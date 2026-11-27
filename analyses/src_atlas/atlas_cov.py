"""Coverage of the PDX atlas at the level of chemical classes, metabolic subsystems (pathways), reactions and genes of the human metabolic network (Human-GEM), and comparison with published resources.
Detection tiers for a network metabolite (cumulative): name (a named compound of evidence level 1-4 has the same canonical name or a synonym), annotated (a named compound of level 1-4 has a neutral mass within the tolerance: the annotation
and the mass agree, the name differs), and mass-only (an unannotated or level 5 empirical compound has a neutral mass within the tolerance: ambiguous, because isomers share a mass)."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

NON_PATHWAY = {"Transport reactions", "Exchange/demand reactions", "Isolated", "Miscellaneous", "Artificial reactions", "Pool reactions"}


def gem_reactions(yml_path, cache_dir=None):
    """All reactions of Human-GEM (directional or not) as a list of dicts: id, subsystem (one per reaction), genes (Ensembl ids), keys (metabolites of the reaction, compartments collapsed with the key name|formula), reversible.
    Cached as JSON."""
    import yaml
    import gem_pathways as gp
    cache = Path(cache_dir) / "gem_reactions.json" if cache_dir else None
    if cache is not None and cache.is_file(): return json.load(open(cache))
    Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader); top = gp._omap(yaml.load(open(yml_path), Loader=Loader)); top = {k: v for item in top for k, v in item.items()} if isinstance(top, list) else top
    key_of = {m["id"]: f"{m.get('name')}|{m.get('formula')}" for m in top["metabolites"]}; out = []
    for r in top["reactions"]:
        s = r.get("subsystem"); s = s[0] if isinstance(s, list) and s else (s if isinstance(s, str) else "Miscellaneous"); lb, ub = float(r.get("lower_bound", 0) or 0), float(r.get("upper_bound", 0) or 0)
        out.append(dict(id=r["id"], subsystem=s, genes=sorted(set(re.findall(r"ENSG\d+", str(r.get("gene_reaction_rule") or "")))), keys=sorted({key_of[m] for m in (r.get("metabolites") or {}) if m in key_of}), reversible=bool(lb < 0 < ub)))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(cache, "w"))
    return out


def hub_keys(reactions, max_reactions=25):
    """Metabolites used by more than max_reactions reactions (water, H+, ATP, CoA, NADH ...): they say nothing about a pathway and are left out of the coverage denominators."""
    from collections import Counter
    c = Counter(k for r in reactions for k in r["keys"]); return {k for k, n in c.items() if n > max_reactions}


def detected_tiers(UNI, names, mets, ppm=5.0, max_cand=5):
    """GEM metabolite keys detected by tier. Returns (dict tier -> set of keys, neutral masses of the empirical compounds): 'name' (named compound, level 1-4, same canonical name or synonym), 'annot_mass' (named compound with a neutral mass within ppm of
    the metabolite; at most max_cand candidates), 'mass' (unannotated or level 5 compound within ppm; at most max_cand candidates). Cumulative sets: t['annot'] = name + annot_mass; t['any'] = annot + mass."""
    import atlas_origin as ao, gem_pathways as gp, atlas_ext as ex
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]; neutral = np.where(UNI["key_SM"].notna(), UNI["key_SM"].map(nm), UNI["key_MT"].map(nm)).astype(float)
    cands = gp.match_masses(neutral, mets, ppm); mkey = mets["key"].to_numpy(); mname = mets["name"].astype(str).map(ex.canon).to_numpy(); syn = ex.atlas_synonyms(UNI).groupby("u")["k"].apply(set).to_dict(); by_name = {}
    for i, n_ in enumerate(mname): by_name.setdefault(n_, set()).add(mkey[i])
    t = dict(name=set(), annot_mass=set(), mass=set())
    for u, cl in zip(UNI.index, cands):
        lv = UNI.at[u, "level"]; named = lv in ("L1a", "L1b", "L2", "L3/4")
        if named and u in syn and syn[u]: t["name"] |= set().union(*[by_name.get(s, set()) for s in syn[u]])
        if cl and len(cl) <= max_cand: t["annot_mass" if named else "mass"] |= {mkey[i] for i in cl}
    t["annot"] = t["name"] | t["annot_mass"]; t["any"] = t["annot"] | t["mass"]; return t, pd.Series(neutral, index=UNI.index)


def subsystem_coverage(reactions, hubs, tiers, min_size=5, universe=None):
    """Per subsystem (pathways only): number of non-hub metabolites (restricted to `universe` if given: e.g. the metabolites inside the mass range of the data), how many are detected by tier (cumulative: name, annotated, any), reactions and the
    reactions touched by a detected metabolite, genes and the genes covered. A reaction is touched when at least one of its non-hub metabolites is detected."""
    rows = []
    for s in sorted({r["subsystem"] for r in reactions} - NON_PATHWAY):
        rs = [r for r in reactions if r["subsystem"] == s]; ks = {k for r in rs for k in r["keys"]} - hubs
        if universe is not None: ks &= universe
        if len(ks) < min_size: continue
        def touched(det): return [r for r in rs if (set(r["keys"]) - hubs) & det]
        tn, ta, ty = touched(tiers["name"]), touched(tiers["annot"]), touched(tiers["any"])
        rows.append(dict(subsystem=s, metabolites=len(ks), name=len(ks & tiers["name"]), annot=len(ks & tiers["annot"]), any=len(ks & tiers["any"]), reactions=len(rs), rx_name=len(tn), rx_annot=len(ta), rx_any=len(ty),
                         genes=len({g for r in rs for g in r["genes"]}), genes_annot=len({g for r in ta for g in r["genes"]}), genes_any=len({g for r in ty for g in r["genes"]})))
    return pd.DataFrame(rows).set_index("subsystem")


def lipid_category(name):
    """LIPID MAPS category of a named lipid from its shorthand name (fallback when RefMet is not available): returns None for non-lipids."""
    import atlas_lipids as al
    p = al.parse_lipid_full(str(name))
    if not p: return None
    c = p["cls"]; sphingo = {"Cer", "SM", "HexCer", "GlcCer", "GalCer", "SPB", "Hex2Cer", "LacCer", "CerP", "SHexCer", "Cer-P", "Cer[NS]", "Cer[NDS]", "Cer[AS]"}; gpl = {"PC", "PE", "PS", "PI", "PG", "PA", "LPC", "LPE", "LPS", "LPI", "LPG", "LPA", "CL", "PEtOH"}; gl = {"TG", "TAG", "DG", "DAG", "MG", "MAG"}
    return "Sphingolipids" if c in sphingo else "Glycerophospholipids" if c in gpl else "Glycerolipids" if c in gl else "Fatty Acyls" if c in {"FA", "FFA", "CAR", "ACar", "AcylCar", "NAE", "FAHFA"} else "Lipids (other)"


# published resources used for the comparison (numbers from the cited papers; edit here)
PUBLISHED = [
    dict(resource="CCLE metabolomics (2019)", sample="928 cancer cell lines", metabolites=225, note="124 polar + 101 lipid species; targeted LC-MS", year=2019),
    dict(resource="Mouse brain atlas (2021)", sample="640 brain samples, 10 regions", metabolites=1547, note="three untargeted platforms; annotated", year=2021),
    dict(resource="Mouse organ atlas (2025)", sample="22 tissues, 4 matrices", metabolites=2875, note="MS/MS-annotated", year=2025),
    dict(resource="Human Metabolome Atlas (2026)", sample="70 cell lines, 22 tissues", metabolites=1768, note="highest identification confidence; >50 lipid classes", year=2026),
]


# ------------------------------------------------------------------------------------------------ RefMet classes
LIPID_ALIAS = {"Acylcarnitine": "CAR", "TAG": "TG", "DAG": "DG", "MAG": "MG", "FFA": "FA"}


def _read_refmet_table(path, nrows=None):
    """Reads a RefMet file into a DataFrame with the columns refmet_name, exactmass (float), super_class, main_class, sub_class (+ identifiers when present). Handles the REST download (JSON: a dictionary of rows {"Row1": {name, exactmass, ...}, ...}),
    other JSON layouts and CSV / TSV files."""
    import json
    p = str(path)
    if p.lower().endswith(".json"):
        d = json.load(open(p, encoding="utf8"))
        if isinstance(d, dict) and d and all(isinstance(v, dict) for v in itertools_islice(d.values(), 5)):
            R = pd.DataFrame.from_dict(d, orient="index")
        else: R = pd.DataFrame(d)
    else:
        try: R = pd.read_csv(p, low_memory=False)
        except Exception: R = pd.read_csv(p, sep=None, engine="python")
    if nrows is not None: R = R.head(nrows)
    R.columns = [str(c).strip() for c in R.columns]; R = R.rename(columns={"name": "refmet_name"}) if "refmet_name" not in R.columns and "name" in R.columns else R
    if "exactmass" in R.columns: R["exactmass"] = pd.to_numeric(R["exactmass"], errors="coerce")
    return R.reset_index(drop=True)


def itertools_islice(it, n):
    import itertools
    return itertools.islice(it, n)


def find_refmet(search_dir, explicit=None):
    """Finds a RefMet file and tells which kind it is: 'converter' (output of the RefMet name converter: has the submitted name) or 'database' (the complete RefMet table: refmet_name, exactmass, super_class, main_class; CSV or the JSON
    of the REST download). `explicit` (a path) is tried first; otherwise every CSV, TSV or JSON with 'refmet' in its name under search_dir is checked and other files (e.g. the list of names that we write for the converter) are ignored.
    Returns (path, kind) or (None, None)."""
    import glob, os
    cands = ([str(explicit)] if explicit is not None and os.path.isfile(str(explicit)) else []) + sorted(glob.glob(os.path.join(str(search_dir), "**", "*refmet*"), recursive=True))
    for p in cands:
        if not p.lower().endswith((".csv", ".tsv", ".txt", ".json")): continue
        try: head = _read_refmet_table(p, nrows=5)
        except Exception: continue
        cols = [str(c).lower().replace("_", " ").strip() for c in head.columns]
        if any(("input" in c or "original" in c or "submitted" in c) for c in cols) and any("main" in c for c in cols): return p, "converter"
        if "refmet name" in cols and "exactmass" in cols and any("main" in c for c in cols): return p, "database"
    return None, None


def load_refmet_database(path):
    return _read_refmet_table(path)


def classify_with_refmet_db(named, R, ppm=5.0):
    """Classes (RefMet super, main, sub class) of the named compounds from the complete RefMet table, in three steps: (1) lipids: the lipid class parsed from the name (LIPID MAPS shorthand) takes the classes that RefMet gives to entries of
    that class; (2) other compounds: exact canonical name (or synonym of our library) equal to a RefMet name; (3) the rest: neutral mass within ppm of RefMet exact masses when all matches have the SAME main class. Returns a DataFrame
    (name, level, super_class, main_class, sub_class, method); compounds without a class get 'not classified'."""
    import atlas_ext as ex, atlas_lipids as al, atlas_origin as ao
    R = R.copy(); tok = R["refmet_name"].astype(str).str.extract(r"^([A-Za-z][A-Za-z0-9\[\]\-]*)\s+(?:[OP]-)?\d+:\d+")[0]; lip = R.assign(tok=tok).dropna(subset=["tok"])
    cls_map = lip.groupby("tok").apply(lambda g: g.groupby(["super_class", "main_class", "sub_class"]).size().idxmax()).to_dict()
    R["canon"] = R["refmet_name"].astype(str).map(ex.canon); byname = R.drop_duplicates("canon").set_index("canon"); Rs = R.dropna(subset=["exactmass"]).sort_values("exactmass"); em = Rs["exactmass"].to_numpy()
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]; neutral = np.where(named["key_SM"].notna(), named["key_SM"].map(nm), named["key_MT"].map(nm)).astype(float); out = []
    for (u, r), x in zip(named.iterrows(), neutral):
        nmv = str(r["name"]); p = al.parse_lipid_full(nmv); cls = (p or {}).get("cls"); cls = LIPID_ALIAS.get(cls, cls); sup = main = sub = None; method = "not classified"
        if cls in cls_map: sup, main, sub = cls_map[cls]; method = "lipid class"
        else:
            c = ex.canon(nmv)
            if c in byname.index: e = byname.loc[c]; sup, main, sub = e["super_class"], e["main_class"], e["sub_class"]; method = "name"
            elif np.isfinite(x):
                lo, hi = np.searchsorted(em, x * (1 - ppm * 1e-6)), np.searchsorted(em, x * (1 + ppm * 1e-6)); s = Rs.iloc[lo:hi]
                if len(s) and s["main_class"].nunique() == 1: sup, main, sub = s["super_class"].iloc[0], s["main_class"].iloc[0], s["sub_class"].mode().iloc[0]; method = "mass (one main class)"
        out.append(dict(name=nmv, level=r["level"], super_class=sup if sup is not None else "not classified", main_class=main if main is not None else "not classified", sub_class=sub, method=method))
    return pd.DataFrame(out, index=named.index)


# ------------------------------------------------------------------------------------------------ coverage per PDX model and tumor type
def compound_key_sets(UNI, names, mets, ppm=5.0, max_cand=5):
    """For every empirical compound the Human-GEM metabolite keys it supports: name_keys (named compound, level 1-4, same canonical name or synonym) and mass_keys (neutral mass within ppm, at most max_cand candidates), and whether the
    compound is named. Returns (dict u -> (name_keys, mass_keys, named), neutral masses)."""
    import atlas_origin as ao, gem_pathways as gp, atlas_ext as ex
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]; neutral = np.where(UNI["key_SM"].notna(), UNI["key_SM"].map(nm), UNI["key_MT"].map(nm)).astype(float)
    cands = gp.match_masses(neutral, mets, ppm); mkey = mets["key"].to_numpy(); mname = mets["name"].astype(str).map(ex.canon).to_numpy(); syn = ex.atlas_synonyms(UNI).groupby("u")["k"].apply(set).to_dict(); by_name = {}
    for i, n_ in enumerate(mname): by_name.setdefault(n_, set()).add(mkey[i])
    out = {}
    for u, cl in zip(UNI.index, cands):
        named = UNI.at[u, "level"] in ("L1a", "L1b", "L2", "L3/4"); nk = set()
        if named and u in syn and syn[u]: nk = set().union(*[by_name.get(s, set()) for s in syn[u]])
        mk = {mkey[i] for i in cl} if (cl and len(cl) <= max_cand) else set(); out[u] = (nk, mk, named)
    return out, pd.Series(neutral, index=UNI.index)


def tiers_of(compounds, cks):
    """Detection tiers (cumulative sets of metabolite keys) supported by a set of empirical compounds: name, annot (= name + mass match of a named compound), any (= annot + mass match of an unannotated compound)."""
    name, am, mass = set(), set(), set()
    for u in compounds:
        nk, mk, named = cks[u]; name |= nk
        (am if named else mass).update(mk)
    annot = name | am; return dict(name=name, annot=annot, any=annot | mass)


def model_detection(D, UNI):
    """Detected empirical compounds (index of UNI) of every PDX model: the compounds with a model-level value (detected in the model) among the compounds present in the dataset of the model. D[k]['M'] = models x compound keys."""
    det = {}
    for k, d in D.items():
        key2u = {kk: u for u, kk in UNI["key_" + k].dropna().items()}; M = d["M"]
        for m in M.index: det[m] = {key2u[c] for c in M.columns[M.loc[m].notna().to_numpy()] if c in key2u}
    return det


def model_network_coverage(det, cks, reactions, hubs, universe, subsystems):
    """Per model: named compounds detected, network metabolites detected (annotated tier and any tier; fraction of the non-hub metabolites of the pathway subsystems inside the mass range), reactions touched and genes covered (fractions), and the
    fraction of the metabolites of every subsystem detected (annotated tier). Returns (per-model table, models x subsystems matrix of fractions)."""
    pathrx = [r for r in reactions if r["subsystem"] not in NON_PATHWAY]; allm = ({k for r in pathrx for k in r["keys"]} - hubs) & universe; genes = {g for r in pathrx for g in r["genes"]}; rx_of = {}
    for i, r in enumerate(pathrx):
        for k in set(r["keys"]) - hubs: rx_of.setdefault(k, []).append(i)
    sub_keys = {s: ({k for r in reactions if r["subsystem"] == s for k in r["keys"]} - hubs) & universe for s in subsystems}; rows, mat = [], {}
    for m, comp in det.items():
        T = tiers_of(comp, cks); row = dict(model=m, named=sum(1 for u in comp if cks[u][2]))
        for t in ("annot", "any"):
            d = T[t] & allm; touched = {i for k in d for i in rx_of.get(k, [])}; row["met_" + t] = len(d) / len(allm); row["rx_" + t] = len(touched) / len(pathrx); row["gene_" + t] = len({g for i in touched for g in pathrx[i]["genes"]}) / len(genes)
        rows.append(row); mat[m] = {s: len(sub_keys[s] & T["annot"]) / len(sub_keys[s]) for s in subsystems}
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(mat).T


# ------------------------------------------------------------------------------------------------ network of subsystems
def subsystem_network(reactions, hubs, universe, subsystems, min_shared=2):
    """Network of the metabolic subsystems: two subsystems are linked when they share at least min_shared non-hub metabolites (shared intermediates; metabolites inside `universe`); edge weight = number shared. Returns (graph, dict subsystem -> metabolite set)."""
    import networkx as nx
    sk = {s: ({k for r in reactions if r["subsystem"] == s for k in r["keys"]} - hubs) & universe for s in subsystems}; G = nx.Graph(); G.add_nodes_from(subsystems)
    for a in range(len(subsystems)):
        for b in range(a + 1, len(subsystems)):
            w = len(sk[subsystems[a]] & sk[subsystems[b]])
            if w >= min_shared: G.add_edge(subsystems[a], subsystems[b], weight=w)
    return G, sk


def network_layout(G, k_scale=3.4, seed=7, iters=1500, strip_y=-0.14):
    """Positions in [0, 1]^2 for the largest connected component (force-directed with the shared-metabolite weights); the other (small) components are put in a strip below. Also returns the modules (Louvain communities) of the
    main component and the list of nodes of the strip."""
    import networkx as nx
    comps = sorted(nx.connected_components(G), key=len, reverse=True); main = comps[0]; H = G.subgraph(main).copy(); mods = sorted(nx.community.louvain_communities(H, weight="weight", seed=1), key=len, reverse=True)
    pos = nx.spring_layout(H, weight="weight", seed=seed, k=k_scale / np.sqrt(len(main)), iterations=iters); A = np.array(list(pos.values())); lo, hi = A.min(0), A.max(0); pos = {s: (np.array(p) - lo) / (hi - lo) for s, p in pos.items()}
    rest = [s for c in comps[1:] for s in sorted(c)]
    for q, s in enumerate(rest): pos[s] = np.array([0.03 + q * (0.94 / max(1, len(rest) - 1)), strip_y])
    return pos, mods, rest, H


def relax_nodes(pos, nodes, radii, iters=600, step=0.5, bounds=(0.0, 1.0, 0.0, 1.0)):
    """Moves nodes apart until their circles (radius in axis units) no longer overlap (simple pairwise relaxation)."""
    P = np.array([pos[s] for s in nodes], float); R = np.array([radii[s] for s in nodes], float)
    for _ in range(iters):
        moved = False
        for i in range(len(nodes)):
            d = P - P[i]; dist = np.sqrt((d ** 2).sum(1)); need = R + R[i] + 0.002 - dist; need[i] = 0
            for j in np.where(need > 0)[0]:
                v = (P[j] - P[i]) / (dist[j] + 1e-9) if dist[j] > 1e-9 else np.random.default_rng(i * 7 + j).normal(size=2); P[j] += v * need[j] * step / 2; P[i] -= v * need[j] * step / 2; moved = True
        P[:, 0] = np.clip(P[:, 0], bounds[0], bounds[1]); P[:, 1] = np.clip(P[:, 1], bounds[2], bounds[3])
        if not moved: break
    return {s: P[i] for i, s in enumerate(nodes)}


def place_labels(fig, ax, items, fontsize, dpi=100, blocked=()):
    """Greedy placement of text labels without overlap. items: list of (text, (x, y) data position, node radius in pixels), in order of priority. A label is tried at 12 angles and 3 distances around its node and kept at the first position
    whose box overlaps neither a placed label, a node circle nor a blocked box; labels that do not fit are skipped. Returns a list of (text, xy, dx_points, dy_points, ha, va) and the list of skipped texts."""
    fig.canvas.draw(); tr = ax.transData; ab = ax.get_window_extent(); k = dpi / 72.0
    nodes = [(tr.transform(xy), r) for _, xy, r in items]; boxes = [tuple(b) for b in blocked]; out, skipped = [], []
    def hit(b1, b2): return not (b1[2] < b2[0] or b2[2] < b1[0] or b1[3] < b2[1] or b2[3] < b1[1])
    for idx, (text, xy, r) in enumerate(items):
        px = tr.transform(xy); w = len(text) * fontsize * 0.53 * k; h = fontsize * 1.25 * k; done = False
        for rad in (r + 5 * k, r + 14 * k, r + 26 * k):
            for ang in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                dx = np.cos(np.radians(ang)) * rad; dy = np.sin(np.radians(ang)) * rad; ha = "left" if dx > 3 * k else ("right" if dx < -3 * k else "center"); va = "bottom" if dy > 3 * k else ("top" if dy < -3 * k else "center")
                x0 = px[0] + dx - (0 if ha == "left" else (w if ha == "right" else w / 2)); y0 = px[1] + dy - (0 if va == "bottom" else (h if va == "top" else h / 2)); box = (x0, y0, x0 + w, y0 + h)
                if box[0] < ab.x0 or box[2] > ab.x1 or box[1] < ab.y0 or box[3] > ab.y1: continue
                if any(hit(box, b) for b in boxes): continue
                if any(hit(box, (n[0][0] - n[1], n[0][1] - n[1], n[0][0] + n[1], n[0][1] + n[1])) for j, n in enumerate(nodes) if j != idx): continue
                boxes.append(box); out.append((text, xy, dx / k, dy / k, ha, va)); done = True; break
            if done: break
        if not done: skipped.append(text)
    return out, skipped


# ------------------------------------------------------------------------------------------------ published resources
CCLE_LINEAGE_TYPE = {"breast": "Breast", "colorectal": "Colorectal", "glioma": "Glioblastoma", "lung_NSC": "Lung", "lung_small_cell": "Lung", "pancreas": "Pancreas", "stomach": "Stomach", "urinary_tract": "Bladder", "soft_tissue": "Soft Tissue", "melanoma": "Skin"}
CAMP_DATASET_TYPE = {"BRCA1": "Breast", "BRCA2": "Breast", "COAD": "Colorectal", "GBM": "Glioblastoma", "PDAC": "Pancreas"}


def published_overlaps(UNI, lit_dir, cptac_names=None):
    """Overlap of our named compounds (level 1-2 and level 3/4) with the metabolite lists of published resources: CCLE (Li 2019; polar and lipid species, with the cell lines per lineage), the CAMP atlas (Benedetti 2023; harmonized metabolites with the
    cancer-type datasets that measured them), Rao 2025 (melanoma PDX) and, when the names are given, CPTAC glioblastoma (Wang 2021). Names are matched by canonical name or synonym; lipids by class and sum composition (CCLE: their own shorthand).
    Returns a DataFrame with one row per resource or dataset (list size, metabolites matched, our level 1-2 and level 3/4 compounds matched, tumor types in common, cell lines per lineage)."""
    import re
    from collections import defaultdict
    import openpyxl
    import atlas_ext as ex
    S = ex.atlas_synonyms(UNI); c2u, l2u = defaultdict(set), defaultdict(set)
    for r in S.itertuples():
        c2u[r.k].add(r.u)
        if r.lk is not None: l2u[r.lk].add(r.u)
    lvl = UNI["level"].map(lambda x: "L12" if x in ("L1a", "L1b", "L2") else ("L34" if x == "L3/4" else None))
    def match(names, ccle=False):
        us, hit = set(), set()
        for n in names:
            n = str(n); lk = ex.ccle_lip(n) if ccle else ex.lipkey(n); m = c2u.get(ex.canon(n), set()) | (l2u.get(lk, set()) if lk is not None else set())
            for syn in (ex.SYN.get(n, []) if ccle else []): m = m | c2u.get(ex.canon(syn), set())
            if m: us |= m; hit.add(n)
        return us, len(hit)
    rows = []
    def add(label, names, types, extra=None, ccle=False):
        us, h = match(names, ccle); rows.append(dict(resource=label, list_size=len(names), matched=h, our_L12=sum(1 for u in us if lvl[u] == "L12"), our_L34=sum(1 for u in us if lvl[u] == "L34"), types=types, extra=extra or {}))
    try:
        X, L = ex.load_ccle(ex.find_file(lit_dir, "41591_2019_404_MOESM2_ESM.xlsx")); cnt = {}
        for lin, t in CCLE_LINEAGE_TYPE.items(): cnt[t] = cnt.get(t, 0) + int((L == lin).sum())
        add("CCLE metabolomics (2019)", list(X.columns), list(cnt), cnt, ccle=True)
    except Exception as e: print("CCLE not available:", type(e).__name__, e)
    try:
        wb = openpyxl.load_workbook(ex.find_file(lit_dir, "42255_2023_817_MOESM2_ESM.xlsx"), read_only=True, data_only=True); rows5 = list(wb["table_S5"].iter_rows(min_row=2, values_only=True)); hdr = rows5[0]; df = pd.DataFrame(rows5[1:], columns=hdr); ds = list(hdr[7:])
        met = df.drop_duplicates("Metabolite").set_index("Metabolite")[ds].replace({"NA": np.nan}).astype(float); add("CAMP atlas, all datasets", list(met.index), [])
        for d, t in CAMP_DATASET_TYPE.items():
            if d in ds: add(f"CAMP {t.lower()} ({d})", list(met.index[met[d].notna()]), [t])
    except Exception as e: print("CAMP not available:", type(e).__name__, e)
    if cptac_names: add("CPTAC glioblastoma (2021)", list(cptac_names), ["Glioblastoma"])
    try:
        S4, _s6 = ex.load_rao(ex.find_file(lit_dir, "42255_2025_1338_MOESM2_ESM.xlsx")); add("Rao 2025 melanoma PDX", list(S4["metabolite"].astype(str)), ["Skin"])
    except Exception as e: print("Rao not available:", type(e).__name__, e)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ metabolite identities and pathway maps
def gem_full(yml_path, tsv_path=None, cache_dir=None):
    """Human-GEM in one pass: (table of the metabolites collapsed over compartments, reactions with roles). The metabolite table is indexed by the key name|formula and holds the identifiers of the compartment copies (from metabolites.tsv:
    PubChem, KEGG, HMDB, ChEBI, LIPID MAPS, InChI) as '|'-joined strings. Reactions: id, subsystem, genes (Ensembl), substrates and products (keys; by the sign of the stoichiometry), reversible."""
    import yaml, re, pickle
    import gem_pathways as gp
    cache = Path(cache_dir) / "gem_full.pkl" if cache_dir else None
    fp = (Path(yml_path).stat().st_size, Path(tsv_path).stat().st_size if tsv_path and Path(tsv_path).is_file() else 0)
    if cache is not None and cache.is_file():
        d = pickle.load(open(cache, "rb"))
        if d.get("fp") == fp: return d["mets"], d["rx"]
    Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader); top = gp._omap(yaml.load(open(yml_path), Loader=Loader)); top = {k: v for item in top for k, v in item.items()} if isinstance(top, list) else top
    rows = [dict(mid=m["id"], name=m.get("name"), formula=m.get("formula")) for m in top["metabolites"]]; M = pd.DataFrame(rows); M["name"] = M["name"].map(lambda x: str(x)); M["formula"] = M["formula"].map(lambda x: str(x)); M["key"] = M["name"] + "|" + M["formula"]; key_of = {m_: str(k_) for m_, k_ in zip(M["mid"], M["key"])}
    if tsv_path and Path(tsv_path).is_file():
        T = pd.read_csv(tsv_path, sep="\t", dtype=str).rename(columns={"mets": "mid"}); cols = {"metPubChemID": "pubchem", "metKEGGID": "kegg", "metHMDBID": "hmdb", "metChEBIID": "chebi", "metLipidMapsID": "lipidmaps", "metInChI": "inchi"}
        M = M.merge(T[["mid"] + [c for c in cols if c in T.columns]].rename(columns=cols), on="mid", how="left")
    for c in ("pubchem", "kegg", "hmdb", "chebi", "lipidmaps", "inchi"):
        if c not in M.columns: M[c] = np.nan
    def j(s): v = sorted({str(x) for x in s.dropna() if str(x) not in ("", "nan")}); return "|".join(v)
    mets = M.groupby("key").agg(name=("name", "first"), formula=("formula", "first"), pubchem=("pubchem", j), kegg=("kegg", j), hmdb=("hmdb", j), chebi=("chebi", j), lipidmaps=("lipidmaps", j), inchi=("inchi", j))
    rx = []
    for r in top["reactions"]:
        s = r.get("subsystem"); s = s[0] if isinstance(s, list) and s else (s if isinstance(s, str) else "Miscellaneous"); lb, ub = float(r.get("lower_bound", 0) or 0), float(r.get("upper_bound", 0) or 0); subs_, prods = set(), set()
        for mid, c in (r.get("metabolites") or {}).items():
            if mid in key_of: (prods if c > 0 else subs_).add(key_of[mid])
        rx.append(dict(id=r["id"], subsystem=s, genes=sorted(set(re.findall(r"ENSG\d+", str(r.get("gene_reaction_rule") or "")))), substrates=sorted(subs_), products=sorted(prods), reversible=bool(lb < 0 < ub)))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True); pickle.dump(dict(fp=fp, mets=mets, rx=rx), open(cache, "wb"))
    return mets, rx


def refmet_ids(R):
    """Identifier columns of a RefMet table in a uniform form: refmet_name (canonical name in 'canon'), pubchem_cid, inchi_key and, when the table has them, kegg_id, hmdb_id, chebi_id, lipidmaps_id."""
    import atlas_ext as ex
    R = R.copy(); R["canon"] = R["refmet_name"].astype(str).map(ex.canon); return R.drop_duplicates("canon").set_index("canon")


def id_confirmed_keys(named, UNI, RI, met_table):
    """Metabolites of Human-GEM whose identity is CONFIRMED by an identifier: the named compound is looked up in RefMet by canonical name or synonym; its PubChem CID (and KEGG, HMDB, ChEBI, LIPID MAPS IDs when the RefMet table has them; InChIKey when
    rdkit is installed and the InChI of the metabolite can be converted) must equal an identifier of the metabolite. Returns dict compound -> set of metabolite keys and the number of compounds found in RefMet."""
    import atlas_ext as ex
    from collections import defaultdict
    idx = defaultdict(set)
    def add(kind, ser):
        for key, v in ser.items():
            for x in str(v).split("|"):
                if x and x != "nan": idx[(kind, x.strip().upper())].add(key)
    add("pubchem", met_table["pubchem"]); add("kegg", met_table["kegg"]); add("hmdb", met_table["hmdb"]); add("chebi", met_table["chebi"].str.replace("CHEBI:", "", regex=False)); add("lipidmaps", met_table["lipidmaps"])
    try:
        from rdkit import Chem
        from rdkit.Chem.inchi import InchiToInchiKey
        for key, v in met_table["inchi"].items():
            for x in str(v).split("|"):
                if x.startswith("InChI="):
                    k = InchiToInchiKey(x)
                    if k: idx[("inchikey", k)].add(key); idx[("inchikey14", k[:14])].add(key)
    except Exception: pass
    syn = ex.atlas_synonyms(UNI).groupby("u")["k"].apply(set).to_dict(); out, found = {}, 0
    for u in named.index:
        row = None
        for s in sorted(syn.get(u, set())):
            if s in RI.index: row = RI.loc[s]; break
        if row is None: continue
        found += 1; ks = set()
        for kind, col in (("pubchem", "pubchem_cid"), ("kegg", "kegg_id"), ("hmdb", "hmdb_id"), ("chebi", "chebi_id"), ("lipidmaps", "lipidmaps_id")):
            if col in row.index and pd.notna(row[col]):
                for x in str(row[col]).replace(";", "|").replace(",", "|").split("|"):
                    x = x.strip().upper().replace("CHEBI:", "").replace(".0", "") if kind != "pubchem" else x.strip().replace(".0", "")
                    if x: ks |= idx.get((kind, x.upper() if kind != "pubchem" else x), set())
        if "inchi_key" in row.index and pd.notna(row["inchi_key"]):
            k = str(row["inchi_key"]).strip(); ks |= idx.get(("inchikey", k), set()) | idx.get(("inchikey14", k[:14]), set())
        if ks: out[u] = ks
    return out, found


def metabolite_evidence(UNI, CKS, idkeys):
    """Evidence for every Human-GEM metabolite from the named compounds: one row per (metabolite key, compound, tier, level group). Tiers: 'ID' (identifier of the compound equals an identifier of the metabolite), 'name' (canonical name or synonym), 'mass'
    (neutral mass within the tolerance of a named compound: the identity is tentative). Level group: 'L12' (level 1-2) or 'L34' (level 3/4)."""
    rows = []
    for u, (nk, mk, named) in CKS.items():
        if not named: continue
        lg = "L12" if UNI.at[u, "level"] in ("L1a", "L1b", "L2") else "L34"
        for k in idkeys.get(u, ()): rows.append((k, u, "ID", lg))
        for k in nk: rows.append((k, u, "name", lg))
        for k in mk: rows.append((k, u, "mass", lg))
    return pd.DataFrame(rows, columns=["key", "u", "tier", "lg"]).drop_duplicates()


def subsystem_graph(rx_roles, subsystem, hubs, universe):
    """Reaction graph of one subsystem: nodes are the non-hub metabolites (inside `universe`), edges link every substrate to every product of a reaction of the subsystem (edge attribute n = number of reactions)."""
    import networkx as nx
    G = nx.Graph()
    for r in rx_roles:
        if r["subsystem"] != subsystem: continue
        su = [k for k in r["substrates"] if k not in hubs and k in universe]; pr = [k for k in r["products"] if k not in hubs and k in universe]
        for a in su:
            for b in pr:
                if a == b: continue
                if G.has_edge(a, b): G[a][b]["n"] += 1
                else: G.add_edge(a, b, n=1)
    return G


def map_layout(G, seed=3):
    """Positions in [0, 1]^2: Kamada-Kawai layout of the largest connected component; every other component is laid out on its own (small cluster) and put side by side in a strip below. Returns (positions, nodes of the strip)."""
    import networkx as nx
    def lay(H):
        if H.number_of_nodes() <= 2: return {k: np.array([0.0, float(i)]) for i, k in enumerate(H.nodes)}
        return nx.kamada_kawai_layout(H)
    comps = sorted(nx.connected_components(G), key=len, reverse=True); main = comps[0]; pos = lay(G.subgraph(main)); A = np.array(list(pos.values())); lo, hi = A.min(0), A.max(0); span = np.where(hi - lo > 0, hi - lo, 1.0); pos = {k: (np.array(p) - lo) / span for k, p in pos.items()}
    small = comps[1:]; rest = []; n = len(small)
    for q, c in enumerate(small):
        cx = 0.5 if n == 1 else 0.06 + q * (0.88 / (n - 1)); p = lay(G.subgraph(c)); B = np.array(list(p.values())); B = B - B.mean(0); sc = max(np.abs(B).max(), 1e-9); rad = 0.022 * np.sqrt(len(c))
        for k, v in p.items(): pos[k] = np.array([cx, -0.13]) + (np.array(v) - np.array(list(p.values())).mean(0)) / sc * rad; rest.append(k)
    return pos, rest


# ------------------------------------------------------------------------------------------------ detection and annotation summary (empirical compounds, 12C/13C pairing, reference lists)
def paired_empcpds(raw_dir, mode):
    """Empirical compounds (khipus) of one acquisition mode that are 12C/13C paired: the table asari_annotation_<mode>.tsv has, for the same ion form (e.g. M+H+), the M0 peak and the 13C/12C (M+1) peak of the compound. Returns the set of
    empirical compound ids (as strings), the high-confidence compounds of the summary figure."""
    a = pd.read_csv(Path(raw_dir) / f"asari_annotation_{mode}.tsv", sep="\t"); a.columns = [c.strip() for c in a.columns]
    rel = a["[EmpCpd]ion_relation"].fillna("").astype(str); emp = a["[EmpCpd]interim_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True); parts = rel.str.split(",", n=1, expand=True); iso = parts[0].str.strip(); ion = (parts[1] if parts.shape[1] > 1 else pd.Series("", index=a.index)).fillna("").str.strip()
    m0 = set(zip(emp[iso == "M0"], ion[iso == "M0"])); c13 = set(zip(emp[iso == "13C/12C"], ion[iso == "13C/12C"]))
    return {e for e, _ in (m0 & c13)}


def mass_match(masses, ref_masses, ppm=5.0):
    """Boolean per query mass (a reference mass within ppm) and the set of matched reference indices."""
    ref = np.asarray(ref_masses, float); order = np.argsort(ref); r = ref[order]; hit, refs = [], set()
    for m in np.asarray(masses, float):
        tol = m * ppm * 1e-6; a, b = np.searchsorted(r, [m - tol, m + tol + 1e-12]); hit.append(b > a); refs.update(order[a:b].tolist())
    return np.array(hit, bool), refs


def mass_offset_ppm(masses, ref_masses, window=15.0):
    """Systematic mass error of a dataset: median ppm deviation of the neutral masses from the nearest reference mass, among those within +- window ppm."""
    r = np.sort(np.asarray(ref_masses, float)); masses = np.asarray(masses, float); i = np.clip(np.searchsorted(r, masses), 1, len(r) - 1); near = np.where(np.abs(r[i] - masses) < np.abs(r[i - 1] - masses), r[i], r[i - 1]); ppm = (masses - near) / near * 1e6
    ppm = ppm[np.abs(ppm) < window]; return float(np.median(ppm)) if len(ppm) else 0.0


def published_lists(lit_dir, cptac_names=None):
    """Metabolite names of published tumor and cell-line metabolomics resources: CCLE (Li 2019), CAMP atlas (Benedetti 2023), Rao 2025 (melanoma PDX) and, when given, CPTAC glioblastoma (Wang 2021). Returns dict resource -> list of names; a missing resource is skipped."""
    import openpyxl
    import atlas_ext as ex
    out = {}
    try: X, L = ex.load_ccle(ex.find_file(lit_dir, "41591_2019_404_MOESM2_ESM.xlsx")); out["CCLE"] = list(X.columns)
    except Exception as e: print("CCLE not available:", type(e).__name__)
    try:
        wb = openpyxl.load_workbook(ex.find_file(lit_dir, "42255_2023_817_MOESM2_ESM.xlsx"), read_only=True, data_only=True); rows5 = list(wb["table_S5"].iter_rows(min_row=2, values_only=True)); df = pd.DataFrame(rows5[1:], columns=rows5[0]); out["CAMP"] = list(df["Metabolite"].dropna().unique())
    except Exception as e: print("CAMP not available:", type(e).__name__)
    try: S4, _s6 = ex.load_rao(ex.find_file(lit_dir, "42255_2025_1338_MOESM2_ESM.xlsx")); out["Rao 2025"] = list(S4["metabolite"].astype(str))
    except Exception as e: print("Rao not available:", type(e).__name__)
    if cptac_names: out["CPTAC glioblastoma"] = list(cptac_names)
    return out
