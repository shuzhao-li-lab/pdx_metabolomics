"""Primary vs metastatic models (Figure 3), analysed so that tumor type is not mistaken for origin.

In the SM campaign origin (metastatic yes/no) is confounded with tumor type: Brain, Bladder and Soft tissue are primary, Colorectal, Stomach, Pancreas, Appendix, Anal and Skin are metastatic and only Lung has both.
The unit of the origin test is therefore the BLOCK (tumor type x origin, 11 blocks: 4 primary, 7 metastatic): the effect of a compound is the mean of the metastatic block means minus the mean of the primary block means, and the
null is the exact distribution over all 330 ways of calling 7 of the 11 blocks metastatic (minimum p = 1/330). Sets of compounds (lipid classes, pathways) use the same labelings, so correlated compounds move together."""
import itertools
import numpy as np, pandas as pd
import atlas_config as cfg, atlas_models as am


def origin_table(man):
    one = man[man["sample_class"] == "biological"].drop_duplicates("piece_uid")
    t = one.groupby("model_id").agg(type=("cancer_type_plot", "first"), met=("metastatic", "first"), site=("sample_site", "first"), sex=("sex", "first"), mice=("mouse_key", "nunique"), pieces=("piece_uid", "nunique"))
    t["origin"] = np.where(t["met"] == "yes", "metastatic", "primary"); t["block"] = t["type"] + " (" + np.where(t["met"] == "yes", "met", "prim") + ")"; return t


def block_matrix(M, otab):
    """Blocks x compounds (mean of the model means of the block, NaN-aware)."""
    X = M.loc[otab.index].to_numpy(float); blocks = sorted(otab["block"].unique()); B = np.vstack([np.nanmean(X[(otab["block"] == b).to_numpy()], axis=0) for b in blocks])
    isM = np.array([b.endswith("(met)") for b in blocks]); return B, blocks, isM


def labelings(n_blocks, k):
    combos = list(itertools.combinations(range(n_blocks), k)); labs = np.zeros((len(combos), n_blocks), bool)
    for i, c in enumerate(combos): labs[i, list(c)] = True
    return labs


def effects_all(B, labs):
    """Effect (metastatic - primary, log2) of every compound under every labeling: (labelings x compounds)."""
    with np.errstate(all="ignore"):
        return np.vstack([np.nanmean(B[l], 0) - np.nanmean(B[~l], 0) for l in labs])


def observed_index(labs, isM):
    return int(np.where((labs == isM[None, :]).all(1))[0][0])


def set_test(E, obs_idx, positions):
    """Mean effect of a set of compounds under every labeling: observed value, exact two-sided p (share of labelings with |mean| at least as large), the null."""
    stat = np.nanmean(E[:, positions], axis=1); o = stat[obs_idx]; p = float(np.mean(np.abs(stat) >= abs(o) - 1e-12)); return o, p, stat


def leave_one_block_out(B, isM, positions):
    """Mean effect of a set after dropping each block in turn (a side must keep at least 2 blocks). Returns {block index: mean effect}."""
    out = {}
    for b in range(len(isM)):
        keep = np.arange(len(isM)) != b; m, p = isM & keep, (~isM) & keep
        if m.sum() < 2 or p.sum() < 2: continue
        with np.errstate(all="ignore"): out[b] = float(np.nanmean((np.nanmean(B[m], 0) - np.nanmean(B[p], 0))[positions]))
    return out


def within_type(M, otab, ty, positions):
    """The only contrast inside one tumor type (Lung): every way of calling k of its n models metastatic (exact). Returns observed mean effect of the set, exact p, null."""
    sub = otab[otab["type"] == ty]; X = M.loc[sub.index].to_numpy(float); isM = (sub["origin"] == "metastatic").to_numpy(); k = int(isM.sum())
    if k == 0 or k == len(sub): return np.nan, np.nan, np.array([])
    labs = labelings(len(sub), k)
    with np.errstate(all="ignore"): E = np.vstack([np.nanmean(X[l], 0) - np.nanmean(X[~l], 0) for l in labs])
    o_idx = observed_index(labs, isM); return set_test(E, o_idx, positions)


def welch_origin(M, otab):
    """Naive model-level test (metastatic vs primary models, tumor type ignored): effect, p, q."""
    X = M.loc[otab.index].to_numpy(float); m = (otab["origin"] == "metastatic").to_numpy(); e, p, se, nG, nR = am.welch_full(X[m], X[~m]); return e, p, am.bh(p)


# ---------------------------------------------------------------------------------------------------- pathways (Human-GEM, neutral mass)
def neutral_masses(key):
    """Neutral mass of the representative feature of every empirical compound (khipu neutral_formula_mass), indexed by compound key."""
    import atlas_common as ac
    P = ac.cohort_paths(key); parts = []
    for m in cfg.MODES:
        raw = pd.read_csv(P["raw"] / f"asari_annotation_{m}.tsv", sep="\t"); raw.columns = [c.strip() for c in raw.columns]; raw = raw[["[peak]id_number", "neutral_formula_mass"]].drop_duplicates("[peak]id_number")
        raw["key"] = f"{key}:{m}:" + raw["[peak]id_number"].astype(str); parts.append(pd.to_numeric(raw.set_index("key")["neutral_formula_mass"], errors="coerce"))
    return pd.concat(parts)


def load_gem_cached(cache_dir):
    """Human-GEM compounds and pathways (cached). Downloads the model when the file is missing."""
    import urllib.request, gem_pathways as gp
    yml = cfg.GEM_YML
    if not yml.is_file() and not (cache_dir / "gem_compounds.json").is_file():
        yml.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(cfg.GEM_URL, yml)
    return gp.load_gem(yml, cache_dir)


def pathway_sets(columns, neutral, mets, pathways, ppm=None, min_n=None):
    """Returns ({pathway: array of column positions}, number of compounds with a candidate, {(pathway, position): Human-GEM name}) for the compounds whose neutral mass matches a Human-GEM compound of that pathway (every isomeric candidate counts, as in mummichog)."""
    import gem_pathways as gp
    ppm = ppm or cfg.GEM_PPM; min_n = min_n or cfg.MIN_PATHWAY_COMPOUNDS
    masses = np.array([neutral.get(c, np.nan) for c in columns], float); cands = gp.match_masses(masses, mets, ppm); key_of = mets["key"].to_numpy()
    pw_of = {}
    for p_, keys in pathways.items():
        for k in keys: pw_of.setdefault(k, []).append(p_)
    sets, names = {}, {}
    for j, cl in enumerate(cands):
        for i in cl:
            for p_ in pw_of.get(key_of[i], []):
                if j not in sets.setdefault(p_, []): sets[p_].append(j); names[(p_, j)] = str(mets["name"].to_numpy()[i])
    return {p_: np.array(v) for p_, v in sets.items() if len(v) >= min_n}, int(sum(1 for c in cands if c)), names


def mt_origin_table(xlsx):
    """MT campaign: 'Tumor Type' of the implanted patient tumor of every model (Primary Malignancy, Recurrent/Relapse, Metastatic) from the JAX model table (20240125_sample_info.xlsx)."""
    raw = pd.read_excel(xlsx, header=None); rows = []
    for _, r in raw.iterrows():
        v = r.iloc[:10].tolist()
        if isinstance(v[0], str) and v[0].startswith("TM") and isinstance(v[8], str):
            rows.append(dict(model_code=v[0], aka=v[2], sex=v[3], age=v[4], specimen_site=v[5], primary_site=v[6], diagnosis=v[7], tumor_type=v[8]))
    t = pd.DataFrame(rows); t["implanted_tumor"] = np.where(t["tumor_type"].str.contains("Metast", case=False), "metastatic", np.where(t["tumor_type"].str.contains("Recurr|Relapse", case=False), "recurrent", "primary")); return t


# ------------------------------------------------------------------------------------------------ groups of named compounds and indices
def aggregate_by_name(X, names, positions):
    """Average the columns of X (rows x compounds) that carry the same name (adducts and modes of one compound are not independent compounds). Returns (rows x unique names, list of names)."""
    d = {}
    for n, p in zip(names, positions): d.setdefault(str(n).lower(), []).append(int(p))
    keys = list(d)
    with np.errstate(all="ignore"):
        out = np.column_stack([np.nanmean(X[:, d[k]], axis=1) for k in keys])
    return out, keys


def index_stat(vec, ia, ib=None):
    """Mean of the compounds ia minus mean of the compounds ib (vec = effect per unique compound)."""
    a = np.nanmean(vec[ia])
    return a if ib is None else a - np.nanmean(vec[ib])
