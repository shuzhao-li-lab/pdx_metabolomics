"""iPSC atlas annotation library for the PDX atlas.

The iPSC atlas library (four JSON files, one per LC-MS mode) holds experimental MS/MS spectra of compounds annotated in iPSC cell pellets, with their precursor m/z, retention time and the public-library compound they matched (name, formula,
InChIKey). It is used here as an ADDITIONAL MS/MS library for the DDA spectra of the PDX pools, with the scoring and criteria of the MS/MS annotation of the pipeline (legacy/pdx_dda_lcmsms.py: entropy search, cosine, tiers A/B/C):

  1. search_cohort_mode      the clusters of the DDA run (asari ms2_spectra.json) are searched against the library of the mode; the hits are linked to DDA features and tiered (A/B/C) exactly as the pipeline does
  2. augment_evidence        the hits (tier <= cfg.IPSC_MIN_TIER) are carried through the bridge DDA feature -> per-tumor feature to the empirical compounds and the evidence table of the pipeline is updated:
                               no annotation / mass candidate only / formula supported + hit  ->  'MS/MS only' (level 2), name from the library
                               standard only + hit that agrees with the standard              ->  'standard + MS/MS agree' (level 1a)
                               compounds that already have MS/MS evidence are kept (agreement with the iPSC hit is recorded)
  3. rt_mz_candidates        OPTIONAL and not used for the levels: tentative m/z (5 ppm) + retention-time candidates for compounds without MS/MS evidence, with a decoy estimate of random matches

The notebooks read the augmented table through atlas_common.evidence_file (cfg.USE_IPSC_LIBRARY)."""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
import atlas_config as cfg, atlas_common as ac

TIER_RANK = {"A": 0, "B": 1, "C": 2}
NEW_EVIDENCE = ("no annotation", "mass candidate only", "formula supported")


def _legacy():
    p = str(cfg.LEGACY_SRC)
    if p not in sys.path: sys.path.insert(0, p)
    import pdx_dda_lcmsms as L, pdx_dda_viz as V
    return L, V


def library_files(lib_dir):
    """Mode -> JSON file of the iPSC atlas library (file names contain iPSCatlas_<mode>_)."""
    out = {}
    for m in cfg.MODES:
        fs = sorted(Path(lib_dir).glob(f"*iPSCatlas_{m.lower()}_*.json"))
        if fs: out[m] = fs[-1]
    return out


def load_library(lib_dir=None, min_cosine=None, min_peaks=None):
    """The library of every mode as a FlashEntropySearch index (needs the package ms_entropy, which the MS/MS pipeline uses) plus a table of its entries. An entry is used when its own match to the public library had cosine >= min_cosine and at least min_peaks
    matched peaks. Returns dict mode -> dict(lib, meta, n_total, n_used, file)."""
    from ms_entropy import FlashEntropySearch
    lib_dir = lib_dir or cfg.IPSC_LIB_DIR; min_cosine = cfg.IPSC_MIN_COSINE if min_cosine is None else min_cosine; min_peaks = cfg.IPSC_MIN_PEAKS if min_peaks is None else min_peaks; out = {}
    for m, f in library_files(lib_dir).items():
        d = json.load(open(f)); spectra, rows = [], []
        for ik, v in d.items():
            e = v.get("db_entry") or {}
            if (v.get("cosine_score") or 0) < min_cosine or (v.get("number_matched_peaks") or 0) < min_peaks: continue
            pk = np.array(v["peaks"], float).reshape(-1, 2)
            if len(pk) == 0: continue
            sp = dict(id="iPSC_" + str(v.get("spid")), name=e.get("NAME"), inchikey=ik, smiles=e.get("SMILES"), formula=e.get("FORMULA"), precursortype=e.get("PRECURSORTYPE"), precursor_mz=float(v["precursor_mz"]), precursormz=float(e.get("PRECURSORMZ") or v["precursor_mz"]), rt_lib=float(v["rtime"]), peaks=pk)
            spectra.append(sp); rows.append(dict(ik=ik, name=e.get("NAME"), formula=e.get("FORMULA"), adduct=e.get("PRECURSORTYPE"), precursor_mz=sp["precursor_mz"], rt_lib=sp["rt_lib"], lib_cosine=v.get("cosine_score"), lib_peaks=v.get("number_matched_peaks")))
        lib = FlashEntropySearch(); lib.build_index(spectra); out[m] = dict(lib=lib, meta=pd.DataFrame(rows), n_total=len(d), n_used=len(spectra), file=str(f))
    return out


def _settings(P):
    st = json.load(open(Path(P["ms2_ann"]) / "annotation_settings.json")); params = dict(st["params"]); params.update(rank_by="cosine", cosine_power=1.0, max_candidates=200, tie_margin=0.05); crit = dict(st["criteria"]); crit.setdefault("primary", "cosine")
    return params, crit


def _asari_project(P, mode):
    return next((Path(P["ms2"]) / mode).glob("asari_*project*"))


def search_cohort_mode(key, mode, entry, progress=False):
    """Hits of the iPSC library for the DDA clusters of one campaign and mode and the feature-level table (best passing hit per DDA feature, tier A/B/C, same columns as the pipeline's features_annotated_<mode>.csv).
    Returns (hits, features)."""
    L, V = _legacy(); P = ac.cohort_paths(key); params, crit = _settings(P); proj = _asari_project(P, mode); clusters = L.read_clusters(proj); hits = L.search_library(clusters, entry["lib"], "iPSC atlas", params, progress=progress)
    links = pd.read_csv(Path(P["ms2_ann"]) / f"ms2_cluster_links_{mode}.csv"); feat, _s = L.read_features(proj); fa = L.feature_annotations(links, hits, feat, crit); fa = fa[fa["db_name"].notna()].copy()
    meta = entry["meta"].drop_duplicates("ik").set_index("ik"); fa["rt_lib"] = fa["db_inchikey"].map(meta["rt_lib"]); return hits, fa


def augment_evidence(key, libs, min_tier=None, progress=False):
    """Updates the evidence table of one campaign with the hits of the iPSC library (rules in the module docstring). Returns dict(ev=augmented table, report=per-mode counts, features=iPSC feature hits of every mode)."""
    L, V = _legacy(); P = ac.cohort_paths(key); min_tier = min_tier or cfg.IPSC_MIN_TIER; lim = TIER_RANK[min_tier]
    ev = pd.read_csv(Path(P["ms2_ext"]) / "compounds_with_evidence.csv", dtype=str); ev["evidence_original"] = ev["evidence"]; ev["name_original"] = ev["name"]; ev["ann_source"] = "pipeline"
    for c in ("ipsc_name", "ipsc_inchikey", "ipsc_tier", "ipsc_agrees_with_existing", "ipsc_conflict_with_standard", "ipsc_cosine", "ipsc_entropy", "ipsc_matched_peaks"): ev[c] = pd.Series([None] * len(ev), index=ev.index, dtype="object")
    ev["ipsc_conflict_with_standard"] = False; rows, feats = [], {}
    for mode, entry in libs.items():
        hits, fa = search_cohort_mode(key, mode, entry, progress=progress); feats[mode] = fa
        br = pd.read_csv(Path(P["ms2"]) / "figures" / f"B_bridge_pairs_{mode}.csv", dtype={"a_id": str, "b_id": str}); a2b = br.groupby("a_id")["b_id"].apply(list).to_dict()
        e = ev[ev["mode"] == mode]; f2c = {}
        for i, r in e.iterrows():
            for f in str(r["forms"]).split(";"): f2c[f.strip()] = i
        good = fa[fa["tier"].map(TIER_RANK).le(lim)].copy(); good["rank"] = good["tier"].map(TIER_RANK); good = good.sort_values(["rank", "cosine_score"], ascending=[True, False]); best = {}
        for _, h in good.iterrows():
            for b in a2b.get(str(h["feature_id"]), []):
                i = f2c.get(b)
                if i is not None and i not in best: best[i] = h
        n_new = n_up = n_agree = n_disagree = n_conf = 0
        for i, h in best.items():
            ev.loc[i, ["ipsc_name", "ipsc_inchikey", "ipsc_tier", "ipsc_cosine", "ipsc_entropy", "ipsc_matched_peaks"]] = [h["db_name"], h["db_inchikey"], h["tier"], h["cosine_score"], h["entropy_score"], h["number_matched_peaks"]]
            cur = ev.at[i, "evidence"]
            if cur in NEW_EVIDENCE:
                ev.loc[i, ["evidence", "name", "library_compound", "ann_source"]] = ["MS/MS only", h["db_name"], h["db_name"], "iPSC atlas (MS/MS)"]; n_new += 1
            elif cur == "standard only":
                if V.agrees(ev.at[i, "standard"], h["db_name"], h.get("near_ties")):
                    ev.loc[i, ["evidence", "library_compound", "ann_source"]] = ["standard + MS/MS agree", h["db_name"], "pipeline + iPSC atlas"]; n_up += 1
                else:
                    ev.loc[i, "ipsc_conflict_with_standard"] = True; n_conf += 1
            else:
                ok = V.names_agree(ev.at[i, "name"], h["db_name"]); ev.loc[i, "ipsc_agrees_with_existing"] = bool(ok); n_agree += int(ok); n_disagree += int(not ok)
        fa_ab = fa[fa["tier"].map(TIER_RANK).le(lim)]
        rows.append(dict(cohort=key, mode=mode, library_entries=entry["n_used"], library_entries_total=entry["n_total"], feature_hits=len(fa), feature_hits_tier_ok=len(fa_ab), compounds_with_hit=len(best), new_level2=n_new, standard_confirmed=n_up, standard_conflict=n_conf, existing_agree=n_agree, existing_disagree=n_disagree))
    return dict(ev=ev, report=pd.DataFrame(rows), features=feats)


def write_augmented(key, ev, out_dir=None):
    out = Path(out_dir or cfg.OUT_DIR) / "ipsc" / key; out.mkdir(parents=True, exist_ok=True); ev.to_csv(out / "compounds_with_evidence.csv", index=False); return out / "compounds_with_evidence.csv"


# ------------------------------------------------------------------------------------------------ optional: m/z + retention-time candidates
def _adduct_ok(relation, adduct):
    """Tentative adduct check with the ion relation of khipu ('M0,M+H+'): protonated and deprotonated library ions must be the M0 peak of the same ion form; other adducts must at least be an M0 peak. Unknown relation: accepted."""
    if not isinstance(relation, str) or not relation: return True
    iso, _, ion = relation.partition(",")
    if iso != "M0": return False
    a = str(adduct or ""); simple = {"[M+H]+": "M+H+", "[M-H]-": "M-H-"}
    return ion == simple[a] if a in simple else True


def rt_mz_candidates(key, libs, ev_aug, ppm=None, rt_tol=None, decoy_shift_ppm=None):
    """OPTIONAL tentative candidates (not used for the evidence levels): features of compounds that still have no MS/MS evidence whose m/z is within ppm of a library precursor, whose retention time is within rt_tol of the library time after the median
    offset of the campaign and mode (from the compounds where the DDA hits and the library agree) and whose ion form fits the library adduct. Also returns the decoy count (library m/z shifted) and the offsets."""
    ppm = ppm or cfg.IPSC_PPM; rt_tol = rt_tol or cfg.IPSC_RT_TOL_S; dsh = decoy_shift_ppm or cfg.DECOY_SHIFT_PPM; P = ac.cohort_paths(key); rows, offs = [], {}
    for mode, entry in libs.items():
        raw = pd.read_csv(P["raw"] / f"asari_annotation_{mode}.tsv", sep="\t"); raw.columns = [c.strip() for c in raw.columns]; raw = raw.rename(columns={"[peak]id_number": "feature", "[EmpCpd]ion_relation": "relation"})[["feature", "mz", "rtime", "relation"]].drop_duplicates("feature")
        e = ev_aug[ev_aug["mode"] == mode]; f2c = {}
        for i, r in e.iterrows():
            for f in str(r["forms"]).split(";"): f2c[f.strip()] = i
        raw = raw[raw["feature"].isin(f2c)].copy(); raw["row"] = raw["feature"].map(f2c); meta = entry["meta"]
        agreed = e[(e["ipsc_agrees_with_existing"] == True) | (e["ann_source"] == "iPSC atlas (MS/MS)")]; d = []
        for _, r in agreed.iterrows():
            ik = str(r["ipsc_inchikey"])[:14]; lib_rt = meta[meta["ik"].str[:14] == ik]["rt_lib"]
            if len(lib_rt) == 0: continue
            rt = raw.loc[raw["feature"] == r["representative"], "rtime"]
            if len(rt): d.append(float(rt.iloc[0]) - float(lib_rt.iloc[0]))
        off = float(np.median(d)) if len(d) >= 3 else 0.0; offs[mode] = dict(offset_s=off, n=len(d), mad_s=float(1.4826 * np.median(np.abs(np.array(d) - off))) if len(d) >= 3 else np.nan)
        open_rows = raw[raw["row"].map(lambda i: ev_aug.at[i, "evidence"] in NEW_EVIDENCE)]
        for shift, tag in ((0.0, "real"), (dsh, "decoy")):
            for _, lb in meta.iterrows():
                pm = lb["precursor_mz"] * (1 + shift * 1e-6); ok = (np.abs(open_rows["mz"].to_numpy() - pm) / pm * 1e6 <= ppm) & (np.abs(open_rows["rtime"].to_numpy() - (lb["rt_lib"] + off)) <= rt_tol)
                for _, f in open_rows[ok].iterrows():
                    if tag == "real" and not _adduct_ok(f["relation"], lb["adduct"]): continue
                    rows.append(dict(cohort=key, mode=mode, kind=tag, compound=mode + ":" + str(ev_aug.at[f["row"], "representative"]), empcpd=ev_aug.at[f["row"], "empcpd"], feature=f["feature"], evidence_now=ev_aug.at[f["row"], "evidence"], library_name=lb["name"], library_inchikey=lb["ik"], library_adduct=lb["adduct"], mz=f["mz"], rt=f["rtime"], rt_lib=lb["rt_lib"], d_rt_after_offset=f["rtime"] - (lb["rt_lib"] + off), ppm=(f["mz"] - pm) / pm * 1e6, relation=f["relation"]))
    C = pd.DataFrame(rows)
    if len(C):
        r = C[C["kind"] == "real"]; r = r.assign(n_library_entries=r.groupby("compound")["library_inchikey"].transform("nunique"), n_compounds_for_entry=r.groupby("library_inchikey")["compound"].transform("nunique")); C = pd.concat([r, C[C["kind"] == "decoy"]], ignore_index=True)
    return C, pd.DataFrame(offs).T
