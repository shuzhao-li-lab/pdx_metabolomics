"""Data helpers of the PDX atlas notebooks: reading the pipeline outputs, sample manifest, hierarchy counts, funnel, the combined compound universe (cross-campaign matching), provenance checks.
Plotting helpers are in atlas_viz.py."""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
import atlas_config as cfg, atlas_match as am

MODES = cfg.MODES
EVID = list(cfg.LEVEL_OF_EVIDENCE)                      # strongest first
EVID_RANK = {e: i for i, e in enumerate(EVID)}          # smaller = stronger


def save_table(df, name, out_dir=None, index=True):
    out = Path(out_dir or cfg.OUT_DIR) / "source_data"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=index); return out / f"{name}.csv"


# ---------------------------------------------------------------------------------------------------------------- paths
def cohort_paths(key):
    c = cfg.COHORTS[key]; out = Path(c["outputs"]); rep = out / c["run"] / "reports"; ms2 = Path(c["ms2_path"]) if c.get("ms2_path") else out / c["ms2_dir"] / c["ms2_run"]
    return dict(key=key, label=c["label"], outputs=out, reports=rep, raw=rep / "raw", combat=rep / "combat" / c["combat"], annotation=rep / "annotation" / c["combat"],
                ms2=ms2, ms2_ext=ms2 / "figures_extended", ms2_ann=ms2 / "annotation", cfg=c)


def locate_spec(key):
    """Spec of pdx_combine.locate() derived from the SAME MS/MS folder as the rest of the notebook: .../<analysis>/outputs/<ms2_dir>/<ms2_run>."""
    ms2 = cohort_paths(key)["ms2"]
    return dict(key=key, analysis=ms2.parents[2], ms2_dir=ms2.parent.name, ms2_tag=ms2.name, group_col="cancer_type")


def ms2_location_report(key):
    """Where the MS/MS run of a campaign is, what it contains, and which per-tumor run / ComBat correction it was bridged to (written by notebook 07)."""
    P = cohort_paths(key); ms2 = P["ms2"]; c = cfg.COHORTS[key]; rows = []
    def add(item, value, ok=None): rows.append(dict(cohort=key, item=item, value=str(value), ok=ok))
    add("MS/MS folder", ms2, ms2.is_dir()); add("manifest.json", (ms2 / "manifest.json").is_file(), (ms2 / "manifest.json").is_file())
    for sub in ("annotation", "figures", "figures_extended", "figures_scorecard"):
        add(sub, (ms2 / sub).is_dir(), (ms2 / sub).is_dir())
    man = json.loads((ms2 / "manifest.json").read_text()) if (ms2 / "manifest.json").is_file() else {}
    bad = [m for m, p in man.get("projects", {}).items() if not Path(p).is_dir()]
    add("asari projects named in manifest.json exist", "all found" if not bad else f"missing for {', '.join(bad)}: run  python repair_manifest_paths.py --write", not bad)
    ctxf = ms2 / "figures" / "B_bridge_context.json"
    if ctxf.is_file():
        ctx = json.loads(ctxf.read_text())
        add("bridge context: per-tumor run (ms1_run)", f"{ctx.get('ms1_run')}  (configured: {c['run']})", ctx.get("ms1_run") == c["run"])
        add("bridge context: ComBat / annotation folder", f"{ctx.get('combat')} / {ctx.get('annotation')}  (configured: {c['combat']})", ctx.get("combat") == c["combat"] and ctx.get("annotation") == c["combat"])
    else:
        add("bridge context (figures/B_bridge_context.json)", "not found: run notebook 07 of this campaign", False)
    return pd.DataFrame(rows)


def expected_files(P):
    need = [P["reports"] / "manifest.json", P["combat"] / "combat_summary.csv", P["annotation"] / "annotation_summary.csv", P["ms2"] / "manifest.json",
            P["ms2_ext"] / "compounds_with_evidence.csv"]
    for m in MODES:
        need += [P["raw"] / f"samples_{m}.csv", P["raw"] / f"asari_annotation_{m}.tsv", P["combat"] / f"feature_filter_{m}.csv.gz", P["annotation"] / f"feature_annotation_{m}.tsv.gz"]
    return [p for p in need if not p.exists()]


# ----------------------------------------------------------------------------------------------------- sample manifest
_ID = re.compile(r"\bID\s*(\d+)", re.I)


def load_manifest(key):
    """One row per injection (all four modes, all classes): the master sample manifest (table 1 of the tracking system)."""
    P = cohort_paths(key); parts = []
    for m in MODES:
        s = pd.read_csv(P["raw"] / f"samples_{m}.csv"); s["mode"] = m; parts.append(s)
    M = pd.concat(parts, ignore_index=True); M.insert(0, "cohort", key)
    idcol = "Sample ID" if "Sample ID" in M.columns else "sample_id"
    M["tumor_id"] = M[idcol].astype(str).str.extract(_ID)[0]
    for c in ("passage", "sex", "metastatic", "sample_site", "histology"):
        if c not in M.columns: M[c] = np.nan
    M["cancer_type_plot"] = M["cancer_type"].replace(cfg.MERGE_TYPES)
    M["mouse_key"] = M["mouse"].astype(str) + np.where(M["passage"].notna(), "|" + M["passage"].astype(str), "")     # model | mouse | passage = one animal
    M["piece_uid"] = key + ":" + M["tumor_key"].astype(str)                                                             # tumor_key repeats between the campaigns
    keep = ["cohort", "mode", "sample", "sample_class", "batch", "run_order", "tumor_key", "piece_uid", "model_id", "mouse", "mouse_key", "tumor_id", "cancer_type", "cancer_type_plot", "sex",
            "sample_site", "metastatic", "histology", "passage", "injection_number", "failed_injection", "low_signal", "bad_qc"]
    return M[[c for c in keep if c in M.columns]]


def hierarchy_counts(M):
    """Counts of every level for any manifest (one campaign or both)."""
    bio = M[M.sample_class == "biological"]; one = bio.drop_duplicates("piece_uid"); nm = max(bio["mode"].nunique(), 1)
    return pd.Series({"models": one["model_id"].nunique(), "mice": one["mouse_key"].nunique(), "mice if the passage is ignored": one.drop_duplicates(["model_id", "mouse"]).shape[0],
                      "pieces": one["piece_uid"].nunique(), "pieces with a tumor ID": int(one["tumor_id"].notna().sum()), "biological injections per mode": len(bio) // nm,
                      "QC and blank injections per mode": int((M.sample_class != "biological").sum() // max(M["mode"].nunique(), 1)), "tumor types": one["cancer_type_plot"].nunique(),
                      "batches": one["batch"].nunique()})


def counts_by_type(M):
    one = M[M.sample_class == "biological"].drop_duplicates("piece_uid")
    t = one.groupby("cancer_type_plot").agg(models=("model_id", "nunique"), mice=("mouse_key", "nunique"), pieces=("piece_uid", "nunique"))
    return t.reindex([x for x in cfg.TYPE_ORDER if x in t.index] + [x for x in t.index if x not in cfg.TYPE_ORDER])


def per_model(M):
    one = M[M.sample_class == "biological"].drop_duplicates("piece_uid")
    return (one.groupby(["cancer_type_plot", "model_id"]).agg(cohort=("cohort", "first"), mice=("mouse_key", "nunique"), pieces=("piece_uid", "nunique"), sex=("sex", "first"), site=("sample_site", "first"),
            metastatic=("metastatic", "first"), passages=("passage", lambda s: "/".join(sorted(set(map(str, s.dropna())))))).reset_index())


# ------------------------------------------------------------------------------------------------ per-campaign funnel
def funnel_features(key):
    """Feature stages of one campaign, recomputed from the pipeline files (rows: stage, columns: modes)."""
    P = cohort_paths(key); rows = {}
    for m in MODES:
        f = pd.read_csv(P["combat"] / f"feature_filter_{m}.csv.gz"); a = f["snr_ok"]; b = a & f["detected_ok"]; c = b & f["qc_ok"]
        rows[m] = {"detected by asari": len(f), "signal-to-noise ok": int(a.sum()), "+ detected in enough injections": int(b.sum()), "+ in the pooled QCs of every batch": int(c.sum())}
    cs = pd.read_csv(P["combat"] / "combat_summary.csv"); cs = cs[cs["version"] == "after"].set_index("mode")
    for m in MODES: rows[m]["batch-corrected features"] = int(cs.loc[m, "features"])
    T = pd.DataFrame(rows); T["all modes"] = T.sum(axis=1); T.index.name = "stage"; return T


# ---------------------------------------------------------------------------------- the combined compound universe
def evidence_file(key):
    """The evidence table of one campaign that the notebooks read: the original table of the MS/MS pipeline, or (cfg.USE_IPSC_LIBRARY) the table that notebook 00 writes: the same table plus the hits of the iPSC atlas library
    (atlas_ipsc.py). If the augmented table is missing, a warning is printed and the original table is used."""
    P = cohort_paths(key); orig = P["ms2_ext"] / "compounds_with_evidence.csv"
    if getattr(cfg, "USE_IPSC_LIBRARY", False):
        aug = Path(cfg.OUT_DIR) / "ipsc" / key / "compounds_with_evidence.csv"
        if aug.is_file(): return aug
        print(f"WARNING: cfg.USE_IPSC_LIBRARY is True but {aug} does not exist (run notebook 00_ipsc_annotation first); using the original evidence table of {key}")
    return orig


def annotation_tag():
    """Short fingerprint of the evidence tables that the notebooks read (original or iPSC-augmented). Cached results that depend on the annotated compounds put it in their file name, so a changed annotation can never reuse an old cache."""
    import hashlib
    h = hashlib.sha1()
    for k in cfg.COHORTS: h.update(Path(evidence_file(k)).read_bytes())
    return ("ipsc-" if getattr(cfg, "USE_IPSC_LIBRARY", False) else "orig-") + h.hexdigest()[:8]


def compound_points(key):
    """One row per empirical compound of one campaign: representative feature, m/z, retention time, strongest evidence, level. m/z and RT come from reports/raw (the asari run the evidence table refers to)."""
    P = cohort_paths(key); ev = pd.read_csv(evidence_file(key)); parts = []
    for m in MODES:
        raw = pd.read_csv(P["raw"] / f"asari_annotation_{m}.tsv", sep="\t", usecols=["[peak]id_number", "mz", "rtime"]); raw.columns = ["representative", "mz", "rtime"]; raw = raw.drop_duplicates("representative")
        parts.append(ev[ev["mode"] == m][["representative", "empcpd", "evidence", "name", "mode"]].merge(raw, on="representative", how="left"))
    D = pd.concat(parts, ignore_index=True); D["cohort"] = key; D["key"] = key + ":" + D["mode"] + ":" + D["representative"].astype(str); D["level"] = D["evidence"].map(cfg.LEVEL_OF_EVIDENCE)
    return D


def build_universe(points, ppm=None, rt_tol=None):
    """Merge the compounds of the two campaigns into ONE universe: matched pairs (m/z within ppm, RT after drift correction) count once. Returns (universe, info per mode)."""
    ppm = ppm or cfg.MATCH_PPM; rt_tol = rt_tol or cfg.MATCH_RT_TOL_S; keys = list(points); a, b = keys[0], keys[1]; rows, info = [], {}
    for m in MODES:
        A = points[a][(points[a]["mode"] == m) & points[a]["mz"].notna()]; B = points[b][(points[b]["mode"] == m) & points[b]["mz"].notna()]
        pairs, inf = am.match_tables(A[["key", "mz", "rtime"]], B[["key", "mz", "rtime"]], ppm, rt_tol); info[m] = inf
        Ai, Bi = A.set_index("key"), B.set_index("key"); used_a, used_b = set(pairs["keyA"]), set(pairs["keyB"])
        for r in pairs.itertuples():
            x, y = Ai.loc[r.keyA], Bi.loc[r.keyB]
            rows.append(dict(mode=m, mz=r.mz, **{f"key_{a}": r.keyA, f"key_{b}": r.keyB, f"rt_{a}": r.rtA, f"rt_{b}": r.rtB, f"evidence_{a}": x["evidence"], f"evidence_{b}": y["evidence"], f"name_{a}": x["name"], f"name_{b}": y["name"]}))
        for k, x in Ai.drop(index=list(used_a)).iterrows():
            rows.append(dict(mode=m, mz=x["mz"], **{f"key_{a}": k, f"rt_{a}": x["rtime"], f"evidence_{a}": x["evidence"], f"name_{a}": x["name"]}))
        for k, y in Bi.drop(index=list(used_b)).iterrows():
            rows.append(dict(mode=m, mz=y["mz"], **{f"key_{b}": k, f"rt_{b}": y["rtime"], f"evidence_{b}": y["evidence"], f"name_{b}": y["name"]}))
    U = pd.DataFrame(rows)
    ev_cols = [f"evidence_{a}", f"evidence_{b}"]
    U["best_evidence"] = U[ev_cols].apply(lambda r: min([e for e in r if isinstance(e, str)], key=EVID_RANK.get), axis=1)
    U["level"] = U["best_evidence"].map(cfg.LEVEL_OF_EVIDENCE)
    U["membership"] = np.where(U[f"key_{a}"].notna() & U[f"key_{b}"].notna(), "both campaigns", np.where(U[f"key_{a}"].notna(), f"{a} only", f"{b} only"))
    U.insert(0, "atlas_compound", ["AC%05d" % i for i in range(1, len(U) + 1)]); return U, info


def matching_sensitivity(points):
    """Matches and decoy matches (m/z of campaign 2 shifted by DECOY_SHIFT_PPM, so only random coincidences remain) for several RT tolerances."""
    keys = list(points); a, b = keys[0], keys[1]; rows = []
    for tol in cfg.MATCH_RT_TOLS_TESTED:
        for m in MODES:
            A = points[a][(points[a]["mode"] == m) & points[a]["mz"].notna()][["key", "mz", "rtime"]]; B = points[b][(points[b]["mode"] == m) & points[b]["mz"].notna()][["key", "mz", "rtime"]]
            _, real = am.match_tables(A, B, cfg.MATCH_PPM, tol); _, dec = am.match_tables(A, B, cfg.MATCH_PPM, tol, shift_ppm=cfg.DECOY_SHIFT_PPM)
            rows.append(dict(rt_tol_s=tol, mode=m, compounds_a=len(A), compounds_b=len(B), matched=real["matched"], decoy_matched=dec["matched"], decoy_rate=dec["matched"] / max(real["matched"], 1)))
    T = pd.DataFrame(rows); tot = T.groupby("rt_tol_s")[["matched", "decoy_matched"]].sum(); tot["decoy_rate"] = tot["decoy_matched"] / tot["matched"]; return T, tot


# -------------------------------------------------------------------------------------------------- feature quality
def quality_table(key):
    """Representative features of the final feature tables with their MS1-level annotation (quality of unannotated vs annotated features)."""
    P = cohort_paths(key); parts = []
    for m in MODES:
        fa = pd.read_csv(P["annotation"] / f"feature_annotation_{m}.tsv.gz", sep="\t"); fa["mode"] = m
        parts.append(fa[fa["is_representative"].astype(bool)][["mode", "id_number", "mz", "rtime", "snr", "tumor_detection", "annotation_level", "tier"]])
    Q = pd.concat(parts, ignore_index=True); Q["cohort"] = key
    Q["annotated_ms1"] = np.where(Q["annotation_level"].str.contains("standard"), "standard (level 1)", np.where(Q["annotation_level"].str.contains("mass candidate"), "m/z candidate", "unannotated"))
    Q["good_quality"] = (Q["snr"] >= cfg.QUALITY["min_snr"]) & (Q["tumor_detection"] >= cfg.QUALITY["min_tumor_detection"]); return Q


# ------------------------------------------------------------------------------------------------------- provenance
def provenance(key):
    P = cohort_paths(key); rows = []
    def add(check, value, ok, note=""): rows.append(dict(cohort=key, check=check, value=value, ok=ok, note=note))
    man = json.load(open(P["reports"] / "manifest.json")); m2 = json.load(open(P["ms2"] / "manifest.json"))
    add("asari run tag (per-tumor run)", man.get("run_tag"), True); add("ComBat/annotation folder", cfg.COHORTS[key]["combat"], True)
    add("asari version (per-tumor run)", man.get("asari_version"), True); add("asari version (MS/MS run)", m2.get("asari_version"), m2.get("asari_version") == man.get("asari_version"), "should be equal")
    an = pd.read_csv(P["annotation"] / "annotation_summary.csv", index_col=0); n_emp = int(an.loc["empirical compounds"].sum()); ev = pd.read_csv(P["ms2_ext"] / "compounds_with_evidence.csv")
    add("empirical compounds: annotation table vs MS/MS evidence table", f"{n_emp} vs {len(ev)}", n_emp == len(ev), "must be equal: both must come from the same asari/ComBat/annotation run")
    found = 0
    for m in MODES:
        fa = pd.read_csv(P["annotation"] / f"feature_annotation_{m}.tsv.gz", sep="\t", usecols=["id_number"]); found += ev[ev["mode"] == m]["representative"].isin(set(fa["id_number"])).sum()
    add("representative features of the evidence table found in the annotation table", f"{found / max(len(ev), 1):.1%}", found / max(len(ev), 1) > 0.99, "below 100% means the evidence table was made on another feature table")
    rep = ms2_location_report(key); br = rep[rep["item"].str.startswith("bridge context")]
    for r in br.itertuples(): add("MS/MS run " + r.item, r.value, bool(r.ok), "the MS/MS evidence must have been built on the configured per-tumor run and ComBat folder")
    pts = compound_points(key); add("evidence-table compounds with m/z and RT in reports/raw", f"{pts['mz'].notna().mean():.1%}", pts["mz"].notna().mean() > 0.99, "the matching across campaigns needs them")
    return pd.DataFrame(rows)


def filter_settings():
    """Thresholds of the feature filters, read from combat_settings.json of each campaign (so the funnel labels cannot drift from the pipeline)."""
    out = {}
    for k in cfg.COHORTS:
        s = json.load(open(cohort_paths(k)["combat"] / "combat_settings.json")); out[k] = (s["min_snr"], s["min_det_fraction"], s["qc_min_fraction"])
    same = len(set(out.values())) == 1
    return out, same


def hierarchy_detail(M):
    """What the counts mean: mice per model, pieces per mouse, passages per model, single-mouse models, per campaign and for the whole dataset."""
    one = M[M.sample_class == "biological"].drop_duplicates("piece_uid"); rows = []
    for name, o in list(one.groupby("cohort")) + [("all", one)]:
        mm = o.groupby("model_id")["mouse_key"].nunique(); pm = o.groupby("mouse_key")["piece_uid"].nunique(); ps = o.groupby("model_id")["passage"].nunique()
        pc = o["passage"].value_counts().to_dict()
        rows.append({"campaign": name, "models": o["model_id"].nunique(), "mice": o["mouse_key"].nunique(), "pieces": o["piece_uid"].nunique(),
                     "mice per model: min / median / max": f"{mm.min()} / {mm.median():.0f} / {mm.max()}", "models with a single mouse": int((mm == 1).sum()),
                     "pieces per mouse: min / median / max": f"{pm.min()} / {pm.median():.0f} / {pm.max()}", "mice with more than 5 pieces": int((pm > 5).sum()),
                     "models with pieces from more than one passage": int((ps > 1).sum()), "pieces per passage": ", ".join(f"{k}: {v}" for k, v in sorted(pc.items())) if pc else "all P0 / not recorded"})
    return pd.DataFrame(rows).set_index("campaign").T
