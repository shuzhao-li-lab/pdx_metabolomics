"""
pdx_dda_lcmsms.py - helpers for notebooks 05 and 06 (the DDA runs of the pooled tumors: MS1 + MS2 processed together with asari --workflow LCMSMS).

Put this file next to pdx_pipeline_config.py (the folder of the notebooks).

PROJ-121 has no AcquireX. The DDA injections (sample class `dda_pooled`, 2 per batch and mode) are acquired in the same sequences as the tumors, are
listed in the same sequence sheets and sit in the same run folders as the other RAW files. Notebook 01 has already put them into
data/metadata/injection_table.csv (and converted them to mzML unless CONVERT_CLASSES excluded them). They contain full-scan MS1 AND MS2 of the pooled tumors,
so they are processed on their own:
    05  asari process --workflow LCMSMS   -> MS1 feature table of the DDA files + MS/MS clusters (ms2_spectra.json)
    06  library search of the clusters (asari annotate, plus the same search per cluster) -> annotated features
No retention-time matching to the per-tumor MS1 runs is needed for the link between clusters and features: they come from the same asari run
(they share parent_masstrack_id). Notebook 07 then bridges the DDA features to the features of the per-tumor run (m/z + retention time).

Units: retention times in seconds (asari's).
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ID_INJECTION = "ID injection (used)"


# ----------------------------------------------------------------------------------------------
# the DDA injections (from the injection table of notebook 01)
# ----------------------------------------------------------------------------------------------

DDA_CLASS = "dda_pooled"

# How the pool a DDA file was made from is read from its Sample ID / File Name. Ordered, first match wins; no match = "pool" (printed by notebook 05 so it can be set here).
DDA_POOL_RULES = [(r"brain", "Brain"), (r"breast", "Breast"), (r"all|mix|combined", "All")]


def dda_pool_label(sample_id, rules=None):
    sid = str(sample_id)
    return next((lab for pat, lab in (rules or DDA_POOL_RULES) if re.search(pat, sid, re.I)), "pool")


def find_dda_injections(itab_path, modes, raw_resolver=None, pool_rules=None):
    """
    The DDA injections of data/metadata/injection_table.csv (sample_class == 'dda_pooled'), one row per injection and mode:
    mode, batch, stem, sample (= <batch>_<stem>, the name used for the mzML link and for asari's sample column), sample_id, dda_pool, sheet, run_order,
    gradient, mzml_path, raw_path (None when `raw_resolver` is not given or finds nothing).
    raw_resolver(batch, sheet, stem) -> Path of the RAW file (used by notebook 05 to convert an mzML that is still missing).
    """
    t = pd.read_csv(itab_path, low_memory=False)
    d = t[(t["sample_class"] == DDA_CLASS) & t["mode"].isin(list(modes))].copy()
    d["sample_id_dda"] = d["Sample ID"].astype(str)
    d["dda_pool"] = [dda_pool_label(x, pool_rules) for x in d["sample_id_dda"]]
    d["mzml_path"] = [Path(p) if isinstance(p, str) and p else None for p in d["mzml_path"]]
    if raw_resolver is not None:
        d["raw_path"] = [raw_resolver(r.batch, r.sheet, r.stem) for r in d.itertuples()]
    else:
        d["raw_path"] = None
    keep = [c for c in ["mode", "batch", "stem", "sample", "sample_id_dda", "dda_pool", "sheet", "run_order", "seq_pos", "gradient", "acq_timestamp", "fixed_from", "reacquired", "mzml_path", "raw_path", "last_scan_min", "status"] if c in d.columns]
    return d[keep].sort_values(["mode", "batch", "run_order"]).reset_index(drop=True)


def is_complete_mzml(path):
    """A finished mzML ends with </mzML> or </indexedmzML> (a partly written file does not)."""
    try:
        size = Path(path).stat().st_size
        if size == 0:
            return False
        with open(path, "rb") as fh:
            fh.seek(max(0, size - 4096))
            tail = fh.read()
    except (OSError, TypeError):
        return False
    return b"</indexedmzML>" in tail or b"</mzML>" in tail


def file_polarity(path, nbytes=3_000_000):
    """'neg', 'pos', 'mixed' or 'unknown' from the scan polarity cvParams at the start of an mzML."""
    with open(path, "rb") as fh:
        head = fh.read(nbytes)
    neg, pos = b"MS:1000129" in head, b"MS:1000130" in head
    return "mixed" if neg and pos else "neg" if neg else "pos" if pos else "unknown"


def scan_counts(path):
    """(MS1 scans, MS2 scans, last retention time in s) of an mzML, read with pymzml."""
    import contextlib
    import io
    import pymzml
    n1 = n2 = 0
    last = 0.0
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for spec in pymzml.run.Reader(str(path)):
            if spec.ms_level == 1:
                n1 += 1
            elif spec.ms_level == 2:
                n2 += 1
            last = float(spec.scan_time_in_minutes()) * 60.0
    return n1, n2, last


# ----------------------------------------------------------------------------------------------
# asari --workflow LCMSMS
# ----------------------------------------------------------------------------------------------

def stage_inputs(files, stage_dir):
    """
    Symbolic links to the mzML files in one folder (asari takes a folder). `files` is a {link name: path} dict (the link name is what asari calls the sample;
    notebook 05 uses <batch>_<stem>.mzML, the same name as the per-tumor run) or a list of paths (the file name is kept). Existing links are kept; a stale or foreign link is replaced.
    """
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    wanted = dict(files) if isinstance(files, dict) else {Path(f).name: Path(f) for f in files}
    wanted = {(k if str(k).endswith(".mzML") else f"{k}.mzML"): Path(v) for k, v in wanted.items()}
    for old in stage_dir.glob("*.mzML"):
        if old.name not in wanted:
            old.unlink()
    for name, src in wanted.items():
        dst = stage_dir / name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and Path(os.readlink(dst)) == src.resolve():
                continue
            dst.unlink()
        os.symlink(src.resolve(), dst)
    return sorted(stage_dir.glob("*.mzML"))


def run_asari_lcmsms(asari_cmd, polarity, in_dir, out_dir, ppm, cores, log, extra=()):
    """
    asari process -m <pol> --ppm <ppm> -c <cores> -i <in_dir> -o <out_dir> --workflow LCMSMS [extra]
    Asari writes the project next to `out_dir` as <out_dir>_asari_project_<id>/. Returns that project folder (the one with export/ms2_spectra.json).
    """
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(c) for c in [asari_cmd, "process", "-m", polarity, "--ppm", ppm, "-c", cores, "-i", in_dir, "-o", out_dir, "--workflow", "LCMSMS", *extra]]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text(f"$ {' '.join(cmd)}\n\n{r.stdout}\n{r.stderr}")
    if r.returncode != 0:
        raise RuntimeError(f"asari failed (exit {r.returncode}); last lines:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-15:]))
    return find_project(out_dir, since=t0)


def find_project(out_dir, since=0.0):
    """The newest asari project written for `out_dir` (folder with export/ms2_spectra.json and export/full_Feature_table.tsv)."""
    out_dir = Path(out_dir)
    cands = [p for p in out_dir.parent.glob(out_dir.name + "*")
             if (p / "export" / "ms2_spectra.json").is_file() and (p / "export" / "full_Feature_table.tsv").is_file() and p.stat().st_mtime >= since]
    if not cands:
        raise FileNotFoundError(f"no asari LCMSMS project with export/ms2_spectra.json found for {out_dir}")
    return max(cands, key=lambda p: p.stat().st_mtime)


FEATURE_COLS = ["id_number", "mz", "rtime", "rtime_left_base", "rtime_right_base", "parent_masstrack_id", "peak_area", "cSelectivity",
                "goodness_fitting", "snr", "detection_counts"]


def read_features(project):
    """The feature columns of full_Feature_table.tsv (no sample columns) and the list of injection columns."""
    path = Path(project) / "export" / "full_Feature_table.tsv"
    head = list(pd.read_csv(path, sep="\t", nrows=0).columns)
    missing = [c for c in FEATURE_COLS if c not in head]
    if missing:
        raise ValueError(f"{path.name} lacks {missing}")
    f = pd.read_csv(path, sep="\t", dtype={"id_number": str})
    samples = [c for c in head if c not in FEATURE_COLS]
    f["n_injections_detected"] = (f[samples].apply(pd.to_numeric, errors="coerce").fillna(0) > 0).sum(axis=1)
    return f[FEATURE_COLS + ["n_injections_detected"]].sort_values("mz").reset_index(drop=True), samples


def read_clusters(project):
    """The MS/MS clusters of asari (ms2_spectra.json) as a DataFrame: id, spid (unique), precursor_mz, rtime, parent_masstrack_id, sample, cluster_size (= number of scans, always >= 1),
    cluster_size_raw (asari's signed value), kde_cluster (True: representative picked by retention-time extraction, not by similarity clustering), peaks (n x 2 array)."""
    recs = json.load(open(Path(project) / "export" / "ms2_spectra.json"))
    if not recs:
        return pd.DataFrame(columns=["id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size", "cluster_size_raw", "kde_cluster", "peaks"])
    d = pd.DataFrame([{k: r.get(k) for k in ("id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size")} for r in recs])
    d["peaks"] = [np.array(r["peaks"], dtype=float).reshape(-1, 2) for r in recs]
    d["cluster_size"] = d["cluster_size"].fillna(1).astype(int)
    # Asari stores cluster_size NEGATIVE (= minus the number of scans) when the representative comes from retention-time (KDE) extraction on a crowded mass track
    # (asari/tools/ms2.py: "negative value in cluster_size indicates from KDE extraction, not similarity clustering"), positive when it comes from similarity clustering.
    # Both mean "this many scans stand behind the spectrum", so the number of scans is the absolute value. Reading the sign as a size (<= 1 = single scan) flagged every
    # KDE cluster as a single scan and put the least-supported cluster first when a feature has several. DDA data (the same ions fragmented again and again) are mostly KDE clusters.
    d["cluster_size_raw"] = d["cluster_size"]
    d["kde_cluster"] = d["cluster_size"] < 0
    d["cluster_size"] = d["cluster_size"].abs().clip(lower=1)
    # Asari's id is track_<m/z, 4 decimals>_clus<n> and n restarts for every mass track, so two mass tracks with the same rounded m/z share ids.
    # Records that are identical are one cluster listed twice (dropped); the others get a unique spid (the id, plus the mass track where it is shared).
    d = d.drop_duplicates(subset=["id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size_raw"]).reset_index(drop=True)
    d["spid"] = d["id"]
    shared = d["id"].duplicated(keep=False)
    d.loc[shared, "spid"] = d.loc[shared, "id"] + "~t" + d.loc[shared, "parent_masstrack_id"].astype(str)
    still = d["spid"].duplicated(keep=False)
    d.loc[still, "spid"] = d.loc[still, "spid"] + "~" + d[still].groupby("spid").cumcount().astype(str)
    return d


# ----------------------------------------------------------------------------------------------
# link MS2 clusters to features of the same asari run
# ----------------------------------------------------------------------------------------------

def link_clusters(clusters, feat, rt_tol=10.0, min_offset_points=5, max_offset=60.0):
    """
    Link every MS/MS cluster to a feature of the SAME asari run.

    Both carry the mass track (parent_masstrack_id), so the candidates are the features of that mass track. Asari puts the feature
    retention times on its aligned scale but keeps the MS/MS clusters at the native time of the injection they came from. The offset of each
    injection (native minus aligned) is therefore estimated from the clusters whose mass track has exactly one feature, as the median
    difference (needs `min_offset_points` clusters, else 0), and removed. A cluster belongs to a feature if its corrected time is inside the
    feature's peak (rtime_left_base ... rtime_right_base) or at most `rt_tol` s outside it. With several candidates (isomers, split peaks)
    the one with the nearest peak wins, then the nearest apex, then the larger peak area; `n_candidates` says how many fitted.

    Returns (links, offsets). links: one row per linked cluster (cluster columns, feature_id, mz, rtime, distances, n_candidates, inside_peak).
    """
    c = clusters.copy()
    c["parent_masstrack_id"] = pd.to_numeric(c["parent_masstrack_id"], errors="coerce")
    f = feat.copy()
    f["parent_masstrack_id"] = pd.to_numeric(f["parent_masstrack_id"], errors="coerce")
    pairs = c[["spid", "parent_masstrack_id", "rtime", "sample"]].merge(
        f[["id_number", "parent_masstrack_id", "rtime", "rtime_left_base", "rtime_right_base", "peak_area"]].rename(columns={"rtime": "f_rtime"}),
        on="parent_masstrack_id", how="inner")
    n_feat = pairs.groupby("spid")["id_number"].transform("size")
    single = pairs[(n_feat == 1) & ((pairs["rtime"] - pairs["f_rtime"]).abs() <= max_offset)]
    off = (single.assign(diff=single["rtime"] - single["f_rtime"]).groupby("sample")["diff"].agg(["median", "size"]))
    offsets = pd.DataFrame({"offset_s": np.where(off["size"] >= min_offset_points, off["median"], 0.0), "clusters_used": off["size"]}, index=off.index)
    pairs["offset"] = pairs["sample"].map(offsets["offset_s"]).fillna(0.0)
    pairs["rt_corr"] = pairs["rtime"] - pairs["offset"]
    pairs["dist_to_peak_s"] = np.maximum.reduce([pairs["rtime_left_base"] - pairs["rt_corr"], pairs["rt_corr"] - pairs["rtime_right_base"], np.zeros(len(pairs))])
    pairs["dist_to_apex_s"] = (pairs["rt_corr"] - pairs["f_rtime"]).abs()
    ok = pairs[pairs["dist_to_peak_s"] <= rt_tol].copy()
    n_cand = ok.groupby("spid").size()
    best = ok.sort_values(["spid", "dist_to_peak_s", "dist_to_apex_s", "peak_area"], ascending=[True, True, True, False]).drop_duplicates("spid")
    best["n_candidates"] = best["spid"].map(n_cand).astype(int)
    best["inside_peak"] = best["dist_to_peak_s"] == 0
    links = c.merge(best[["spid", "id_number", "rt_corr", "dist_to_peak_s", "dist_to_apex_s", "n_candidates", "inside_peak"]], on="spid", how="inner")
    links = links.rename(columns={"id_number": "feature_id"})
    fi = f.set_index("id_number")
    links["feature_mz"] = links["feature_id"].map(fi["mz"])
    links["feature_rtime"] = links["feature_id"].map(fi["rtime"])
    links["ppm_error_ms1"] = (links["precursor_mz"] - links["feature_mz"]) / links["feature_mz"] * 1e6
    return links, offsets


# ----------------------------------------------------------------------------------------------
# library search (the same scoring as asari annotate and the HEU notebook; every cluster keeps its hit)
# ----------------------------------------------------------------------------------------------

def extract_db(comment):
    """The DB# of an MS-DIAL library comment ('DB#=KO000046; origin=...')."""
    m = re.search(r"DB#=([^;]+)", comment or "")
    return m.group(1) if m else None


def simple_cosine(spec1, spec2, mz_tolerance=0.05, power=1.0):
    """Greedy cosine: peaks paired by descending intensity product, each peak used once. `power` rescales the intensities first (1 = raw, 0.5 = square root, which
    keeps one dominant fragment from deciding the score)."""
    s1, s2 = np.array(spec1, dtype=float), np.array(spec2, dtype=float)
    if power != 1.0:
        s1[:, 1] = np.power(np.clip(s1[:, 1], 0, None), power)
        s2[:, 1] = np.power(np.clip(s2[:, 1], 0, None), power)
    n1, n2 = np.linalg.norm(s1[:, 1]), np.linalg.norm(s2[:, 1])
    if n1 == 0 or n2 == 0:
        return 0.0
    s1[:, 1] /= n1
    s2[:, 1] /= n2
    cand = [(s1[i, 1] * s2[j, 1], i, j) for i in range(len(s1)) for j in range(len(s2)) if abs(s1[i, 0] - s2[j, 0]) <= mz_tolerance]
    cand.sort(reverse=True)
    u1, u2, score = set(), set(), 0.0
    for prod, i, j in cand:
        if i not in u1 and j not in u2:
            score += prod
            u1.add(i)
            u2.add(j)
    return min(score, 1.0)


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _entry_meta(entry):
    return {k.lower(): v for k, v in entry.items() if k != "peaks"}


def _compound_id(meta):
    ik = str(meta.get("inchikey") or "").strip()[:14]
    return ik if len(ik) == 14 else "name:" + str(meta.get("name") or "").lower().strip()


def search_library(clusters, lib, db_name, params, progress=True):
    """
    Search each cluster (columns spid, precursor_mz, peaks) against one FlashEntropySearch library.

    The library search returns the entropy similarity of every library spectrum whose precursor fits. The candidates (entropy > params['ms2_sim_tol'], a low floor)
    are then scored with the cosine too and RANKED by params['rank_by'] ('cosine' = default, or 'entropy'); the best candidate is kept if its ranking score exceeds the floor.
    Cosine uses params['cosine_power'] (1 = raw intensities, 0.5 = square root). Library keys are read case-insensitively (MS-DIAL entries are upper case, MoNA entries lower case).
    Also kept: n_lib_candidates; cosine_margin = the best score minus the best score of any DIFFERENT compound among the candidates; near_ties / n_near_ties = the different compounds within
    params['tie_margin'] (0.05) of the best score (isomers: no score can tell them apart); ent_* = the candidate the entropy score alone would have picked.
    params: mz_tol_ms1, mz_tol_ms2 (Da), ms2_sim_tol, precursor_mz_offset, rank_by, cosine_power, max_candidates, tie_margin
    """
    rank_by = params.get("rank_by", "cosine")
    power = params.get("cosine_power", 1.0)
    max_cand = int(params.get("max_candidates", 200))
    tie_margin = float(params.get("tie_margin", 0.05))
    rows = []
    it = clusters.itertuples(index=False)
    if progress:
        from tqdm import tqdm
        it = tqdm(it, total=len(clusters), desc=f"search {db_name}")
    for r in it:
        cleaned = lib.clean_spectrum_for_search(r.precursor_mz, np.asarray(r.peaks, float), precursor_ions_removal_da=params["precursor_mz_offset"])
        if len(cleaned) == 0:
            continue
        sim, nmatch = lib.identity_search(precursor_mz=r.precursor_mz, peaks=cleaned, ms1_tolerance_in_da=params["mz_tol_ms1"],
                                          ms2_tolerance_in_da=params["mz_tol_ms2"], output_matched_peak_number=True)
        cand = np.where(np.asarray(sim) > params["ms2_sim_tol"])[0]
        if len(cand) == 0:
            continue
        if len(cand) > max_cand:
            cand = cand[np.argsort(-np.asarray(sim)[cand])[:max_cand]]
        entries = [lib[int(i)] for i in cand]
        cos = np.array([simple_cosine(cleaned, e["peaks"], mz_tolerance=params["mz_tol_ms2"], power=power) for e in entries])
        ent = np.asarray(sim)[cand].astype(float)
        npk = np.asarray(nmatch)[cand]
        keys = (npk, cos, ent) if rank_by == "entropy" else (npk, ent, cos)          # np.lexsort: the LAST key is the primary one, then the ones before it break ties
        order = np.lexsort(keys)
        j = int(order[-1])
        primary = ent if rank_by == "entropy" else cos
        if primary[j] <= params["ms2_sim_tol"]:
            continue
        meta = _entry_meta(entries[j])
        ids = np.array([_compound_id(_entry_meta(e)) for e in entries])
        other = ids != ids[j]
        margin = float(primary[j] - primary[other].max()) if other.any() else np.nan
        # near ties: OTHER compounds whose score is within tie_margin of the best (isomers and spectra that no score can tell apart); one entry per compound, best first
        tie_names, seen = [], {ids[j]}
        for k in np.argsort(-primary):
            if other[k] and primary[k] >= primary[j] - tie_margin and ids[k] not in seen:
                seen.add(ids[k])
                tie_names.append(str(_entry_meta(entries[k]).get("name")))
        # the pick the ENTROPY score alone would have made (head-to-head comparison of the two scores, notebook 07)
        je = int(np.lexsort((npk, cos, ent))[-1])
        meta_e = _entry_meta(entries[je])
        db_pmz = _float(meta.get("precursor_mz", meta.get("precursormz")))
        rows.append({
            "spid": r.spid, "db": db_name,
            "db_id": extract_db(meta.get("comment")) if db_name.lower().startswith("ms") else meta.get("id"),
            "db_name": meta.get("name"), "db_inchikey": meta.get("inchikey"), "db_smiles": meta.get("smiles"),
            "db_formula": meta.get("formula"), "db_precursor_type": meta.get("precursortype", meta.get("precursor_type")),
            "db_precursor_mz": db_pmz,
            "ppm_error_db": (r.precursor_mz - db_pmz) / db_pmz * 1e6 if db_pmz == db_pmz and db_pmz else np.nan,
            "entropy_score": float(ent[j]), "number_matched_peaks": int(npk[j]), "cosine_score": float(cos[j]),
            "n_lib_candidates": int(len(cand)), "cosine_margin": margin,
            "near_ties": " | ".join(tie_names), "n_near_ties": len(tie_names),
            "ent_name": meta_e.get("name"), "ent_inchikey": meta_e.get("inchikey"), "ent_entropy": float(ent[je]), "ent_cosine": float(cos[je]), "ent_peaks": int(npk[je]),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# decoy library: how often does a spectrum match by chance?
# ----------------------------------------------------------------------------------------------

def _lib_size(lib):
    try:
        return int(len(lib.precursor_mz_array))
    except Exception:
        n = 0
        while True:
            try:
                lib[n]
                n += 1
            except Exception:
                return n


def make_decoy_library(lib, min_mz=20.0, remove_da=1.6):
    """
    A decoy library with the same precursors and intensities as `lib` but REFLECTED fragment masses: every fragment m/z becomes precursor_mz - m/z (a fragment that keeps
    the neutral-loss pattern but not the real mass). Fragments within `remove_da` of the precursor are dropped first, fragments that would fall below `min_mz` are dropped.
    Searched with the same function, cut-offs and queries as the real library, the number of decoy hits at a score estimates how many real hits at that score are random.
    It estimates random matching only; it does not measure confusion between real, near-identical spectra (isomers).
    """
    from ms_entropy import FlashEntropySearch
    spectra = []
    for i in range(_lib_size(lib)):
        e = dict(lib[i])
        low = {k.lower(): k for k in e}
        pm = _float(e.get(low.get("precursor_mz", ""), e.get(low.get("precursormz", ""), np.nan)))
        pk = np.asarray(e["peaks"], float).reshape(-1, 2)
        if not np.isfinite(pm) or len(pk) == 0:
            continue
        pk = pk[pk[:, 0] < pm - remove_da]
        new = np.c_[pm - pk[:, 0], pk[:, 1]]
        new = new[new[:, 0] >= min_mz]
        if len(new) == 0:
            continue
        e["peaks"] = new[np.argsort(new[:, 0])]
        e["precursor_mz"] = pm
        spectra.append(e)
    dec = FlashEntropySearch()
    dec.build_index(spectra)
    return dec


def best_hit_per_cluster(h, metric):
    """One row per cluster (spid): the best hit over all libraries by `metric`."""
    return h.sort_values([metric, "number_matched_peaks"], ascending=False).drop_duplicates("spid") if len(h) else h


def decoy_fdr(target, decoy, metric="cosine_score", min_peaks=3, max_ppm=10.0, grid=None):
    """
    FDR(t) = decoy hits / target hits with `metric` >= t and >= min_peaks matched peaks (and the precursor within max_ppm of the library), both searched with the same
    clusters. target / decoy: hit tables of search_library (every library, one unit). Returns DataFrame threshold, targets, decoys, fdr (made non-increasing in t, as a q-value).
    """
    grid = np.round(np.arange(0.30, 1.0001, 0.02), 2) if grid is None else grid
    t = best_hit_per_cluster(target, metric)
    d = best_hit_per_cluster(decoy, metric)
    def ok(h):
        if h is None or len(h) == 0:
            return h
        return h[(h["number_matched_peaks"] >= min_peaks) & (h["ppm_error_db"].abs().fillna(0) <= max_ppm)]
    t, d = ok(t), ok(d)
    rows = []
    for x in grid:
        nt = int((t[metric] >= x).sum()) if t is not None and len(t) else 0
        nd = int((d[metric] >= x).sum()) if d is not None and len(d) else 0
        rows.append({"metric": metric, "threshold": float(x), "targets": nt, "decoys": nd, "fdr": min(1.0, nd / nt) if nt else np.nan})
    out = pd.DataFrame(rows)
    out["qvalue"] = out["fdr"].cummin()          # q(t) = the lowest FDR at any threshold <= t (a hit that passes a looser threshold at lower FDR is accepted there)
    return out


def threshold_at_fdr(table, level):
    """Lowest score whose q-value is <= level (NaN if none)."""
    ok = table[table["qvalue"] <= level]
    return float(ok["threshold"].min()) if len(ok) else np.nan


def read_asari_annotation(folder):
    """The `<name>_MS2_annotation.tsv` that `asari annotate` wrote in `folder` (one row per compound; None if it is not there)."""
    hits = sorted(Path(folder).glob("*_MS2_annotation.tsv"))
    return pd.read_csv(hits[-1], sep="\t") if hits else None


def run_asari_annotate(asari_cmd, db_path, ms2_json, out_dir, name, log):
    """asari annotate --db <db> -i <ms2_spectra.json> -o <out_dir> -j <name> --workflow LCMSMS. Returns (folder, None) or (None, error text)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [str(c) for c in [asari_cmd, "annotate", "--db", db_path, "-i", ms2_json, "-o", out_dir, "-j", name, "--workflow", "LCMSMS"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text(f"$ {' '.join(cmd)}\n\n{r.stdout}\n{r.stderr}")
    if r.returncode != 0:
        return None, "\n".join((r.stdout + r.stderr).splitlines()[-4:])
    new = [p for p in out_dir.glob(f"annotation_{name}*") if p.is_dir() and p.stat().st_mtime >= t0]
    return (max(new, key=lambda p: p.stat().st_mtime) if new else None), None


# ----------------------------------------------------------------------------------------------
# from clusters to features
# ----------------------------------------------------------------------------------------------

def _primary(h, crit):
    """The score that decides: crit['primary'] = 'cosine' (default), 'entropy', or 'either' (the earlier rule: a hit passes with cosine OR entropy)."""
    p = crit.get("primary", "cosine")
    if p == "entropy":
        return h["entropy_score"]
    if p == "either":
        return h[["cosine_score", "entropy_score"]].max(axis=1)
    return h["cosine_score"]


def sort_columns(crit):
    """Order of the hit tables: the primary score first."""
    return ["entropy_score", "cosine_score", "number_matched_peaks"] if crit.get("primary", "cosine") in ("entropy", "either") else ["cosine_score", "entropy_score", "number_matched_peaks"]


def passes(h, crit):
    """Rows of a hit table that pass the cut-offs; crit keys: primary, score, min_peaks, max_ppm_db."""
    ok = (h["number_matched_peaks"] >= crit["min_peaks"]) & (_primary(h, crit) >= crit["score"])
    ok &= h["ppm_error_db"].abs().fillna(0) <= crit["max_ppm_db"]          # a missing library m/z is not penalised
    return ok


def high_confidence(h, crit):
    """'high': the primary score >= high_score (cosine: high_cosine), >= high_peaks matched peaks and, if crit['high_entropy'] is not None, the entropy score >= high_entropy too."""
    if crit.get("primary", "cosine") == "cosine":
        hi = h["cosine_score"] >= crit["high_cosine"]
    elif crit.get("primary") == "entropy":
        hi = h["entropy_score"] >= crit["high_entropy"]
    else:
        hi = (h["entropy_score"] >= crit["high_entropy"]) & (h["cosine_score"] >= crit["high_cosine"])
    if crit.get("primary", "cosine") == "cosine" and crit.get("high_entropy") is not None:
        hi &= h["entropy_score"] >= crit["high_entropy"]
    return hi & (h["number_matched_peaks"] >= crit["high_peaks"])


def compound_key(db_inchikey, db_name):
    """Identity of a library compound: first block of the InChIKey (no stereo); the lower-cased name if there is none."""
    ik = db_inchikey.astype("string").str.strip().str[:14]
    ok = ik.notna() & (ik.str.len() == 14) & (ik != "<NA>")
    name = "name:" + db_name.astype("string").str.lower().str.strip()
    return ik.where(ok, name).where(db_name.notna() | ok)


def feature_annotations(links, hits, feat, crit):
    """
    One row per feature that has at least one linked MS/MS cluster, with the best passing library hit and review flags.
    Columns: n_clusters, n_spectra (scans merged into the clusters), best-hit columns, n_pass_hits, n_compounds (distinct InChIKey blocks among
    passing hits), support (share of passing clusters that agree with the best hit), confidence ('high' / 'pass' / ''), flags and tier:
      flags: single_scan (the cluster is one scan), ambiguous_link (all its clusters also fitted another feature), mixed_support, outside_peak, few_peaks (< 3), near_tie (another compound scores within tie_margin)
      tier A = high confidence and no flag, B = at most one flag, C = the rest (a review aid, not an identification level).
    """
    g = links.groupby("feature_id").agg(n_clusters=("spid", "size"), n_spectra=("cluster_size", "sum"), n_inside_peak=("inside_peak", "sum"),
                                         min_candidates=("n_candidates", "min"), max_cluster_size=("cluster_size", "max"))    # cluster_size = number of scans (read_clusters: absolute value)
    rep = links.sort_values("cluster_size", ascending=False).drop_duplicates("feature_id").set_index("feature_id")
    g["best_cluster"] = rep["spid"]
    g["ms2_precursor_mz"] = rep["precursor_mz"]
    keep = ["db", "db_id", "db_name", "db_inchikey", "db_smiles", "db_formula", "db_precursor_type", "db_precursor_mz", "ppm_error_db",
            "entropy_score", "cosine_score", "number_matched_peaks", "cosine_margin", "near_ties", "n_near_ties"]
    if len(hits):
        h = hits.merge(links[["spid", "feature_id", "cluster_size", "n_candidates", "inside_peak"]], on="spid", how="inner")
        h["ik14"] = h["db_inchikey"].astype(str).str[:14]
        h = h[passes(h, crit)].copy()
        h["high"] = high_confidence(h, crit)
        h = h.sort_values(sort_columns(crit), ascending=False)
        best = h.drop_duplicates("feature_id").set_index("feature_id")
        stats = h.groupby("feature_id").agg(n_pass_hits=("spid", "size"), n_compounds=("ik14", "nunique"))
        support = (h["ik14"] == h["feature_id"].map(best["ik14"])).groupby(h["feature_id"]).mean()
        b = best[keep + ["spid", "cluster_size", "high"]].rename(columns={"spid": "hit_cluster", "cluster_size": "hit_cluster_size", "high": "_high"})
        g = g.join(b).join(stats).join(support.rename("support"))
        g["confidence"] = np.where(g["db_name"].isna(), "", np.where(g["_high"].eq(True), "high", "pass"))
        g = g.drop(columns="_high")
    else:
        for c in keep + ["hit_cluster", "hit_cluster_size", "n_pass_hits", "n_compounds", "support"]:
            g[c] = np.nan
        g["confidence"] = ""
    own = g["db_name"].notna()
    g["single_scan"] = own & (g["hit_cluster_size"].fillna(0) <= 1)
    g["ambiguous_link"] = own & (g["min_candidates"] > 1)
    g["mixed_support"] = own & ((g["support"] < 1) | (g["n_compounds"] > 1))
    g["outside_peak"] = own & (g["n_inside_peak"] == 0)
    g["few_peaks"] = own & (g["number_matched_peaks"] < 3)
    g["near_tie"] = own & (g["n_near_ties"].fillna(0) > 0)          # a different compound scores within tie_margin of the hit: the spectrum does not decide between them
    flags = ["single_scan", "ambiguous_link", "mixed_support", "outside_peak", "few_peaks", "near_tie"]
    g["n_flags"] = g[flags].sum(axis=1).where(own)
    g["tier"] = np.where(~own, "", np.where((g["confidence"] == "high") & (g["n_flags"] == 0), "A", np.where(g["n_flags"] <= 1, "B", "C")))
    g["compound_key"] = compound_key(g["db_inchikey"], g["db_name"]).where(own)
    g = g.reset_index().merge(feat, left_on="feature_id", right_on="id_number", how="left").drop(columns="id_number")
    lead = ["feature_id", "mz", "rtime", "peak_area", "snr", "n_injections_detected", "n_clusters", "n_spectra", "confidence", "tier", "db_name", "db_inchikey",
            "db_formula", "db_precursor_type", "cosine_score", "entropy_score", "number_matched_peaks", "cosine_margin", "near_ties", "ppm_error_db", "n_pass_hits", "n_compounds", "support"]
    return g[lead + [c for c in g.columns if c not in lead]]


def compound_table(annot_by_unit, primary="cosine"):
    """
    One row per compound across units (modes): which units and features carry it, retention times, best score and best tier.
    annot_by_unit: {unit: feature_annotations(...)}.
    """
    parts = []
    for unit, a in annot_by_unit.items():
        h = a[a["db_name"].notna() & a["compound_key"].notna()].copy()
        h.insert(0, "unit", unit)
        parts.append(h)
    h = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if h.empty:
        return pd.DataFrame()
    h = h.sort_values(["entropy_score" if primary == "entropy" else "cosine_score", "n_spectra"], ascending=False)
    h["key"] = h["unit"] + ":" + h["feature_id"].astype(str)
    rank = {"A": 0, "B": 1, "C": 2}
    h["tier_rank"] = h["tier"].map(rank)
    g = h.groupby("compound_key")
    out = pd.DataFrame({
        "name": g["db_name"].first(), "inchikey": g["db_inchikey"].first(), "formula": g["db_formula"].first(),
        "n_units": g["unit"].nunique(), "units": g["unit"].agg(lambda x: ",".join(sorted(set(x)))),
        "n_features": g["key"].nunique(), "features": g["key"].agg(lambda x: ";".join(x)),
        "rt_s": g["key"].agg(lambda x: ";".join(h.loc[x.index, "unit"] + ":" + h.loc[x.index, "rtime"].round(0).astype(int).astype(str))),
        "best_cosine": g["cosine_score"].max(), "best_entropy": g["entropy_score"].max(), "best_tier": g["tier_rank"].min().map({0: "A", 1: "B", 2: "C"}),
    }).reset_index()
    return out.sort_values(["n_units", "best_entropy" if primary == "entropy" else "best_cosine"], ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# provenance: which DDA injections / pools a feature's MS/MS comes from
# ----------------------------------------------------------------------------------------------

def add_provenance(fa, links, hits_best_cluster_col="hit_cluster", sample_info=None):
    """
    Add to the feature table `fa` (feature_annotations(...)):
      n_dda_files      number of different DDA injections that contributed an MS/MS cluster to the feature
      dda_batches      batches of those injections
      dda_pools        pools of those injections (e.g. 'Brain,Breast'); the Brain / Breast pools are different material, so this says in which tissue the spectrum was seen
      hit_pool         pool of the injection of the cluster that gave the best library hit
    sample_info: DataFrame indexed by asari sample name with columns batch, dda_pool (notebook 05 writes it as dda_files.csv).
    """
    if sample_info is None or links.empty:
        return fa
    l = links[["spid", "feature_id", "sample"]].copy()
    l["batch"] = l["sample"].map(sample_info["batch"])
    l["pool"] = l["sample"].map(sample_info["dda_pool"])
    g = l.groupby("feature_id")
    out = pd.DataFrame({"n_dda_files": g["sample"].nunique(),
                        "dda_batches": g["batch"].agg(lambda x: ",".join(sorted({str(v) for v in x.dropna()}))),
                        "dda_pools": g["pool"].agg(lambda x: ",".join(sorted({str(v) for v in x.dropna()})))})
    fa = fa.merge(out, left_on="feature_id", right_index=True, how="left")
    if hits_best_cluster_col in fa.columns:
        cl_pool = l.drop_duplicates("spid").set_index("spid")["pool"]
        fa["hit_pool"] = fa[hits_best_cluster_col].map(cl_pool)
    return fa


def fig_decoy_fdr(tables, crit=None, levels=(0.01, 0.05)):
    """tables: {unit: DataFrame from decoy_fdr for cosine_score and entropy_score stacked}. Row 1: q-value (FDR) against the score threshold for both scores; row 2: target hits at each threshold."""
    import matplotlib.pyplot as plt
    units = list(tables)
    fig, axes = plt.subplots(2, len(units), figsize=(3.8 * len(units), 5.8), squeeze=False)
    col = {"cosine_score": "#0072B2", "entropy_score": "#D55E00"}
    for k, u in enumerate(units):
        t = tables[u]
        for m, g in t.groupby("metric"):
            axes[0][k].plot(g["threshold"], g["qvalue"].clip(lower=1e-4), color=col.get(m, "k"), label=m.replace("_score", ""))
            axes[1][k].plot(g["threshold"], g["targets"], color=col.get(m, "k"))
        for lv in levels:
            axes[0][k].axhline(lv, color="0.7", lw=0.6, ls="--")
        if crit is not None:
            axes[0][k].axvline(crit["score"], color="0.4", lw=0.8)
            axes[1][k].axvline(crit["score"], color="0.4", lw=0.8)
        axes[0][k].set_yscale("log")
        axes[0][k].set_ylim(1e-3, 1.05)
        axes[0][k].set_title(u, loc="left", fontweight="bold")
        axes[0][k].set_xlabel("score threshold")
        axes[0][k].set_ylabel("decoy FDR (q-value)")
        axes[1][k].set_xlabel("score threshold")
        axes[1][k].set_ylabel("clusters with a hit >= threshold")
    axes[0][0].legend(frameon=False, fontsize=8)
    plt.tight_layout()
    return fig
