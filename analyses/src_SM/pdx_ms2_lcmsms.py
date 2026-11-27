"""
pdx_ms2_lcmsms.py - helpers for notebooks 05 and 06 (AcquireX MS1 + MS2 processed together with asari --workflow LCMSMS).

Put this file next to pdx_pipeline_config.py (the folder of the notebooks).

The AcquireX ID injections contain full-scan MS1 AND MS2 of the pooled sample, so they are processed on their own:
    05  asari process --workflow LCMSMS   -> MS1 feature table of the AcquireX files + MS/MS clusters (ms2_spectra.json)
    06  library search of the clusters (asari annotate, plus the same search per cluster) -> annotated features
No retention-time matching to the per-tumor MS1 runs is needed: the MS2 clusters and the features come from the same asari run
(they share parent_masstrack_id), so the link between them is exact.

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
# the AcquireX injections
# ----------------------------------------------------------------------------------------------

def find_injections(raw_root, mzml_root, modes):
    """
    Every .raw file of <raw_root>/<mode>_AcquireX/<mode>_Batch<n>/ classified by its name, plus the converted mzML files that
    exist without a RAW file. Returns (all_files, id_injections). Only `PDX_<mode>Batch<n>_<nn>` (the 6 AcquireX ID runs) are used:
    Blank_*, *_ExclusionRef and *_Inclusion are the blanks and the full-scan runs AcquireX builds its exclusion / inclusion lists from.
    id_injections has: mode, batch, stem, raw_path (None if only the mzML exists), mzml_path.
    """
    rows = []
    for mode in modes:
        top = Path(raw_root) / f"{mode}_AcquireX"
        for d in (sorted(top.glob(f"{mode}_Batch*")) if top.is_dir() else []):
            batch = d.name.split("_")[-1]
            for f in sorted(d.glob("*.raw")):
                if re.fullmatch(rf"PDX_{mode}{batch}_(\d+)\.raw", f.name):
                    role = ID_INJECTION
                elif f.name.lower().startswith("blank"):
                    role = "blank"
                elif f.stem.endswith("_Inclusion"):
                    role = "inclusion full scan"
                elif f.stem.endswith("_ExclusionRef"):
                    role = "exclusion reference"
                else:
                    role = "other"
                rows.append({"mode": mode, "batch": batch, "stem": f.stem, "role": role, "raw_path": f})
    allf = pd.DataFrame(rows, columns=["mode", "batch", "stem", "role", "raw_path"])
    have = set(zip(allf["mode"], allf["batch"], allf["stem"]))
    extra = []
    for mode in modes:
        for f in sorted((Path(mzml_root) / mode).rglob("*.mzML")) if (Path(mzml_root) / mode).is_dir() else []:
            m = re.fullmatch(rf"PDX_{mode}(Batch\d+)_\d+", f.stem)
            if m and (mode, m.group(1), f.stem) not in have:
                extra.append({"mode": mode, "batch": m.group(1), "stem": f.stem, "role": ID_INJECTION, "raw_path": None})
    if extra:
        allf = pd.concat([allf, pd.DataFrame(extra)], ignore_index=True)
    inj = allf[allf["role"] == ID_INJECTION].copy().reset_index(drop=True)
    inj["mzml_path"] = [Path(mzml_root) / r.mode / r.batch / f"{r.stem}.mzML" for r in inj.itertuples()]
    return allf, inj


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
    """Symbolic links to the mzML files in one folder (asari takes a folder). Existing links are kept; a stale or foreign link is replaced."""
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    wanted = {Path(f).name: Path(f) for f in files}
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
    """The MS/MS clusters of asari (ms2_spectra.json) as a DataFrame: id, spid (unique), precursor_mz, rtime, parent_masstrack_id, sample, cluster_size, peaks (n x 2 array)."""
    recs = json.load(open(Path(project) / "export" / "ms2_spectra.json"))
    if not recs:
        return pd.DataFrame(columns=["id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size", "peaks"])
    d = pd.DataFrame([{k: r.get(k) for k in ("id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size")} for r in recs])
    d["peaks"] = [np.array(r["peaks"], dtype=float).reshape(-1, 2) for r in recs]
    d["cluster_size"] = d["cluster_size"].fillna(1).astype(int)
    # Asari's id is track_<m/z, 4 decimals>_clus<n> and n restarts for every mass track, so two mass tracks with the same rounded m/z share ids.
    # Records that are identical are one cluster listed twice (dropped); the others get a unique spid (the id, plus the mass track where it is shared).
    d = d.drop_duplicates(subset=["id", "precursor_mz", "rtime", "parent_masstrack_id", "sample", "cluster_size"]).reset_index(drop=True)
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


def simple_cosine(spec1, spec2, mz_tolerance=0.05):
    """Greedy cosine: peaks paired by descending intensity product, each peak used once."""
    s1, s2 = np.array(spec1, dtype=float), np.array(spec2, dtype=float)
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


def search_library(clusters, lib, db_name, params, progress=True):
    """
    Search each cluster (columns spid, precursor_mz, peaks) against one FlashEntropySearch library. The best entropy match per cluster is kept if its
    similarity exceeds params['ms2_sim_tol']; the cosine score of that match is added. Library keys are read case-insensitively (MS-DIAL entries are
    upper case, MoNA entries lower case).
    params: mz_tol_ms1, mz_tol_ms2 (Da), ms2_sim_tol, precursor_mz_offset
    """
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
        if len(sim) == 0 or np.max(sim) <= params["ms2_sim_tol"]:
            continue
        i = int(np.argmax(sim))
        entry = lib[i]
        meta = {k.lower(): v for k, v in entry.items() if k != "peaks"}
        db_pmz = _float(meta.get("precursor_mz", meta.get("precursormz")))
        rows.append({
            "spid": r.spid, "db": db_name,
            "db_id": extract_db(meta.get("comment")) if db_name.lower().startswith("ms") else meta.get("id"),
            "db_name": meta.get("name"), "db_inchikey": meta.get("inchikey"), "db_smiles": meta.get("smiles"),
            "db_formula": meta.get("formula"), "db_precursor_type": meta.get("precursortype", meta.get("precursor_type")),
            "db_precursor_mz": db_pmz,
            "ppm_error_db": (r.precursor_mz - db_pmz) / db_pmz * 1e6 if db_pmz == db_pmz and db_pmz else np.nan,
            "entropy_score": float(sim[i]), "number_matched_peaks": int(nmatch[i]),
            "cosine_score": float(simple_cosine(cleaned, entry["peaks"], mz_tolerance=params["mz_tol_ms2"])),
        })
    return pd.DataFrame(rows)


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

def passes(h, crit):
    """Rows of a hit table that pass the cut-offs; crit keys: score, min_peaks, max_ppm_db."""
    ok = (h["number_matched_peaks"] >= crit["min_peaks"]) & ((h["cosine_score"] >= crit["score"]) | (h["entropy_score"] >= crit["score"]))
    ok &= h["ppm_error_db"].abs().fillna(0) <= crit["max_ppm_db"]          # a missing library m/z is not penalised
    return ok


def high_confidence(h, crit):
    return (h["entropy_score"] >= crit["high_entropy"]) & (h["cosine_score"] >= crit["high_cosine"]) & (h["number_matched_peaks"] >= crit["high_peaks"])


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
      flags: single_scan (the cluster is one scan), ambiguous_link (all its clusters also fitted another feature), mixed_support, outside_peak, few_peaks (< 3)
      tier A = high confidence and no flag, B = at most one flag, C = the rest (a review aid, not an identification level).
    """
    g = links.groupby("feature_id").agg(n_clusters=("spid", "size"), n_spectra=("cluster_size", "sum"), n_inside_peak=("inside_peak", "sum"),
                                         min_candidates=("n_candidates", "min"), max_cluster_size=("cluster_size", "max"))
    rep = links.sort_values("cluster_size", ascending=False).drop_duplicates("feature_id").set_index("feature_id")
    g["best_cluster"] = rep["spid"]
    g["ms2_precursor_mz"] = rep["precursor_mz"]
    keep = ["db", "db_id", "db_name", "db_inchikey", "db_smiles", "db_formula", "db_precursor_type", "db_precursor_mz", "ppm_error_db",
            "entropy_score", "cosine_score", "number_matched_peaks"]
    if len(hits):
        h = hits.merge(links[["spid", "feature_id", "cluster_size", "n_candidates", "inside_peak"]], on="spid", how="inner")
        h["ik14"] = h["db_inchikey"].astype(str).str[:14]
        h = h[passes(h, crit)].copy()
        h["high"] = high_confidence(h, crit)
        h = h.sort_values(["entropy_score", "cosine_score", "number_matched_peaks"], ascending=False)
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
    flags = ["single_scan", "ambiguous_link", "mixed_support", "outside_peak", "few_peaks"]
    g["n_flags"] = g[flags].sum(axis=1).where(own)
    g["tier"] = np.where(~own, "", np.where((g["confidence"] == "high") & (g["n_flags"] == 0), "A", np.where(g["n_flags"] <= 1, "B", "C")))
    g["compound_key"] = compound_key(g["db_inchikey"], g["db_name"]).where(own)
    g = g.reset_index().merge(feat, left_on="feature_id", right_on="id_number", how="left").drop(columns="id_number")
    lead = ["feature_id", "mz", "rtime", "peak_area", "snr", "n_injections_detected", "n_clusters", "n_spectra", "confidence", "tier", "db_name", "db_inchikey",
            "db_formula", "db_precursor_type", "entropy_score", "cosine_score", "number_matched_peaks", "ppm_error_db", "n_pass_hits", "n_compounds", "support"]
    return g[lead + [c for c in g.columns if c not in lead]]


def compound_table(annot_by_unit):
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
    h = h.sort_values(["entropy_score", "n_spectra"], ascending=False)
    h["key"] = h["unit"] + ":" + h["feature_id"].astype(str)
    rank = {"A": 0, "B": 1, "C": 2}
    h["tier_rank"] = h["tier"].map(rank)
    g = h.groupby("compound_key")
    out = pd.DataFrame({
        "name": g["db_name"].first(), "inchikey": g["db_inchikey"].first(), "formula": g["db_formula"].first(),
        "n_units": g["unit"].nunique(), "units": g["unit"].agg(lambda x: ",".join(sorted(set(x)))),
        "n_features": g["key"].nunique(), "features": g["key"].agg(lambda x: ";".join(x)),
        "rt_s": g["key"].agg(lambda x: ";".join(h.loc[x.index, "unit"] + ":" + h.loc[x.index, "rtime"].round(0).astype(int).astype(str))),
        "best_entropy": g["entropy_score"].max(), "best_tier": g["tier_rank"].min().map({0: "A", 1: "B", 2: "C"}),
    }).reset_index()
    return out.sort_values(["n_units", "best_entropy"], ascending=False).reset_index(drop=True)
