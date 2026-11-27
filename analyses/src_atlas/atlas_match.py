"""Matching of the features of the two acquisition campaigns (same LC-MS methods, different runs): m/z within ppm, retention time after a LOWESS drift correction.
Same logic as src_atlas_figures/atlas_match.py, on plain tables (columns key, mz, rtime) so it can be applied to any set of features (representatives of empirical compounds, annotated features, ...)."""
import numpy as np, pandas as pd


def _lowess(x, y, frac=0.3):
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        return lowess(y, x, frac=frac, return_sorted=True)
    except Exception:                                   # statsmodels missing: running median in 40 bins, interpolated
        order = np.argsort(x); x, y = np.asarray(x)[order], np.asarray(y)[order]
        edges = np.quantile(x, np.linspace(0, 1, 41)); idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 39)
        cx = np.array([x[idx == i].mean() for i in range(40) if (idx == i).any()]); cy = np.array([np.median(y[idx == i]) for i in range(40) if (idx == i).any()])
        return np.c_[cx, cy]


def match_tables(A, B, ppm=5.0, rt_tol=20.0, shift_ppm=0.0):
    """One-to-one matches between the features of A and B. A, B: DataFrames with key, mz, rtime. shift_ppm shifts the m/z of B (decoy). Returns (pairs, info)."""
    A = A.sort_values("mz").reset_index(drop=True); B = B.sort_values("mz").reset_index(drop=True)
    mzA, rtA = A["mz"].to_numpy(float), A["rtime"].to_numpy(float); mzB, rtB = B["mz"].to_numpy(float) * (1 + shift_ppm * 1e-6), B["rtime"].to_numpy(float)
    lo = np.searchsorted(mzB, mzA * (1 - ppm * 1e-6)); hi = np.searchsorted(mzB, mzA * (1 + ppm * 1e-6), side="right")
    ia = np.repeat(np.arange(len(A)), hi - lo); ib = np.concatenate([np.arange(l, h) for l, h in zip(lo, hi)]) if len(ia) else np.array([], int)
    P = pd.DataFrame({"ia": ia, "ib": ib}); P["rtA"] = rtA[P["ia"]]; P["rtB"] = rtB[P["ib"]]; P["drt"] = P["rtB"] - P["rtA"]
    info = {"candidate_pairs": len(P), "drift_fit": False}
    near = P[P["drt"].abs() < 90]
    if len(near) < 30:
        P["drt_corr"] = P["drt"]; P["offset"] = 0.0
    else:
        fit = _lowess(near["rtA"].to_numpy(), near["drt"].to_numpy()); off = np.interp(P["rtA"], fit[:, 0], fit[:, 1]); P["drt_corr"] = P["drt"] - off
        ok = P[P["drt_corr"].abs() < 30]
        if len(ok) >= 30:
            fit = _lowess(ok["rtA"].to_numpy(), ok["drt"].to_numpy()); off = np.interp(P["rtA"], fit[:, 0], fit[:, 1]); P["drt_corr"] = P["drt"] - off
        P["offset"] = off; info["drift_fit"] = True; info["median_offset_s"] = float(np.median(P["offset"]))
    acc = P[P["drt_corr"].abs() <= rt_tol].assign(a=lambda d: d["drt_corr"].abs()).sort_values("a").drop_duplicates("ia").drop_duplicates("ib")
    out = pd.DataFrame({"keyA": A["key"].to_numpy()[acc["ia"]], "keyB": B["key"].to_numpy()[acc["ib"]], "mz": mzA[acc["ia"]], "rtA": acc["rtA"].to_numpy(), "rtB": acc["rtB"].to_numpy(), "drt_corr": acc["drt_corr"].to_numpy()})
    info["matched"] = len(out); return out, info
