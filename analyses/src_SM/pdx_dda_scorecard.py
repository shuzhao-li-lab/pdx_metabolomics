"""
pdx_dda_scorecard.py - helpers for notebook 10 (a scorecard: how strongly is a compound, and a difference between cancer types, confirmed?).

Two questions are kept apart:
  IDENTITY   Is the compound what its name says? Independent lines of evidence (authentic standard, library MS/MS spectrum, a clean bridge between the two runs,
             a second ion form, a second mode, the formula).
  EFFECT     Is a difference between cancer types real? Not driven by one batch, still there in the uncorrected data, not a chance result in a permutation test
             that respects the batches, the same direction in a second mode, and the compound is plausible in a tumor.
Both are reported as checks that pass or fail, with the numbers, so every call can be argued with.
"""

import re

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------
# IDENTITY
# ----------------------------------------------------------------------------------------------

def bridge_flags(pairs, A, B, rt_frac=0.6, z_cut=2.5):
    """
    Quality of every match between the two runs, indexed by the per-tumor feature (b_id).
      unique    no other candidate on either side (n_cand_a == n_cand_b == 1)
      rt_ok     |RT difference after the curve| <= rt_frac x the largest accepted difference (the tolerance)
      area_z    robust z-score of the log10 area pair against the straight line through all matched pairs (the pool should give the same area in both runs, up to a factor common to all)
      area_ok   |area_z| <= z_cut
      clean     unique and rt_ok and area_ok
    A: DDA features (id_number, peak_area); B: per-tumor features (id_number, area = pooled-QC area).
    """
    m = pairs.merge(A.set_index("id_number")[["peak_area"]], left_on="a_id", right_index=True, how="left").merge(B.set_index("id_number")[["area"]], left_on="b_id", right_index=True, how="left")
    x, y = np.log10(m["peak_area"].where(m["peak_area"] > 0)), np.log10(m["area"].where(m["area"] > 0))
    ok = x.notna() & y.notna()
    z = pd.Series(np.nan, index=m.index)
    if ok.sum() >= 20:
        b, a = np.polyfit(x[ok], y[ok], 1)
        for _ in range(3):
            res = y[ok] - (a + b * x[ok])
            mad = 1.4826 * np.median(np.abs(res - np.median(res)))
            keep = np.abs(res - np.median(res)) <= 3 * max(mad, 1e-6)
            b, a = np.polyfit(x[ok][keep], y[ok][keep], 1)
        res = y - (a + b * x)
        mad = 1.4826 * np.median(np.abs(res[ok] - np.median(res[ok])))
        z = (res - np.median(res[ok])) / max(mad, 1e-6)
    tol = float(m["d_rt_corr"].abs().max()) if len(m) else np.nan
    out = pd.DataFrame({"b_id": m["b_id"], "a_id": m["a_id"], "unique": (m["n_cand_a"] == 1) & (m["n_cand_b"] == 1), "rt_ok": m["d_rt_corr"].abs() <= rt_frac * tol, "area_z": z})
    out["area_ok"] = out["area_z"].abs() <= z_cut
    out["clean"] = out["unique"] & out["rt_ok"] & out["area_ok"]
    return out.set_index("b_id")


_ARTIFACT_PATTERNS = [r";\s*AIF", r"\bCE\d+\b", r"LC-tDDA", r"MS2Dec", r"\bCorr\b", r"^NCGC\d", r"^MLS\d", r"_C\d+H\d+", r"\bSTANDARD MIX\b", r"\bISTD\b", r"-d\d+\b", r"\(TENTATIVE\)"]
DEFAULT_EXOGENOUS = ["abietic", "penicillin", "caffeine", "nicotine", "paracetamol", "acetaminophen", "ibuprofen", "lidocaine", "octopine", "eudesmin", "koninginin", "canrenone", "berberine",
                     # buffers, detergents and plasticisers that arrive with the sample preparation or the LC system (PROJ-121: HEPES, sodium lauryl sulfate appeared among the confirmed compounds)
                     "hepes", "lauryl sulfate", "dodecyl sulfate", "dodecylsulfate", "benzalkonium", "cetrimonium", "polysorbate", "triton", "phthalate", "tributyl phosphate", "triethyl phosphate",
                     # surfactants seen in several modes of PROJ-121
                     "dimethyldodecylamine", "dodecyldimethyl", "lauramidopropyl", "c14-sas", "c12-sas", "c16-sas", "sas (tentative)", "alkane sulfonate", "laurylamine"]


def plausibility_flag(name, exogenous=DEFAULT_EXOGENOUS):
    """
    '' if nothing is suspicious, else why a name should be looked at before it is believed in a tumor: a library-artifact tag (MS-DIAL in-source fragment / collision-energy / curation tags,
    NCGC / MLS screening-library ids, an internal standard), or a compound that is not expected in mammalian tissue (plant / drug / dietary; the default list is short, extend it for your study).
    """
    n = str(name)
    for p in _ARTIFACT_PATTERNS:
        if re.search(p, n, re.I):
            return "library tag / not a clean annotation"
    low = n.lower()
    for e in exogenous:
        if e in low:
            return "exogenous compound?"
    return ""


# ----------------------------------------------------------------------------------------------
# EFFECT
# ----------------------------------------------------------------------------------------------

def _perm_labels(label, strata, n_perm, rng):
    """n_perm permutations of a boolean label vector, permuted WITHIN every stratum (batch), so the batch composition of the group is preserved."""
    out = np.empty((n_perm, len(label)), dtype=bool)
    idx = {s: np.where(strata == s)[0] for s in pd.unique(strata)}
    for k in range(n_perm):
        p = label.copy()
        for ii in idx.values():
            p[ii] = label[ii][rng.permutation(len(ii))]
        out[k] = p
    return out


def permutation_effect(X, label, strata, n_perm=2000, seed=0):
    """
    X: compounds x tumors (log2, NaN = not detected); label: boolean, the group; strata: batch of every tumor.
    Returns a DataFrame indexed like X: diff (mean in the group minus mean in the rest) and p_perm (two-sided, labels permuted within batches; (1 + #as extreme) / (1 + n_perm)).
    """
    rng = np.random.default_rng(seed)
    V = X.to_numpy(float)
    M = np.isfinite(V)
    V0 = np.where(M, V, 0.0)
    tot, ntot = V0.sum(axis=1), M.sum(axis=1)

    def diff(L):
        L = L.astype(float)
        s_in, n_in = L @ V0.T, L @ M.T.astype(float)
        s_out, n_out = tot[None, :] - s_in, ntot[None, :] - n_in
        with np.errstate(all="ignore"):
            return s_in / n_in - s_out / n_out
    obs = diff(label[None, :])[0]
    null = diff(_perm_labels(np.asarray(label, bool), np.asarray(strata), n_perm, rng))
    p = (1 + (np.abs(null) >= np.abs(obs)[None, :] - 1e-12).sum(axis=0)) / (1 + n_perm)
    return pd.DataFrame({"diff": obs, "p_perm": p}, index=X.index)


def batch_consistency(x, label, batches, min_n=3):
    """
    Does the difference have the same sign in every batch in which it can be measured (>= min_n tumors in the group and in the rest)?
    Returns (n batches evaluable, n batches with the overall sign, per-batch differences as a dict).
    """
    x, label, batches = np.asarray(x, float), np.asarray(label, bool), np.asarray(batches)
    ok = np.isfinite(x)
    overall = np.nanmean(x[label & ok]) - np.nanmean(x[~label & ok]) if (label & ok).any() and (~label & ok).any() else np.nan
    per = {}
    for b in pd.unique(batches):
        k = batches == b
        a, r = k & label & ok, k & ~label & ok
        if a.sum() >= min_n and r.sum() >= min_n:
            per[b] = float(x[a].mean() - x[r].mean())
    n_same = sum(1 for d in per.values() if np.sign(d) == np.sign(overall) and d != 0)
    return len(per), n_same, per


def cross_validate_identity(lines, weights=None):
    """Combine the identity lines of one compound. lines: dict of name -> True / False / None (None = not testable). Returns (count of lines passed, number testable)."""
    t = [v for v in lines.values() if v is not None]
    return int(sum(bool(v) for v in t)), len(t)


def adjusted_effect(x, label, covariates):
    """
    Difference between the group and the rest after adjusting for covariates (ordinary least squares on the tumors where x is measured).
    covariates: (n tumors x k) array, e.g. the z-scored log2 total signal of every tumor and batch dummies. Returns (adjusted difference, p-value of the group term, n tumors used).
    Adjusting for total signal can also remove a real difference when the group has a different total signal for biological reasons, so a failure here is a reason to look, not proof of an artifact.
    """
    from scipy import stats
    x, label = np.asarray(x, float), np.asarray(label, bool)
    C = np.asarray(covariates, float).reshape(len(x), -1)
    ok = np.isfinite(x) & np.isfinite(C).all(axis=1)
    if ok.sum() < C.shape[1] + 6 or label[ok].sum() < 2 or (~label[ok]).sum() < 2:
        return np.nan, np.nan, int(ok.sum())
    D = np.column_stack([np.ones(ok.sum()), label[ok].astype(float), C[ok]])
    beta, res, rank, _ = np.linalg.lstsq(D, x[ok], rcond=None)
    resid = x[ok] - D @ beta
    dof = ok.sum() - rank
    s2 = float(resid @ resid) / max(dof, 1)
    cov = s2 * np.linalg.pinv(D.T @ D)
    se = float(np.sqrt(max(cov[1, 1], 1e-12)))
    t = beta[1] / se
    return float(beta[1]), float(2 * stats.t.sf(abs(t), max(dof, 1))), int(ok.sum())


def global_shift(X, label):
    """
    Is the group different across ALL features, not only the annotated ones? X: features x tumors (log2). Returns (median difference group - rest over the features, share of features that are higher in the group).
    A median far from 0 means a global shift (total material, extraction, normalization), and then single-compound differences in the same direction need care.
    """
    V = X.to_numpy(float)
    label = np.asarray(label, bool)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.nanmean(V[:, label], axis=1) - np.nanmean(V[:, ~label], axis=1)
    d = d[np.isfinite(d)]
    return (float(np.median(d)), float((d > 0).mean())) if len(d) else (np.nan, np.nan)
