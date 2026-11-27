"""
pdx_dda_viz.py - helpers for notebook 07 (does the MS2 (DDA) run confirm the MS1 (per-tumor) run, and what does it say per cancer type).

Put this file next to pdx_pipeline_config.py and pdx_dda_lcmsms.py.

Parts
  A  what the DDA run annotated: overview, quality, mirror plots, agreement between modes     (needs only the MS2 results)
  B  bridge DDA features <-> per-tumor MS1 features (m/z + retention time, thousands of landmarks), validated with peak areas;
     confirmation of the authentic standards (level 1) by the MS/MS library hits
  C  per cancer type: heatmap, dot plot, volcano grid, PCA, lipid classes, the same compound across modes

Units: retention times in seconds; intensities as log2 where stated.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

# colour-blind safe palettes
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
TIER_COLORS = {"A": "#009E73", "B": "#E69F00", "C": "#999999"}
MODE_COLORS = {"HILICneg": "#0072B2", "HILICpos": "#56B4E9", "RPneg": "#D55E00", "RPpos": "#E69F00"}
STATUS_ORDER = ["confirmed by MS/MS (same compound)", "MS/MS names a different compound", "MS/MS spectrum, no library hit", "no MS/MS spectrum", "not found in the DDA run"]
STATUS_COLORS = {STATUS_ORDER[0]: "#009E73", STATUS_ORDER[1]: "#D55E00", STATUS_ORDER[2]: "#E69F00", STATUS_ORDER[3]: "#999999", STATUS_ORDER[4]: "#DDDDDD"}


def group_colors(groups):
    """A colour per group: Okabe-Ito for up to 8, tab20 beyond."""
    import matplotlib.pyplot as plt
    groups = list(groups)
    pal = OKABE if len(groups) <= 8 else [plt.get_cmap("tab20")(i) for i in range(20)]
    return {g: pal[i % len(pal)] for i, g in enumerate(groups)}


def save_fig(fig, stem):
    """PNG (for the notebook) and PDF (vector, for papers) next to each other."""
    stem = Path(stem)
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


# ----------------------------------------------------------------------------------------------
# names
# ----------------------------------------------------------------------------------------------

_STOP = {"l", "d", "dl", "salt", "sodium", "reduced", "from", "yeast", "hydrochloride", "chloride", "monohydrate", "hydrate", "potassium", "disodium",
         "free", "base", "ms2dec", "aif", "ce0", "ce10", "ce20", "ce30"}


def name_tokens(x):
    s = re.sub(r"\([+\-\u00b1]*\)", " ", str(x).lower())
    return {t for t in re.findall(r"[a-z0-9]+", s) if t not in _STOP}


def _norm_key(x):
    """A name reduced to letters and digits, without the MS-DIAL tags after a semicolon ('N1-Methyladenosine; LC-tDDA; CE30' -> 'n1methyladenosine')."""
    return re.sub(r"[^a-z0-9]", "", str(x).split(";")[0].lower())


# Names of the SAME compound that share no words (found in the first real run). Each group is written in any spelling; add your own groups with add_synonyms().
SYNONYM_GROUPS = [
    ["1-methyladenosine", "N1-methyladenosine", "1-methyl adenosine"],
    ["glycerol trioctanoate", "tricaprylin", "Tricaprylin (C8:0)", "trioctanoin"],
    ["1-palmitoyl-2-hydroxy-sn-glycero-3-PC", "1-palmitoyl-2-hydroxy-sn-glycero-3-phosphocholine", "LPC 16:0", "LysoPC(16:0)", "LysoPC(0:0/16:0)", "LysoPhosphatidylcholine_16_0"],
    ["1-stearoyl-2-hydroxy-sn-glycero-3-PC", "LPC 18:0", "LysoPC(18:0)", "LysoPC(0:0/18:0)", "LysoPhosphatidylcholine_18_0"],
    ["glycerol tributyrate", "tributyrin"],
    ["glycerol trihexanoate", "tricaproin", "trihexanoin"],
    ["pantothenate", "pantothenic acid", "D-pantothenic acid", "D-pantothenic acid hemicalcium salt", "sodium D-pantothenate", "vitamin B5"],
    ["N-acetylneuraminic acid", "N-acetylneuraminate", "sialic acid", "NANA", "Neu5Ac"],
    ["acetylcarnitine", "O-acetyl-L-carnitine", "O-acetyl-L-carnitine HCl", "L-acetylcarnitine"],
    ["citrulline", "L-citrulline"],
    ["alpha-aminoadipic acid", "aminoadipic acid", "2-aminoadipic acid", "aminoadipate"],
    ["carnitine", "L-carnitine", "L-carnitine inner salt"],
    ["lauryl sulfate", "sodium lauryl sulfate", "dodecyl sulfate", "sodium dodecyl sulfate"],
    # found in the HILICpos standards of the corrected PROJ-121 run
    ["glycocyamine", "guanidoacetic acid", "guanidinoacetic acid", "guanidinoacetate"],
    ["propionylcarnitine", "propionyllevocarnitine", "propionyl-L-carnitine", "L-propionylcarnitine"],
    ["glycerophosphocholine", "sn-glycero-3-phosphocholine", "L-alpha-glycerophosphocholine", "GPC"],
    ["N-acetylarginine", "N-acetyl-L-arginine", "N-acetyl-L-arginine dihydrate"],
    ["alanylglutamine", "L-alanyl-L-glutamine", "L-alany-L-glutamine", "Ala-Gln"],
    ["4-guanidinobutyric acid", "4-guanidinobutanoate", "4-guanidinobutanoic acid", "gamma-guanidinobutyrate"],
    ["1-palmitoyl-2-hydroxy-sn-glycero-3-PC", "PC(16:0/0:0)", "PC 16:0/0:0", "LPC 16:0"],
    ["urocanic acid", "trans-urocanic acid", "urocanate"],
    ["choline", "choline chloride"],
]
_SYN = {}


def add_synonyms(*names):
    """Declare names of one compound: V.add_synonyms('D-methionine', 'methionine')."""
    key = {_norm_key(n) for n in names}
    for k in key:
        _SYN[k] = key | _SYN.get(k, set())
    for k in key:
        _SYN[k] = set().union(*[_SYN[j] for j in key])


for _g in SYNONYM_GROUPS:
    add_synonyms(*_g)


def names_agree(a, b):
    """Loose name comparison: a declared synonym, one name's words contained in the other's, or at least half shared. A review aid, not a proof of identity."""
    if _norm_key(b) in _SYN.get(_norm_key(a), ()):
        return True
    ta, tb = name_tokens(str(a).split(";")[0]), name_tokens(str(b).split(";")[0])
    if not ta or not tb:
        return False
    return ta <= tb or tb <= ta or len(ta & tb) / len(ta | tb) >= 0.5


def agrees(std, name, ties=None):
    """How a hit supports an authentic standard: 'top hit' (the name agrees), 'near tie' (the name of a different compound that scores within tie_margin of the best agrees:
    isomers have the same spectrum, the retention time of the standard decides), or '' (no agreement). `ties` = the near_ties string of notebook 06 (names separated by ' | ')."""
    if isinstance(name, str) and names_agree(std, name):
        return "top hit"
    if isinstance(ties, str) and ties:
        for t in ties.split(" | "):
            if names_agree(std, t):
                return "near tie"
    return ""


def name_key(x):
    """The same compound written differently gets the same key (sorted words)."""
    return " ".join(sorted(name_tokens(x)))


def lipid_class(name):
    """Lipid class from a library name ('PC 34:1' -> PC, 'LysoPC(0:0/18:0)' / 'LPC 18:1' -> LPC, 'Cer[NS] d32:1' / 'Ceramide (d18:1/16:0)' -> Cer, ...); '' if it is not a lipid name."""
    n = str(name).strip()
    low = n.lower()
    rules = [(r"^(lysophosphatidylcholine|lysopc|lpc)", "LPC"), (r"^(lysophosphatidylethanolamine|lysope|lpe|1-palmitoyl-2-hydroxy-sn-glycero-3-phosphoethanolamine)", "LPE"),
             (r"^(phosphatidylcholine|pc)\b|^pc[ (_]", "PC"), (r"^(phosphatidylethanolamine|pe)\b|^pe[ (_]", "PE"), (r"^(phosphatidylglycerol|pg)\b|^pg[ (_]", "PG"),
             (r"^(phosphatidylinositol|pi)\b|^pi[ (_]", "PI"), (r"^(phosphatidylserine|ps)\b|^ps[ (_]", "PS"), (r"^(ceramide|cer)", "Cer"), (r"^(sphingomyelin|sm)\b|^sm[ (_]", "SM"),
             (r"^(triacylglycerol|triglyceride|tg|tricaprylin|tripalmitin)", "TG"), (r"^(diacylglycerol|dg)\b|^dg[ (_]", "DG"), (r"^(sphingosine|d-sphingosine)", "Sph"),
             (r"^(hexosylceramide|hexcer)", "HexCer")]
    for pat, cls in rules:
        if re.search(pat, low):
            return cls
    return ""


# ----------------------------------------------------------------------------------------------
# B. bridge DDA features <-> per-tumor MS1 features
# ----------------------------------------------------------------------------------------------

def mz_pairs(sorted_mz, query_mz, ppm):
    """(query index, sorted_mz index) of every pair that agrees in m/z within `ppm`. sorted_mz must be ascending."""
    q = np.asarray(query_mz, float)
    tol = q * ppm * 1e-6
    lo = np.searchsorted(sorted_mz, q - tol, side="left")
    hi = np.searchsorted(sorted_mz, q + tol, side="right")
    n = hi - lo
    qi = np.repeat(np.arange(len(q)), n)
    starts = np.repeat(np.cumsum(n) - n, n)
    return qi, np.repeat(lo, n) + (np.arange(n.sum()) - starts)


# Pools of the pooled QCs used as the reference of the bridge (None = all pooled QCs). The DDA runs of PROJ-121 are made from pooled tumors; if they are
# one pool per tissue (Brain / Breast), set e.g. V.DEFAULT_QC_POOLS = ["Brain"] to compare with that pool only. Notebooks 07-10 read it from their configuration.
DEFAULT_QC_POOLS = None


def qc_area_table(path, samples, chunksize=5000, pools=None):
    """
    Median peak area of each asari feature in the pooled QC injections (the same kind of material the DDA runs used), and the share of pooled QCs it is detected in.
    path: asari_full_<mode>.tsv; samples: samples_<mode>.csv of notebook 02 (columns sample, sample_class, and where present qc_pool, bad_qc).
    Pooled QCs flagged `bad_qc` (a failed injection of the pool, notebook 02) are left out; `pools` (or DEFAULT_QC_POOLS) restricts the pools used.
    Returns a DataFrame indexed by id_number: qc_area, qc_det.
    """
    pools = pools if pools is not None else DEFAULT_QC_POOLS
    q = samples[samples["sample_class"] == "pooled_qc"]
    if "bad_qc" in q.columns:
        q = q[~q["bad_qc"].fillna(False).astype(bool)]
    if pools is not None and "qc_pool" in q.columns:
        q = q[q["qc_pool"].isin(list(pools))]
    qc = q["sample"].tolist()
    header = set(pd.read_csv(path, sep="\t", nrows=0).columns)
    cols = [c for c in qc if c in header]
    if not cols:
        raise ValueError("no pooled-QC columns in the table (check DEFAULT_QC_POOLS / the bad_qc flags)")
    parts = []
    for ch in pd.read_csv(path, sep="\t", usecols=["id_number"] + cols, chunksize=chunksize, dtype={"id_number": str}, low_memory=False):
        A = ch[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.where(A > 0, A, np.nan), axis=1)
        parts.append(pd.DataFrame({"id_number": ch["id_number"].to_numpy(), "qc_area": med, "qc_det": (A > 0).mean(axis=1)}))
    return pd.concat(parts, ignore_index=True).set_index("id_number")


def bridge_features(A, B, ppm=5.0, max_shift=60.0, tol=None, top_frac=0.5, min_landmarks=30):
    """
    Match the features of the DDA run (A) to the features of the per-tumor MS1 run (B) by m/z and retention time.

    Both are asari feature tables from the SAME material (the pool), so thousands of abundant features are present in both and serve as landmarks:
    a landmark is a pair that agrees in m/z within `ppm`, is the only candidate on both sides within +-max_shift s, and has both features in the upper `top_frac` of the areas.
    The retention-time relation (B minus A is not constant; it is a smooth curve) is the robust LOWESS curve through the landmarks, fitted from a first curve (mode of the differences in RT bins) in three passes
    (window +-12, +-6, +-4 s). All candidate pairs are then judged after the curve is removed: |RT difference| <= tol (default 3.5 robust standard deviations of the landmark residuals, between 3 and 12 s),
    and matched one-to-one, best pair first (cost = |dRT| / tol + |ppm| / ppm).

    A: DataFrame with id_number, mz, rtime, peak_area.  B: id_number, mz, rtime, area.
    Returns (pairs, info). pairs: a_id, b_id, ppm_error, d_rt_raw, d_rt_corr, n_cand_a, n_cand_b. info: tol, mad, n_landmarks, shift_at (callable A retention time -> expected A minus B).
    """
    A = A.reset_index(drop=True)
    B = B.sort_values("mz").reset_index(drop=True)
    ai, bi = mz_pairs(B["mz"].to_numpy(), A["mz"].to_numpy(), ppm)
    ta, tb = A["rtime"].to_numpy()[ai], B["rtime"].to_numpy()[bi]
    d = ta - tb
    keep = np.abs(d) <= max_shift
    ai, bi, d, ta = ai[keep], bi[keep], d[keep], ta[keep]
    out_info = {"tol": np.nan, "mad": np.nan, "n_landmarks": 0, "shift_at": lambda x: np.zeros_like(np.asarray(x, float))}
    if len(ai) == 0:
        return pd.DataFrame(columns=["a_id", "b_id", "ppm_error", "d_rt_raw", "d_rt_corr", "n_cand_a", "n_cand_b"]), out_info

    na = np.bincount(ai, minlength=len(A))[ai]
    nb = np.bincount(bi, minlength=len(B))[bi]
    area_a, area_b = A["peak_area"].to_numpy(), B["area"].to_numpy()
    def top(x, f):
        v = np.where(np.isfinite(x), x, -np.inf)
        return v >= np.nanquantile(v[np.isfinite(v)], 1 - f) if np.isfinite(v).any() else np.zeros(len(x), bool)
    lm = (na == 1) & (nb == 1) & top(area_a, top_frac)[ai] & top(area_b, top_frac)[bi]
    if lm.sum() < min_landmarks:
        lm = (na == 1) & (nb == 1)
    out_info["n_landmarks"] = int(lm.sum())
    shift_at = lambda x: np.zeros_like(np.asarray(x, float))
    if lm.sum() >= 10:
        # first curve: the mode of the RT differences in RT bins (the offset can change by tens of seconds along the gradient), interpolated
        edges = np.arange(-max_shift, max_shift + 1.0, 1.0)
        dl, tl = d[lm], ta[lm]
        nb_ = int(np.clip(lm.sum() // 40, 1, 14))
        qs = np.quantile(tl, np.linspace(0, 1, nb_ + 1))
        cx, cy = [], []
        for k in range(nb_):
            m_ = (tl >= qs[k]) & (tl <= qs[k + 1])
            if m_.sum() < 8:
                continue
            cnt, _ = np.histogram(dl[m_], edges)
            sm = np.convolve(cnt, np.ones(3) / 3, "same")
            j = int(np.argmax(sm))
            if cnt[max(j - 1, 0):j + 2].sum() >= 4:
                cx.append(float(np.median(tl[m_])))
                cy.append(float(edges[j] + 0.5))
        if len(cx) == 0:
            cx, cy = [float(np.median(tl))], [float(edges[int(np.argmax(np.histogram(dl, edges)[0]))] + 0.5)]
        cy = np.convolve(np.pad(cy, 1, mode="edge"), np.ones(3) / 3, mode="valid") if len(cy) >= 3 else np.array(cy)
        cur = lambda q, cx=np.array(cx), cy=np.array(cy): np.interp(np.asarray(q, float), cx, cy)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        for window in (12.0, 6.0, 4.0):
            sel = lm & (np.abs(d - cur(ta)) <= window)
            if sel.sum() < 15:
                break
            fit = lowess(d[sel], ta[sel], frac=min(1.0, max(0.1, 60.0 / sel.sum())), it=3, return_sorted=True)
            x, idx = np.unique(fit[:, 0], return_index=True)
            y = fit[idx, 1]
            cur = lambda q, x=x, y=y: np.interp(np.asarray(q, float), x, y)
        shift_at = cur
    resid = d - shift_at(ta)
    near = lm & (np.abs(resid) <= 10.0)
    mad = float(1.4826 * np.median(np.abs(resid[near] - np.median(resid[near])))) if near.sum() >= 10 else np.nan
    if tol is None:
        tol = float(np.clip(3.5 * mad, 3.0, 12.0)) if np.isfinite(mad) else 6.0
    out_info.update(tol=tol, mad=mad, shift_at=shift_at)

    ppm_err = (A["mz"].to_numpy()[ai] - B["mz"].to_numpy()[bi]) / B["mz"].to_numpy()[bi] * 1e6
    ok = np.abs(resid) <= tol
    pr = pd.DataFrame({"ai": ai[ok], "bi": bi[ok], "ppm_error": ppm_err[ok], "d_rt_raw": d[ok], "d_rt_corr": resid[ok]})
    pr["cost"] = pr["d_rt_corr"].abs() / tol + pr["ppm_error"].abs() / ppm
    pr["n_cand_a"] = pr.groupby("ai")["bi"].transform("size")
    pr["n_cand_b"] = pr.groupby("bi")["ai"].transform("size")
    pr = pr.sort_values("cost")
    used_a, used_b, rows = set(), set(), []
    for r in pr.itertuples(index=False):
        if r.ai in used_a or r.bi in used_b:
            continue
        used_a.add(r.ai)
        used_b.add(r.bi)
        rows.append(r)
    res = pd.DataFrame(rows, columns=pr.columns)
    res["a_id"] = A["id_number"].to_numpy()[res["ai"].to_numpy()]
    res["b_id"] = B["id_number"].to_numpy()[res["bi"].to_numpy()]
    return res[["a_id", "b_id", "ppm_error", "d_rt_raw", "d_rt_corr", "n_cand_a", "n_cand_b"]].reset_index(drop=True), out_info


def confirmation_status(std, pairs, ms2):
    """
    For each per-tumor feature with an authentic standard (level 1): does the DDA run confirm it?
    std: DataFrame with id_number (B feature) and standard (name).  pairs: bridge_features pairs.  ms2: features_annotated_<unit> table of the DDA run
    (id_number, n_clusters, db_name, near_ties, tier, ...).
    status: one of STATUS_ORDER. 'confirmed' = the hit names the standard OR a near-tie compound does (agree_via says which).
    """
    p = pairs.set_index("b_id")["a_id"]
    m = ms2.set_index("id_number")
    rows = []
    for r in std.itertuples(index=False):
        a = p.get(r.id_number)
        if a is None or a not in m.index:
            rows.append((r.id_number, r.standard, "not found in the DDA run", None, None, None, None, None, None))
            continue
        x = m.loc[a]
        if int(x.get("n_clusters", 0) or 0) == 0:
            rows.append((r.id_number, r.standard, "no MS/MS spectrum", a, None, None, None, None, None))
        elif pd.isna(x.get("db_name")):
            rows.append((r.id_number, r.standard, "MS/MS spectrum, no library hit", a, None, None, None, None, None))
        else:
            via = agrees(r.standard, x["db_name"], x.get("near_ties"))
            rows.append((r.id_number, r.standard, "confirmed by MS/MS (same compound)" if via else "MS/MS names a different compound", a, x["db_name"], x.get("cosine_score"), x.get("entropy_score"), x.get("tier"), via or None))
    return pd.DataFrame(rows, columns=["id_number", "standard", "status", "dda_feature", "ms2_name", "cosine_score", "entropy_score", "tier", "agree_via"])


# ----------------------------------------------------------------------------------------------
# C. statistics
# ----------------------------------------------------------------------------------------------

def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (NaN stay NaN)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(len(pv))
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def group_tests(X, groups, min_group=5, min_valid=3):
    """
    Each group against all other tumors, per feature: Welch t-test on log2 values (missing values dropped), log2 fold change (mean group minus mean rest), BH FDR across the features of that comparison.
    X: DataFrame features x tumors (log2); groups: array-like of the group of every tumor column. Groups with fewer than `min_group` tumors are skipped.
    """
    from scipy import stats
    g = np.asarray(groups)
    rows = []
    for grp in pd.unique(g):
        inn = g == grp
        if inn.sum() < min_group or (~inn).sum() < min_group:
            continue
        a, b = X.to_numpy()[:, inn], X.to_numpy()[:, ~inn]
        na, nb = np.isfinite(a).sum(axis=1), np.isfinite(b).sum(axis=1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                t, p = stats.ttest_ind(a, b, axis=1, equal_var=False, nan_policy="omit")
                lfc = np.nanmean(a, axis=1) - np.nanmean(b, axis=1)
        p = np.where((na >= min_valid) & (nb >= min_valid), p, np.nan)
        rows.append(pd.DataFrame({"feature": X.index, "group": grp, "n_in": inn.sum(), "n_out": (~inn).sum(), "log2fc": lfc, "t": t, "p": p, "fdr": bh_fdr(p)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def zscore_rows_filled(X, shift=1.0):
    """
    Row z-scores where a missing value (not detected) is first replaced by the row's lowest detected value minus `shift` (one log2 unit = half the intensity).
    Used for the colour of dot plots: a compound that is detected in only one group is then high there and low elsewhere (without the fill its mean z in that group would be 0).
    """
    v = X.to_numpy(float).copy()
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo = np.nanmin(v, axis=1, keepdims=True) - shift
    v = np.where(np.isfinite(v), v, lo)
    return zscore_rows(pd.DataFrame(v, index=X.index, columns=X.columns))


def zscore_rows(X):
    """Row z-scores of a features x tumors log2 matrix (missing values stay missing)."""
    v = X.to_numpy(float)
    mu, sd = np.nanmean(v, axis=1, keepdims=True), np.nanstd(v, axis=1, keepdims=True)
    sd = np.where(sd == 0, np.nan, sd)
    return pd.DataFrame((v - mu) / sd, index=X.index, columns=X.columns)


# ----------------------------------------------------------------------------------------------
# A. figures that need only the MS2 results
# ----------------------------------------------------------------------------------------------

def fig_overview(FEATS, FA):
    """Per unit: annotated features by tier (bars) and the share of features that are annotated by abundance decile (the DDA bias towards abundant ions)."""
    import matplotlib.pyplot as plt
    units = list(FA)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.2, 1.2, 1.4]})
    x = np.arange(len(units))
    bottom = np.zeros(len(units))
    for t in ("A", "B", "C"):
        v = np.array([int((FA[u]["tier"] == t).sum()) for u in units])
        a1.bar(x, v, bottom=bottom, color=TIER_COLORS[t], label=f"tier {t}", width=0.7)
        bottom += v
    for i, tot in enumerate(bottom):
        a1.text(i, tot + 1, int(tot), ha="center", fontsize=8)
    a1.set_xticks(x)
    a1.set_xticklabels(units, rotation=30, ha="right")
    a1.set_ylabel("annotated features")
    a1.legend(frameon=False, fontsize=7)
    a1.set_title("annotated by tier", loc="left", fontsize=9, fontweight="bold")
    steps = ["features", "with MS/MS", "with a library hit", "tier A or B"]
    w = 0.8 / len(units)
    for k, u in enumerate(units):
        a = FA[u]
        vals = [len(FEATS[u]), len(a), int(a["db_name"].notna().sum()), int(a["tier"].isin(["A", "B"]).sum())]
        a2.barh(np.arange(4) + k * w, vals, height=w, color=MODE_COLORS.get(u, OKABE[k % 8]), label=u)
    a2.set_yticks(np.arange(4) + 0.4 - w / 2)
    a2.set_yticklabels(steps)
    a2.invert_yaxis()
    a2.set_xscale("log")
    a2.set_xlabel("features (log scale)")
    a2.legend(frameon=False, fontsize=7)
    a2.set_title("from feature to annotation", loc="left", fontsize=9, fontweight="bold")
    for u in units:
        F = FEATS[u]
        ann = F["id_number"].isin(set(FA[u].loc[FA[u]["db_name"].notna(), "feature_id"].astype(str)))
        dec = pd.qcut(np.log10(F["peak_area"].clip(lower=1)), 10, labels=False, duplicates="drop")
        a3.plot(np.arange(len(ann.groupby(dec).mean())), 100 * ann.groupby(dec).mean().to_numpy(), marker="o", ms=3, color=MODE_COLORS.get(u, "k"), label=u)
    a3.set_xlabel("peak-area decile of the DDA features (9 = most abundant)")
    a3.set_ylabel("% of features annotated")
    a3.set_title("annotation follows abundance", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_quality(FA):
    """Per unit: precursor mass error against m/z, entropy against cosine score (colour = tier), matched peaks."""
    import matplotlib.pyplot as plt
    units = list(FA)
    fig, axes = plt.subplots(len(units), 3, figsize=(11, 2.5 * len(units)), squeeze=False)
    for i, u in enumerate(units):
        a = FA[u][FA[u]["db_name"].notna()]
        c = [TIER_COLORS.get(t, "#999") for t in a["tier"]]
        axes[i][0].scatter(a["mz"], a["ppm_error_db"], s=10, c=c, alpha=0.8)
        axes[i][0].axhline(0, color="0.6", lw=0.6)
        axes[i][0].set_ylabel(f"{u}\nmass error (ppm)")
        axes[i][1].scatter(a["cosine_score"], a["entropy_score"], s=10, c=c, alpha=0.8)
        axes[i][1].set_xlim(0.45, 1.02)
        axes[i][1].set_ylim(0.15, 1.02)
        axes[i][1].set_ylabel("entropy score")
        axes[i][2].hist(a["number_matched_peaks"].clip(upper=20), bins=np.arange(0.5, 21.5, 1), color="0.5")
        axes[i][2].set_ylabel("features")
    axes[-1][0].set_xlabel("precursor m/z")
    axes[-1][1].set_xlabel("cosine score")
    axes[-1][2].set_xlabel("matched fragment peaks (20 = 20 or more)")
    for t, col in TIER_COLORS.items():
        axes[0][1].scatter([], [], c=col, s=12, label=f"tier {t}")
    axes[0][1].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig


def pick_cluster(clusters, cluster_id, track=None, precursor_mz=None):
    """
    One row of the cluster table for the id written in the annotation tables. Works for both id styles: the unique `spid` of the current notebooks,
    and the plain asari `id` of earlier results (shared by several mass tracks): then the cluster of the feature's mass track (`track`) is taken, else the nearest precursor m/z.
    Returns a Series or None.
    """
    col = "spid" if "spid" in clusters.columns else "id"
    m = clusters[clusters[col] == cluster_id]
    if m.empty and col == "spid":
        m = clusters[clusters["id"] == cluster_id]
    if m.empty:
        return None
    if len(m) > 1 and track is not None and "parent_masstrack_id" in m.columns:
        t = m[pd.to_numeric(m["parent_masstrack_id"], errors="coerce") == float(track)]
        m = t if len(t) else m
    if len(m) > 1 and precursor_mz is not None:
        m = m.iloc[[int(np.argmin(np.abs(m["precursor_mz"].to_numpy(float) - float(precursor_mz))))]]
    return m.iloc[0]


def mirror_data(precursor_mz, peaks, lib, params):
    """
    Best library match of one spectrum, for a mirror plot. Returns (experimental peaks, library peaks, meta, entropy score) with both spectra scaled to a base peak of 1,
    or None if there is no match. Library keys are read case-insensitively.
    """
    cleaned = lib.clean_spectrum_for_search(precursor_mz, np.asarray(peaks, float), precursor_ions_removal_da=params["precursor_mz_offset"])
    if len(cleaned) == 0:
        return None
    sim, nm = lib.identity_search(precursor_mz=precursor_mz, peaks=cleaned, ms1_tolerance_in_da=params["mz_tol_ms1"], ms2_tolerance_in_da=params["mz_tol_ms2"], output_matched_peak_number=True)
    if len(sim) == 0 or np.max(sim) <= 0:
        return None
    i = int(np.argmax(sim))
    e = lib[i]
    meta = {k.lower(): v for k, v in e.items() if k != "peaks"}
    ex = np.asarray(peaks, float)
    ex = ex[ex[:, 0] < precursor_mz - 1]
    ex = ex[ex[:, 1] > 0]
    lb = np.asarray(e["peaks"], float)
    ex = np.c_[ex[:, 0], ex[:, 1] / ex[:, 1].max()] if len(ex) else ex
    lb = np.c_[lb[:, 0], lb[:, 1] / lb[:, 1].max()]
    return ex, lb, meta, float(sim[i])


def draw_mirror(ax, ex, lb, title, mz_tol=0.01):
    """Experimental spectrum up, library spectrum down; fragments present in both are drawn dark (matched)."""
    matched_e = np.zeros(len(ex), bool)
    matched_l = np.zeros(len(lb), bool)
    for i, (m, _) in enumerate(ex):
        j = np.where(np.abs(lb[:, 0] - m) <= mz_tol)[0]
        if len(j):
            matched_e[i] = True
            matched_l[j] = True
    for (m, v), ok in zip(ex, matched_e):
        ax.vlines(m, 0, v, color="#0072B2" if ok else "#9CC9E8", lw=1.2)
    for (m, v), ok in zip(lb, matched_l):
        ax.vlines(m, 0, -v, color="#D55E00" if ok else "#F2B9A0", lw=1.2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticklabels(["1", "0.5", "0", "0.5", "1"], fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title(title, fontsize=7, loc="left")


def fig_mirror(items, ncols=3, mz_tol=0.01, suptitle=None):
    """items: list of (ex, lb, title). One panel each; label: experimental (up) / library (down)."""
    import matplotlib.pyplot as plt
    n = len(items)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.3 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (ex, lb, title) in zip(axes.ravel(), items):
        ax.axis("on")
        draw_mirror(ax, ex, lb, title, mz_tol)
    fig.text(0.005, 0.5, "relative intensity   (up: DDA spectrum, down: library)", rotation=90, va="center", fontsize=8)
    fig.tight_layout(rect=(0.02, 0, 1, 0.985 if suptitle else 1))
    if suptitle:
        fig.suptitle(suptitle, x=0.02, y=0.995, ha="left", va="top", fontsize=10, fontweight="bold")
    return fig


def fig_upset(CT, units):
    """How many compounds are annotated in which combination of modes (an UpSet plot without extra packages)."""
    import matplotlib.pyplot as plt
    combos = CT["units"].str.split(",").map(lambda x: tuple(sorted(set(x))))
    cnt = combos.value_counts()
    cnt = cnt.sort_values(ascending=False).head(15)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(5, 0.55 * len(cnt) + 2), 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(cnt))
    ax1.bar(x, cnt.to_numpy(), color="0.35")
    for i, v in enumerate(cnt.to_numpy()):
        ax1.text(i, v + 0.3, int(v), ha="center", fontsize=7)
    ax1.set_ylabel("compounds")
    for k, u in enumerate(units):
        for i, c in enumerate(cnt.index):
            on = u in c
            ax2.scatter(i, k, s=40, color=MODE_COLORS.get(u, "k") if on else "0.88", zorder=3)
        ax2.axhline(k, color="0.95", lw=6, zorder=1)
    ax2.set_yticks(range(len(units)))
    ax2.set_yticklabels(units, fontsize=8)
    ax2.set_xticks([])
    ax2.invert_yaxis()
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def fig_same_column_rt(FA, pairs=(("RPpos", "RPneg"), ("HILICpos", "HILICneg"))):
    """The same compound in the positive and negative mode of one column must elute at about the same time (an orthogonal check of the annotation and the alignment)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs), 4))
    axes = np.atleast_1d(axes)
    for ax, (a_, b_) in zip(axes, pairs):
        if a_ not in FA or b_ not in FA:
            ax.axis("off")
            continue
        def best(u):
            d = FA[u][FA[u]["db_name"].notna() & FA[u]["compound_key"].notna()].sort_values("cosine_score", ascending=False).drop_duplicates("compound_key")
            return d.set_index("compound_key")["rtime"]
        x, y = best(a_), best(b_)
        both = x.index.intersection(y.index)
        ax.scatter(x[both], y[both], s=14, color="#0072B2")
        lim = max(float(x[both].max()), float(y[both].max())) * 1.05 if len(both) else 1
        ax.plot([0, lim], [0, lim], color="0.6", lw=0.8)
        n_off = int((abs(x[both] - y[both]) > 20).sum()) if len(both) else 0
        ax.set_title(f"{len(both)} compounds in both; {n_off} differ by > 20 s", fontsize=8, loc="left")
        ax.set_xlabel(f"{a_} RT (s)")
        ax.set_ylabel(f"{b_} RT (s)")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# B. figures: bridge and confirmation
# ----------------------------------------------------------------------------------------------

def fig_bridge(items):
    """
    items: {unit: dict(A, B, pairs, info)}. Per unit: (a) RT difference against RT of the DDA feature (all candidate pairs grey, landmark curve red), (b) residuals after the curve,
    (c) peak areas of matched features (DDA against pooled QC of the per-tumor run) with Spearman rho, (d) share of the DDA features that have a partner, by abundance decile.
    """
    import matplotlib.pyplot as plt
    from scipy import stats
    units = list(items)
    fig, axes = plt.subplots(len(units), 4, figsize=(15, 2.7 * len(units)), squeeze=False)
    for i, u in enumerate(units):
        A, B, pr, info = items[u]["A"], items[u]["B"], items[u]["pairs"], items[u]["info"]
        a_rt = A.set_index("id_number")["rtime"]
        ax = axes[i][0]
        ai, bi = mz_pairs(B.sort_values("mz")["mz"].to_numpy(), A["mz"].to_numpy(), 5.0)
        Bs = B.sort_values("mz").reset_index(drop=True)
        d = A["rtime"].to_numpy()[ai] - Bs["rtime"].to_numpy()[bi]
        t = A["rtime"].to_numpy()[ai]
        k = np.abs(d) <= 60
        ax.hexbin(t[k] / 60, d[k], gridsize=(45, 30), bins="log", cmap="Greys", mincnt=1, extent=(0, t.max() / 60 + 0.1, -60, 60))
        grid = np.linspace(A["rtime"].min(), A["rtime"].max(), 200)
        ax.plot(grid / 60, info["shift_at"](grid), color="firebrick", lw=1.5)
        ax.set_ylabel(f"{u}\nRT DDA - RT per-tumor (s)")
        ax.set_xlabel("RT of the DDA feature (min)")
        ax = axes[i][1]
        ax.hist(pr["d_rt_corr"], bins=np.linspace(-info["tol"] * 1.2, info["tol"] * 1.2, 41), color="0.4")
        ax.axvline(-info["tol"], color="firebrick", lw=0.8)
        ax.axvline(info["tol"], color="firebrick", lw=0.8)
        ax.set_xlabel("RT difference after the curve (s)")
        ax.set_title(f"tolerance +-{info['tol']:.1f} s; {info['n_landmarks']} landmarks", fontsize=8, loc="left")
        ax = axes[i][2]
        m = pr.merge(A.set_index("id_number")[["peak_area"]], left_on="a_id", right_index=True).merge(B.set_index("id_number")[["area"]], left_on="b_id", right_index=True)
        m = m[(m["peak_area"] > 0) & (m["area"] > 0)]
        if len(m) > 5:
            x, y = np.log10(m["peak_area"]), np.log10(m["area"])
            ax.scatter(x, y, s=3, alpha=0.3, color="#0072B2", rasterized=True)
            rho = stats.spearmanr(x, y)[0]
            ax.set_title(f"Spearman rho {rho:.2f} ({len(m)} pairs)", fontsize=8, loc="left")
        ax.set_xlabel("log10 area, DDA (pool)")
        ax.set_ylabel("log10 area, per-tumor run (pooled QC)")
        ax = axes[i][3]
        has = A["id_number"].isin(set(pr["a_id"]))
        dec = pd.qcut(np.log10(A["peak_area"].clip(lower=1)), 10, labels=False, duplicates="drop")
        ax.bar(np.arange(len(has.groupby(dec).mean())), 100 * has.groupby(dec).mean().to_numpy(), color="#009E73")
        ax.set_xlabel("peak-area decile of the DDA features")
        ax.set_ylabel("% with a partner")
        ax.set_title(f"{100 * has.mean():.0f}% of {len(A)} DDA features matched", fontsize=8, loc="left")
    fig.tight_layout()
    return fig


def fig_confirmation(STATUS):
    """STATUS: {unit: confirmation_status table}. Horizontal stacked bars of the authentic standards (level 1) by what the DDA run says."""
    import matplotlib.pyplot as plt
    units = list(STATUS)
    fig, ax = plt.subplots(figsize=(8.5, 0.9 * len(units) + 1.6))
    for i, u in enumerate(units):
        left = 0
        vc = STATUS[u]["status"].value_counts()
        for s in STATUS_ORDER:
            v = int(vc.get(s, 0))
            if v:
                ax.barh(i, v, left=left, color=STATUS_COLORS[s], edgecolor="white", label=s if i == 0 else None)
                if v >= 3:
                    ax.text(left + v / 2, i, v, ha="center", va="center", fontsize=8, color="white" if s != STATUS_ORDER[3] and s != STATUS_ORDER[4] else "k")
                left += v
        ax.text(left + 0.5, i, f"n={left}", va="center", fontsize=8)
    ax.set_yticks(range(len(units)))
    ax.set_yticklabels(units)
    ax.invert_yaxis()
    ax.set_xlabel("per-tumor features matched to an authentic standard (level 1)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS_COLORS[s]) for s in STATUS_ORDER]
    ax.legend(handles, STATUS_ORDER, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# C. figures per cancer type
# ----------------------------------------------------------------------------------------------

EVIDENCE_COLORS = {"standard + MS/MS agree": "#009E73", "standard only": "#7F7F7F", "MS/MS only": "#CC79A7", "standard + MS/MS conflict": "#D55E00"}


def fig_heatmap(Z, col_meta, row_meta, group_col, order_rows=True, vlim=2.5, max_rows=100):
    """
    Z: compounds x tumors (row z-scores, NaN = not detected, shown grey). col_meta: DataFrame indexed by tumor column (group_col, batch). row_meta: indexed by row (label, mode, evidence).
    Tumors are ordered by group; rows by hierarchical clustering (average linkage, correlation distance) unless order_rows is False.
    Bars: above = group and batch of each tumor; left = mode and evidence of each compound. At most `max_rows` rows (those with the largest spread between tumors).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from scipy.cluster import hierarchy
    if len(Z) > max_rows:
        spread = np.nanstd(Z.to_numpy(), axis=1)
        Z = Z.iloc[np.argsort(-np.nan_to_num(spread))[:max_rows]]
    g = col_meta[group_col].astype(str)
    order_cols = g.sort_values(kind="stable").index
    Zv = Z[order_cols]
    if order_rows and len(Zv) > 2:
        v = np.nan_to_num(Zv.to_numpy(), nan=0.0)
        try:
            Zv = Zv.iloc[hierarchy.leaves_list(hierarchy.linkage(v, method="average", metric="correlation"))]
        except Exception:
            pass
    rm = row_meta.reindex(Zv.index)
    gv = g[order_cols].to_numpy()
    groups = sorted(pd.unique(gv))
    gcol = group_colors(groups)
    batches = sorted(pd.unique(col_meta["batch"].astype(str))) if "batch" in col_meta.columns else []
    bcol = group_colors(batches) if batches else {}
    n_r, n_c = Zv.shape
    n_leg = int(np.ceil(len(groups) / 3))                                   # rows of the group legend (3 columns)
    bottom_in = max(1.1, 0.17 * (n_leg + 2) + 0.55)                          # room for colour bar and legends below the heatmap, in inches
    top_in = 1.5
    H = 0.16 * n_r + top_in + bottom_in
    fig = plt.figure(figsize=(10.5, H))
    gs = fig.add_gridspec(4, 3, width_ratios=[0.03, 0.03, 1], height_ratios=[3.0, 1.4, 1.4, n_r], hspace=0.04, wspace=0.01, bottom=bottom_in / H, top=0.99)
    ax = fig.add_subplot(gs[3, 2])
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E6E6E6")
    im = ax.imshow(np.ma.masked_invalid(Zv.to_numpy()), aspect="auto", cmap=cmap, vmin=-vlim, vmax=vlim, interpolation="nearest")
    ax.set_yticks(range(n_r))
    ax.set_yticklabels(rm["label"] if "label" in rm.columns else Zv.index, fontsize=6)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for k in range(1, len(gv)):
        if gv[k] != gv[k - 1]:
            ax.axvline(k - 0.5, color="white", lw=1.0)
    ax_g = fig.add_subplot(gs[2, 2], sharex=ax)
    ax_g.imshow(np.array([[groups.index(x) for x in gv]]), aspect="auto", cmap=ListedColormap([gcol[x] for x in groups]), interpolation="nearest")
    ax_g.axis("off")
    if batches:
        ax_b = fig.add_subplot(gs[1, 2], sharex=ax)
        bv = col_meta.loc[order_cols, "batch"].astype(str).to_numpy()
        ax_b.imshow(np.array([[batches.index(x) for x in bv]]), aspect="auto", cmap=ListedColormap([bcol[x] for x in batches]), interpolation="nearest")
        ax_b.axis("off")
    ax_t = fig.add_subplot(gs[0, 2], sharex=ax)
    ax_t.axis("off")
    pos = {}
    for k, x in enumerate(gv):
        pos.setdefault(x, []).append(k)
    for x, ks in pos.items():
        ax_t.text(np.mean(ks), 0.1, f"{x} ({len(ks)})", ha="left", va="bottom", fontsize=6.5, rotation=55, rotation_mode="anchor")
    ax_m = fig.add_subplot(gs[3, 0])
    mode_list = list(MODE_COLORS)
    ax_m.imshow(np.array([[mode_list.index(x) if x in MODE_COLORS else 0] for x in rm["mode"]]), aspect="auto", cmap=ListedColormap(list(MODE_COLORS.values())), interpolation="nearest")
    ax_m.axis("off")
    ev_list = list(EVIDENCE_COLORS)
    ax_e = fig.add_subplot(gs[3, 1])
    ax_e.imshow(np.array([[ev_list.index(x) if x in EVIDENCE_COLORS else 0] for x in rm["evidence"]]), aspect="auto", cmap=ListedColormap(list(EVIDENCE_COLORS.values())), interpolation="nearest")
    ax_e.axis("off")
    # colour bar and legends below the heatmap, in the reserved margin
    cax = fig.add_axes([0.08, 0.30 / H, 0.17, 0.11 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("z-score of log2 intensity (grey = not detected)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    h1 = [Patch(color=c, label=m) for m, c in MODE_COLORS.items() if m in set(rm["mode"])]
    h2 = [Patch(color=EVIDENCE_COLORS[e], label=e) for e in ev_list if e in set(rm["evidence"])]
    h3 = [Patch(color=gcol[x], label=x) for x in groups]
    y0 = 0.08 / H
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.29, y0), ncol=2, fontsize=6.5, frameon=False, title="mode (left bar 1)", title_fontsize=6.5)
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.45, y0), ncol=1, fontsize=6.5, frameon=False, title="evidence (left bar 2)", title_fontsize=6.5)
    fig.legend(handles=h3, loc="lower left", bbox_to_anchor=(0.64, y0), ncol=3, fontsize=6.5, frameon=False, title=f"{group_col} (top bar)", title_fontsize=6.5)
    return fig


def fig_dotplot(Z, groups, row_labels, min_valid=3, max_rows=60, detected=None):
    """
    Compound x group: colour = mean z-score of the group, size = share of the group's tumors in which the compound is detected.
    At most `max_rows` compounds (those whose group means differ most), ordered by the group in which they are highest.
    detected: optional boolean matrix (compounds x tumors) for the dot size; by default the finite values of Z.
    """
    import matplotlib.pyplot as plt
    g = np.asarray(groups)
    gl = sorted(pd.unique(g))
    mean = pd.DataFrame({x: np.nanmean(Z.to_numpy()[:, g == x], axis=1) for x in gl}, index=Z.index)
    D = np.isfinite(Z.to_numpy()) if detected is None else np.asarray(detected, bool)            # `detected`: the matrix to take the dot size from (e.g. the unfilled values)
    det = pd.DataFrame({x: D[:, g == x].mean(axis=1) for x in gl}, index=Z.index)
    if len(mean) > max_rows:
        keep = (mean.max(axis=1) - mean.min(axis=1)).fillna(0).sort_values(ascending=False).index[:max_rows]
        mean, det = mean.loc[keep], det.loc[keep]
    order = mean.fillna(0).idxmax(axis=1).map({x: i for i, x in enumerate(gl)}).sort_values(kind="stable").index
    mean, det = mean.loc[order], det.loc[order]
    labels = pd.Series(list(row_labels), index=Z.index)
    fig, ax = plt.subplots(figsize=(0.5 * len(gl) + 4.2, 0.17 * len(order) + 1.8))
    xx, yy = np.meshgrid(np.arange(len(gl)), np.arange(len(order)))
    sc = ax.scatter(xx.ravel(), yy.ravel(), s=(det.to_numpy().ravel() * 60) + 2, c=mean.to_numpy().ravel(), cmap="RdBu_r", vmin=-1.5, vmax=1.5, edgecolor="0.5", linewidth=0.3)
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels(gl, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(list(labels.loc[order]), fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(-0.6, len(gl) - 0.4)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean z-score", fontsize=7)
    for s_ in (0.25, 0.5, 1.0):
        ax.scatter([], [], s=s_ * 60 + 2, color="0.6", label=f"{int(s_ * 100)}% detected")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.22, 1.0), title="size", title_fontsize=7)
    fig.tight_layout()
    return fig


def fig_volcano_grid(T, label_of, fdr_cut=0.05, fc_cut=0.5, ncols=4, top_n=6):
    """One volcano per group (group against all other tumors). T: group_tests table with columns feature, group, log2fc, p, fdr, mode. label_of: feature -> short label."""
    import matplotlib.pyplot as plt
    gl = list(pd.unique(T["group"]))
    nrows = int(np.ceil(len(gl) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, grp in zip(axes.ravel(), gl):
        ax.axis("on")
        d = T[T["group"] == grp].dropna(subset=["p"])
        sig = (d["fdr"] < fdr_cut) & (d["log2fc"].abs() >= fc_cut)
        ax.scatter(d.loc[~sig, "log2fc"], -np.log10(d.loc[~sig, "p"]), s=7, color="0.75")
        for mode, col in MODE_COLORS.items():
            s = d[sig & (d["mode"] == mode)]
            ax.scatter(s["log2fc"], -np.log10(s["p"]), s=14, color=col, label=mode)
        top = d[sig].reindex(d[sig]["fdr"].sort_values().index).head(top_n)
        for r in top.itertuples():
            ax.annotate(label_of.get(r.feature, str(r.feature))[:22], (r.log2fc, -np.log10(r.p)), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        ax.axvline(0, color="0.6", lw=0.5)
        ax.set_title(f"{grp}  (n={int(d['n_in'].iloc[0]) if len(d) else 0}; {int(sig.sum())} significant)", fontsize=8, loc="left")
        ax.set_xlabel("log2 fold change vs other tumors")
        ax.set_ylabel("-log10 p")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    return fig


def fig_pca(X, groups, title=""):
    """PCA of the tumors on the confirmed compounds (row z-scores, missing = 0), coloured by group. Returns (fig, explained variance of PC1, PC2)."""
    import matplotlib.pyplot as plt
    Zv = np.nan_to_num(zscore_rows(X).to_numpy(), nan=0.0).T
    Zv = Zv - Zv.mean(axis=0)
    U, S, Vt = np.linalg.svd(Zv, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    pcs = U[:, :2] * S[:2]
    g = np.asarray(groups)
    gl = sorted(pd.unique(g))
    col = group_colors(gl)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for x in gl:
        k = g == x
        ax.scatter(pcs[k, 0], pcs[k, 1], s=22, color=col[x], label=f"{x} ({k.sum()})", edgecolor="white", linewidth=0.3)
    ax.set_xlabel(f"PC1 ({100 * var[0]:.0f}%)")
    ax.set_ylabel(f"PC2 ({100 * var[1]:.0f}%)")
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig, float(var[0]), float(var[1])


def fig_lipid_classes(X, labels, groups, modes):
    """Mean log2 intensity of the annotated lipids by class and group (rows: class, mode). Classes with at least two compounds."""
    import matplotlib.pyplot as plt
    cls = pd.Series([lipid_class(l) for l in labels], index=X.index)
    ok = cls != ""
    if ok.sum() == 0:
        return None
    g = np.asarray(groups)
    gl = sorted(pd.unique(g))
    keys = pd.Series([f"{c} ({m})" for c, m in zip(cls[ok], np.asarray(modes)[ok.to_numpy()])], index=X.index[ok])
    cnt = keys.value_counts()
    keep = cnt[cnt >= 2].index
    if len(keep) == 0:
        return None
    mat = {}
    for k in keep:
        rows = X.loc[keys.index[keys == k]].to_numpy()
        z = (rows - np.nanmean(rows, axis=1, keepdims=True))
        per_tumor = np.nanmean(z, axis=0)
        mat[k] = [np.nanmean(per_tumor[g == x]) for x in gl]
    M = pd.DataFrame(mat, index=gl).T
    fig, ax = plt.subplots(figsize=(0.6 * len(gl) + 3, 0.32 * len(M) + 1.8))
    im = ax.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(gl)))
    ax.set_xticklabels(gl, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels([f"{k}  n={cnt[k]}" for k in M.index], fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("mean log2 difference to the tumor mean\n(average of the lipids of the class)", fontsize=7)
    fig.tight_layout()
    return fig


def fig_crossmode_corr(R, pairs_df):
    """R: Spearman correlation (across tumors) of the same compound seen in two modes; pairs_df: compound, mode_a, mode_b, rho."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(pairs_df["rho"].dropna(), bins=np.linspace(-1, 1, 21), color="#009E73")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Spearman correlation across tumors\n(same compound, two different modes)")
    ax.set_ylabel("compound pairs")
    med = pairs_df["rho"].median()
    ax.set_title(f"{len(pairs_df)} pairs, median rho {med:.2f}", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# C. the matrix of confirmed compounds
# ----------------------------------------------------------------------------------------------

TIER_RANK = {"A": 0, "B": 1, "C": 2}


def tumor_columns(X, samples, group_col="cancer_type", batch_col="batch"):
    """
    Rename the tumor columns of a per-mode table to 'K<tumor_key>' so that the same tumor lines up across modes, and return (X, meta).
    meta is indexed by the new column names (group_col, batch). Columns that are not tumors of `samples` are dropped.
    """
    s = samples.drop_duplicates("sample").set_index("sample")
    cols = [c for c in X.columns if c in s.index]
    def key(c):
        k = s.loc[c, "tumor_key"] if "tumor_key" in s.columns else np.nan
        try:
            return "K" + str(int(float(k)))
        except (TypeError, ValueError):
            return str(c)
    new = [key(c) for c in cols]
    Xr = X[cols].copy()
    Xr.columns = new
    meta = pd.DataFrame({group_col: s.loc[cols, group_col].astype(str).to_numpy(), "batch": s.loc[cols, batch_col].astype(str).to_numpy() if batch_col in s.columns else ""}, index=new)
    return Xr, meta


def build_confirmed(unit, X, ann, pairs, ms2, min_tier="B"):
    """
    Which features of the per-tumor corrected table (X, features x tumors, log2) are confirmed or annotated, and by what.
      standard + MS/MS agree     level-1 standard and the bridged DDA feature has a library hit (tier <= min_tier) with the same compound
      standard + MS/MS conflict  ... a hit that names a different compound
      standard only              level-1 standard, no usable MS/MS hit
      MS/MS only                 no standard, but the bridged DDA feature has a library hit (tier <= min_tier)
    One row per compound and unit (the feature with the highest median is kept when several features carry the same compound).
    ann: feature_annotation_<mode> (index id_number; standard, annotation_level); pairs: bridge pairs; ms2: features_annotated_<unit> of the DDA run.
    Returns a DataFrame indexed by id_number with: unit, standard, ms2_name, ms2_tier, cosine_score, entropy_score, agree_via, n_near_ties, evidence, name, label, name_key, dda_feature.
    """
    lim = TIER_RANK[min_tier]
    a2b = pairs.set_index("b_id")["a_id"]
    m = ms2.set_index("id_number")
    rows = []
    for i in X.index:
        std = ann["standard"].get(i) if "standard" in ann.columns and i in ann.index else None
        std = std if isinstance(std, str) and std else None
        a = a2b.get(i)
        hit, via = None, None
        if a is not None and a in m.index and isinstance(m.loc[a, "db_name"], str) and TIER_RANK.get(m.loc[a, "tier"], 9) <= lim:
            hit = m.loc[a]
        if std is None and hit is None:
            continue
        if std and hit is not None:
            via = agrees(std, hit["db_name"], hit.get("near_ties"))
            ev = "standard + MS/MS agree" if via else "standard + MS/MS conflict"
        elif std:
            ev = "standard only"
        else:
            ev = "MS/MS only"
        name = std if std else hit["db_name"]
        rows.append({"id_number": i, "unit": unit, "standard": std, "ms2_name": hit["db_name"] if hit is not None else None, "ms2_tier": hit["tier"] if hit is not None else None,
                     "cosine_score": hit["cosine_score"] if hit is not None else np.nan, "entropy_score": hit["entropy_score"] if hit is not None else np.nan, "evidence": ev, "name": name, "dda_feature": a, "agree_via": (via if (std and hit is not None) else None), "n_near_ties": hit.get("n_near_ties") if hit is not None else np.nan})
    d = pd.DataFrame(rows)
    if d.empty:
        return d.set_index("id_number") if "id_number" in d.columns else d
    d["name_key"] = d["name"].map(name_key)
    d["median_log2"] = [float(np.nanmedian(X.loc[i].to_numpy())) if np.isfinite(X.loc[i].to_numpy()).any() else -np.inf for i in d["id_number"]]
    d = d.sort_values("median_log2", ascending=False).drop_duplicates("name_key").sort_index()
    d["label"] = d["name"].astype(str).str.slice(0, 34) + " [" + d["unit"] + "]"
    return d.set_index("id_number")


def crossmode_correlation(X_all, rows):
    """
    Spearman correlation across tumors of the same compound seen in two different modes (an orthogonal confirmation: two chromatographies / polarities must agree on the tumors).
    X_all: DataFrame indexed by row key ('<unit>|<id>'), tumors in columns; rows: DataFrame indexed by that key with name_key and unit.
    """
    from scipy import stats
    out = []
    for k, g in rows.groupby("name_key"):
        if g["unit"].nunique() < 2:
            continue
        idx = list(g.index)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if g.loc[idx[a], "unit"] == g.loc[idx[b], "unit"]:
                    continue
                x, y = X_all.loc[idx[a]].to_numpy(float), X_all.loc[idx[b]].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() >= 10:
                    out.append({"compound": g.loc[idx[a], "name"], "mode_a": g.loc[idx[a], "unit"], "mode_b": g.loc[idx[b], "unit"], "n_tumors": int(ok.sum()),
                                "rho": float(stats.spearmanr(x[ok], y[ok])[0])})
    return pd.DataFrame(out, columns=["compound", "mode_a", "mode_b", "n_tumors", "rho"])


# ----------------------------------------------------------------------------------------------
# notebook 08: confirmed features only
# ----------------------------------------------------------------------------------------------

COUNT_ORDER = [("standard", "Authentic standard (level 1)"), ("confirmed", "Confirmed by MS/MS (library match)"),
               ("both", "Authentic standard confirmed by MS/MS"), ("mass_only", "Annotated by mass only")]
COUNT_COLORS = {"standard": "#0072B2", "confirmed": "#E69F00", "both": "#009E73", "mass_only": "#999999"}


def feature_counts(ids, ann, pairs, ms2):
    """
    Counts for the features of the per-tumor run that are analysed (`ids`, the ComBat table):
      standard    matched an authentic standard by m/z and RT (level 1, notebook 04)
      confirmed   bridged to a DDA feature that has a library hit (MS/MS)
      both        standard AND an MS/MS hit naming the same compound
      mass_only   annotated by mass alone (asari's mass candidate) and neither a standard nor an MS/MS hit
    The groups overlap (a standard can also be MS/MS confirmed), so they are counted separately, not stacked.
    """
    ids = pd.Index(ids).astype(str)
    a2b = pairs.set_index("b_id")["a_id"]
    m = ms2.set_index("id_number")
    a_of = a2b.reindex(ids)
    hit = pd.Series([m["db_name"].get(a) if isinstance(a, str) else None for a in a_of], index=ids)
    has_hit = hit.map(lambda x: isinstance(x, str))
    a = ann.reindex(ids)
    std = a["standard"] if "standard" in a.columns else pd.Series(None, index=ids, dtype=object)
    is_std = std.map(lambda x: isinstance(x, str) and x != "")
    level = a["annotation_level"] if "annotation_level" in a.columns else pd.Series("", index=ids)
    mass_only = (level == "mass candidate (asari)") & ~is_std & ~has_hit
    ties = pd.Series([m["near_ties"].get(a) if (isinstance(a, str) and "near_ties" in m.columns) else None for a in a_of], index=ids)
    both = pd.Series([bool(is_std[i] and has_hit[i] and agrees(std[i], hit[i], ties[i])) for i in ids], index=ids)
    return {"analysed": int(len(ids)), "standard": int(is_std.sum()), "confirmed": int(has_hit.sum()), "both": int(both.sum()), "mass_only": int(mass_only.sum())}


def fig_counts(counts):
    """counts: {unit: feature_counts dict}. Grouped bars per mode (log scale: the mass-only group is much larger than the others); the number is written on every bar."""
    import matplotlib.pyplot as plt
    units = list(counts)
    fig, ax = plt.subplots(figsize=(1.7 * len(units) + 3.2, 4.4))
    w = 0.8 / len(COUNT_ORDER)
    for k, (key, label) in enumerate(COUNT_ORDER):
        vals = [counts[u][key] for u in units]
        xs = np.arange(len(units)) + (k - (len(COUNT_ORDER) - 1) / 2) * w
        ax.bar(xs, [max(v, 0.8) for v in vals], width=w * 0.92, color=COUNT_COLORS[key], label=label)
        for x_, v in zip(xs, vals):
            ax.text(x_, max(v, 0.8) * 1.12, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.7, max(max(c[k] for k, _ in COUNT_ORDER) for c in counts.values()) * 3)
    ax.set_xticks(np.arange(len(units)))
    ax.set_xticklabels([f"{u}\n(n={counts[u]['analysed']} analysed)" for u in units], fontsize=8)
    ax.set_ylabel("features of the per-tumor MS1 run (log scale)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return fig


def presence_matrix(X, groups, frac=0.5, min_tumors=2):
    """
    Where is a compound present? Per group: the share of the group's tumors in which it was detected (not missing), and a True / False 'present':
    detected in at least max(min_tumors, frac * n) tumors of the group (at most n). Returns (share, present), both rows x groups.
    """
    g = np.asarray(groups)
    v = np.isfinite(X.to_numpy(float))
    share, present = {}, {}
    for x in sorted(pd.unique(g)):
        k = g == x
        n = int(k.sum())
        det = v[:, k].sum(axis=1)
        need = min(n, max(min_tumors, int(np.ceil(frac * n))))
        share[x] = det / n
        present[x] = det >= need
    return pd.DataFrame(share, index=X.index), pd.DataFrame(present, index=X.index)


def specificity_ranking(X, groups, min_group=5, top_n=5):
    """
    For each group (with at least `min_group` tumors): the compounds that are most specific to it, i.e. present in it and not in the other groups.
    specificity = detection share in the group minus the highest share in any other group (1 = only here, 0 = equally present elsewhere);
    ties (compounds detected everywhere) are ordered by the z-score difference: mean z in the group minus the highest mean z in any other group (z-scores with missing values filled, see zscore_rows_filled).
    Returns a long table: group, rank, feature, share_in, share_other_max, z_in, z_other_max, specificity.
    """
    g = np.asarray(groups)
    share, _ = presence_matrix(X, g, frac=0.0, min_tumors=0)
    Z = zscore_rows_filled(X)
    zmean = pd.DataFrame({x: np.nanmean(Z.to_numpy()[:, g == x], axis=1) for x in sorted(pd.unique(g))}, index=X.index)
    rows = []
    for x in sorted(pd.unique(g)):
        if (g == x).sum() < min_group:
            continue
        others = [y for y in zmean.columns if y != x]
        if not others:
            continue
        d = pd.DataFrame({"feature": X.index, "share_in": share[x].to_numpy(), "share_other_max": share[others].max(axis=1).to_numpy(), "z_in": zmean[x].to_numpy(), "z_other_max": zmean[others].max(axis=1).to_numpy()})
        d["specificity"] = d["share_in"] - d["share_other_max"]
        d["z_diff"] = d["z_in"].fillna(-9) - d["z_other_max"].fillna(-9)
        d = d.sort_values(["specificity", "z_diff"], ascending=False).head(top_n)
        d.insert(0, "rank", range(1, len(d) + 1))
        d.insert(0, "group", x)
        rows.append(d.drop(columns="z_diff"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fig_upset_sets(sets, title="", max_intersections=25):
    """
    UpSet plot of sets (e.g. cancer types) of elements (e.g. compounds): bars = how many elements have exactly this combination of sets (dots), left bars = size of each set.
    sets: {name: set of elements}.
    """
    import matplotlib.pyplot as plt
    names = sorted(sets, key=lambda k: -len(sets[k]))
    allel = sorted(set().union(*sets.values())) if sets else []
    pat = {}
    for e in allel:
        key = tuple(n for n in names if e in sets[n])
        pat.setdefault(key, []).append(e)
    items = sorted(pat.items(), key=lambda kv: (-len(kv[1]), len(kv[0])))[:max_intersections]
    if not items:
        return None
    fig = plt.figure(figsize=(0.42 * len(items) + 4.2, 0.34 * len(names) + 4.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, max(len(items) * 0.42, 3)], height_ratios=[2.4, max(len(names) * 0.34, 1.5)], hspace=0.04, wspace=0.34)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_m = fig.add_subplot(gs[1, 1], sharex=ax_b)
    ax_l = fig.add_subplot(gs[1, 0])
    x = np.arange(len(items))
    ax_b.bar(x, [len(v) for _, v in items], color="0.3", width=0.7)
    for i, (_, v) in enumerate(items):
        ax_b.text(i, len(v) + 0.02 * max(len(v2) for _, v2 in items), len(v), ha="center", va="bottom", fontsize=7)
    ax_b.set_ylabel("compounds in this combination", fontsize=8)
    from matplotlib.ticker import MaxNLocator
    ax_b.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_b.tick_params(axis="x", bottom=False, labelbottom=False)
    for k, n in enumerate(names):
        ax_m.axhline(k, color="0.95", lw=7, zorder=0)
    for i, (key, _) in enumerate(items):
        ys = [names.index(n) for n in key]
        ax_m.plot([i, i], [min(ys), max(ys)], color="0.3", lw=1.6, zorder=1)
        for k, n in enumerate(names):
            ax_m.scatter(i, k, s=34, color="0.2" if n in key else "0.85", zorder=2)
    ax_m.set_yticks(range(len(names)))
    ax_m.set_yticklabels(names, fontsize=8)
    ax_m.tick_params(axis="y", length=0, pad=6)
    ax_m.set_xticks([])
    ax_m.set_ylim(len(names) - 0.5, -0.5)
    ax_l.barh(range(len(names)), [len(sets[n]) for n in names], color="#0072B2", height=0.6)
    ax_l.invert_xaxis()
    ax_l.set_ylim(len(names) - 0.5, -0.5)
    ax_l.set_yticks([])
    ax_l.set_xlabel("compounds in the cancer type", fontsize=8)
    ax_l.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    for a in (ax_b, ax_m, ax_l):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax_l.spines["left"].set_visible(False)
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=9, fontweight="bold")
    return fig


def bridge_pairs_for(unit, A_all, raw_dir, reuse=None, ppm=5.0, max_shift=60.0, **bridge_kw):
    """
    Bridge pairs (DDA feature a_id <-> per-tumor feature b_id) of one mode. `reuse` = the B_bridge_pairs_<unit>.csv written by notebook 07 (read if it exists, so
    the pairs are exactly those of notebook 07); otherwise the bridge is computed (bridge_features) from asari_full_<mode>.tsv and its pooled QCs.
    """
    if reuse is not None and Path(reuse).is_file():
        return pd.read_csv(reuse, dtype={"a_id": str, "b_id": str})
    raw_dir = Path(raw_dir)
    Aq = A_all[["id_number", "mz", "rtime", "peak_area"]]
    full = pd.read_csv(raw_dir / f"asari_full_{unit}.tsv", sep="\t", usecols=["id_number", "mz", "rtime"], dtype={"id_number": str}).set_index("id_number")
    qc = qc_area_table(raw_dir / f"asari_full_{unit}.tsv", pd.read_csv(raw_dir / f"samples_{unit}.csv"))
    B = full.join(qc).rename(columns={"qc_area": "area"}).reset_index().dropna(subset=["area"])[["id_number", "mz", "rtime", "area"]]
    pairs, _ = bridge_features(Aq, B, ppm=ppm, max_shift=max_shift, **bridge_kw)
    return pairs


# ----------------------------------------------------------------------------------------------
# notebook 09: formulas, ion forms, the extended evidence set
# ----------------------------------------------------------------------------------------------

EVIDENCE_COLORS.update({"formula supported": "#E69F00", "mass candidate only": "#BBBBBB"})
EVIDENCE_EXT_ORDER = ["standard + MS/MS agree", "standard only", "MS/MS only", "formula supported", "mass candidate only"]
EVIDENCE_TAG = {"standard + MS/MS agree": "std+MS2", "standard only": "std", "MS/MS only": "MS2 lib", "formula supported": "formula", "mass candidate only": "mass"}


def fig_evidence_by_mode(table, title=None):
    """
    table: DataFrame indexed by mode with one column per evidence class (EVIDENCE_EXT_ORDER) = number of COMPOUNDS (all ion forms together) in that class.
    Horizontal stacked bars, the count written in every segment.
    """
    import matplotlib.pyplot as plt
    modes = list(table.index)
    fig, ax = plt.subplots(figsize=(9.5, 0.8 * len(modes) + 1.8))
    for i, m in enumerate(modes):
        left = 0
        for cls in EVIDENCE_EXT_ORDER:
            v = int(table.loc[m].get(cls, 0))
            if v:
                ax.barh(i, v, left=left, color=EVIDENCE_COLORS[cls], edgecolor="white", label=cls if i == 0 else None)
                if v >= max(6, 0.03 * table.sum(axis=1).max()):
                    ax.text(left + v / 2, i, v, ha="center", va="center", fontsize=8, color="white" if cls in ("standard + MS/MS agree", "standard only", "MS/MS only") else "k")
                left += v
        ax.text(left + 0.01 * table.sum(axis=1).max(), i, f"n={left}", va="center", fontsize=8)
    ax.set_yticks(range(len(modes)))
    ax.set_yticklabels(modes)
    ax.invert_yaxis()
    ax.set_xlabel("compounds (empirical compounds: all ion forms counted once)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=EVIDENCE_COLORS[c]) for c in EVIDENCE_EXT_ORDER]
    ax.legend(handles, EVIDENCE_EXT_ORDER, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    if title:
        ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def fig_formula_spectra(items, ncols=2):
    """
    items: list of (peaks, matched, precursor_mz, title); matched = list of (m/z, intensity, formula, ppm) from pdx_dda_formula.explain_spectrum.
    Fragments that a sub-formula of the candidate formula explains are dark and labelled with that sub-formula; the others are light.
    """
    import matplotlib.pyplot as plt
    n = len(items)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 2.7 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (pk, matched, pmz, title) in zip(axes.ravel(), items):
        ax.axis("on")
        pk = np.asarray(pk, float).reshape(-1, 2)
        pk = pk[(pk[:, 0] < pmz - 1.5) & (pk[:, 1] > 0)]
        top = pk[:, 1].max() if len(pk) else 1.0
        hit = {round(m, 4): (f, p) for m, _, f, p in matched}
        for m, i in pk:
            ok = round(m, 4) in hit
            ax.vlines(m, 0, i / top, color="#0072B2" if ok else "#BBD7EA", lw=1.3)
            if ok:
                ax.text(m, i / top + 0.02, f"{hit[round(m, 4)][0]}\n{hit[round(m, 4)][1]:+.1f} ppm", ha="center", va="bottom", fontsize=5.2, rotation=0)
        ax.axvline(pmz, color="#D55E00", lw=0.8, ls=":")
        ax.set_ylim(0, 1.45)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=7, loc="left")
        ax.set_xlim(left=max(0, pk[:, 0].min() - 10) if len(pk) else 0, right=pmz + 8)
    fig.text(0.005, 0.5, "relative intensity", rotation=90, va="center", fontsize=8)
    fig.tight_layout(rect=(0.02, 0, 1, 1))
    return fig


def fig_ion_form_corr(df):
    """
    df: one row per pair of ion forms of one compound: form (e.g. '13C isotopologue', 'adduct / other form'), rho (Spearman across tumors), n_tumors.
    Two forms of one compound come from the same compound in the same tumors, so they must rise and fall together; rho near 0 points to a wrong grouping or a poorly measured form.
    """
    import matplotlib.pyplot as plt
    forms = [f for f in pd.unique(df["form"])]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    col = {f: c for f, c in zip(forms, ["#009E73", "#0072B2", "#E69F00", "#CC79A7"])}
    for f in forms:
        ax.hist(df.loc[df["form"] == f, "rho"].dropna(), bins=np.linspace(-1, 1, 21), alpha=0.65, color=col[f], label=f"{f} (n={int((df['form'] == f).sum())}, median {df.loc[df['form'] == f, 'rho'].median():.2f})")
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlabel("Spearman correlation across tumors between two ion forms of one compound")
    ax.set_ylabel("pairs of ion forms")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# bridge diagnostics: why do analysed features not find a partner in the DDA run?
# ----------------------------------------------------------------------------------------------

def bridge_coverage(A, B, analysed_ids, pairs, info, ppm=5.0, max_shift=60.0):
    """
    For the ANALYSED features of the per-tumor run (the corrected table): how many have a DDA feature of the same m/z at all, how many within the retention-time tolerance after the
    fitted curve, how many are matched. Returns (summary dict, DataFrame of the m/z-compatible candidate pairs of the analysed features with raw and corrected RT differences).
    A large gap between 'm/z candidate' and 'within the tolerance' means the retention-time relation of these features is not the curve that was fitted on the landmarks.
    """
    A = A.reset_index(drop=True)
    Bs = B[B["id_number"].isin(set(analysed_ids))].sort_values("mz").reset_index(drop=True)
    As = A.sort_values("mz").reset_index(drop=True)
    bi, ai = mz_pairs(As["mz"].to_numpy(), Bs["mz"].to_numpy(), ppm)
    d = pd.DataFrame({"b_id": Bs["id_number"].to_numpy()[bi], "a_id": As["id_number"].to_numpy()[ai], "rt_b": Bs["rtime"].to_numpy()[bi], "rt_a": As["rtime"].to_numpy()[ai]})
    d["d_rt_raw"] = d["rt_a"] - d["rt_b"]
    d = d[d["d_rt_raw"].abs() <= max_shift].copy()
    shift = info["shift_at"](d["rt_a"].to_numpy()) if len(d) else np.array([])
    d["d_rt_corr"] = d["d_rt_raw"] - shift
    tol = info.get("tol", np.nan)
    within = d[d["d_rt_corr"].abs() <= tol] if np.isfinite(tol) else d.iloc[0:0]
    matched = set(pairs["b_id"])
    n = len(Bs)
    summ = {"analysed features": int(len(set(analysed_ids))), "with a per-tumor area": n,
            "with a DDA feature of the same m/z (within max_shift)": int(d["b_id"].nunique()),
            "... and within the RT tolerance after the curve": int(within["b_id"].nunique()),
            "matched one-to-one": int(Bs["id_number"].isin(matched).sum()),
            "RT tolerance (s)": tol, "landmarks": info.get("n_landmarks")}
    return summ, d


def fig_bridge_coverage(items):
    """items: {unit: (summary, candidate pairs)}. Row 1: raw RT difference against RT of the DDA feature for the analysed features' candidates; row 2: the difference after the curve (tolerance dashed)."""
    import matplotlib.pyplot as plt
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(3.8 * n, 6.0), squeeze=False)
    for k, (u, (summ, d)) in enumerate(items.items()):
        ax = axes[0][k]
        ax.scatter(d["rt_a"] / 60, d["d_rt_raw"], s=3, color="0.6", rasterized=True)
        ax.set_title(f"{u}", loc="left", fontweight="bold")
        ax.set_xlabel("RT of the DDA feature (min)")
        ax.set_ylabel("RT DDA - RT per-tumor (s)")
        ax = axes[1][k]
        ax.hist(d["d_rt_corr"], bins=np.linspace(-60, 60, 121), color="#0072B2")
        tol = summ.get("RT tolerance (s)")
        if tol == tol and tol is not None:
            ax.axvline(tol, color="firebrick", ls="--", lw=0.8)
            ax.axvline(-tol, color="firebrick", ls="--", lw=0.8)
        ax.set_xlabel("RT difference after the curve (s)")
        ax.set_ylabel("candidate pairs")
        ax.set_title(f"{summ['matched one-to-one']} of {summ['with a per-tumor area']} analysed matched", fontsize=8, loc="left")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# head-to-head: which score picks the right compound for the authentic standards?
# ----------------------------------------------------------------------------------------------

def head_to_head(std, pairs, links, hits, ms2=None):
    """
    Does the cosine pick or the entropy pick name the authentic standard?  Uses every MS/MS cluster linked to the DDA feature that a standard bridges to.
    std: id_number (per-tumor feature) and standard (name); pairs: bridge pairs; links: ms2_cluster_links_<unit> (spid, feature_id); hits: ms2_cluster_hits_<unit> (one row per cluster and library, with
    cosine_score, near_ties, ent_name, ent_entropy, ...).  Per standard and per score the cluster with the highest value of that score is judged:
      cosine pick   name of the hit with the best cosine; 'near tie' = a different compound within tie_margin of it names the standard
      entropy pick  name of the candidate with the best entropy score
    Returns one row per standard that has at least one library hit: standard, dda_feature, cosine_name, cosine_score, cosine_top1, cosine_incl_ties, entropy_name, entropy_score, entropy_top1, n_clusters.
    """
    if len(hits) == 0 or len(links) == 0:
        return pd.DataFrame()
    a_of = pairs.set_index("b_id")["a_id"]
    lk = links[["spid", "feature_id"]].copy()
    lk["feature_id"] = lk["feature_id"].astype(str)
    h = hits.merge(lk, on="spid", how="inner")
    rows = []
    for r in std.itertuples(index=False):
        a = a_of.get(r.id_number)
        if a is None:
            continue
        g = h[h["feature_id"] == str(a)]
        if g.empty:
            continue
        c = g.sort_values("cosine_score", ascending=False).iloc[0]
        e = g.sort_values(["ent_entropy", "ent_cosine"], ascending=False).iloc[0]
        via = agrees(r.standard, c["db_name"], c.get("near_ties"))
        rows.append({"id_number": r.id_number, "standard": r.standard, "dda_feature": a, "n_clusters_with_hit": int(g["spid"].nunique()),
                     "cosine_name": c["db_name"], "cosine_score": c["cosine_score"], "cosine_top1": via == "top hit", "cosine_incl_ties": bool(via), "near_ties": c.get("near_ties"),
                     "entropy_name": e["ent_name"], "entropy_score": e["ent_entropy"], "entropy_top1": bool(agrees(r.standard, e["ent_name"]) == "top hit")})
    return pd.DataFrame(rows)


def fig_head_to_head(tab):
    """tab: head_to_head tables stacked, column unit. Bars: standards with a library hit, the share named correctly by the cosine pick, the cosine pick incl. near ties, the entropy pick."""
    import matplotlib.pyplot as plt
    units = list(tab["unit"].unique()) + ["all"]
    fig, ax = plt.subplots(figsize=(1.6 * len(units) + 2, 3.4))
    w = 0.26
    cols = {"cosine_top1": ("#0072B2", "cosine: top hit"), "cosine_incl_ties": ("#56B4E9", "cosine: top hit or near tie"), "entropy_top1": ("#D55E00", "entropy: top hit")}
    for k, (c, (colr, lab)) in enumerate(cols.items()):
        v = [100 * (tab if u == "all" else tab[tab["unit"] == u])[c].mean() for u in units]
        ax.bar(np.arange(len(units)) + (k - 1) * w, v, w, color=colr, label=lab)
    n = [len(tab if u == "all" else tab[tab["unit"] == u]) for u in units]
    ax.set_xticks(np.arange(len(units)))
    ax.set_xticklabels([f"{u}\n(n={m})" for u, m in zip(units, n)])
    ax.set_ylabel("standards named correctly (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    plt.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# reference check: m/z agreement between the analysed features and the DDA run, independent of retention time
# ----------------------------------------------------------------------------------------------

def mz_offset_scan(A, B_analysed, max_ppm=30.0):
    """
    For every analysed feature (B_analysed: id_number, mz) the nearest DDA feature in m/z (A: id_number, mz) within +-max_ppm, whatever its retention time.
    Returns a DataFrame b_id, ppm (signed, DDA minus per-tumor). If a mode has a systematic m/z offset between the two runs (calibration), the offsets cluster away from 0
    and a 5 ppm bridge finds no partners; if there is no peak at all, the features are simply not in the DDA table.
    """
    As = A.sort_values("mz").reset_index(drop=True)
    amz = As["mz"].to_numpy()
    q = B_analysed["mz"].to_numpy(float)
    idx = np.clip(np.searchsorted(amz, q), 1, len(amz) - 1)
    left, right = amz[idx - 1], amz[idx]
    near = np.where(np.abs(q - left) <= np.abs(q - right), left, right)
    ppm = (near - q) / q * 1e6
    out = pd.DataFrame({"b_id": B_analysed["id_number"].to_numpy(), "ppm": ppm})
    return out[np.abs(out["ppm"]) <= max_ppm].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# which ComBat correction? and are the tables of the run consistent with each other?
# ----------------------------------------------------------------------------------------------

def _correction_status(ms1_dir, name, modes, combat_sub, annot_sub):
    """(complete?, what is missing) for the correction `name` of a run folder."""
    c, a = Path(ms1_dir) / combat_sub / name, Path(ms1_dir) / annot_sub / name
    miss = [f"combat_log2_{m}" for m in modes if not (c / f"combat_log2_{m}.tsv.gz").is_file()]
    if not a.is_dir():
        miss.append("annotation folder (notebook 04 not run for this correction)")
    else:
        miss += [f"feature_annotation_{m}" for m in modes if not (a / f"feature_annotation_{m}.tsv.gz").is_file()]
    return (not miss), miss


def resolve_combat(ms1_dir, modes, tag="latest", combat_sub=Path("reports") / "combat", annot_sub=Path("reports") / "annotation"):
    """
    The ComBat folder and the annotation folder (notebook 04) of the same correction. A correction is complete if it has combat_log2_<mode>.tsv.gz AND feature_annotation_<mode>.tsv.gz for every mode.
    tag='latest': the complete correction whose ANNOTATION was written last (notebook 04 is the last step of the per-tumor run; the modification time of the folder is not used, it changes when anything
    is added to it). Any other tag is used as given. EVERY correction folder is listed with its number of ComBat batches, the time of its annotation, or what is missing; complete corrections in the other
    run folders next to this one are listed too (information only: they belong to another asari run). Returns (combat_dir, annot_dir).
    """
    import datetime
    ms1_dir = Path(ms1_dir)
    rows = []
    cdir = ms1_dir / combat_sub
    for p in sorted(cdir.glob("*")) if cdir.is_dir() else []:
        if not p.is_dir():
            continue
        ok, miss = _correction_status(ms1_dir, p.name, modes, combat_sub, annot_sub)
        a = ms1_dir / annot_sub / p.name
        nb, t = np.nan, np.nan
        sp = p / f"samples_{modes[0]}.csv"
        if sp.is_file() and "combat_batch" in pd.read_csv(sp, nrows=0).columns:
            nb = pd.read_csv(sp, usecols=["combat_batch"])["combat_batch"].nunique()
        if ok:
            t = max((a / f"feature_annotation_{m}.tsv.gz").stat().st_mtime for m in modes)
        rows.append({"correction": p.name, "ComBat batches": nb, "annotation written": datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if ok else "-",
                     "status": "complete" if ok else "MISSING: " + ", ".join(miss), "_t": t, "_c": p, "_a": a, "_ok": ok})
    cand = pd.DataFrame(rows)
    ok_c = cand[cand["_ok"]] if len(cand) else cand
    if tag == "latest":
        pick = ok_c.sort_values("_t").iloc[-1] if len(ok_c) else None
    else:
        hit = ok_c[ok_c["correction"] == tag] if len(ok_c) else ok_c
        pick = hit.iloc[0] if len(hit) else None
    if len(cand):
        show = cand[["correction", "ComBat batches", "annotation written", "status"]].copy()
        show["used"] = ["<--" if (pick is not None and n == pick["correction"]) else "" for n in cand["correction"]]
        print(show.to_string(index=False))
    else:
        print(f"no correction folder under {cdir}")
    others = []
    for run in sorted(p for p in ms1_dir.parent.glob("*") if p.is_dir() and p != ms1_dir):
        oc = run / combat_sub
        for q in sorted(oc.glob("*")) if oc.is_dir() else []:
            if q.is_dir() and _correction_status(run, q.name, modes, combat_sub, annot_sub)[0]:
                others.append(f"{run.name}/{q.name}")
    if others:
        print("complete corrections in other run folders (not used here; they belong to another asari run):", others)
    if pick is None:
        what = f"COMBAT_TAG {tag!r} is not a complete correction" if tag != "latest" else "no complete correction"
        raise FileNotFoundError(f"{what} in {ms1_dir.name} (table above). A correction needs notebook 03 (combat_log2_<mode>) AND notebook 04 (feature_annotation_<mode>) for every mode: "
                                "run the missing notebook with the COMBAT_TAG of the folder, or run 03 and 04 with a new COMBAT_TAG.")
    if len(ok_c) > 1 and tag == "latest":
        print(f"several complete corrections exist: the one whose annotation was written last is used ({pick['correction']}). Set COMBAT_TAG to use another.")
    return pick["_c"], pick["_a"]


def check_run_consistency(raw_dir, combat_dir, annot_dir, modes, context_file=None, write_context=False):
    """
    The tables of one run must belong together: asari feature ids are per run, so a ComBat table made from another asari table (for example before a re-injection was fixed) pairs its ids
    with the wrong m/z. Per mode: analysed features (ids of the ComBat table) that are NOT in asari_full_<mode>.tsv, analysed features without a pooled-QC area (they were required to be detected
    in the pooled QCs), ids of the annotation that are not in the ComBat table (or the reverse), number of ComBat batches. Raises ValueError if an analysed id is missing from the asari table
    or if the annotation and the ComBat table disagree. context_file: JSON written by notebook 07 (write_context=True) and compared by 08-10, so that they use the same correction and run as the bridge pairs.
    """
    import json
    raw_dir, combat_dir, annot_dir = Path(raw_dir), Path(combat_dir), Path(annot_dir)
    rows, bad = [], []
    for m in modes:
        full_ids = set(pd.read_csv(raw_dir / f"asari_full_{m}.tsv", sep="\t", usecols=["id_number"], dtype=str)["id_number"])
        cb = pd.read_csv(combat_dir / f"combat_log2_{m}.tsv.gz", sep="\t", usecols=["id_number"], dtype=str)["id_number"]
        an = pd.read_csv(annot_dir / f"feature_annotation_{m}.tsv.gz", sep="\t", usecols=[0], dtype=str).iloc[:, 0]
        cbs, ans = set(cb), set(an)
        sm = pd.read_csv(raw_dir / f"samples_{m}.csv")
        try:
            qa = qc_area_table(raw_dir / f"asari_full_{m}.tsv", sm)
            noqc = int((~pd.Index(list(cbs)).isin(qa["qc_area"].dropna().index)).sum())
        except ValueError:
            noqc = np.nan
        sp = combat_dir / f"samples_{m}.csv"
        nbatch = pd.read_csv(sp, usecols=["combat_batch"])["combat_batch"].nunique() if sp.is_file() and "combat_batch" in pd.read_csv(sp, nrows=0).columns else np.nan
        import datetime
        t_full = (raw_dir / f"asari_full_{m}.tsv").stat().st_mtime
        t_cb = (combat_dir / f"combat_log2_{m}.tsv.gz").stat().st_mtime
        fmt = lambda t: datetime.datetime.fromtimestamp(t).strftime("%m-%d %H:%M")
        r = {"mode": m, "analysed features": len(cbs), "not in asari_full": len(cbs - full_ids), "without pooled-QC area": noqc,
             "in annotation, not in ComBat table": len(ans - cbs), "in ComBat table, not in annotation": len(cbs - ans), "ComBat batches": nbatch,
             "asari_full modified": fmt(t_full), "ComBat table written": fmt(t_cb) + ("  (OLDER than the asari table)" if t_cb < t_full else "")}
        rows.append(r)
        if r["not in asari_full"] or r["in annotation, not in ComBat table"] or r["in ComBat table, not in annotation"]:
            bad.append(m)
    tab = pd.DataFrame(rows).set_index("mode")
    print(tab.T.to_string())
    older = [m for m in modes if "OLDER" in str(tab.loc[m, "ComBat table written"])]
    if bad and older:
        print(f"\nThe ComBat table was written BEFORE the asari table of {older} was last modified: the correction was made from an earlier asari table (feature ids are per run). "
              "Run notebook 03 and then 04 on the current tables.")
    if bad:
        raise ValueError(f"the tables of the run do not belong together for {bad} (see the table above): the ComBat table {combat_dir.name} contains feature ids that are not in the asari table of {raw_dir}, "
                         "or its annotation was made from another table. The correction table above (resolve_combat) lists every correction of this run and what each one lacks: finish the one made on THIS asari table (notebook 04 with its COMBAT_TAG), or run 03 and 04 with a new COMBAT_TAG.")
    if (tab["without pooled-QC area"].fillna(0) > 0).any():
        print("WARNING: some analysed features have no pooled-QC area although the ComBat selection required pooled-QC detection: the QC columns used here differ from those of notebook 03.")
    ctx = {"ms1_run": raw_dir.parent.parent.name if raw_dir.parent.name == "reports" else raw_dir.name, "combat": combat_dir.name, "annotation": annot_dir.name,
           "analysed": {m: int(tab.loc[m, "analysed features"]) for m in modes}}
    if write_context and context_file is not None:
        Path(context_file).write_text(json.dumps(ctx, indent=2))
    elif context_file is not None:
        cf = Path(context_file)
        if not cf.is_file():
            print(f"note: {cf.name} not found (notebook 07 writes it); the bridge pairs of notebook 07 cannot be checked against this correction")
        else:
            old = json.loads(cf.read_text())
            if old.get("combat") != ctx["combat"] or old.get("ms1_run") != ctx["ms1_run"] or old.get("analysed") != ctx["analysed"]:
                raise ValueError(f"the bridge pairs of notebook 07 were made with {old.get('ms1_run')} / {old.get('combat')} ({old.get('analysed')}), this notebook uses {ctx['ms1_run']} / {ctx['combat']} ({ctx['analysed']}). Rerun notebook 07.")
    return tab
