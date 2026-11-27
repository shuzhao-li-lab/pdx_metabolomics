"""Model-level tables of the whole dataset and the three-tier evidence framework of Figure 2.

The unit of inference is the PDX model: tumor pieces of one model are averaged (after ComBat), pieces and mice are used only to judge reproducibility.
Tumor types that exist in one campaign only (Breast: MT; Lung, Colorectal, Bladder, ...: SM) are compared INSIDE their campaign, never across campaigns.
Tier A (>= 5 models): Welch test on model means, label-permutation calibration.   Tier B (2-4 models): exact permutation over all model subsets.
Tier C (1 model): robust z against the other models, reproducible in every piece/mouse; calibrated by applying the same rule to every model as a pseudo-single."""
import itertools
import numpy as np, pandas as pd
from scipy import stats
import atlas_config as cfg, atlas_common as ac

MODES = cfg.MODES


# ------------------------------------------------------------------------------------------------ pieces and model means
def combat_dir(key):
    return cfg.COMBAT_DIR_OVERRIDE.get(key) or ac.cohort_paths(key)["combat"]


def load_piece_values(key, points):
    """ComBat log2 values (pieces x compounds) of the representative features of the empirical compounds of one campaign (NaN = not detected), and the piece table."""
    P = ac.cohort_paths(key); cdir = __import__("pathlib").Path(combat_dir(key)); parts, meta = [], []
    for m in MODES:
        reps = points[(points["mode"] == m)].set_index("representative")["key"]
        T = pd.read_csv(cdir / f"combat_log2_{m}.tsv.gz", sep="\t").set_index("id_number"); T = T.loc[T.index.intersection(reps.index)]
        S = pd.read_csv(P["combat"] / f"samples_{m}.csv").set_index("sample"); cols = [c for c in T.columns if c in S.index and c not in ("mz", "rtime")]
        V = T[cols].T; V.columns = reps.loc[V.columns].values; V.index = [f"{key}:{int(S.loc[c, 'tumor_key'])}" for c in V.index]
        parts.append(V); mm = S.loc[cols]; meta.append(pd.DataFrame({"piece_uid": V.index, "model_id": mm["model_id"].values, "mouse": mm["mouse"].values, "cancer_type": mm["cancer_type"].values}))
    V = pd.concat(parts, axis=1); V = V.groupby(level=0).first() if V.index.duplicated().any() else V
    pm = pd.concat(meta).drop_duplicates("piece_uid").set_index("piece_uid").loc[V.index]
    pm["cancer_type_plot"] = pm["cancer_type"].replace(cfg.MERGE_TYPES)
    # one animal = model | mouse | passage: the manifest knows the passage
    man = ac.load_manifest(key); man = man[man["sample_class"] == "biological"].drop_duplicates("piece_uid"); man["tk"] = man["tumor_key"].astype(float).astype(int); tk2mouse = man.set_index("tk")["mouse_key"]
    pm["mouse_key"] = [tk2mouse[int(u.split(":")[1])] for u in pm.index]
    return V.astype(np.float32), pm


def model_level(V, pm, min_det=None):
    """Model means (models x compounds; NaN if the compound is detected in < min_det of the pieces), detection fraction, pieces per model, mouse means."""
    min_det = cfg.MODEL_MIN_DETECTION if min_det is None else min_det
    g = V.groupby(pm["model_id"]); M = g.mean(); D = g.count().div(g.size(), axis=0); M = M.where(D >= min_det)
    gm = V.groupby(pm["mouse_key"]); MouseM = gm.mean(); mouse_model = pm.groupby("mouse_key")["model_id"].first()
    info = pm.groupby("model_id").agg(cancer_type_plot=("cancer_type_plot", "first"), pieces=("mouse_key", "size"), mice=("mouse_key", "nunique"))
    return M, D, info, MouseM, mouse_model


def icc_by_compound(V, pm):
    """One-way ICC(1) of the pieces grouped by model, per compound (share of the variance that is between models). NaN if < 3 models or no replication."""
    X = V.to_numpy(float); groups = [np.where(pm["model_id"].to_numpy() == g)[0] for g in pm["model_id"].unique()]
    n_tot = np.zeros(X.shape[1]); ssw = np.zeros(X.shape[1]); k = np.zeros(X.shape[1]); sum_n2 = np.zeros(X.shape[1]); gmeans, gn = [], []
    for idx in groups:
        Xg = X[idx]; n = (~np.isnan(Xg)).sum(0); mean = np.nanmean(np.where(n > 0, Xg, np.nan), axis=0)
        ssw += np.nansum((Xg - mean) ** 2, axis=0); n_tot += n; k += (n > 0); sum_n2 += n ** 2; gmeans.append(mean); gn.append(n)
    grand = np.nansum(X, axis=0) / np.maximum(n_tot, 1); ssb = sum(np.where(n > 0, n * (mu - grand) ** 2, 0) for mu, n in zip(gmeans, gn))
    with np.errstate(all="ignore"):
        msb = ssb / (k - 1); msw = ssw / (n_tot - k); n0 = (n_tot - sum_n2 / n_tot) / (k - 1); icc = (msb - msw) / (msb + (n0 - 1) * msw)
    icc = np.where((k >= 3) & (n_tot - k > 0), icc, np.nan); return pd.Series(np.clip(icc, 0, 1), index=V.columns)


# ---------------------------------------------------------------------------------------------------------- tests
def welch_full(G, R):
    """Vectorized Welch test over compounds (columns); G, R: models x compounds with NaN. Returns effect (mean G - mean R), p, se, nG, nR."""
    nG, nR = (~np.isnan(G)).sum(0), (~np.isnan(R)).sum(0)
    with np.errstate(all="ignore"):
        mG, mR = np.nanmean(G, 0), np.nanmean(R, 0); vG, vR = np.nanvar(G, 0, ddof=1), np.nanvar(R, 0, ddof=1)
        se2 = vG / nG + vR / nR; se = np.sqrt(se2); t = (mG - mR) / se; df = se2 ** 2 / ((vG / nG) ** 2 / (nG - 1) + (vR / nR) ** 2 / (nR - 1)); p = 2 * stats.t.sf(np.abs(t), df)
    ok = (nG >= 3) & (nR >= 3) & np.isfinite(p); return mG - mR, np.where(ok, p, np.nan), np.where(ok, se, np.nan), nG, nR


def welch(G, R):
    e, p, se, nG, nR = welch_full(G, R); return e, p, nG, nR


def bh(p):
    p = np.asarray(p, float); q = np.full(p.shape, np.nan); m = np.isfinite(p)
    if m.any():
        pv = p[m]; o = np.argsort(pv); r = np.empty(len(pv)); r[o] = np.arange(1, len(pv) + 1); qq = pv * len(pv) / r
        qq[o[::-1]] = np.minimum.accumulate(qq[o[::-1]]); q[m] = np.clip(qq, 0, 1)
    return q


def stats_A(M, gi, ri):
    """Tier A statistics for one group (indices gi) against the rest (ri): effect, p, se, q (BH over all compounds) and whether the sign survives dropping any one group model."""
    G, R = M[gi], M[ri]; eff, p, se, nG, nR = welch_full(G, R); q = bh(p); sgn = np.sign(eff); lomo = np.ones(M.shape[1], bool)
    if len(gi) >= 4:
        for j in range(len(gi)):
            keep = [x for x in range(len(gi)) if x != j]; e_j = welch_full(G[keep], R)[0]; lomo &= np.where(np.isnan(e_j), True, sgn * e_j > 0)
    return dict(eff=eff, p=p, se=se, q=q, lomo=lomo, nG=nG, nR=nR)


def call_A(st):
    return (np.abs(st["eff"]) >= cfg.EFFECT_MIN) & (st["q"] < cfg.Q_CALL) & st["lomo"]


def tier_a(M, models_of_type, pool, rng, n_perm=None):
    """Tier A for one type in one campaign: observed calls (|log2FC| >= EFFECT_MIN, BH q < Q_CALL, sign stable) and the label-permutation null (random groups of the same size from the pool)."""
    n_perm = n_perm or cfg.N_PERM_A; idx = {m: i for i, m in enumerate(M.index)}; Mv = M.to_numpy(float)
    gi = [idx[m] for m in models_of_type]; ri = [idx[m] for m in pool if m not in models_of_type]; st = stats_A(Mv, gi, ri); call = call_A(st); null = []
    pool_i = [idx[m] for m in pool]
    for _ in range(n_perm):
        g = list(rng.choice(pool_i, len(gi), replace=False)); r = [i for i in pool_i if i not in g]; null.append(int(call_A(stats_A(Mv, g, r)).sum()))
    return pd.DataFrame({"effect": st["eff"], "se": st["se"], "p": st["p"], "q": st["q"], "call": call, "lomo": st["lomo"], "n_group": st["nG"], "n_rest": st["nR"]}, index=M.columns), np.array(null)


def tier_b(M, models_of_type, pool, chunk=400):
    """Tier B (2-4 models): the statistics of EVERY subset of the same size are computed (exact permutation: p = share of subsets with an effect at least as large). q = BH over the compounds of a subset.
    Call = |effect| >= EFFECT_MIN, q < Q_CALL and all models of the group on the same side of the rest. Returns the observed table and the number of calls of every subset (the null)."""
    names = list(M.index); idx = {m: i for i, m in enumerate(names)}; Mv = M.to_numpy(float); pool_i = [idx[m] for m in pool]; k = len(models_of_type)
    gi = np.array([idx[m] for m in models_of_type]); combos = np.array(list(itertools.combinations(pool_i, k)))
    S = np.nansum(Mv[pool_i], 0); N = (~np.isnan(Mv[pool_i])).sum(0); C = Mv.shape[1]
    def stats_for(cm):
        sub = Mv[cm]; present = ~np.isnan(sub).any(1); s_sub = np.nansum(sub, 1); mg = s_sub / k
        mr = (S[None, :] - s_sub) / np.maximum(N[None, :] - k, 1); d = mg - mr
        cons = np.all(np.sign(sub - mr[:, None, :]) == np.sign(d)[:, None, :], axis=1)
        return d, present, cons
    obs_d, obs_present, obs_cons = [x[0] for x in stats_for(gi[None, :])]
    absd = np.full((len(combos), C), np.nan, np.float32); pres = np.zeros((len(combos), C), bool); cons = np.zeros((len(combos), C), bool)
    for a in range(0, len(combos), chunk):
        d, pr, cs = stats_for(combos[a:a + chunk]); absd[a:a + chunk] = np.where(pr, np.abs(d), np.nan); pres[a:a + chunk] = pr; cons[a:a + chunk] = cs
    nvalid = pres.sum(0); order = np.argsort(np.where(np.isnan(absd), -np.inf, absd), axis=0); ranks = np.empty_like(order); ar = np.arange(len(combos))[:, None]
    np.put_along_axis(ranks, order, np.broadcast_to(ar, order.shape), axis=0)
    n_neg = len(combos) - nvalid; ge = nvalid[None, :] - (ranks - n_neg[None, :]); p_all = np.where(pres, ge / np.maximum(nvalid[None, :], 1), np.nan)
    gi_row = int(np.where((combos == np.sort(gi)).all(1))[0][0]); n_calls = np.zeros(len(combos), int); q_obs = None
    for s_ in range(len(combos)):
        q_s = bh(p_all[s_]); call_s = pres[s_] & cons[s_] & (absd[s_] >= cfg.EFFECT_MIN) & (q_s < cfg.Q_CALL); n_calls[s_] = int(call_s.sum())
        if s_ == gi_row: q_obs, call_obs = q_s, call_s
    obs = pd.DataFrame({"effect": obs_d[0], "p": p_all[gi_row], "q": q_obs, "call": call_obs, "consistent": obs_cons[0], "present_all": obs_present[0], "n_subsets": nvalid}, index=M.columns)
    return obs, n_calls, gi_row


def tier_c(M, V_piece, pm, model, pool_models, mouse_means, mouse_model):
    """Tier C for one model: robust z of its model mean against the other models, plus reproducibility in every piece and every mouse. Returns a table over compounds."""
    others = [m for m in pool_models if m != model]; O = M.loc[others].to_numpy(float); x = M.loc[model].to_numpy(float)
    with np.errstate(all="ignore"):
        med = np.nanmedian(O, 0); mad = 1.4826 * np.nanmedian(np.abs(O - med), 0); sd = np.nanstd(O, 0, ddof=1); scale = np.where(mad > 0, mad, sd); z = (x - med) / scale; diff = x - med
    n_other = (~np.isnan(O)).sum(0); sgn = np.sign(diff)
    pieces = V_piece[pm["model_id"].to_numpy() == model].to_numpy(float); pdiff = pieces - med[None, :]
    piece_ok = np.all(np.isnan(pdiff) | ((np.sign(pdiff) == sgn[None, :]) & (np.abs(pdiff) >= cfg.TIER_C_PIECE_DIFF)), axis=0)
    mice = mouse_means[mouse_model.to_numpy() == model].to_numpy(float); mdiff = mice - med[None, :]
    mouse_ok = np.all(np.isnan(mdiff) | ((np.sign(mdiff) == sgn[None, :]) & (np.abs(mdiff) >= cfg.TIER_C_PIECE_DIFF)), axis=0)
    call = np.isfinite(z) & (np.abs(z) >= cfg.TIER_C_Z) & (np.abs(diff) >= cfg.TIER_C_DIFF) & piece_ok & mouse_ok & (n_other >= 0.7 * len(others))
    return pd.DataFrame({"effect": diff, "z": z, "call": call}, index=M.columns)


# ------------------------------------------------------------------------------------------------ all types of one campaign
def run_campaign(M, V, pm, info, MouseM, mouse_model, seed=7, n_perm=None):
    """Runs the tier that fits the number of models of every tumor type of ONE campaign. Returns {type: dict(tier, models, table, null, observed)}.
    The pool of a type is every model of the campaign except the models listed in EXCLUDE_FROM_TYPE_TESTS for that type."""
    rng = np.random.default_rng(seed); out = {}
    for t in [x for x in cfg.TYPE_ORDER if x in set(info["cancer_type_plot"])]:
        excl = {m for m, tt in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if tt == t}
        models = [m for m in info.index[info["cancer_type_plot"] == t] if m not in excl]; pool = [m for m in info.index if m not in excl]
        n = len(models)
        if n >= 5:
            tab, null = tier_a(M, models, pool, rng, n_perm); out[t] = dict(tier="A", models=models, table=tab, null=null, observed=int(tab["call"].sum()))
        elif 2 <= n <= 4:
            tab, null, row = tier_b(M, models, pool); out[t] = dict(tier="B", models=models, table=tab, null=null, observed=int(tab["call"].sum()))
        elif n == 1:
            tab = tier_c(M, V, pm, models[0], pool, MouseM, mouse_model)
            null = np.array([int(tier_c(M, V, pm, m, pool, MouseM, mouse_model)["call"].sum()) for m in pool])        # every model of the campaign as a pseudo-single
            out[t] = dict(tier="C", models=models, table=tab, null=null, observed=int(tab["call"].sum()))
    return out


# ------------------------------------------------------------------------------- Brain harmonized across the two campaigns
def _pos(UNI, M, key_col):
    s = pd.Series(np.arange(M.shape[1]), index=M.columns); return UNI[key_col].map(s).to_numpy(float)       # NaN where the compound was not measured in that campaign


def _map(arr, pos, fill=np.nan):
    out = np.full(len(pos), fill, float); ok = np.isfinite(pos); out[ok] = np.asarray(arr, float)[pos[ok].astype(int)]; return out


def combine_campaigns(E, S, L, P):
    """Combination of the campaign-specific results of one compound. E, S, L, P: arrays (campaigns x compounds): effect, standard error, sign stable on dropping a model, campaign p (Welch t test).
    Effect = inverse-variance weighted mean (descriptive). p = Stouffer combination of the signed campaign p values (exact Welch p for a compound measured in one campaign only, so few models never
    inflate the evidence). Call = combined |effect| >= EFFECT_MIN, BH q < Q_CALL, same sign in every campaign that measured the compound, sign stable in each.
    replicated = call and measured in both campaigns with p < 0.05 in each."""
    fin = np.isfinite(E) & np.isfinite(S) & np.isfinite(P); w = np.where(fin, 1 / np.where(S > 0, S, np.nan) ** 2, 0.0); w = np.nan_to_num(w); sw = w.sum(0)
    with np.errstate(all="ignore"):
        eff = np.where(sw > 0, (w * np.nan_to_num(E)).sum(0) / sw, np.nan); se = np.where(sw > 0, np.sqrt(1 / sw), np.nan)
        z_c = np.where(fin, np.sign(np.nan_to_num(E)) * stats.norm.isf(np.clip(np.nan_to_num(P, nan=1.0), 1e-300, 1) / 2), 0.0); n_c = fin.sum(0); Z = z_c.sum(0) / np.sqrt(np.maximum(n_c, 1))
    p = np.where(n_c > 0, 2 * stats.norm.sf(np.abs(Z)), np.nan); q = bh(p)
    same = np.all(~fin | (np.sign(np.nan_to_num(E)) == np.sign(np.nan_to_num(eff))[None, :]), axis=0); lomo = np.all(~fin | L, axis=0)
    call = (np.abs(eff) >= cfg.EFFECT_MIN) & (q < cfg.Q_CALL) & same & lomo
    rep = call & (n_c >= 2) & np.all(~fin | (P < 0.05), axis=0)
    return dict(eff=eff, se=se, p=p, q=q, call=call, rep=rep, n_c=n_c)


def meta_brain(UNI, D, RES, n_perm=200, seed=11):
    """Brain presented as ONE tumor type: SM (glioblastoma vs the other SM models) and MT (Brain vs Breast) are combined per compound (stratified by campaign, inverse-variance weights) and the null
    is obtained by permuting the labels in BOTH campaigns at the same time. Returns (table over the universe, null counts, models per campaign)."""
    rng = np.random.default_rng(seed); camps = [c for c in D if "Brain" in RES[c]]; spec = {}
    for c in camps:
        M = D[c]["M"]; idx = {m: i for i, m in enumerate(M.index)}; excl = {m for m, t in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if t == "Brain"}
        g = [idx[m] for m in RES[c]["Brain"]["models"]]; pool = [idx[m] for m in M.index if m not in excl]; spec[c] = dict(Mv=M.to_numpy(float), g=g, pool=pool, pos=_pos(UNI, M, f"key_{c}"))
    def one(draw):
        E, S, L, P = [], [], [], []
        for c in camps:
            sp = spec[c]; g, r = draw[c]; st = stats_A(sp["Mv"], g, r)
            E.append(_map(st["eff"], sp["pos"])); S.append(_map(st["se"], sp["pos"])); L.append(_map(st["lomo"], sp["pos"], fill=1.0).astype(bool)); P.append(_map(st["p"], sp["pos"]))
        return combine_campaigns(np.vstack(E), np.vstack(S), np.vstack(L), np.vstack(P)), (E, P)
    obs, (E, P) = one({c: (spec[c]["g"], [i for i in spec[c]["pool"] if i not in spec[c]["g"]]) for c in camps})
    null = []
    for _ in range(n_perm):
        draw = {}
        for c in camps:
            sp = spec[c]; g = list(rng.choice(sp["pool"], len(sp["g"]), replace=False)); draw[c] = (g, [i for i in sp["pool"] if i not in g])
        null.append(int(one(draw)[0]["call"].sum()))
    tab = pd.DataFrame({"effect": obs["eff"], "se": obs["se"], "p": obs["p"], "q": obs["q"], "call": obs["call"], "replicated": obs["rep"], "n_campaigns": obs["n_c"]}, index=UNI.index)
    for c, e, p in zip(camps, E, P): tab[f"effect_{c}"] = e; tab[f"p_{c}"] = p
    return tab, np.array(null), {c: [D[c]["M"].index[i] for i in spec[c]["g"]] for c in camps}


# ---------------------------------------------------------------------------------------------- heatmap of types x compounds
HEAT_COLUMNS = [("Brain", "META", "Brain"), ("Breast", "MT", "Breast"), ("Lung", "SM", "Lung"), ("Colorectal", "SM", "Colorectal"), ("Bladder", "SM", "Bladder"), ("Stomach", "SM", "Stomach"),
                ("Pancreas", "SM", "Pancreas"), ("Appendix", "SM", "Appendix"), ("Anal", "SM", "Anal"), ("Skin", "SM", "Skin"), ("Soft Tissue", "SM", "Soft tissue")]


def display_name(row, maxlen=48):
    """Full name for the evidence levels with a structure or formula (L1a-L3/4): the first synonym, or the shortest synonym when the first is longer than maxlen. Nothing is truncated.
    Otherwise an unannotated label with m/z, retention time and mode."""
    if row["level"] in ("L1a", "L1b", "L2", "L3/4"):
        for c in ("name_SM", "name_MT"):
            v = row.get(c)
            if isinstance(v, str) and v.strip() and v.lower() != "nan":
                syn = [x.strip() for x in v.split(";") if x.strip()]
                if len(syn[0]) > maxlen and len(syn) > 1: syn = sorted(syn, key=len)
                return syn[0]
    rt = row["rt_SM"] if pd.notna(row.get("rt_SM")) else row.get("rt_MT")
    return f"unannotated, m/z {row['mz']:.4f}, {rt / 60:.1f} min ({row['mode']})"


def heat_matrix(UNI, results, meta=None):
    """Effects and calls of every heatmap column for every compound of the universe. results = {"SM": run_campaign(...), "MT": run_campaign(...)}; meta = table of meta_brain (the Brain column)."""
    E = pd.DataFrame(index=UNI.index, columns=[c[2] for c in HEAT_COLUMNS], dtype=float); C = pd.DataFrame(False, index=UNI.index, columns=E.columns)
    for ty, camp, label in HEAT_COLUMNS:
        if camp == "META":
            if meta is not None: E[label] = meta["effect"]; C[label] = meta["call"].astype(bool)
            continue
        r = results.get(camp, {}).get(ty)
        if r is None: continue
        keys = UNI[f"key_{camp}"]; tab = r["table"]; E[label] = keys.map(tab["effect"]); C[label] = keys.map(tab["call"]).fillna(False).astype(bool)
    return E, C


def select_rows(UNI, E, C, k_by_tier=None, replicated=None):
    """Rows of the heatmap: for every tumor type the strongest calls (about 60% with a name or formula), no compound twice, no drugs/dietary/library-tag compounds. For Brain the calls that
    replicate in both campaigns come first. Returns a table row -> type."""
    k_by_tier = k_by_tier or {"A": 6, "B": 4, "C": 3}; used, rows = set(), []
    order = [("Brain", "Brain"), ("Breast", "Breast"), ("Lung", "Lung"), ("Colorectal", "Colorectal"), ("Bladder", "Bladder"), ("Stomach", "Stomach"), ("Pancreas", "Pancreas"), ("Appendix", "Appendix"),
             ("Anal", "Anal"), ("Skin", "Skin"), ("Soft Tissue", "Soft tissue")]
    names = UNI.apply(display_name, axis=1); named = UNI["level"].isin(["L1a", "L1b", "L2", "L3/4"]); seen_names = set()
    exo = names.str.contains(cfg.EXOGENOUS_REGEX, case=False, regex=True)
    for ty, label in order:
        k = k_by_tier[cfg.TIER_OF_TYPE[ty]]; cand = E.index[C[label]]
        if len(cand) == 0: continue
        score = E.loc[cand, label].abs()
        if ty == "Brain" and replicated is not None: score = score + 100 * replicated.reindex(cand).fillna(False).astype(float)
        score = score.sort_values(ascending=False); pick = []
        for want_named, limit in ((True, int(np.ceil(0.6 * k))), (False, k)):
            for i in score.index:
                if len(pick) >= limit: break
                if i in used or i in pick or named[i] != want_named or exo[i]: continue
                if want_named and names[i] in seen_names: continue
                pick.append(i); seen_names.add(names[i]) if want_named else None
        for i in sorted(pick, key=lambda j: -E.loc[j, label]): rows.append((i, ty, label)); used.add(i)
    return pd.DataFrame(rows, columns=["compound_index", "type", "column"])
