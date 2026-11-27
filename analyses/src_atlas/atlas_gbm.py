"""Figure 4: glioblastoma against all other models, with replication across the two campaigns.
SM: the 5 glioblastoma models (BN, SA0082 left out) against the other 23 models; MT: the 7 Brain models against the 5 Breast models. Model-level Welch tests (atlas_models), the two campaigns are never pooled
into one test except by the Stouffer combination of atlas_models.combine_campaigns."""
import numpy as np, pandas as pd
from scipy import stats
import atlas_config as cfg, atlas_models as am


def groups(info, camp):
    """(models of the focal group, comparator models) of a campaign."""
    excl = {m for m, t in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if t == "Brain"}
    g = [m for m in info.index[info["cancer_type_plot"] == "Brain"] if m not in excl]; pool = [m for m in info.index if m not in excl]
    return g, [m for m in pool if m not in g]


def brain_table(M, info, camp):
    """Brain-vs-comparator statistics of every compound of one campaign: effect (log2), se, t, p, q, sign stable when any model is dropped."""
    g, r = groups(info, camp); idx = {m: i for i, m in enumerate(M.index)}; Mv = M.to_numpy(float)
    st = am.stats_A(Mv, [idx[m] for m in g], [idx[m] for m in r])
    return pd.DataFrame({"effect": st["eff"], "se": st["se"], "t": st["eff"] / st["se"], "p": st["p"], "q": st["q"], "lomo": st["lomo"], "n_group": st["nG"], "n_rest": st["nR"]}, index=M.columns)


def matched(UNI):
    """Compounds measured in both campaigns (one row per matched compound): keys of SM and MT."""
    u = UNI.dropna(subset=["key_SM", "key_MT"]); return u


def draw_effects(M, info, rng, k, pool):
    """Effect vector of a random group of k models of `pool` against the rest of the pool (null of the replication statistics)."""
    idx = {m: i for i, m in enumerate(M.index)}; Mv = M.to_numpy(float); g = list(rng.choice([idx[m] for m in pool], k, replace=False)); r = [idx[m] for m in pool if idx[m] not in g]
    e, p, se, nG, nR = am.welch_full(Mv[g], Mv[r]); return e, p


def replication_stats(eS, pS, eM, pM):
    """Spearman correlation of the two effect vectors and the number of compounds with p < 0.05 and the same sign in both campaigns."""
    ok = np.isfinite(eS) & np.isfinite(eM); rho = stats.spearmanr(eS[ok], eM[ok])[0]
    rep = int(((pS < 0.05) & (pM < 0.05) & (np.sign(eS) == np.sign(eM)) & ok).sum()); return rho, rep


def replication_null(D, UNI, n_perm=1000, seed=5):
    """Null of (rho, replicated count): labels permuted at random in BOTH campaigns (5 of the 28 SM models; 7 of the 12 MT models)."""
    rng = np.random.default_rng(seed); u = matched(UNI); out = []
    kS = {c: pd.Series(np.arange(D[c]["M"].shape[1]), index=D[c]["M"].columns) for c in ("SM", "MT")}; iS = u["key_SM"].map(kS["SM"]).to_numpy(int); iM = u["key_MT"].map(kS["MT"]).to_numpy(int)
    poolS = list(groups(D["SM"]["info"], "SM")[0]) + list(groups(D["SM"]["info"], "SM")[1]); poolM = list(groups(D["MT"]["info"], "MT")[0]) + list(groups(D["MT"]["info"], "MT")[1])
    nS = len(groups(D["SM"]["info"], "SM")[0]); nM = len(groups(D["MT"]["info"], "MT")[0])
    for _ in range(n_perm):
        eS, pS = draw_effects(D["SM"]["M"], D["SM"]["info"], rng, nS, poolS); eM, pM = draw_effects(D["MT"]["M"], D["MT"]["info"], rng, nM, poolM)
        out.append(replication_stats(eS[iS], pS[iS], eM[iM], pM[iM]))
    return np.array(out)


def specificity(D, UNI, mt_effect):
    """Correlation of the SM effect of every tumor type (type against the other SM models) with the MT Brain-vs-Breast effect over the matched compounds."""
    info = D["SM"]["info"]; M = D["SM"]["M"]; Mv = M.to_numpy(float); idx = {m: i for i, m in enumerate(M.index)}; u = matched(UNI)
    iS = u["key_SM"].map(pd.Series(np.arange(M.shape[1]), index=M.columns)).to_numpy(int); eM = u["key_MT"].map(mt_effect).to_numpy(float); rows = []
    for t in [x for x in cfg.TYPE_ORDER if x in set(info["cancer_type_plot"])]:
        excl = {m for m, tt in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if tt == t}; g = [m for m in info.index[info["cancer_type_plot"] == t] if m not in excl]; pool = [m for m in info.index if m not in excl]; r = [m for m in pool if m not in g]
        if not g or len(r) < 3: continue
        e = (np.nanmean(Mv[[idx[m] for m in g]], 0) - np.nanmean(Mv[[idx[m] for m in r]], 0))[iS]; ok = np.isfinite(e) & np.isfinite(eM)
        rows.append(dict(type=t, n_models=len(g), rho=stats.spearmanr(e[ok], eM[ok])[0]))
    return pd.DataFrame(rows)


def specificity_null(D, UNI, mt_effect, k, n_perm=1000, seed=9):
    """Spearman rho with the MT Brain effect for random SM groups of k models (the band that a tumor type without a relation to Brain stays inside)."""
    rng = np.random.default_rng(seed); info = D["SM"]["info"]; M = D["SM"]["M"]; u = matched(UNI); excl = {m for m, tt in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if tt == "Brain"}; pool = [m for m in info.index if m not in excl]
    iS = u["key_SM"].map(pd.Series(np.arange(M.shape[1]), index=M.columns)).to_numpy(int); eM = u["key_MT"].map(mt_effect).to_numpy(float); Mv = M.to_numpy(float); idx = {m: i for i, m in enumerate(M.index)}; out = []
    for _ in range(n_perm):
        g = list(rng.choice([idx[m] for m in pool], k, replace=False)); r = [idx[m] for m in pool if idx[m] not in g]; e = (np.nanmean(Mv[g], 0) - np.nanmean(Mv[r], 0))[iS]; ok = np.isfinite(e) & np.isfinite(eM); out.append(stats.spearmanr(e[ok], eM[ok])[0])
    return np.array(out)


# --------------------------------------------------------------------------------------------- pathways with label permutations
def pathway_test(M, info, camp, sets, t_obs, n_perm=2000, seed=3):
    """Pathway statistic = mean Welch t of its compounds (positive: higher in Brain). The null is the same statistic under random labels (exact enumeration when there are <= n_perm labelings), so correlated
    compounds of a pathway move together. Returns a table (pathway, n, mean_t, p)."""
    import itertools
    from scipy import sparse
    g, r = groups(info, camp); idx = {m: i for i, m in enumerate(M.index)}; Mv = M.to_numpy(float); pool = [idx[m] for m in g + r]; k = len(g); names = list(sets)
    rows, cols = [], []
    for i, p_ in enumerate(names):
        rows += [i] * len(sets[p_]); cols += list(sets[p_])
    S = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names), M.shape[1]))
    def mean_t(t):
        f = np.isfinite(t); num = S @ np.where(f, t, 0.0); den = S @ f.astype(float); return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    obs = mean_t(np.asarray(t_obs, float)); n_lab = int(__import__("math").comb(len(pool), k)); null = []
    if n_lab <= n_perm: draws = [list(c) for c in itertools.combinations(pool, k)]
    else:
        rng = np.random.default_rng(seed); draws = [list(rng.choice(pool, k, replace=False)) for _ in range(n_perm)]
    for gdraw in draws:
        rr = [i for i in pool if i not in gdraw]; e, p, se, nG, nR = am.welch_full(Mv[gdraw], Mv[rr]); null.append(mean_t(e / se))
    null = np.array(null); p = (1 + (np.abs(null) >= np.abs(obs)[None, :] - 1e-12).sum(0)) / (1 + len(null))
    return pd.DataFrame({"pathway": names, "n": [len(sets[x]) for x in names], "mean_t": obs, "p": p, "n_labelings": len(null)})


def stouffer_pathways(A, B):
    """Combine two campaigns (tables of pathway_test): signed z of each, Stouffer, BH q. Replicated = same sign and p < 0.05 in both."""
    from scipy.stats import norm
    m = A.merge(B, on="pathway", suffixes=("_SM", "_MT"))
    zS = np.sign(m["mean_t_SM"]) * norm.isf(m["p_SM"].clip(1e-12, 1) / 2); zM = np.sign(m["mean_t_MT"]) * norm.isf(m["p_MT"].clip(1e-12, 1) / 2)
    m["z"] = (zS + zM) / np.sqrt(2); m["p_comb"] = 2 * norm.sf(np.abs(m["z"])); m["q_comb"] = am.bh(m["p_comb"].to_numpy())
    m["replicated"] = (np.sign(m["mean_t_SM"]) == np.sign(m["mean_t_MT"])) & (m["p_SM"] < 0.05) & (m["p_MT"] < 0.05); return m


# ------------------------------------------------------------------------------------------------------ transcriptomes and gene-metabolite pairs
# (gene, metabolite regex, expected sign: +1 gene up -> metabolite up, -1 gene up -> metabolite down, why). Only pairs with a direct enzymatic or transport relation are listed.
PAIRS = [("NNMT", r"methylnicotinamide", +1, "NNMT makes 1-methylnicotinamide from nicotinamide and SAM (the 1-, 2- and N-methyl isomers are not resolved by MS)"),
         ("NAMPT", r"^nicotinamide$", -1, "NAMPT consumes nicotinamide (NAD salvage)"),
         ("GLUL", r"^(L-)?glutamine$", +1, "glutamine synthetase"), ("SLC1A5", r"^(L-)?glutamine$", +1, "glutamine import"),
         ("NT5E", r"^adenosine$", +1, "CD73 makes adenosine from AMP"), ("ADA", r"^inosine$", +1, "adenosine deaminase makes inosine"), ("PNP", r"^inosine$", -1, "PNP degrades inosine"),
         ("PNP", r"^(hypoxanthine)$", +1, "PNP makes hypoxanthine"), ("ASS1", r"^(L-)?citrulline$", -1, "ASS1 consumes citrulline"), ("OTC", r"^(L-)?citrulline$", +1, "OTC makes citrulline"),
         ("ASNS", r"^(L-)?asparagine$", +1, "asparagine synthetase"), ("ASPG", r"^(L-)?asparagine$", -1, "asparaginase"), ("GOT1", r"^(L-)?aspartate|aspartic acid", +1, "aspartate transaminase"),
         ("ARG2", r"^(L-)?arginine$", -1, "arginase consumes arginine"), ("ODC1", r"^(ornithine|L-ornithine)$", -1, "ODC consumes ornithine"), ("CPT1A", r"carnitine$", -1, "CPT1A converts acylcarnitines to acyl-CoA"),
         ("CERS2", r"Cer\(d18:1/2[2-4]:\d", +1, "CerS2 makes C22-C24 ceramides"), ("CERS1", r"Cer\(d18:1/18:0|Ceramide \(d18:1/18:0", +1, "CerS1 makes C18 ceramide"), ("CERS5", r"Cer\(d18:1/16:0|Ceramide \(d18:1/16:0", +1, "CerS5/6 make C16 ceramide"),
         ("PLA2G4A", r"^LysoPC", +1, "cPLA2 releases lysophospholipids"), ("LPCAT1", r"^LysoPC", -1, "LPCAT1 reacylates lysoPC")]


def sdrf_table(dirs):
    """Sample table of the ArrayExpress sdrf files (any file whose name ends with 'sdrf.txt' in the folders): one row per sample (= file stem) with the patient or model id (individual: TMxxxxx or the JAX id J000...),
    disease, organ, sampling site, tumor type (Primary / Metastatic / Recurrent), passage, sex and age."""
    import glob, os
    cols = {"Source Name": "stem", "Characteristics[individual]": "individual", "Characteristics[disease]": "disease", "Characteristics[organism part]": "organ", "Characteristics[sampling site]": "site",
            "Characteristics[tumor type]": "tumor_type", "Characteristics[passage number]": "passage_sdrf", "Characteristics[sex]": "sex", "Characteristics[age]": "age"}
    out = []
    for d in dirs:
        for f in glob.glob(os.path.join(str(d), "*sdrf.txt")):
            try: t = pd.read_csv(f, sep="\t", dtype=str)
            except Exception: continue
            t = t[[c for c in cols if c in t.columns]].rename(columns=cols); out.append(t)
    if not out: return pd.DataFrame(columns=list(cols.values()))
    S = pd.concat(out, ignore_index=True).drop_duplicates("stem"); S["passage_sdrf"] = pd.to_numeric(S["passage_sdrf"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"); return S


def rna_files_table(dirs):
    """Every transcriptome txt of the ArrayExpress folders (a file present in several folders is listed once): file, stem (= source_name), model code and passage. The model code is the TMxxxxx of the file name; for files
    named by JAX identifiers (J000...) it is the sdrf `individual` (the sdrf carries no TMxxxxx for these, so they cannot be matched to an atlas model, but they are usable as transcriptomes of their own).
    The passage is taken from the sdrf, else from the last P<digits> of the stem."""
    import glob, os, re
    rows, seen = [], set()
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(str(d), "*.txt"))):
            b = os.path.basename(f)
            if b.endswith("sdrf.txt") or b.endswith(".idf.txt") or b.endswith("idf.txt") or b in seen: continue
            seen.add(b); stem = b[:-4]; m = re.match(r"^(TM\d{5})_", stem); p = re.search(r"P(\d{1,2})$", stem)
            rows.append(dict(file=f, stem=stem, code=m.group(1) if m else None, passage_name=float(p.group(1)) if p else np.nan, folder=os.path.basename(str(d))))
    T = pd.DataFrame(rows)
    if T.empty: return T
    S = sdrf_table(dirs)
    if len(S): T = T.merge(S, on="stem", how="left")
    else:
        for c in ("individual", "disease", "organ", "site", "tumor_type", "passage_sdrf", "sex", "age"): T[c] = np.nan
    T["code"] = T["code"].fillna(T["individual"]); T["passage"] = T["passage_sdrf"].fillna(T["passage_name"]); return T


def load_rna_models(dirs, codes=None, max_passage=2, genes=None):
    """Expression per model: log2(TPM + 1) averaged over the samples of the model (passage <= max_passage; samples without a passage are kept). codes = atlas model codes to keep, or None for every sample.
    genes = symbols to keep (the files are large; restricting the genes makes reading 369 files fast). Genes with several Ensembl ids keep the largest TPM of the symbol; genes are matched by symbol because the row order
    differs between files. Returns (genes x models DataFrame, table of the samples used with their sdrf annotation)."""
    T = rna_files_table(dirs)
    if T.empty: return pd.DataFrame(), T
    T = T.dropna(subset=["code"]); T = T[T["code"].isin(codes)] if codes is not None else T; T = T[T["passage"].isna() | (T["passage"] <= max_passage)].copy(); per = {}; keep = set(genes) if genes is not None else None
    for r in T.itertuples():
        t = pd.read_csv(r.file, sep="\t", usecols=["gene_symbol", "tpm"])
        if keep is not None: t = t[t["gene_symbol"].isin(keep)]
        per.setdefault(r.code, []).append(np.log2(t.groupby("gene_symbol")["tpm"].max() + 1.0))
    R = pd.DataFrame({c: pd.concat(v, axis=1).mean(axis=1) for c, v in per.items()})
    return R, T.assign(n_model=T.groupby("code")["stem"].transform("size"))


def rna_groups(RS, code2type):
    """Group of every transcriptome model: Brain (glioblastoma and other brain tumors: atlas type Brain, or organ = Brain in the sdrf) or 'other' (every other tumor, atlas models keep their atlas type).
    Returns {code: type}."""
    meta = RS.drop_duplicates("code").set_index("code"); out = {}
    for c in meta.index:
        if c in code2type: out[c] = code2type[c]
        elif str(meta.at[c, "organ"]).strip().lower() == "brain": out[c] = "Brain"
        else: out[c] = "other"
    return out


def load_rna(rna_dir):
    """Older helper: one file per model (kept for compatibility)."""
    R, _ = load_rna_models([rna_dir], None, 99); return R


def find_compound(UNI, names, regex, tS, tM, levels=("L1a", "L1b", "L2", "L3/4")):
    """The named compound matching a regex that is best supported: measured in both campaigns first, then the smallest Stouffer p of the two campaigns. Returns a dict or None."""
    from scipy.stats import norm
    u = UNI.assign(nm=names); s = u[u["nm"].str.contains(regex, case=False, regex=True) & u["level"].isin(levels)].copy()
    if s.empty: return None
    s["eS"] = s["key_SM"].map(tS["effect"]); s["pS"] = s["key_SM"].map(tS["p"]); s["eM"] = s["key_MT"].map(tM["effect"]); s["pM"] = s["key_MT"].map(tM["p"])
    z = lambda e, p: np.sign(e) * norm.isf(np.clip(p, 1e-12, 1) / 2)
    zs = np.nansum(np.vstack([z(s["eS"].to_numpy(float), s["pS"].to_numpy(float)), z(s["eM"].to_numpy(float), s["pM"].to_numpy(float))]), axis=0); n = (s["eS"].notna().astype(int) + s["eM"].notna().astype(int)).to_numpy()
    s["both"] = n == 2; s["zabs"] = np.abs(zs) / np.sqrt(np.maximum(n, 1)); s = s[n > 0].sort_values(["both", "zabs"], ascending=False)
    if s.empty: return None
    r = s.iloc[0]; return dict(index=r.name, name=r["nm"], level=r["level"], mode=r["mode"], eS=r["eS"], pS=r["pS"], eM=r["eM"], pM=r["pM"], key_SM=r["key_SM"], key_MT=r["key_MT"])


# pairs in which the enzyme CONSUMES the metabolite: the expected sign is not reliable (Benedetti 2023: ASS1 and citrulline are positively concordant across tumors), so they are not shown in the figure
SUBSTRATE_PAIRS = {("NAMPT", r"^nicotinamide$"), ("PNP", r"^inosine$"), ("ASS1", r"^(L-)?citrulline$"), ("ASPG", r"^(L-)?asparagine$"), ("ARG2", r"^(L-)?arginine$"), ("ODC1", r"^(ornithine|L-ornithine)$"), ("CPT1A", r"carnitine$"), ("LPCAT1", r"^LysoPC")}


def pair_table(R, code2type, UNI, names, tS, tM, pairs=None):
    """Gene-metabolite pairs. R: genes x models (log2 TPM + 1, atlas model codes). Glioblastoma models = type Brain; comparison = every other atlas model with a transcriptome. gene_delta = median of the glioblastoma
    models minus the median of the others; a pair is concordant when |gene_delta| >= 1 log2, every glioblastoma model lies on the same side of the median of the others, and the direction times the expected sign
    equals the direction of the metabolite effect (mean of SM and MT). kind = product (the enzyme or transporter supplies the metabolite) or substrate (it consumes it)."""
    pairs = pairs or PAIRS; types = pd.Series({c: code2type.get(c, "?") for c in R.columns}); gc = [c for c in R.columns if types[c] == "Brain"]; oth = [c for c in R.columns if types[c] != "Brain"]; rows = []
    for gene, rx, sign, why in pairs:
        if gene not in R.index: continue
        v = R.loc[gene]; f = find_compound(UNI, names, rx, tS, tM)
        if f is None: continue
        gv = v[gc]; om = float(v[oth].median()); d = float(gv.median() - om); effs = [e for e in (f["eS"], f["eM"]) if np.isfinite(e)]; me = float(np.mean(effs)); same = all(np.sign(e) == np.sign(effs[0]) for e in effs)
        rows.append(dict(gene=gene, metabolite=f["name"], level=f["level"], expected=sign, why=why, kind="substrate" if (gene, rx) in SUBSTRATE_PAIRS else "product", n_gbm=len(gc), n_others=len(oth), gbm=float(gv.median()),
                         gbm_values=tuple(float(x) for x in gv.values), others_median=om, others_min=float(v[oth].min()), others_max=float(v[oth].max()), gene_delta=d, beyond_range=bool(gv.median() > v[oth].max() or gv.median() < v[oth].min()),
                         gbm_same_side=bool(all(np.sign(x - om) == np.sign(d) for x in gv.values)), met_effect_SM=f["eS"], met_p_SM=f["pS"], met_effect_MT=f["eM"], met_p_MT=f["pM"], met_effect=me, same_sign_campaigns=same,
                         concordant=bool(np.sign(d) * sign == np.sign(me)) and abs(d) >= 1.0 and bool(all(np.sign(x - om) == np.sign(d) for x in gv.values))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- pooled analysis and calibration of the pathway claims
def pooled_brain(UNI, D, n_perm=300, seed=11):
    """Glioblastoma as ONE group over both campaigns: the harmonized Brain analysis of notebook 02 (stratified by campaign, inverse-variance weights, joint permutation null). Returns (table, null calls)."""
    res = {c: {"Brain": {"models": groups(D[c]["info"], c)[0]}} for c in D}; tab, null, _ = am.meta_brain(UNI, D, res, n_perm=n_perm, seed=seed); return tab, null


def pooled_mummichog(UNI, META, out_dir):
    """Mummichog on the pooled evidence of every compound of the universe (pooled effect and Stouffer p). Needs atlas_mcg; one run per polarity and direction."""
    import atlas_mcg as mcg
    from pathlib import Path
    rt = UNI["rt_SM"].fillna(UNI["rt_MT"]); F = pd.DataFrame({"key": UNI.index.astype(str), "mz": UNI["mz"].values, "rtime": rt.values, "mode": UNI["mode"].values, "effect": META["effect"].values, "p": META["p"].values}).dropna(subset=["effect", "p", "mz", "rtime"])
    F["polarity"] = np.where(F["mode"].str.endswith("neg"), "negative", "positive"); rows = []
    for pol in ("positive", "negative"):
        for direc, sign in (("up", 1), ("down", -1)):
            d = mcg.build_input(F, pol, sign); tables = mcg.run(Path(out_dir) / f"POOLED_{pol}_brain_{direc}", d, pol)
            if tables is None: continue
            r = mcg.read(tables, d); rows.append(r[r["overlap_size"] >= cfg.MCG_MIN_OVERLAP].assign(polarity=pol, direction=direc))
    return pd.concat(rows, ignore_index=True)


def calibration_draw(D, PTS, it, out_dir, seed0=2000):
    """One random label set in BOTH campaigns (same group sizes as the real glioblastoma groups) pushed through the per-campaign mummichog pipeline. Returns the number of pathways with p < 0.05 per campaign
    and the number of pathways replicated in both campaigns (p < 0.05, same direction); this is the chance level of the replicated-pathway count of the real labels."""
    import atlas_mcg as mcg
    from pathlib import Path
    rng = np.random.default_rng(seed0 + it); res = {}
    for k in ("SM", "MT"):
        M = D[k]["M"]; Mv = M.to_numpy(float); g0, r0 = groups(D[k]["info"], k); pool = [M.index.get_loc(m) for m in g0 + r0]; g = list(rng.choice(pool, len(g0), replace=False)); r = [i for i in pool if i not in g]
        st = am.stats_A(Mv, g, r); pt = PTS[k].set_index("key").loc[M.columns]
        F = pd.DataFrame({"key": M.columns, "mz": pt["mz"].values, "rtime": pt["rtime"].values, "mode": pt["mode"].values, "effect": st["eff"], "p": st["p"]}); F["polarity"] = np.where(F["mode"].str.endswith("neg"), "negative", "positive"); rows = []
        for pol in ("positive", "negative"):
            for direc, sign in (("up", 1), ("down", -1)):
                d = mcg.build_input(F, pol, sign); tables = mcg.run(Path(out_dir) / f"C2_{it}_{k}_{pol}_{direc}", d, pol)
                if tables is None: continue
                t = mcg.read(tables, d); rows.append(t[t["overlap_size"] >= cfg.MCG_MIN_OVERLAP].assign(direction=direc))
        res[k] = pd.concat(rows).sort_values("p").drop_duplicates(["direction", "pathway"]).set_index(["direction", "pathway"])["p"]
    both = pd.concat([res["SM"].rename("SM"), res["MT"].rename("MT")], axis=1).dropna(); rep = both[(both["SM"] < 0.05) & (both["MT"] < 0.05)]
    return dict(draw=it, sig_SM=int((res["SM"] < 0.05).sum()), sig_MT=int((res["MT"] < 0.05).sum()), tested_both=len(both), replicated=len(rep))


# ------------------------------------------------------------------------------ pooled pathway test (label permutations, mummichog's human_mfn pathway sets)
def mfn_sets(UNI, ppm=5.0, min_n=3):
    """Pathway sets of the human_mfn model of mummichog on the whole compound universe: a compound belongs to a pathway when its neutral mass (khipu, per campaign) matches a model compound of that pathway within
    ppm. Returns ({pathway: array of UNI positions}, number of universe compounds with a candidate). Mummichog itself adds adduct logic and permutes features; this set definition is used with label permutations."""
    from mummichog import JSON_metabolicModels as J
    import atlas_origin as ao
    m = J.metabolicModels["human_model_mfn"]; c2p = m["cpd2pathways"]; dm = m["dict_cpds_mass"]
    ids = [c for c in c2p if c in dm and float(dm[c]) > 0]; mass = np.array([float(dm[c]) for c in ids]); o = np.argsort(mass); mass = mass[o]; ids = [ids[i] for i in o]
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]
    neutral = np.where(UNI["key_SM"].notna(), UNI["key_SM"].map(nm), UNI["key_MT"].map(nm)).astype(float); sets = {}; n_c = 0
    for j, x in enumerate(neutral):
        if not np.isfinite(x): continue
        tol = x * ppm * 1e-6; a, b = np.searchsorted(mass, x - tol), np.searchsorted(mass, x + tol)
        if b > a: n_c += 1
        for i in range(a, b):
            for p_ in c2p[ids[i]]: sets.setdefault(p_, set()).add(j)
    return {p_: np.array(sorted(v)) for p_, v in sets.items() if len(v) >= min_n}, n_c


def pooled_pathway_test(UNI, D, sets, n_perm=2000, seed=21):
    """Pathway statistic = mean pooled signed z (Stouffer over the campaigns that measured the compound; sign = direction of the pooled effect; positive = higher in glioblastoma) of the member compounds.
    Null = the same statistic under random labels permuted in BOTH campaigns at once (same group sizes). Returns a table with the observed mean z, the empirical two-sided p and the BH q."""
    from scipy import sparse
    from scipy.stats import norm
    rng = np.random.default_rng(seed); camps = list(D); spec = {}
    for c in camps:
        M = D[c]["M"]; g0, r0 = groups(D[c]["info"], c); idx = {m: i for i, m in enumerate(M.index)}; spec[c] = dict(Mv=M.to_numpy(float), pool=[idx[m] for m in g0 + r0], k=len(g0), g=[idx[m] for m in g0], pos=am._pos(UNI, M, f"key_{c}"))
    def zvec(draw):
        E, S, L, P = [], [], [], []
        for c in camps:
            sp = spec[c]; g, r = draw[c]; st = am.stats_A(sp["Mv"], g, r); E.append(am._map(st["eff"], sp["pos"])); S.append(am._map(st["se"], sp["pos"])); L.append(am._map(st["lomo"], sp["pos"], fill=1.0).astype(bool)); P.append(am._map(st["p"], sp["pos"]))
        r_ = am.combine_campaigns(np.vstack(E), np.vstack(S), np.vstack(L), np.vstack(P)); return np.sign(r_["eff"]) * norm.isf(np.clip(r_["p"], 1e-300, 1) / 2)
    names = list(sets); rows, cols = [], []
    for i, p_ in enumerate(names): rows += [i] * len(sets[p_]); cols += list(sets[p_])
    S_ = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(names), len(UNI)))
    def stat(z):
        f = np.isfinite(z); num = S_ @ np.where(f, z, 0.0); den = S_ @ f.astype(float); return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    obs = stat(zvec({c: (spec[c]["g"], [i for i in spec[c]["pool"] if i not in spec[c]["g"]]) for c in camps})); null = []
    for _ in range(n_perm):
        dr = {}
        for c in camps:
            sp = spec[c]; g = list(rng.choice(sp["pool"], sp["k"], replace=False)); dr[c] = (g, [i for i in sp["pool"] if i not in g])
        null.append(stat(zvec(dr)))
    null = np.array(null); p = (1 + (np.abs(null) >= np.abs(obs)[None, :] - 1e-12).sum(0)) / (1 + n_perm)
    out = pd.DataFrame({"pathway": names, "n": [len(sets[x]) for x in names], "mean_z": obs, "p": p}); out["q"] = am.bh(out["p"].to_numpy()); out["null_sd"] = null.std(0); out.attrs["null"] = null; return out


def pathway_excess(R, alpha=0.05):
    """Global test: how many pathways reach p < alpha under the observed labels compared with random labels. Every null draw gets its own empirical p values (against the other null draws); the number of pathways below
    alpha in a null draw gives the null distribution of the count. Returns (observed count, null median, null 95th percentile, empirical p)."""
    null = R.attrs["null"]; A = np.abs(null); n = len(null); cnt = []
    for i in range(n):
        others = np.delete(A, i, axis=0); p_i = (1 + (others >= A[i][None, :]).sum(0)) / (1 + len(others)); cnt.append(int((p_i < alpha).sum()))
    obs = int((R["p"] < alpha).sum()); cnt = np.array(cnt); return obs, float(np.median(cnt)), float(np.percentile(cnt, 95)), (1 + int((cnt >= obs).sum())) / (1 + n), cnt


# ------------------------------------------------------------------------------------------------- cross-validated glioblastoma score of every model
def loo_scores(UNI, D, n_min_calls=5):
    """Leave-one-model-out: for each model, the pooled analysis is redone WITHOUT that model; its calls (q < Q_CALL, |log2| >= EFFECT_MIN) define a score = mean over the calls of sign(effect) x z, where z is the model's value
    minus the mean of the other models of its campaign divided by their SD. Out-of-sample by construction: a glioblastoma model scores high only if the signature learned on the other models fits it."""
    import copy
    rows = []; excl = {m for m, t in cfg.EXCLUDE_FROM_TYPE_TESTS.items() if t == "Brain"}
    for c in D:
        for h in D[c]["M"].index:
            if h in excl: continue
            D2 = {k: dict(M=D[k]["M"].drop(index=h) if k == c else D[k]["M"], info=D[k]["info"].drop(index=h) if k == c else D[k]["info"]) for k in D}
            res = {k: {"Brain": {"models": groups(D2[k]["info"], k)[0]}} for k in D2}; tab, _, _ = am.meta_brain(UNI, D2, res, n_perm=0); calls = tab[tab["call"]]
            M = D[c]["M"]; oth = M.drop(index=[h] + [m for m in M.index if m in excl]); key = UNI.loc[calls.index, f"key_{c}"]; ok = key.notna() & key.isin(M.columns); calls = calls[ok.to_numpy()]; key = key[ok]
            mu = oth[key].mean(); sd = oth[key].std(); z = (M.loc[h, key] - mu) / sd; sc = (np.sign(calls["effect"].to_numpy()) * z.to_numpy())
            rows.append(dict(model=h, campaign=c, type=D[c]["info"].loc[h, "cancer_type_plot"], n_calls=int(np.isfinite(sc).sum()), score=float(np.nanmean(sc)) if np.isfinite(sc).sum() >= n_min_calls else np.nan))
    return pd.DataFrame(rows)


def auc(scores, is_gbm):
    from scipy.stats import mannwhitneyu
    a = np.asarray(scores)[np.asarray(is_gbm)]; b = np.asarray(scores)[~np.asarray(is_gbm)]; a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    u = mannwhitneyu(a, b, alternative="greater"); return float(u.statistic / (len(a) * len(b))), float(u.pvalue)


def find_compound_pooled(UNI, names, regex, META, levels=("L1a", "L1b", "L2", "L3/4")):
    """Best supported named compound matching a regex in the pooled analysis (measured in both campaigns first, then the smallest pooled p)."""
    u = UNI.assign(nm=names).join(META[["effect", "p", "n_campaigns"]]); s = u[u["nm"].str.contains(regex, case=False, regex=True) & u["level"].isin(levels) & u["effect"].notna()]
    if s.empty: return None
    s = s.sort_values(["n_campaigns", "p"], ascending=[False, True]); r = s.iloc[0]; return dict(index=r.name, name=r["nm"], level=r["level"], effect=float(r["effect"]), p=float(r["p"]), n_campaigns=int(r["n_campaigns"]))


def pair_table_pooled(R, code2type, UNI, names, META, pairs=None):
    """Gene-metabolite pairs with the POOLED glioblastoma effect of the metabolite. R: genes x transcriptome models; glioblastoma models = type Brain, comparison = every other model. gene_delta = median of the glioblastoma
    models minus the median of the others; rna_p = Mann-Whitney test of glioblastoma against the others; the others are summarized by their 5-95th percentile band. A pair is concordant when |gene_delta| >= 1 log2, every
    glioblastoma model is on the same side of the median of the others, rna_p < 0.05 and direction x expected sign equals the direction of the pooled metabolite effect. kind = product or substrate."""
    from scipy.stats import mannwhitneyu
    pairs = pairs or PAIRS; types = pd.Series({c: code2type.get(c, "other") for c in R.columns}); gc = [c for c in R.columns if types[c] == "Brain"]; oth = [c for c in R.columns if types[c] != "Brain"]; rows = []
    for gene, rx, sign, why in pairs:
        if gene not in R.index: continue
        v = R.loc[gene]; f = find_compound_pooled(UNI, names, rx, META)
        if f is None: continue
        gv = v[gc]; ov = v[oth]; om = float(ov.median()); d = float(gv.median() - om); side = bool(all(np.sign(x - om) == np.sign(d) for x in gv.values)); rp = float(mannwhitneyu(gv, ov, alternative="two-sided").pvalue) if len(gv) >= 1 and len(ov) >= 3 else np.nan
        lo, hi = float(ov.quantile(0.05)), float(ov.quantile(0.95))
        rows.append(dict(gene=gene, metabolite=f["name"], level=f["level"], expected=sign, why=why, kind="substrate" if (gene, rx) in SUBSTRATE_PAIRS else "product", n_gbm=len(gc), n_others=len(oth), gbm=float(gv.median()), gbm_values=tuple(float(x) for x in gv.values),
                         others_median=om, others_lo=lo, others_hi=hi, others_min=float(ov.min()), others_max=float(ov.max()), gene_delta=d, outside_band=bool(gv.median() > hi or gv.median() < lo), gbm_same_side=side, rna_p=rp,
                         met_effect=f["effect"], met_p=f["p"], n_campaigns=f["n_campaigns"], concordant=bool(np.sign(d) * sign == np.sign(f["effect"])) and abs(d) >= 1.0 and side and (np.isfinite(rp) and rp < 0.05)))
    return pd.DataFrame(rows)


# ================================================================================== transcriptome matrix, glioma identity and the network-wide supply test
def load_rna_matrix(dirs, max_passage=2, cache_file=None):
    """All genes of every transcriptome model: log2(TPM + 1) averaged over the samples of a model (passage <= max_passage), genes indexed by Ensembl id (the Human-GEM gene id). Returns (genes x models, Series
    Ensembl id -> gene symbol, table of the samples used). Cached when cache_file is given (the cache is rebuilt when the number or sizes of the files change)."""
    import os, pickle
    T = rna_files_table(dirs)
    if T.empty: return pd.DataFrame(), pd.Series(dtype=str), T
    T = T.dropna(subset=["code"]); T = T[T["passage"].isna() | (T["passage"] <= max_passage)].copy(); fp = (len(T), int(sum(os.path.getsize(f) for f in T["file"])), max_passage)
    if cache_file is not None and os.path.exists(cache_file):
        d = pickle.load(open(cache_file, "rb"))
        if d["fp"] == fp: return d["R"], d["sym"], T.assign(n_model=T.groupby("code")["stem"].transform("size"))
    per, sym = {}, {}
    for r in T.itertuples():
        t = pd.read_csv(r.file, sep="\t", usecols=["gene_symbol", "ensembl_gene_id", "tpm"]).drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")
        sym.update(t["gene_symbol"].to_dict()); per.setdefault(r.code, []).append(np.log2(t["tpm"].astype(float) + 1.0))
    R = pd.DataFrame({c: pd.concat(v, axis=1).mean(axis=1) for c, v in per.items()}); sym = pd.Series(sym)
    if cache_file is not None: pickle.dump(dict(fp=fp, R=R, sym=sym), open(cache_file, "wb"))
    return R, sym, T.assign(n_model=T.groupby("code")["stem"].transform("size"))


def glioma_identity(R, sym, brain_codes, gfap_min=4.0, olig2_min=2.0, force_include=(), force_exclude=()):
    """Identity check of the brain-tumor samples: GFAP or OLIG2 expressed well above the other tumors (log2 TPM + 1 >= gfap_min or olig2_min). The sdrf only says organ = Brain. Returns a table with PASS / FAIL;
    force_include / force_exclude override the rule."""
    s2e = {v: k for k, v in sym.items()}; rows = []
    for c in brain_codes:
        r = dict(code=c)
        for g in ("GFAP", "OLIG2", "SOX2", "CDKN2A", "EGFR"):
            r[g] = float(R.loc[s2e[g], c]) if g in s2e and s2e[g] in R.index else np.nan
        ok = (r["GFAP"] >= gfap_min) or (r["OLIG2"] >= olig2_min); ok = (c in force_include) or (ok and c not in force_exclude); r["glioma_like"] = bool(ok); rows.append(r)
    return pd.DataFrame(rows).set_index("code")


def gem_network(yml_path, cache_dir=None):
    """Directional reactions of Human-GEM with genes: list of dicts (id, genes = Ensembl ids, prod = metabolite keys made, cons = keys consumed). Metabolites are collapsed over compartments with the same key as
    gem_pathways (name|formula). Reversible reactions (lower bound < 0 < upper bound) have no direction and are dropped; a metabolite that appears on both sides of a reaction (transport) is ignored in it."""
    import json, re, yaml
    from pathlib import Path
    import gem_pathways as gp
    cache = Path(cache_dir) / "gem_network.json" if cache_dir else None
    if cache is not None and cache.is_file(): return json.load(open(cache))
    Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader); top = gp._omap(yaml.load(open(yml_path), Loader=Loader)); top = {k: v for item in top for k, v in item.items()} if isinstance(top, list) else top
    key_of = {m["id"]: f"{m.get('name')}|{m.get('formula')}" for m in top["metabolites"]}; out = []
    for r in top["reactions"]:
        genes = re.findall(r"ENSG\d+", str(r.get("gene_reaction_rule") or ""))
        if not genes: continue
        lb, ub = float(r.get("lower_bound", 0) or 0), float(r.get("upper_bound", 0) or 0)
        if lb >= 0 and ub > 0: sign = 1
        elif ub <= 0 and lb < 0: sign = -1
        else: continue
        subs, prods = set(), set()
        for mid, c in (r.get("metabolites") or {}).items():
            (prods if c * sign > 0 else subs).add(key_of.get(mid))
        both = subs & prods; out.append(dict(id=r["id"], genes=sorted(set(genes)), prod=sorted(k for k in prods - both if k), cons=sorted(k for k in subs - both if k)))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(cache, "w"))
    return out


def supply_matrix(net, gene_index, deg_max=25):
    """Sparse matrix A (metabolite keys x genes): A @ z = supply score of every metabolite = mean z of the genes of the reactions that MAKE it minus mean z of the genes of the reactions that CONSUME it (each reaction
    counts once, its genes averaged). Hub metabolites (more than deg_max reactions: water, ATP, NADH, CoA, ...) and metabolites without a gene-associated reaction are left out."""
    from scipy import sparse
    from collections import defaultdict
    gidx = {g: i for i, g in enumerate(gene_index)}; P, Cn = defaultdict(list), defaultdict(list)
    for i, r in enumerate(net):
        gi = [gidx[g] for g in r["genes"] if g in gidx]
        if not gi: continue
        for k in r["prod"]: P[k].append(gi)
        for k in r["cons"]: Cn[k].append(gi)
    keys = [k for k in set(P) | set(Cn) if 1 <= len(P[k]) + len(Cn[k]) <= deg_max]; rows, cols, vals = [], [], []
    for a, k in enumerate(keys):
        for lst, sg in ((P[k], 1.0), (Cn[k], -1.0)):
            for gi in lst:
                for g in gi: rows.append(a); cols.append(g); vals.append(sg / (len(lst) * len(gi)))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(keys), len(gene_index))), keys


def gene_z(Rv, is_g, is_o, expressed):
    """Effect size of every gene: (mean of the glioblastoma samples - mean of the others) / SD of the others (floor 0.5), clipped to +-5; genes that are not expressed (mean log2 TPM + 1 < 1 over all samples) get 0."""
    mg = Rv[:, is_g].mean(1); mo = Rv[:, is_o].mean(1); sd = np.maximum(Rv[:, is_o].std(1, ddof=1), 0.5); z = np.clip((mg - mo) / sd, -5, 5); z[~expressed] = 0.0; return z


def supply_test(UNI, META, names, mets, A, keys, R, gcodes, ocodes, ppm=5.0, max_cand=5, n_perm=1000, seed=7, min_expr=1.0, levels=None):
    """Network-wide test of transcripts against metabolites. Every compound of the universe is matched to Human-GEM metabolites by neutral mass (5 ppm; when the compound has a name, to the candidates with the same
    canonical name if there are any; compounds with more than max_cand candidates are dropped); its supply score = mean over its candidates. Statistic = Spearman rho between the supply score and the pooled
    glioblastoma effect of the metabolite. Null: the glioblastoma label of the transcriptomes is permuted (random sets of the same size among all brain and other samples), the metabolite effects stay fixed.
    levels = evidence levels kept (None = every compound with a mass match). Returns (table per compound, observed rho, null rho, helper dict)."""
    from scipy import sparse
    from scipy.stats import spearmanr
    import atlas_origin as ao, gem_pathways as gp, atlas_ext as ex
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]
    neutral = np.where(UNI["key_SM"].notna(), UNI["key_SM"].map(nm), UNI["key_MT"].map(nm)).astype(float); cands = gp.match_masses(neutral, mets, ppm); mkey = mets["key"].to_numpy(); mname = mets["name"].astype(str).map(ex.canon).to_numpy()
    syn = ex.atlas_synonyms(UNI).groupby("u")["k"].apply(set).to_dict(); kpos = {k: i for i, k in enumerate(keys)}; rows, cols, vals, comp = [], [], [], []
    for j, (u, cl) in enumerate(zip(UNI.index, cands)):
        if not cl or len(cl) > 40 or not np.isfinite(META.at[u, "effect"]): continue
        if levels is not None and UNI.at[u, "level"] not in levels: continue
        if u in syn:
            same = [i for i in cl if mname[i] in syn[u]]; cl = same if same else cl
        ks = sorted({kpos[mkey[i]] for i in cl if mkey[i] in kpos})
        if not ks or len(ks) > max_cand: continue
        for k in ks: rows.append(len(comp)); cols.append(k); vals.append(1.0 / len(ks))
        comp.append(u)
    B = sparse.csr_matrix((vals, (rows, cols)), shape=(len(comp), len(keys))); BA = B @ A; Rv = R.to_numpy(float); allc = list(gcodes) + list(ocodes); Rv = R[allc].to_numpy(float); is_g = np.arange(len(allc)) < len(gcodes); expressed = Rv.mean(1) >= min_expr
    eff = META.loc[comp, "effect"].to_numpy(float); z0 = gene_z(Rv, is_g, ~is_g, expressed); S0 = BA @ z0; ok = np.abs(S0) > 1e-9; rho0 = float(spearmanr(S0[ok], eff[ok])[0]); rng = np.random.default_rng(seed); null = []
    for _ in range(n_perm):
        g = np.zeros(len(allc), bool); g[rng.choice(len(allc), len(gcodes), replace=False)] = True; S = BA @ gene_z(Rv, g, ~g, expressed); okk = np.abs(S) > 1e-9; null.append(float(spearmanr(S[okk], eff[okk])[0]) if okk.sum() > 10 else np.nan)
    out = pd.DataFrame({"u": comp, "name": names.loc[comp].to_numpy(), "supply": S0, "effect": eff, "p": META.loc[comp, "p"].to_numpy(float)}).set_index("u")
    return out[ok], rho0, np.array(null), dict(BA=BA, z=z0, comp=comp, genes=list(R.index), n_cand=len(comp))


def top_gene(helper, u, sym, n=1):
    """Symbol(s) of the gene(s) that contribute most to the supply score of compound u."""
    i = helper["comp"].index(u); row = helper["BA"][i].toarray().ravel() * helper["z"]
    if not np.any(np.abs(row) > 1e-9): return ["(no expressed gene)"]                                   # the supply score is 0: no gene of the network is expressed, there is no transcript evidence
    o = np.argsort(-np.abs(row))[:n]; return [str(sym.get(helper["genes"][k], helper["genes"][k])) for k in o]


def sample_supply(helper, R, gcodes, ocodes, min_expr=1.0):
    """Supply score of every metabolite in every transcriptome sample: the gene z scores are computed against the mean and SD of the OTHER tumors (floor 0.5, clipped to +-5, genes with mean log2 TPM + 1 < min_expr get 0)
    and pushed through the Human-GEM supply matrix (helper['BA'], made by supply_test). Returns (metabolites x brain-tumor samples, metabolites x other tumors) as DataFrames indexed by the universe index."""
    allc = list(gcodes) + list(ocodes); Rv = R[allc].to_numpy(float); expressed = Rv.mean(1) >= min_expr; o = Rv[:, len(gcodes):]; mu = o.mean(1); sd = np.maximum(o.std(1, ddof=1), 0.5)
    Z = np.clip((Rv - mu[:, None]) / sd[:, None], -5, 5); Z[~expressed, :] = 0.0; S = np.asarray(helper["BA"] @ Z); comp = helper["comp"]
    return pd.DataFrame(S[:, :len(gcodes)], index=comp, columns=list(gcodes)), pd.DataFrame(S[:, len(gcodes):], index=comp, columns=list(ocodes))
