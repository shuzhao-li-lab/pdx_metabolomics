"""Integrative map of all PDX models (Figure 5): metadata of the 41 models, the model x compound matrix on the compounds common to both datasets (SM and MT), PCA / UMAP / t-SNE with 1-5 dimensions, and a cross-validated
score of how well each embedding separates the tumor types."""
import re
import numpy as np, pandas as pd
from scipy import stats


def build_metadata(design_xlsx, sample_info_xlsx):
    """One row per model (index = model_id as in the atlas, e.g. TM00165_CN0446). Columns: dataset (SM / MT), tumor_type (Colon and Rectum merged to Colorectal; the Brain-site embryonal rhabdomyosarcoma TM00360_SA0082 is its own type), sex, age (MT only),
    site (SM sample_site; MT specimen site), origin (primary / metastatic / recurrent), histology, grade (MT only), passages, mice, tumors."""
    sm = pd.read_excel(design_xlsx, sheet_name="SM_models"); mt = pd.read_excel(design_xlsx, sheet_name="MT_models"); si = pd.read_excel(sample_info_xlsx, header=2)
    si = si[si["Model ID"].astype(str).str.match(r"^TM\d{5}$")].copy(); si["code"] = si["Model ID"].astype(str); out = []
    for r in sm.itertuples():
        t = {"Colon": "Colorectal", "Rectum": "Colorectal"}.get(r.cancer_type, r.cancer_type); hist = None if pd.isna(r.histology) else str(r.histology)
        if r.model_id == "TM00360_SA0082": t = "Rhabdomyosarcoma"
        elif t == "Brain": t = "Glioblastoma"
        out.append(dict(model_id=r.model_id, dataset="SM", tumor_type=t, sex=r.patient_sex, age=np.nan, site=r.sample_site, origin="metastatic" if str(r.metastatic).lower() == "yes" else "primary", histology=hist or ("glioblastoma" if t == "Glioblastoma" else None), grade=None, passages=r.passages, mice=int(r.mice), tumors=int(r.tumors)))
    for r in mt.itertuples():
        code = r.model_id.split("_")[0]; s = si[si["code"] == code]; s = s.iloc[0] if len(s) else None; tt = "Glioblastoma" if r.tissue == "Brain" else r.tissue
        origin = None if s is None else ("recurrent" if "recurrent" in str(s["Tumor Type"]).lower() else "primary")
        out.append(dict(model_id=r.model_id, dataset="MT", tumor_type=tt, sex=None if s is None else s["Gender"], age=np.nan if s is None else float(s["Age"]), site=None if s is None else s["Specimen Site"], origin=origin,
                        histology=None if s is None else s["Clinical Diagnosis"], grade=None if s is None or pd.isna(s["Grades"]) else str(s["Grades"]).replace("Grade:", ""), passages=r.passages, mice=int(r.mice), tumors=int(r.tumors)))
    return pd.DataFrame(out).set_index("model_id")


def prepare_matrix(X, ds, max_missing=0.2, anchor=None):
    """X: models x compounds (log2 model means, NaN = not detected in the model). Keeps compounds with at most max_missing missing in BOTH datasets; imputes the rest with (minimum of the compound in its dataset - 1) on the log2 scale;
    optionally aligns the datasets with an anchor (a boolean Series over models, e.g. the glioblastoma models, present in both datasets): per compound, the median of the anchor models of each dataset is moved to the mean of the two
    (assumes the dataset offset is the same for all tumor types). Returns the z-scored matrix (columns standardized over the models) and the kept compounds."""
    ds = np.asarray(ds); miss_s = X[ds == "SM"].isna().mean(); miss_m = X[ds == "MT"].isna().mean(); keep = (miss_s <= max_missing) & (miss_m <= max_missing); Y = X.loc[:, keep].copy()
    for d in ("SM", "MT"):
        idx = ds == d; sub = Y.loc[idx]; fill = sub.min() - 1.0; Y.loc[idx] = sub.fillna(fill)
    if anchor is not None:
        a = np.asarray(anchor, bool); ms = Y[(ds == "SM") & a].median(); mm = Y[(ds == "MT") & a].median(); tgt = (ms + mm) / 2
        Y.loc[ds == "SM"] = Y[ds == "SM"] - (ms - tgt); Y.loc[ds == "MT"] = Y[ds == "MT"] - (mm - tgt)
    Z = (Y - Y.mean()) / Y.std(ddof=1).replace(0, 1.0); return Z, list(Y.columns)


def embed(Z, method, n_dims, seed=0, n_neighbors=6, perplexity=8):
    """Coordinates (models x n_dims) of the z-scored matrix: pca (nested: the first d components), umap or tsne (separate embedding for every d; t-SNE with more than 3 dimensions uses the exact method)."""
    A = np.asarray(Z, float)
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=n_dims, random_state=seed).fit_transform(A)
    if method == "umap":
        import umap
        return umap.UMAP(n_components=n_dims, n_neighbors=n_neighbors, min_dist=0.25, random_state=seed, n_jobs=1).fit_transform(A)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=n_dims, perplexity=perplexity, init="pca" if n_dims <= A.shape[1] else "random", random_state=seed, method="exact" if n_dims > 3 else "barnes_hut", learning_rate="auto").fit_transform(A)
    raise ValueError(method)


def loo_knn(C, labels, k=3, min_group=3):
    """Leave-one-model-out k-nearest-neighbor prediction of the tumor type from the coordinates C, among the types with at least min_group models. Returns (accuracy, balanced accuracy, predictions Series)."""
    lab = pd.Series(labels); ok = lab.map(lab.value_counts()) >= min_group; idx = np.where(ok.to_numpy())[0]; Cc = np.asarray(C)[idx]; yy = lab.iloc[idx].to_numpy(); pred = []
    for i in range(len(idx)):
        d = np.linalg.norm(Cc - Cc[i], axis=1); d[i] = np.inf; nn = np.argsort(d)[:k]; vals, cnt = np.unique(yy[nn], return_counts=True); best = vals[cnt == cnt.max()]
        pred.append(best[0] if len(best) == 1 else yy[nn[np.argmin(d[nn])]] if yy[nn[np.argmin(d[nn])]] in best else best[0])
    pred = np.array(pred); acc = float((pred == yy).mean()); bal = float(np.mean([(pred[yy == t] == t).mean() for t in np.unique(yy)])); return acc, bal, pd.Series(pred, index=lab.index[idx])


def silhouette_type(C, labels, min_group=3):
    from sklearn.metrics import silhouette_score
    lab = pd.Series(labels); ok = (lab.map(lab.value_counts()) >= min_group).to_numpy(); return float(silhouette_score(np.asarray(C)[ok], lab[ok].to_numpy()))


def prepare_centered(X, ds, anchor=None, max_missing=0.2, n_top=300):
    """Matrix of the map: compounds with at most max_missing missing in BOTH datasets; missing values filled with (minimum of the compound in its dataset - 1) on the log2 scale; datasets aligned by the anchor models (glioblastoma, present in both)
    when given; columns centered over the models and NOT scaled, so a compound weighs in proportion to how much it varies (z scoring gives every noisy compound the same weight and hides the tumor-type signal). Returns (centered matrix of all
    kept compounds, list of the n_top compounds with the largest variance (label-free selection))."""
    ds = np.asarray(ds); ms_ = X[ds == "SM"].isna().mean(); mm_ = X[ds == "MT"].isna().mean(); keep = (ms_ <= max_missing) & (mm_ <= max_missing); Y = X.loc[:, keep].copy()
    for d in ("SM", "MT"):
        i = ds == d; Y.loc[i] = Y.loc[i].fillna(Y.loc[i].min() - 1.0)
    if anchor is not None:
        a = np.asarray(anchor, bool); m1 = Y[(ds == "SM") & a].median(); m2 = Y[(ds == "MT") & a].median(); tg = (m1 + m2) / 2; Y.loc[ds == "SM"] = Y[ds == "SM"] - (m1 - tg); Y.loc[ds == "MT"] = Y[ds == "MT"] - (m2 - tg)
    Yc = Y - Y.mean(); return Yc, list(Yc.var().sort_values(ascending=False).index[:n_top])


MARKERS = ["o", "s", "^", "v", "D", "P", "X", "*", "<", ">", "h", "p", "H", "d"]


def model_markers(MD):
    """A marker shape for every model that is unique inside its tumor type (the color gives the type)."""
    out = {}
    for t, g in MD.groupby("tumor_type"):
        for i, m in enumerate(g.index): out[m] = MARKERS[i % len(MARKERS)]
    return out


def axis_correlations(Y, coord, names, levels=None, exclude_regex=None, top=10):
    """Spearman correlation of every compound (columns of Y, over the models) with an axis of the map; the top positive and top negative NAMED compounds (names Series indexed like Y's columns; same lipid or compound counted once)."""
    import atlas_ext as ex
    r = pd.Series({c: stats.spearmanr(Y[c], coord)[0] for c in Y.columns}); df = pd.DataFrame({"rho": r, "name": names.reindex(r.index)}).dropna(subset=["name"])
    df = df[~df["name"].astype(str).str.startswith("unannotated")]
    if levels is not None: df = df[df.index.isin(levels)]
    if exclude_regex is not None: df = df[~df["name"].astype(str).str.contains(exclude_regex, case=False, regex=True)]
    df["dk"] = [("L",) + ex.lipkey(n) if ex.lipkey(n) is not None else ("N", ex.canon(n)) for n in df["name"]]; df = df.reindex(df["rho"].abs().sort_values(ascending=False).index).drop_duplicates("dk")
    return df[df["rho"] > 0].sort_values("rho", ascending=False).head(top), df[df["rho"] < 0].sort_values("rho").head(top)


def evaluate_grid(Z, lab, ds, gbm, methods=("pca", "umap", "tsne"), dims=(1, 2, 3, 4, 5), seeds=3, n_perm=60, seed0=0):
    """Cross-validated separation of the tumor types by every embedding: leave-one-model-out 3-nearest-neighbor accuracy (types with >= 3 models), balanced accuracy, silhouette, accuracy inside SM and inside MT, the dataset leak
    (accuracy of predicting the dataset among the glioblastoma models: chance level when the datasets are aligned) and a label-permutation p of the accuracy. PCA is deterministic; UMAP and t-SNE are averaged over seeds."""
    rng = np.random.default_rng(seed0); lab = np.asarray(lab); ds = np.asarray(ds); gbm = np.asarray(gbm, bool); rows = []
    for method in methods:
        for d in dims:
            ss = (seed0,) if method == "pca" else tuple(range(seed0, seed0 + seeds)); acc, bal, sil, a_sm, a_mt, leak, pv = [], [], [], [], [], [], []
            for s in ss:
                C = embed(Z, method, d, seed=s); a, b, _ = loo_knn(C, lab, 3); acc.append(a); bal.append(b); sil.append(silhouette_type(C, lab)); a_sm.append(loo_knn(C[ds == "SM"], lab[ds == "SM"], 3)[0]); a_mt.append(loo_knn(C[ds == "MT"], lab[ds == "MT"], 3)[0]); leak.append(loo_knn(C[gbm], ds[gbm], 3)[0])
                null = [loo_knn(C, rng.permutation(lab), 3)[0] for _ in range(n_perm)]; pv.append((1 + np.sum(np.array(null) >= a)) / (1 + len(null)))
            rows.append(dict(method=method, dims=d, accuracy=np.mean(acc), balanced=np.mean(bal), silhouette=np.mean(sil), within_SM=np.mean(a_sm), within_MT=np.mean(a_mt), dataset_leak_GBM=np.mean(leak), perm_p=np.mean(pv)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ clustering, classifier, variance explained, transcript link
def cluster_models(Y, k_range=range(2, 11), method="ward"):
    """Hierarchical clustering of the models (Ward on Euclidean distances of the centered matrix). The number of clusters is the one with the largest silhouette among k_range. Returns (linkage, k, labels, silhouette per k)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.metrics import silhouette_score
    A = np.asarray(Y, float); Lk = linkage(A, method=method); sil = {}
    for k in k_range:
        lb = fcluster(Lk, k, criterion="maxclust")
        if 1 < len(np.unique(lb)) < len(lb): sil[k] = float(silhouette_score(A, lb))
    k = max(sil, key=sil.get); return Lk, k, fcluster(Lk, k, criterion="maxclust"), sil


def bootstrap_cocluster(Y, k, n_boot=200, seed=0):
    """Share of bootstrap resamples of the COMPOUNDS (columns drawn with replacement) in which two models fall in the same Ward cluster (k clusters)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    A = np.asarray(Y, float); rng = np.random.default_rng(seed); n = A.shape[0]; co = np.zeros((n, n))
    for _ in range(n_boot):
        cols = rng.integers(0, A.shape[1], A.shape[1]); lb = fcluster(linkage(A[:, cols], method="ward"), k, criterion="maxclust"); co += (lb[:, None] == lb[None, :])
    return co / n_boot


def permanova(Y, groups, n_perm=999, seed=0, strata=None):
    """PERMANOVA on Euclidean distances of Y (models x compounds): pseudo-F, R2 (share of the sum of squares explained by the grouping) and a permutation p; groups are permuted within strata if given. Models with a missing group are dropped."""
    g = pd.Series(groups).reset_index(drop=True); ok = g.notna().to_numpy(); A = np.asarray(Y, float)[ok]; g = g[ok].to_numpy(); st = None if strata is None else np.asarray(strata)[ok]
    def stat(gg):
        mu = A.mean(0); sst = ((A - mu) ** 2).sum(); ssw = 0.0
        for v in np.unique(gg): m = gg == v; ssw += ((A[m] - A[m].mean(0)) ** 2).sum()
        k = len(np.unique(gg)); n = len(gg); ssb = sst - ssw; return (ssb / (k - 1)) / (ssw / (n - k)), ssb / sst
    F0, R2 = stat(g); rng = np.random.default_rng(seed); cnt = 0
    for _ in range(n_perm):
        if st is None: gp = rng.permutation(g)
        else:
            gp = g.copy()
            for s_ in np.unique(st): idx = np.where(st == s_)[0]; gp[idx] = rng.permutation(g[idx])
        cnt += stat(gp)[0] >= F0
    return dict(F=float(F0), R2=float(R2), p=float((1 + cnt) / (1 + n_perm)), n=int(len(g)), groups=int(len(np.unique(g))))


def loo_logreg(Y, labels, C=0.05, min_group=3, n_perm=0, seed=0):
    """Leave-one-model-out multinomial logistic regression (L2) on the matrix Y (types with at least min_group models). Returns accuracy, balanced accuracy, confusion matrix (rows true, columns predicted; DataFrame), predictions and the
    label-permutation p of the accuracy (n_perm > 0)."""
    from sklearn.linear_model import LogisticRegression
    lab = pd.Series(labels); ok = (lab.map(lab.value_counts()) >= min_group).to_numpy(); A = np.asarray(Y, float)[ok]; yy = lab[ok].to_numpy(); types = sorted(np.unique(yy))
    def run(y_):
        pred = np.empty(len(y_), object)
        for i in range(len(y_)):
            tr = np.arange(len(y_)) != i; m = LogisticRegression(C=C, max_iter=2000).fit(A[tr], y_[tr]); pred[i] = m.predict(A[i:i + 1])[0]
        return pred
    pred = run(yy); acc = float((pred == yy).mean()); bal = float(np.mean([(pred[yy == t] == t).mean() for t in types])); cm = pd.crosstab(pd.Series(yy, name="true"), pd.Series(pred, name="predicted")).reindex(index=types, columns=types, fill_value=0); p = np.nan
    if n_perm:
        rng = np.random.default_rng(seed); null = [float((run(rng.permutation(yy)) == yy).mean()) for _ in range(n_perm)]; p = float((1 + np.sum(np.array(null) >= acc)) / (1 + n_perm))
    return acc, bal, cm, pd.Series(pred, index=lab.index[ok]), p


def mantel(D1, D2, n_perm=5000, seed=0):
    """Spearman correlation between the off-diagonal entries of two distance matrices and a permutation p (rows and columns of D2 permuted together)."""
    from scipy.spatial.distance import squareform
    a = squareform(np.asarray(D1, float), checks=False); b = squareform(np.asarray(D2, float), checks=False); r0 = stats.spearmanr(a, b)[0]; rng = np.random.default_rng(seed); n = D1.shape[0]; cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n); cnt += stats.spearmanr(a, squareform(np.asarray(D2, float)[np.ix_(p, p)], checks=False))[0] >= r0
    return float(r0), float((1 + cnt) / (1 + n_perm))


# ------------------------------------------------------------------------------------------------ transcript - metabolite covariation across PDX models
def rank_z(M):
    """Rows of M (variables x models) replaced by their ranks over the models and standardized (mean 0, SD 1, ddof = 1), so that a dot product / (n - 1) is the Spearman correlation."""
    A = np.asarray(M, float); n = A.shape[1]; R = np.apply_along_axis(lambda v: stats.rankdata(v), 1, A); R = (R - R.mean(1, keepdims=True)) / np.maximum(R.std(1, ddof=1, keepdims=True), 1e-12); return R


def map_compounds(UNI, names, mets, keys, ppm=5.0, max_cand=5, levels=None):
    """Compounds of the universe -> Human-GEM metabolite keys by neutral mass (ppm); a named compound keeps the candidates with the same canonical name when there are any; compounds with more than max_cand candidates are dropped.
    Returns (sparse matrix compounds x keys with weights 1 / number of candidates, list of the universe ids of the mapped compounds)."""
    import atlas_origin as ao, gem_pathways as gp, atlas_ext as ex
    from scipy import sparse
    nm = pd.concat([ao.neutral_masses(k) for k in ("SM", "MT")]); nm = nm[~nm.index.duplicated()]; neutral = np.where(UNI["key_SM"].notna(), UNI["key_SM"].map(nm), UNI["key_MT"].map(nm)).astype(float); cands = gp.match_masses(neutral, mets, ppm)
    mkey = mets["key"].to_numpy(); mname = mets["name"].astype(str).map(ex.canon).to_numpy(); syn = ex.atlas_synonyms(UNI).groupby("u")["k"].apply(set).to_dict(); kpos = {k: i for i, k in enumerate(keys)}; rows, cols, vals, comp = [], [], [], []
    for u, cl in zip(UNI.index, cands):
        if not cl or len(cl) > 40: continue
        if levels is not None and UNI.at[u, "level"] not in levels: continue
        if u in syn:
            same = [i for i in cl if mname[i] in syn[u]]; cl = same if same else cl
        ks = sorted({kpos[mkey[i]] for i in cl if mkey[i] in kpos})
        if not ks or len(ks) > max_cand: continue
        for k in ks: rows.append(len(comp)); cols.append(k); vals.append(1.0 / len(ks))
        comp.append(u)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(comp), len(keys))), comp


def scan_pairs(Zg, Zc, gi, ci, w, n_perm=5000, seed=0):
    """Correlation across models for every network pair (gene gi, compound ci): Zg and Zc are rank-standardized (rank_z), w the signed weight of the pair (+ the gene makes the metabolite, - the gene consumes it). Returns rho per pair, the
    two-sided permutation p per pair (models of the transcripts permuted), the observed global statistic (mean of rho x sign(w)) and its null."""
    n = Zg.shape[1]; sg = np.sign(w); rho = (Zg[gi] * Zc[ci]).sum(1) / (n - 1); obs = float(np.mean(rho * sg)); rng = np.random.default_rng(seed); ge = np.zeros(len(rho)); null = np.empty(n_perm)
    for b in range(n_perm):
        p = rng.permutation(n); r = (Zg[gi][:, p] * Zc[ci]).sum(1) / (n - 1); ge += np.abs(r) >= np.abs(rho) - 1e-12; null[b] = np.mean(r * sg)
    return rho, (1 + ge) / (1 + n_perm), obs, null
