"""Human glioblastoma (CPTAC; Wang et al. 2021 Cancer Cell, supplementary Tables S1 and S2): paired RNA, proteome, metabolome and lipidome of the same tumors.
Used to ask, for enzyme-metabolite pairs tied to the PDX findings, whether the transcript or protein of the enzyme tracks the metabolite ACROSS human glioblastomas, which no PDX data set can do (only 2 of the 12 Brain PDX models have both RNA and metabolomics).
It cannot test glioblastoma against other tumors (there is no comparator tumor in the metabolome)."""
import os, re, pickle
import numpy as np, pandas as pd
from scipy import stats
import atlas_ext as ex


def load_cptac(dirpath, cache_file=None):
    """Reads Table S2 (mmc3: gene_expression_fpkm_uq, proteome_normalized, metabolome_normalized, lipidome_negative/positive_normalized) and Table S1 (mmc2: additional_annotations). The files are found anywhere under dirpath.
    RNA: log2(FPKM-UQ + 1) per gene symbol (largest value of duplicated symbols); protein: normalized abundance per symbol. Returns a dict (R, PROT, MET, LIPN, LIPP, ANN, sym2ens, tumors)."""
    f3 = ex.find_file(dirpath, "*mmc3.xlsx"); f2 = ex.find_file(dirpath, "*mmc2.xlsx"); fp = (os.path.getsize(f3), os.path.getsize(f2))
    if cache_file is not None and os.path.exists(cache_file):
        d = pickle.load(open(cache_file, "rb"))
        if d.get("fp") == fp: return d
    ANN = pd.read_excel(f2, sheet_name="additional_annotations").set_index("case"); rna = pd.read_excel(f3, sheet_name="gene_expression_fpkm_uq"); tum = [c for c in rna.columns if str(c).startswith("C3")]
    sym2ens = dict(zip(rna["gene_name"], rna["gene_id"].astype(str).str.replace(r"\.\d+$", "", regex=True))); R = np.log2(rna.groupby("gene_name")[tum].max().astype(float) + 1.0)
    pr = pd.read_excel(f3, sheet_name="proteome_normalized"); PROT = pr.groupby("symbol")[[c for c in pr.columns if str(c).startswith("C3")]].max().astype(float)
    def sheet(name):
        t = pd.read_excel(f3, sheet_name=name); t = t.set_index(t.columns[0]); return t[[c for c in t.columns if str(c).startswith("C3")]].astype(float)
    d = dict(fp=fp, R=R, PROT=PROT, MET=sheet("metabolome_normalized"), LIPN=sheet("lipidome_negative_normalized"), LIPP=sheet("lipidome_positive_normalized"), ANN=ANN, sym2ens=sym2ens, tumors=[c for c in tum if c in ANN.index and ANN.at[c, "sample_type"] == "tumor"])
    if cache_file is not None: pickle.dump(d, open(cache_file, "wb"))
    return d


def tumor_set(D, idh_wt=True):
    """Tumor ids; with idh_wt only tumors without an IDH1 alteration (glioblastoma by definition)."""
    t = [c for c in D["tumors"]]
    return [c for c in t if not (idh_wt and pd.notna(D["ANN"].at[c, "IDH1_alter_status"]))]


def idh_check(D):
    """Positive control of the metabolome: 2-hydroxyglutarate in IDH1-mutant against IDH1 wild-type tumors (median, n, Mann-Whitney p)."""
    row = [i for i in D["MET"].index if "2-hydroxyglutaric" in str(i).lower()]
    if not row: return None
    y = D["MET"].loc[row[0]]; tum = [c for c in D["tumors"] if c in y.index and np.isfinite(y[c])]; mut = np.array([pd.notna(D["ANN"].at[c, "IDH1_alter_status"]) for c in tum]); v = y[tum].to_numpy(float)
    if mut.sum() < 3 or (~mut).sum() < 3: return None
    return dict(median_mut=float(np.median(v[mut])), n_mut=int(mut.sum()), median_wt=float(np.median(v[~mut])), n_wt=int((~mut).sum()), p=float(stats.mannwhitneyu(v[mut], v[~mut]).pvalue))


def _rows(D, names):
    """Metabolite or lipid rows by exact name (metabolome, then negative and positive lipidome), z-scored over tumors and averaged when several names are given (isomers / ion forms of one species)."""
    out = []
    for n in names:
        for k in ("MET", "LIPN", "LIPP"):
            if n in D[k].index: out.append(D[k].loc[n]); break
    if not out: return None
    Z = pd.concat([(r - r.mean()) / r.std() for r in out], axis=1); return Z.mean(axis=1, skipna=True)


def pair_table(D, spec, idh_wt=True, min_n=15):
    """Spearman correlation across human glioblastomas between a gene (mRNA and protein) and a metabolite or lipid. spec = list of (gene, label, [names of the metabolite or lipid rows]). Returns one row per pair and source
    (n, rho, p, 95% interval by the Fisher transformation with SE = 1.06 / sqrt(n - 3))."""
    tum = tumor_set(D, idh_wt); rows = []
    for gene, label, names in spec:
        y = _rows(D, names)
        if y is None: continue
        for src, M in (("mRNA", D["R"]), ("protein", D["PROT"])):
            if gene not in M.index: continue
            x = M.loc[gene]; t = [c for c in tum if c in x.index and c in y.index and np.isfinite(x[c]) and np.isfinite(y[c])]
            if len(t) < min_n: continue
            r, p = stats.spearmanr(x[t], y[t]); z = np.arctanh(np.clip(r, -0.999, 0.999)); se = 1.06 / np.sqrt(len(t) - 3)
            rows.append(dict(gene=gene, label=label, source=src, n=len(t), rho=float(r), p=float(p), lo=float(np.tanh(z - 1.96 * se)), hi=float(np.tanh(z + 1.96 * se))))
    return pd.DataFrame(rows)


def human_supply_test(D, net, mets, n_perm=300, idh_wt=True, min_n=20, seed=1):
    """Does the Human-GEM supply score (genes that make a metabolite minus genes that consume it; z over tumors) computed from the tumor RNA track the measured metabolite across human glioblastomas? One Spearman rho per metabolite
    of the metabolome that maps to Human-GEM by canonical name; statistic = mean rho; null: the tumors of the metabolite matrix are permuted. Returns (table, mean rho, null)."""
    import atlas_gbm as gb
    tum = [c for c in tumor_set(D, idh_wt) if c in D["MET"].columns]; Rg = D["R"].loc[[s for s in D["R"].index if s in D["sym2ens"]], tum].copy(); Rg.index = [D["sym2ens"][s] for s in Rg.index]; Rg = Rg[~Rg.index.duplicated()]
    A, keys = gb.supply_matrix(net, list(Rg.index)); kidx = {k: i for i, k in enumerate(keys)}; mets = mets.copy(); mets["ck"] = mets["name"].astype(str).map(ex.canon)
    Rv = Rg.to_numpy(float); expressed = Rv.mean(1) >= 1.0; Z = np.clip((Rv - Rv.mean(1, keepdims=True)) / np.maximum(Rv.std(1, ddof=1, keepdims=True), 0.25), -5, 5); Z[~expressed, :] = 0.0; S = np.asarray(A @ Z); rows, Ys, Ss = [], [], []
    for nm in D["MET"].index:
        if str(nm).startswith("Unknown"): continue
        ks = [kidx[k] for k in mets.loc[mets["ck"] == ex.canon(re.sub(r"\s*\(.*?\)\s*", "", str(nm)).strip()), "key"] if k in kidx]
        if not ks: continue
        s = S[ks].mean(0)
        if np.allclose(s, 0): continue
        y = D["MET"].loc[nm, tum].to_numpy(float); ok = np.isfinite(y) & np.isfinite(s)
        if ok.sum() < min_n: continue
        r, p = stats.spearmanr(s[ok], y[ok]); rows.append(dict(metabolite=nm, n=int(ok.sum()), rho=float(r), p=float(p))); Ys.append(y); Ss.append(s)
    T = pd.DataFrame(rows); Ys, Ss = np.array(Ys), np.array(Ss)
    def mean_rho(perm):
        out = []
        for i in range(len(Ys)):
            y = Ys[i][perm]; s = Ss[i]; ok = np.isfinite(y) & np.isfinite(s); out.append(stats.spearmanr(s[ok], y[ok])[0])
        return float(np.mean(out))
    obs = mean_rho(np.arange(len(tum))); rng = np.random.default_rng(seed); null = np.array([mean_rho(rng.permutation(len(tum))) for _ in range(n_perm)]); return T, obs, null
