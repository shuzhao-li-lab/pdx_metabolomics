"""External comparisons for Figure 4 (supplement): CCLE metabolomics (Li 2019 Nat Med), patient-vs-PDX fidelity (Rao 2025 Nat Metab) and human tissue sphingolipids (Abuhusain 2013 J Biol Chem).
All three read the supplementary workbooks as downloaded; the atlas side is the pooled glioblastoma analysis (atlas_gbm.pooled_brain)."""
import glob, os, re
import numpy as np, pandas as pd
from scipy import stats
import atlas_config as cfg, atlas_models as am, atlas_lipids as al

LOG2_10 = np.log2(10.0)


def find_file(root, name):
    """First file called `name` anywhere under root (the __MACOSX copies are ignored)."""
    hits = [h for h in glob.glob(os.path.join(str(root), "**", name), recursive=True) if "__MACOSX" not in h]
    if not hits: raise FileNotFoundError(f"{name} not found under {root}: copy the supplementary workbook there or set LIT_DIR in atlas_config.py")
    return hits[0]


def canon(s):
    """Chemical-name key: lower case, no stereo prefix, 'ic acid' -> 'ate', no punctuation or spaces."""
    s = str(s).lower().strip(); s = re.sub(r"^(l|d|dl|n)-", "", s); s = re.sub(r"^(alpha|\u03b1)-", "2-", s); s = re.sub(r"ic acid$", "ate", s); s = re.sub(r" acid$", "", s)
    s = re.sub(r"[\s\-_,\(\)\[\]']", "", s)
    return s.replace("guanidoacetate", "guanidinoacetate")                       # two spellings of the same compound


def lipkey(name):
    p = al.parse_lipid_full(name); return None if p is None or not np.isfinite(p["C"]) else (p["cls"], int(p["C"]), int(p["DB"]))


def ccle_lip(n):
    m = re.match(r"^C(\d+):(\d+)\s+(PC|PE|LPC|LPE|PI|PS|PG|SM|Cer|CE|TAG|DAG|DG|TG|LPI|HexCer)(?:-[A-Z])?$", n)
    return None if not m else ({"DG": "DAG", "TG": "TAG"}.get(m.group(3), m.group(3)), int(m.group(1)), int(m.group(2)))


# manual synonyms of CCLE names (mass spectrometry does not resolve the isomers of methylnicotinamide)
SYN = {"1-methylnicotinamide": ["methylnicotinamide"], "alpha-ketoglutarate": ["2-oxoglutarate", "oxoglutarate"], "alpha-glycerophosphate": ["glycerol 3-phosphate", "sn-glycerol 3-phosphate"], "4-pyridoxate": ["4-pyridoxic acid"],
       "guanidinoacetate": ["guanidoacetic acid", "glycocyamine"], "pyroglutamate": ["pyroglutamic acid", "5-oxoproline"], "N-acetylaspartate": ["n-acetylaspartic acid"]}
TAGS = re.compile(r"^(CE\d+|AIF|HCD|CID)$")


# ------------------------------------------------------------------------------------------------------------------ CCLE
def load_ccle(path):
    """(cell lines x metabolites, log10 intensity) and the lineage of every cell line (curated classes of the paper: glioma, breast, ...)."""
    ann = pd.read_excel(path, sheet_name="1-cell line annotations"); X = pd.read_excel(path, sheet_name="1-clean data", index_col=0).astype(float)
    L = ann.set_index("Name with tissue origins")["Classifications"].reindex(X.index); return X, L


def ccle_effect(X, L, group="glioma"):
    """Lineage-balanced effect (log2): mean of the group minus the mean of the other lineage means, so a large lineage (lung) does not dominate; Welch p over cell lines; BH q."""
    gl = (L == group).to_numpy(); lm = X.groupby(L).mean(); eff = (lm.loc[group] - lm.drop(index=group).mean()) * LOG2_10
    p = [stats.ttest_ind(X.loc[gl, c], X.loc[~gl, c], equal_var=False)[1] for c in X.columns]; C = pd.DataFrame({"ccle_effect": eff, "ccle_p": p}); C["ccle_q"] = am.bh(C["ccle_p"].to_numpy()); C.attrs["n_group"] = int(gl.sum()); C.attrs["n_other"] = int((~gl).sum()); return C


def atlas_synonyms(UNI):
    rows = []
    for u in UNI.index:
        if UNI.at[u, "level"] not in ("L1a", "L1b", "L2", "L3/4"): continue
        for c in ("name_SM", "name_MT"):
            v = UNI.at[u, c]
            if isinstance(v, str) and v.strip() and v.lower() != "nan":
                for x in v.split(";"):
                    x = x.strip()
                    if x and not TAGS.match(x): rows.append((u, x))
    S = pd.DataFrame(rows, columns=["u", "syn"]); S["k"] = S["syn"].map(canon); S["lk"] = S["syn"].map(lipkey); return S


def ccle_match(UNI, META, C):
    """CCLE metabolites matched to atlas compounds (polar: canonical name or synonym; lipids: class and sum composition). The atlas effect of a metabolite = median of its features; p = smallest."""
    S = atlas_synonyms(UNI); ours = META[["effect", "p"]].dropna(subset=["effect"]); S = S[S["u"].isin(ours.index)]; rows = []
    for m in C.index:
        cl = ccle_lip(m)
        if cl is not None: us = set(S.loc[S["lk"] == cl, "u"])
        else: us = set(S.loc[S["k"].isin({canon(m)} | {canon(x) for x in SYN.get(m, [])}), "u"])
        if us:
            e = ours.loc[sorted(us)]; rows.append(dict(metabolite=m, lipid=cl is not None, n_features=len(us), atlas_effect=float(e["effect"].median()), atlas_p=float(e["p"].min()), atlas_names="; ".join(sorted(set(S.loc[S["u"].isin(us), "syn"]))[:2]), **C.loc[m].to_dict()))
    return pd.DataFrame(rows)


def agreement(J):
    """Direction agreement and rank correlation of atlas and CCLE effects."""
    rho, pr = stats.spearmanr(J["atlas_effect"], J["ccle_effect"]); ag = np.sign(J["atlas_effect"]) == np.sign(J["ccle_effect"]); bt = stats.binomtest(int(ag.sum()), len(J), 0.5)
    return dict(n=len(J), rho=float(rho), p_rho=float(pr), n_agree=int(ag.sum()), frac=float(ag.mean()), p_binom=float(bt.pvalue))


# ------------------------------------------------------------------------------------------------------------------ Rao 2025
def load_rao(path):
    return pd.read_excel(path, sheet_name="Table S4 (Pt vs PDX)"), pd.read_excel(path, sheet_name="Table S6 (PDX_passage)")


def rao_flags(UNI, s4, s6):
    """Per atlas compound (by canonical name or synonym): shift of the PDX against the patient tumor (Table S4; the column logFC is on the log10 scale of Avg(log10) and positive = higher in PDX, inferred from allantoin
    up and theophylline down in PDX: please confirm in the legend) and the passage effect (Table S6). Melanoma only; a shift common to all PDXs does not bias a comparison between PDX tumor types."""
    s4 = s4.assign(k=s4["metabolite"].map(canon)); s6 = s6.assign(k=s6["metabolite"].map(canon)); S = atlas_synonyms(UNI); rows = []
    for u, g in S.groupby("u"):
        a = s4[s4["k"].isin(set(g["k"]))]; b = s6[s6["k"].isin(set(g["k"]))]
        if a.empty and b.empty: continue
        rows.append(dict(u=u, rao_metabolite=(a["metabolite"].iloc[0] if len(a) else (b["metabolite"].iloc[0] if len(b) else "")), pdx_vs_patient_log2=(float(a["logFC"].iloc[0]) * LOG2_10 if len(a) else np.nan), pdx_shift_padj=(float(a["adj.P.Val"].iloc[0]) if len(a) else np.nan),
                         passage_beta=(float(b["beta"].iloc[0]) if len(b) else np.nan), passage_padj=(float(b["passage_padj"].iloc[0]) if len(b) else np.nan)))
    F = pd.DataFrame(rows).set_index("u"); F["pdx_shifted"] = F["pdx_shift_padj"] < 0.05; F["passage_sensitive"] = F["passage_padj"] < 0.05; return F


# ------------------------------------------------------------------------------------------------------------------ Abuhusain 2013
def load_abuhusain(path):
    """Tissue sphingolipids (pmol/mg): glioblastoma, astrocytomas and normal gray matter. Returns the analyte table: glioblastoma vs normal gray matter (log2 ratio of the geometric means; Mann-Whitney)."""
    d = pd.read_excel(path, sheet_name="Sheet1", header=None); cols = [str(c) for c in d.iloc[0]]; D = d.iloc[4:].copy(); D.columns = cols; D = D.rename(columns={"Data": "sample"}); D["group"] = D["sample"].str.replace(r"_\d+$", "", regex=True)
    num = [c for c in D.columns if c not in ("sample", "group")]; D[num] = D[num].apply(pd.to_numeric, errors="coerce"); rows = []
    for c in num:
        m = re.match(r"^C(\d+)(?::(\d+))?_(Cer|SM|HexCer)\s", c); head = c.split(" (")[0]
        if not (m or head in ("S1P", "Sph")): continue
        a = D.loc[D["group"] == "GBM", c].dropna(); b = D.loc[D["group"] == "Norm", c].dropna(); a = a[a > 0]; b = b[b > 0]
        if len(a) < 3 or len(b) < 3: continue
        rows.append(dict(analyte=head, cls=(m.group(3) if m else head), acyl=(int(m.group(1)) if m else np.nan), db=((int(m.group(2)) if m.group(2) else 0) if m else np.nan), n_gbm=len(a), n_normal=len(b),
                         log2FC=float(np.log2(np.exp(np.log(a).mean()) / np.exp(np.log(b).mean()))), p=float(stats.mannwhitneyu(a, b).pvalue)))
    return pd.DataFrame(rows)


def atlas_ceramides(UNI, names, META):
    """Level 1-2 ceramides with a d18:1 base: pooled glioblastoma effect by acyl chain."""
    rows = []
    for u in UNI.index:
        if UNI.at[u, "level"] not in ("L1a", "L1b", "L2") or not np.isfinite(META.at[u, "effect"]): continue
        p = al.parse_lipid_full(names[u])
        if p and p["cls"] == "Cer" and p["base"] == "d18:1" and np.isfinite(p["acylC"]): rows.append(dict(name=names[u], acyl=int(p["acylC"]), db=int(p["DB"]) - 1, effect=float(META.at[u, "effect"]), p=float(META.at[u, "p"])))
    return pd.DataFrame(rows)
