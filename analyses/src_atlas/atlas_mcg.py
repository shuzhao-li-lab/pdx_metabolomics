"""Mummichog pathway analysis of the compounds that differ between implanted-tumor origins (mummichog 2.7.0, human_mfn, run logic as in atlas_figures/atlas_mummichog.py).
Hits = features with a block-level p < MCG_FEATURE_P in the tested direction; the background is every measured compound of the polarity. Up and down are run separately, per polarity."""
import os, sys, json, hashlib, subprocess, importlib.metadata
from pathlib import Path
import numpy as np, pandas as pd
import atlas_config as cfg

WRAPPER = ("import sys, random, runpy; import numpy as np; seed=int(sys.argv.pop(1)); random.seed(seed); np.random.seed(seed); "
           "sys.argv=['mummichog']+sys.argv[1:]; runpy.run_module('mummichog.main',run_name='__main__')")


def build_input(F, polarity, sign):
    """F: table with key, mz, rtime, mode, effect, p. sign = +1 hits higher in metastatic, -1 higher in primary. Returns the mummichog input (one row per compound of the polarity)."""
    d = F[(F["polarity"] == polarity) & np.isfinite(F["effect"]) & np.isfinite(F["p"])].copy().reset_index(drop=True)
    d["selection_p"] = np.where(np.sign(d["effect"]) == sign, d["p"], 1.0); d["score"] = sign * d["effect"]; return d


def _recover(folder):
    log = (folder / "execution.log").read_text(errors="replace") if (folder / "execution.log").exists() else ""
    known = "reporting.py" in log and "rescale_color" in log                      # the web report fails when no pathway is significant; the pathway table is complete
    res = list(folder.rglob("mcg_pathwayanalysis_result.tsv"))
    if not known and not res: raise RuntimeError(log[-3000:] or f"mummichog produced nothing in {folder}")
    return res[0]


def run(folder, d, polarity, permutations=None, seed=42):
    """Runs (or reuses) one mummichog analysis. Returns the folder of the result tables, or None if no feature is selected."""
    permutations = permutations or cfg.MCG_PERMUTATIONS; assert importlib.metadata.version("mummichog") == "2.7.0", "use mummichog 2.7.0"
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); infile = folder / "input.tsv"
    d[["mz", "rtime", "selection_p", "score"]].rename(columns={"selection_p": "p-value", "score": "t-score"}).to_csv(infile, sep="\t", index=False, float_format="%.17g"); d.to_csv(folder / "row_lookup.csv", index=False)
    n_sel = int((d["selection_p"] < cfg.MCG_FEATURE_P).sum()); settings = dict(ppm=cfg.MCG_PPM, permutations=permutations, seed=seed, cutoff=cfg.MCG_FEATURE_P, polarity=polarity, selected=n_sel, background=len(d))
    fp = hashlib.sha256(infile.read_bytes() + json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if n_sel < 5: return None
    marker = folder / "completed.json"
    if marker.exists() and json.loads(marker.read_text()).get("fingerprint") == fp: return Path(json.loads(marker.read_text())["tables"])
    args = ["-f", str(infile.resolve()), "-o", "result", "-k", str(folder.resolve()), "-m", polarity, "-u", str(cfg.MCG_PPM), "-n", "human_mfn", "-c", str(cfg.MCG_FEATURE_P), "-p", str(permutations), "-d", "no", "-z", "True"]
    with (folder / "execution.log").open("w") as log:
        subprocess.run([sys.executable, "-c", WRAPPER, str(seed)] + args, stdout=log, stderr=subprocess.STDOUT, cwd=folder)
    tables = _recover(folder).parent; marker.write_text(json.dumps(dict(fingerprint=fp, tables=str(tables.resolve())), indent=2)); return tables


def read(tables, d):
    """Pathway table plus, for every pathway, the compounds (rows of d) behind its hits with the mummichog compound names."""
    t = pd.read_csv(Path(tables) / "mcg_pathwayanalysis_result.tsv", sep="\t").rename(columns={"p-value": "p"})
    emp = pd.read_csv(Path(tables) / "ListOfEmpiricalCompounds.tsv", sep="\t").set_index("EID"); hits = []
    for r in t.itertuples():
        ids = [e for e in str(getattr(r, "_5", "")).split(",") if e in emp.index] if False else []
    col = "overlap_EmpiricalCompounds (id)"
    for _, r in t.iterrows():
        rows = []
        for e in str(r[col]).split(","):
            if e not in emp.index: continue
            nm = str(emp.at[e, "compound_names"]).split("$")[0]
            for rr in str(emp.at[e, "massfeature_rows"]).split(";"):
                i = int(rr.replace("row", "")) - 1                                   # mummichog rows are 1-based
                if 0 <= i < len(d): rows.append((e, nm, i))
        hits.append(rows)
    t["hits"] = hits; return t
