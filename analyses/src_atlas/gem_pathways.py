"""Human-GEM -> neutral masses and pathway (subsystem) membership, as in the Khipu-web paper (mass matching of empirical compounds to the genome-scale model)."""
import re, json, collections
from pathlib import Path
import numpy as np, pandas as pd

ATOM = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473,
        "Na": 22.9897692809, "K": 38.96370668, "Fe": 55.9349375, "Mg": 23.985041699, "Ca": 39.96259098, "Zn": 63.9291422, "Se": 79.9165218, "Cu": 62.9295975, "Mn": 54.9380451,
        "Co": 58.933195, "Mo": 97.9054048, "Ni": 57.9353429, "Si": 27.9769265325, "B": 11.0093054, "As": 74.9215965, "Li": 7.01600455}
EXCLUDE_SUBSYSTEMS = re.compile(r"transport|exchange|demand|artificial|pool reaction|isolated|miscellaneous|protein (assembly|modification|degradation)|^$|tag|biomass|sink", re.I)


def formula_mass(f):
    if not isinstance(f, str) or not f:
        return np.nan
    tot = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", f):
        if el not in ATOM:
            return np.nan
        tot += ATOM[el] * (float(n) if n else 1.0)
    return tot


def _omap(x):
    if isinstance(x, list) and x and all(isinstance(t, tuple) and len(t) == 2 for t in x):
        return {k: _omap(v) for k, v in x}
    if isinstance(x, list):
        return [_omap(v) for v in x]
    return x


def load_gem(yml_path, cache_dir=None):
    """Return (metabolites, pathways): metabolites = one row per unique compound (name + formula, compartments collapsed) with neutral mass and the set of pathways;
    pathways = {pathway: set of compound keys}. Neutral mass = mass of the formula + H atoms for the charge (Human-GEM lists metabolites in their charged state)."""
    import yaml
    cache = Path(cache_dir) / "gem_compounds.json" if cache_dir else None
    if cache is not None and cache.is_file():
        d = json.load(open(cache))
        return pd.DataFrame(d["mets"]), {k: set(v) for k, v in d["pathways"].items()}
    Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    raw = yaml.load(open(yml_path), Loader=Loader)
    top = _omap(raw)
    top = {k: v for item in top for k, v in item.items()} if isinstance(top, list) else top
    mets, rxns = top["metabolites"], top["reactions"]
    rows = {}
    for m in mets:
        mid = m["id"]; f = m.get("formula"); ch = m.get("charge", 0.0) or 0.0
        mass = formula_mass(f)
        neutral = mass + ATOM["H"] * (-ch) if np.isfinite(mass) else np.nan
        rows[mid] = dict(met=mid[:-1], name=m.get("name"), formula=f, charge=ch, neutral_mass=neutral)
    key_of = {}
    comp = {}
    for mid, r in rows.items():
        k = f"{r['name']}|{r['formula']}"
        key_of[mid] = k
        comp.setdefault(k, dict(name=r["name"], formula=r["formula"], neutral_mass=r["neutral_mass"]))
    pw = collections.defaultdict(set)
    for r in rxns:
        subs = r.get("subsystem") or []
        if isinstance(subs, str):
            subs = [subs]
        subs = [s for s in subs if s and not EXCLUDE_SUBSYSTEMS.search(s)]
        if not subs:
            continue
        for mid in (r.get("metabolites") or {}):
            k = key_of.get(mid)
            if k is None or not np.isfinite(comp[k]["neutral_mass"]):
                continue
            for s in subs:
                pw[s].add(k)
    mdf = pd.DataFrame([dict(key=k, **v) for k, v in comp.items() if np.isfinite(v["neutral_mass"])]).sort_values("neutral_mass").reset_index(drop=True)
    pathways = {k: v for k, v in pw.items()}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"mets": mdf.to_dict("list"), "pathways": {k: sorted(v) for k, v in pathways.items()}}, open(cache, "w"))
    return mdf, pathways


def match_masses(neutral_masses, mets, ppm=5.0):
    """For every neutral mass the indices (into `mets`) of the compounds within ppm."""
    mm = mets["neutral_mass"].to_numpy()
    out = []
    for m in neutral_masses:
        if not np.isfinite(m):
            out.append([]); continue
        lo = np.searchsorted(mm, m * (1 - ppm * 1e-6)); hi = np.searchsorted(mm, m * (1 + ppm * 1e-6), side="right")
        out.append(list(range(lo, hi)))
    return out
