"""
pdx_dda_formula.py - helpers for notebook 09 (formulas of mass-annotated features, supported by MS/MS; ion forms).

Put this file next to pdx_pipeline_config.py, pdx_dda_lcmsms.py and pdx_dda_viz.py. Needs mass2chem and jms (both installed with asari).

A feature annotated by mass alone (asari's mass candidate) comes with a candidate neutral formula (column neutral_formula of asari_annotation_<mode>.tsv).
An MS/MS spectrum can SUPPORT that formula: every fragment of the precursor ion has to be a sub-formula of the precursor ion's formula. The fraction of the fragment
intensity that is explained by sub-formulas (within a few ppm) is compared with the fraction explained when the fragment masses are shifted by amounts that are
not real mass differences (decoys). A formula is supported if the real fragments are explained far better than the decoys. This is supporting evidence for a formula
(MSI level 3-4), not an identification: isomers share a formula.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

E_MASS = 0.00054857990946                         # electron mass; the ion mass is the formula mass minus (cation) or plus (anion) it
_ELEMENT_ORDER = ["C", "H", "N", "O", "P", "S", "Na", "K", "Cl", "F", "Br", "I"]
# contribution of one atom to 2 x the double-bond equivalent (2*DBE = 2C + 2 - (H + halogens + alkali) + N + P)
_DBE2 = {"C": 2, "H": -1, "N": 1, "P": 1, "O": 0, "S": 0, "Na": -1, "K": -1, "Cl": -1, "F": -1, "Br": -1, "I": -1}
DECOY_SHIFTS = [s * k for k in (0.0113, 0.0167, 0.0221, 0.0279, 0.0331, 0.0389, 0.0443, 0.0497, 0.0553, 0.0611, 0.0667, 0.0721) for s in (1, -1)]


def _m2c():
    import mass2chem.formula as F
    return F


def parse_formula(formula):
    """'C10H12N4O5' -> {'C': 10, 'H': 12, 'N': 4, 'O': 5}; None if the formula cannot be read or has an element outside the supported set."""
    try:
        d = _m2c().parse_chemformula_dict(str(formula).strip())
    except Exception:
        return None
    if not d or any(k not in _ELEMENT_ORDER for k in d):
        return None
    return {k: int(v) for k, v in d.items() if int(v) != 0}


def formula_string(d):
    return _m2c().dict_to_hill_formula({k: v for k, v in d.items() if v})


def formula_mass(d):
    return float(sum(_m2c().atom_mass_dict[k] * v for k, v in d.items()))


def expected_m1_ratio(d):
    """Expected intensity of the M+1 peak relative to M0 from the natural isotopes of the formula (13C, 2H, 15N, 17O, 33S)."""
    r = {"C": 0.010816, "H": 0.000115, "N": 0.003653, "O": 0.000381, "S": 0.00789}
    return float(sum(r.get(k, 0.0) * v for k, v in d.items()))


def candidate_ion(neutral_formula, precursor_mz, polarity, ppm=5.0):
    """
    The ion of the candidate formula that is the precursor: among the singly charged adducts of jms / mass2chem (M+H, M+Na, M+NH4, M-H2O+H, M-H, M+Cl, M+HCOO, ...)
    the one whose m/z agrees with `precursor_mz` within `ppm` (isotope forms are skipped). Returns (ion name, ion formula dict, charge sign, ppm error) or None.
    """
    d = parse_formula(neutral_formula)
    if d is None:
        return None
    F = _m2c()
    mw = formula_mass(d)
    best = None
    for mz, name, ion_formula in F.compute_adducts_formulae(mw, formula_string(d), mode=polarity, primary_only=False):
        if "(" in name or not (name.endswith("[1+]") or name.endswith("[-]")):
            continue
        err = (precursor_mz - mz) / mz * 1e6
        if abs(err) <= ppm and (best is None or abs(err) < abs(best[3])):
            ion_d = parse_formula(ion_formula)
            if ion_d is not None:
                best = (name, ion_d, 1 if name.endswith("[1+]") else -1, err)
    return best


PRINCIPAL_IONS = {"M[1+]", "M+H[1+]", "M+Na[1+]", "M+NH4[1+]", "M+K[1+]", "M[-]", "M-H[-]", "M+Cl[-]", "M+HCOO[-]", "M+CH3COO[-]"}
ISOTOPE_SHIFTS = [(1.003355, "13C"), (2.00671, "two 13C"), (3.010065, "three 13C"), (1.995796, "34S"), (1.99705, "37Cl")]


def isotope_precursor(neutral_formula, precursor_mz, polarity, ppm=5.0):
    """
    Is the precursor an isotope peak (13C, 2 x 13C, 3 x 13C, 34S, 37Cl) of one of the singly charged ions of the formula (M+H, M+Na, M+NH4, M-H, M+Cl, ...)?
    Returns (ion name, isotope label, ppm error) or None.
    """
    d = parse_formula(neutral_formula)
    if d is None:
        return None
    mw = formula_mass(d)
    best = None
    for mz, name, _ in _m2c().compute_adducts_formulae(mw, formula_string(d), mode=polarity, primary_only=False):
        if name not in PRINCIPAL_IONS:         # only the principal ions: combining every minor adduct with every isotope would label homologues (a CH2 apart) as isotope peaks by coincidence
            continue
        for shift, label in ISOTOPE_SHIFTS:
            err = (precursor_mz - (mz + shift)) / (mz + shift) * 1e6
            if abs(err) <= ppm and (best is None or abs(err) < abs(best[2])):
                best = (name, label, err)
    return best


def subformula_index(ion_formula, sign, max_combos=6_000_000):
    """
    All sub-formulas of an ion formula that are chemically possible even-electron ions (2*DBE odd and >= -1), as a sorted ion-mass array with the atom counts.
    sign: +1 cation (mass = sum of atoms - electron), -1 anion (+ electron). Returns (masses, counts matrix, element list) or None if there are too many combinations.
    """
    els = [e for e in _ELEMENT_ORDER if ion_formula.get(e, 0) > 0]
    n_comb = int(np.prod([ion_formula[e] + 1 for e in els], dtype=float))
    if n_comb > max_combos:
        return None
    atom = _m2c().atom_mass_dict
    mass = np.zeros(1)
    dbe2 = np.full(1, 2, dtype=np.int32)
    counts = np.zeros((1, 0), dtype=np.int16)
    for e in els:
        k = np.arange(ion_formula[e] + 1)
        mass = (mass[:, None] + atom[e] * k[None, :]).ravel()
        dbe2 = (dbe2[:, None] + _DBE2[e] * k[None, :]).ravel()
        counts = np.concatenate([np.repeat(counts, len(k), axis=0), np.tile(k, len(counts))[:, None].astype(np.int16)], axis=1)
    ok = (dbe2 >= -1) & (dbe2 % 2 == 1) & (mass > 0)
    mass, counts = mass[ok] - sign * E_MASS, counts[ok]
    o = np.argsort(mass)
    return mass[o], counts[o], els


def _matched(masses, mz, shift, tol_ppm, tol_abs):
    q = mz + shift
    tol = np.maximum(tol_abs, q * tol_ppm * 1e-6)
    lo = np.searchsorted(masses, q - tol, "left")
    hi = np.searchsorted(masses, q + tol, "right")
    return hi > lo, lo, hi


def explain_spectrum(index, peaks, precursor_mz, tol_ppm=3.0, tol_abs=0.0005, min_mz=50.0, min_rel=0.01, max_fragments=40):
    """
    How well do the sub-formulas of the precursor ion explain the fragments?
    peaks: (n x 2) m/z and intensity. Fragments: m/z >= min_mz, below the precursor minus 1.5 (no precursor / isotope peaks), at least `min_rel` of the base peak, the strongest `max_fragments`.
    Returns a dict: n_fragments, n_matched, explained (share of the fragment intensity explained), decoy_mean, decoy_sd, z (explained minus decoy mean, in decoy sd, sd floor 0.05),
    p_empirical (share of decoys explained at least as well, +1), matched (list of (m/z, intensity, formula string, ppm error)).
    """
    masses, counts, els = index
    pk = np.asarray(peaks, float).reshape(-1, 2)
    pk = pk[(pk[:, 0] >= min_mz) & (pk[:, 0] < precursor_mz - 1.5) & (pk[:, 1] > 0)]
    if len(pk) == 0:
        return {"n_fragments": 0, "n_matched": 0, "explained": np.nan, "decoy_mean": np.nan, "decoy_sd": np.nan, "z": np.nan, "p_empirical": np.nan, "matched": []}
    pk = pk[pk[:, 1] >= min_rel * pk[:, 1].max()]
    pk = pk[np.argsort(-pk[:, 1])][:max_fragments]
    tot = pk[:, 1].sum()
    hit, lo, hi = _matched(masses, pk[:, 0], 0.0, tol_ppm, tol_abs)
    obs = float(pk[hit, 1].sum() / tot)
    dec = np.array([float(pk[_matched(masses, pk[:, 0], s, tol_ppm, tol_abs)[0], 1].sum() / tot) for s in DECOY_SHIFTS])
    sd = max(float(dec.std()), 0.05)
    matched = []
    for (mz, inten), h, a, b in zip(pk, hit, lo, hi):
        if not h:
            continue
        j = a + int(np.argmin(np.abs(masses[a:b] - mz)))
        f = {e: int(c) for e, c in zip(els, counts[j]) if c}
        matched.append((float(mz), float(inten), formula_string(f), float((mz - masses[j]) / masses[j] * 1e6)))
    return {"n_fragments": int(len(pk)), "n_matched": int(hit.sum()), "explained": obs, "decoy_mean": float(dec.mean()), "decoy_sd": float(dec.std()), "z": (obs - float(dec.mean())) / sd,
            "p_empirical": float((1 + (dec >= obs).sum()) / (1 + len(dec))), "matched": matched}


_INDEX_CACHE = {}


def formula_support(neutral_formula, precursor_mz, peaks, polarity, ppm_precursor=5.0, tol_ppm=3.0, **kw):
    """
    Candidate formula + MS/MS spectrum -> the evidence. Returns a dict with status:
      'no formula' | 'isotopologue peak' | 'precursor does not fit the formula' | 'too many sub-formulas' | 'no fragments' | 'tested'
    and, if tested: ion, ppm_precursor, n_fragments, n_matched, explained, decoy_mean, z, p_empirical, informative, matched.
    """
    if not isinstance(neutral_formula, str) or not neutral_formula.strip():
        return {"status": "no formula"}
    ion = candidate_ion(neutral_formula, precursor_mz, polarity, ppm=ppm_precursor)
    if ion is None:
        iso = isotope_precursor(neutral_formula, precursor_mz, polarity, ppm=ppm_precursor)
        if iso is not None:        # the MS/MS was triggered on an isotope peak of the compound (or of one of its adducts): not a failure of the formula, the formula is tested on the monoisotopic form
            return {"status": "isotopologue peak", "ion": iso[0], "isotope": iso[1], "ppm_precursor": iso[2]}
        return {"status": "precursor does not fit the formula"}
    name, ion_d, sign, err = ion
    key = (formula_string(ion_d), sign)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = subformula_index(ion_d, sign)
        if len(_INDEX_CACHE) > 400:                       # keep memory bounded: drop the oldest entry
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
    idx = _INDEX_CACHE[key]
    if idx is None:
        return {"status": "too many sub-formulas", "ion": name}
    r = explain_spectrum(idx, peaks, precursor_mz, tol_ppm=tol_ppm, **kw)
    if r["n_fragments"] == 0:
        return {"status": "no fragments", "ion": name, "ppm_precursor": err}
    r.update(status="tested", ion=name, ion_formula=formula_string(ion_d), ppm_precursor=err, n_subformulas=int(len(idx[0])), informative=bool(r["decoy_mean"] <= MAX_DECOY))
    return r


MAX_DECOY = 0.35           # above this share of decoy fragments explained by chance the test has no power (large molecules: very many sub-formulas)


def is_supported(r, min_z=3.0, min_matched=2, min_explained=0.5):
    """The default rule for 'formula supported by MS/MS': tested, at least `min_matched` fragments explained, at least `min_explained` of the fragment intensity explained, z >= `min_z`, and an informative test (decoys explained by chance <= MAX_DECOY)."""
    return bool(r.get("status") == "tested" and r["n_matched"] >= min_matched and r["explained"] >= min_explained and r["z"] >= min_z and r.get("informative", True))


def verdict(r, min_z=3.0, min_matched=2, min_explained=0.5):
    """One word for a formula_support result: 'supported', 'not supported', 'inconclusive' (a tested spectrum on a molecule so large that decoys match by chance), or the status text."""
    if r.get("status") != "tested":
        return r.get("status", "")
    if is_supported(r, min_z, min_matched, min_explained):
        return "supported"
    return "not supported" if r.get("informative", True) else "inconclusive"


# ----------------------------------------------------------------------------------------------
# asari annotation file (formula, name, resource)
# ----------------------------------------------------------------------------------------------

_RECORD_RE = re.compile(r"\(\s*'([A-Za-z][A-Za-z0-9]*)_(\d+\.\d+)'\s*,\s*'([^']*)'\s*,\s*(\d+)\s*\)")


def parse_db_records(text):
    """
    asari's matched_DB_records, e.g. "('C9H20NO2_174.149404', 'M[1+]', 2), ('C9H17NO_155.131014', 'M+H2O+H[1+]', 1)", -> [(formula, neutral mass, ion relation, n matches), ...].
    The first element of every record is the key of the known-compound database: <neutral formula>_<neutral mass>. This is where the candidate formulas of a mass-annotated feature are;
    asari's own neutral_formula column is usually empty in an annotation run.
    """
    return [(m.group(1), float(m.group(2)), m.group(3), int(m.group(4))) for m in _RECORD_RE.finditer(str(text))]


def candidate_formulas(neutral_formula, db_records):
    """Distinct candidate neutral formulas of one feature, in asari's order: neutral_formula first if it is filled, then those of the matched database records."""
    out = []
    for f in [str(neutral_formula).strip()] + [r[0] for r in parse_db_records(db_records)]:
        if f and f != "nan" and parse_formula(f) is not None and f not in out:
            out.append(f)
    return out


def read_asari_annotation(path):
    """
    asari_annotation_<mode>.tsv (asari's Feature_annotation.tsv) -> a DataFrame indexed by feature id with
    empcpd, neutral_formula, neutral_mass, name_1st_guess, db_shorts, db_records and `candidates` (the candidate formulas: neutral_formula plus the formulas in db_records). Column names are matched by pattern (asari writes the header with trailing spaces).
    """
    a = pd.read_csv(path, sep="\t", low_memory=False)
    a.columns = [str(c).strip() for c in a.columns]
    def pick(pat, pos):
        hit = [c for c in a.columns if re.search(pat, c, re.I)]
        return hit[0] if hit else (a.columns[pos] if pos < len(a.columns) else None)
    cols = {"feature": pick(r"id_number", 0), "empcpd": pick(r"interim_id", 4), "neutral_formula": pick(r"^neutral_formula$", 6), "neutral_mass": pick(r"neutral_formula_mass", 7),
            "name_1st_guess": pick(r"name_1st_guess", 8), "db_shorts": pick(r"matched_DB_shorts", 9), "db_records": pick(r"matched_DB_records", 10)}
    out = a[[c for c in cols.values() if c is not None]].copy()
    out.columns = [k for k, v in cols.items() if v is not None]
    out["feature"] = out["feature"].astype(str).str.strip()
    for c in ("neutral_formula", "name_1st_guess", "db_shorts", "db_records"):
        if c in out.columns:
            out[c] = out[c].where(out[c].notna(), "").astype(str).str.strip().replace({"nan": ""})
    out = out.drop_duplicates("feature").set_index("feature")
    nf = out["neutral_formula"] if "neutral_formula" in out.columns else pd.Series("", index=out.index)
    rec = out["db_records"] if "db_records" in out.columns else pd.Series("", index=out.index)
    out["candidates"] = [candidate_formulas(a, b) for a, b in zip(nf, rec)]
    return out


_RESOURCE_PATTERNS = [(r"HMDB\d+", "HMDB"), (r"\bLM[A-Z]{2}\d+", "LIPID MAPS"), (r"\bCHEBI[:_]?\d+", "ChEBI"), (r"\bC\d{5}\b", "KEGG"), (r"\bDB\d{5}\b", "DrugBank"),
                      (r"\bMSDIAL|\bMS-DIAL", "MS-DIAL"), (r"\bMassBank|\bMB\d+", "MassBank")]


def resources_of(text):
    """Resources named in an asari db_shorts / db_records string, inferred from the record-id prefixes (best effort; 'other' if none is recognised, '' if the text is empty)."""
    t = str(text)
    if not t.strip():
        return ""
    found = sorted({name for pat, name in _RESOURCE_PATTERNS if re.search(pat, t)})
    return ", ".join(found) if found else "other"


# ----------------------------------------------------------------------------------------------
# formula enumeration (used for tests and for the optional "no formula" case)
# ----------------------------------------------------------------------------------------------

def enumerate_formulas(neutral_mass, ppm=3.0, limits=None):
    """
    CHNOPS formulas with a monoisotopic neutral mass within `ppm` of `neutral_mass` (valid even-electron molecules: DBE >= 0 and an integer; H/C between 0.2 and 3.1).
    limits: max atoms per element, default C 70, H 140, N 12, O 24, P 3, S 3. A tool for tests and for looking at alternatives; not an identification.
    """
    lim = {"C": 70, "H": 140, "N": 12, "O": 24, "P": 3, "S": 3}
    lim.update(limits or {})
    atom = _m2c().atom_mass_dict
    tol = neutral_mass * ppm * 1e-6
    out = []
    for p in range(lim["P"] + 1):
        for s in range(lim["S"] + 1):
            for n in range(lim["N"] + 1):
                for o in range(lim["O"] + 1):
                    base = p * atom["P"] + s * atom["S"] + n * atom["N"] + o * atom["O"]
                    rem = neutral_mass - base
                    if rem < 0:
                        continue
                    for c in range(1, lim["C"] + 1):
                        h = round((rem - c * atom["C"]) / atom["H"])
                        if h < 0 or h > lim["H"]:
                            continue
                        m = base + c * atom["C"] + h * atom["H"]
                        if abs(m - neutral_mass) > tol:
                            continue
                        dbe2 = 2 * c + 2 - h + n + p
                        if dbe2 < 0 or dbe2 % 2 or not (0.2 <= h / c <= 3.1):
                            continue
                        out.append({"C": c, "H": h, "N": n, "O": o, "P": p, "S": s})
    return [{k: v for k, v in f.items() if v} for f in out]


# ----------------------------------------------------------------------------------------------
# why does a precursor not fit its candidate formula?
# ----------------------------------------------------------------------------------------------

PROTON = 1.00727646688
# mass differences (precursor minus the [M+H]+ / [M-H]- of the formula) that explain a mismatch; (value, label)
KNOWN_OFFSETS = {
    "pos": [(1.003355, "13C isotopologue (M+1)"), (2.00671, "two 13C (M+2)"), (-1.007825, "formula is already a cation (M+) or a [M-H]+ form"), (21.981942, "[M+Na]+"), (37.955882, "[M+K]+"),
            (17.026549, "[M+NH4]+"), (41.026549, "[M+ACN+H]+"), (18.010565, "[M+H2O+H]+"), (-18.010565, "[M-H2O+H]+"), (-17.026549, "[M-NH3+H]+"),
            (0.0, "no difference: the ion is [M+H]+, so the precursor differs from the formula by more than the ppm limit")],
    "neg": [(1.003355, "13C isotopologue (M+1)"), (2.00671, "two 13C (M+2)"), (35.976678, "[M+Cl]-"), (46.005479, "[M+HCOO]-"), (60.021129, "[M+CH3COO]-"), (-18.010565, "[M-H2O-H]-"),
            (21.981942, "[M+Na-2H]-"), (0.0, "no difference: the ion is [M-H]-, so the precursor differs from the formula by more than the ppm limit")],
}


def precursor_offsets(formulas, precursor_mz, polarity, tol=0.004):
    """
    For features whose candidate formula does not give the precursor: the difference between the precursor m/z and the [M+H]+ (positive) or [M-H]- (negative) of the formula,
    with the label of the known mass difference it matches: an adduct, an isotope peak (13C, 2 x 13C, 3 x 13C, 34S, 37Cl), or an adduct plus an isotope peak; else 'unassigned'.
    Returns a DataFrame (formula, precursor_mz, delta, label).
    """
    sign = 1 if polarity == "pos" else -1
    bases = [(v, l) for v, l in KNOWN_OFFSETS[polarity] if "13C" not in l]
    isos = [(0.0, "")] + [(v, f"{l} isotope peak") for v, l in ISOTOPE_SHIFTS]
    principal = {"no difference", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+HCOO]-", "[M+CH3COO]-"}
    table = []
    for dv, bl in bases:                      # exact adduct first, then principal adduct + isotope peak
        for iv, il in isos:
            if iv == 0.0:
                table.append((dv, bl))
            elif dv == 0.0 or any(bl.startswith(p) for p in principal):
                table.append((dv + iv, il.replace(" isotope peak", " isotope peak of the [M+H]+ / [M-H]- ion") if dv == 0.0 else f"{bl} + {il}"))
    rows = []
    for f, p in zip(formulas, precursor_mz):
        d = parse_formula(f)
        if d is None:
            continue
        delta = float(p) - (formula_mass(d) + sign * PROTON)
        label = next((lab for v, lab in table if abs(delta - v) <= tol), "unassigned")
        rows.append({"formula": f, "precursor_mz": float(p), "delta": delta, "label": label})
    return pd.DataFrame(rows, columns=["formula", "precursor_mz", "delta", "label"])
