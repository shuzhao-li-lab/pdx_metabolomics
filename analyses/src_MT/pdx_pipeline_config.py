"""
Shared configuration of the PDX pipeline, set for PROJ-121 (JAX PDX brain + breast cancer, 7 batches, 4 modes).

Everything that belongs to the PROJECT (folders, instrument modes, file-name and Sample-ID rules, tool locations) lives here, so that a new data set only needs this file
(and cell 2 of notebook 01) to be edited. Settings that belong to ONE step (asari parameters, ComBat options, ...) are in cell 2 of the notebook that uses them.

Each notebook starts with
    import importlib, pdx_pipeline_config as cfg; importlib.reload(cfg)
so a change in this file is picked up by re-running the first cells (no kernel restart needed). Keep this file in the same folder as the notebooks.

Layout of the raw data of this project (one folder per batch; two run folders per batch; every run folder holds the RAW files of TWO modes (interleaved) and its own sequence sheet):

    data/20240709-batch01/20240709-HILICneg-RPpos/  MT_20240709_001.raw ... 20240709-HILICneg-RPpos.csv
                         /20240710-HILICpos-RPneg/  MT_20240710_001.raw ... 20240710-HILICpos-RPneg.csv
    data/20240711-batch02/ ...
"""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------------------------------------------- project
# LAYOUT since the reorganisation (Nov 2026):
#   PROJECT/analysis/analysis_MT/design/    pdx_sample_metadata.csv, design tables and figure                (notebook 01)
#   PROJECT/analysis/analysis_MT/outputs/   <RUN_TAG>/{HILICneg,...,reports/{raw,combat,annotation}}      (notebooks 02-04)
#                                           ms2_dda/<MS2_RUN_TAG>/                                           (notebooks 05-10)
#   PROJECT/data/...                        raw batch folders, the metadata copies (injection_table.csv) and the mzML tree; WHERE exactly is found
#                                           automatically (see _find_dir below) or set in the OVERRIDES. Run `python check_paths.py` to see what was found.
import os, shutil
PROJECT_NAME = "Proj-121-JAX-PDX-brain-breast-cancer"
# PDX_PROJECT_ROOT = folder that holds data/ and analysis/ (see the top-level README). Default: <repository>/project_data
PROJECT   = Path(os.environ.get("PDX_PROJECT_ROOT", Path(__file__).resolve().parent.parent / "project_data"))
STANDARDS_DIR = Path(os.environ.get("PDX_STANDARDS_DIR", PROJECT / "standards"))   # authentic-standard library, MS/MS libraries, ...
ANALYSIS  = PROJECT / "analysis" / "analysis_MT"          # everything the notebooks write (created if missing; the raw-data tree is never written to)
DESIGN_DIR = ANALYSIS / "design"                         # pdx_sample_metadata.csv, design tables and figure              (notebook 01)
OUTPUTS   = ANALYSIS / "outputs"                         # one folder per asari run: outputs/<RUN_TAG>/                  (notebooks 02-04)
META_PREFIX = "pdx"                                       # sequence-sheet copies are named <prefix>_<Batch>_<run folder>.csv

# OVERRIDES: set a path here to stop the automatic search (None = search)
DATA_ROOT_OVERRIDE = None     # folder that holds the <date>-batch<nn> folders with the RAW files
META_DIR_OVERRIDE  = None     # folder with injection_table.csv and the sequence-sheet copies
MZML_ROOT_OVERRIDE = None     # folder with <mode>/<Batch>/<raw file name>.mzML

_BATCH_RE = r"^\d{8}-batch(\d+)$"
_SEARCH_ROOTS = [PROJECT / "data", ANALYSIS, PROJECT / PROJECT_NAME, PROJECT / f"{PROJECT_NAME}_analysis"]


def _walk_dirs(root, max_depth):
    root = Path(root)
    if not root.is_dir():
        return
    queue = [(root, 0)]
    while queue:
        p, d = queue.pop(0)
        yield p
        if d < max_depth:
            try:
                kids = sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith("."))
            except (PermissionError, OSError):
                continue
            queue.extend((k, d + 1) for k in kids)


def _find_dir(test, roots=None, prefer=("121", "mt"), max_depth=4):
    """First folder (breadth first, shallow and project-named folders preferred) under the search roots for which test(folder) is True; None if none."""
    hits = []
    for r in (roots or _SEARCH_ROOTS):
        for p in _walk_dirs(r, max_depth):
            try:
                if test(p):
                    hits.append(p)
            except (PermissionError, OSError):
                pass
    hits.sort(key=lambda p: (-sum(w in str(p).lower() for w in prefer), len(p.parts)))
    return hits[0] if hits else None


def _has_batch_dirs(p):
    return any(re.match(_BATCH_RE, c.name) for c in p.iterdir() if c.is_dir())


def _has_mode_dirs(p):
    return p.name.lower() == "mzml" and any((p / m).is_dir() for m in ("HILICneg", "HILICpos", "RPneg", "RPpos"))


DATA_ROOT = Path(DATA_ROOT_OVERRIDE) if DATA_ROOT_OVERRIDE else (_find_dir(_has_batch_dirs) or PROJECT / "data")
META_DIR  = Path(META_DIR_OVERRIDE) if META_DIR_OVERRIDE else (_find_dir(lambda p: (p / "injection_table.csv").is_file()) or ANALYSIS / "data" / "metadata")
MZML_ROOT = Path(MZML_ROOT_OVERRIDE) if MZML_ROOT_OVERRIDE else (_find_dir(_has_mode_dirs) or ANALYSIS / "data" / "mzml")


def describe_paths():
    """Table of every folder the notebooks use and whether it exists (python check_paths.py prints it)."""
    rows = [("PROJECT", PROJECT), ("ANALYSIS", ANALYSIS), ("DESIGN_DIR", DESIGN_DIR), ("OUTPUTS", OUTPUTS), ("DATA_ROOT (raw batch folders)", DATA_ROOT),
            ("META_DIR (injection_table.csv)", META_DIR), ("MZML_ROOT (mzML tree)", MZML_ROOT), ("AUTH_DIR (standard library)", AUTH_DIR)]
    rows += [(f"asari run {p.name}", p) for p in sorted(OUTPUTS.iterdir()) if p.is_dir() and p.name[:2] == "20"] if OUTPUTS.is_dir() else []
    return pd.DataFrame([{"what": w, "path": str(p), "exists": Path(p).exists()} for w, p in rows])


# The lab's sample sheet is not used in this project: tissue, PDX model and mouse are read from the Sample IDs (see parse_sample_id below). None = no sample sheet.
SAMPLE_SHEET = None

# Authentic standard library (JSON per mode), used by the annotation notebook (04).
# v3 is the newer library (v2 is older and NOT used). Notebook 04 prints the exact files it reads and stops if they are not of this version.
AUTH_VERSION = "v3"
AUTH_ROOT = Path(os.environ.get("PDX_AUTH_LIB_ROOT", STANDARDS_DIR / "AuthStdLibrary-main"))
MS2_LIB_DIR = Path(os.environ.get("PDX_MS2_LIB_DIR", STANDARDS_DIR / "MS2"))      # MS/MS libraries (MS-DIAL VS19, MoNA) used by notebooks 06-08
AUTH_DIR = AUTH_ROOT / AUTH_VERSION

# ThermoRawFileParser (same installation and flags as for the staph project; -f=1 gives mzML)
MONO_PATH   = Path(os.environ.get("MONO_PATH") or shutil.which("mono") or "mono")      # Mono runtime (only needed to convert .raw to mzML)
PARSER_PATH = Path(os.environ.get("THERMO_RAW_FILE_PARSER", PROJECT / "software" / "ThermoRawFileParser" / "ThermoRawFileParser.exe"))   # ThermoRawFileParser.exe (v1.7.4 was used)

# ----------------------------------------------------------------------------------------------------------------- modes
MODE_POLARITY = {"HILICneg": "neg", "HILICpos": "pos", "RPneg": "neg", "RPpos": "pos"}     # chromatographic mode -> ionization polarity
MODES = list(MODE_POLARITY)
AUTH_LIB = {m: AUTH_DIR / f"{AUTH_VERSION}_authlib2024_{m.lower()}.json" for m in MODES}      # e.g. .../v3/v3_authlib2024_rppos.json

# How a mode is recognised in text. The file names of this project do NOT carry the mode: it is read from the Xcalibur Instrument Method
# (e.g. "..._MT_HILIC_neg_Aria_FS_60k_20min", "..._MT_RP_pos_...") and checked against the name of the run folder ("20240709-HILICneg-RPpos").
MODE_PATTERNS = {"HILICneg": r"HILIC[_ -]?neg", "HILICpos": r"HILIC[_ -]?pos", "RPneg": r"RP[_ -]?neg", "RPpos": r"RP[_ -]?pos"}
N_SHEETS_PER_BATCH = 2           # two run folders per batch: HILICneg+RPpos and HILICpos+RPneg

# ----------------------------------------------------------------------------------------------------------------- batches
BATCH_DIR_REGEX = _BATCH_RE      # batch folder name -> batch number; the batch is called Batch<number> everywhere (20240709-batch01 -> Batch1)
BATCHES_OVERRIDE = None                      # e.g. ["Batch1", "Batch2"] to use only some batches; None = every batch folder found


def _batch_number(name):
    return int(re.search(r"\d+", name).group())


def discover_batch_dirs():
    """{ "Batch1": <data>/20240709-batch01, ... } for every batch folder under DATA_ROOT."""
    out = {}
    if DATA_ROOT.is_dir():
        for p in DATA_ROOT.iterdir():
            hit = re.match(BATCH_DIR_REGEX, p.name)
            if p.is_dir() and hit:
                out[f"Batch{int(hit.group(1))}"] = p
    return dict(sorted(out.items(), key=lambda kv: _batch_number(kv[0])))


BATCH_DIRS = discover_batch_dirs()


def detect_batches():
    """Batch names in numerical order: the batch folders under DATA_ROOT, plus the sheet copies already in META_DIR (when the raw data are gone)."""
    if BATCHES_OVERRIDE:
        return list(BATCHES_OVERRIDE)
    found = set(BATCH_DIRS)
    if META_DIR.is_dir():
        for p in META_DIR.glob(f"{META_PREFIX}_Batch*_*.csv"):
            hit = re.match(rf"{META_PREFIX}_(Batch\d+)_", p.name)
            if hit:
                found.add(hit.group(1))
    return sorted(found, key=_batch_number)


BATCHES = detect_batches()

# ----------------------------------------------------------------------------------------------------------------- injection classes
# The class of an injection is read from its SAMPLE ID (the File Names are all "MT_<date>_<number>"). Ordered, first match wins.
# Injections acquired with a DDA (MS/MS) method are their own class: they are for MS2 identification later and are not quantified.
CLASS_RULES = [
    (r"^ProcessBlank\+IS",                  "processed_blank_is"),   # process blank with internal standards
    (r"^ProcessBlank",                       "processed_blank"),      # blank carried through sample preparation
    (r"^(Solvent)?Blank",                    "solvent_blank"),
    (r"^Qstd",                               "standard_qstd"),        # authentic standard mix: its retention times can calibrate the standard library
    (r"^NIST",                               "reference_nist"),       # NIST SRM1950
    (r"^(Brain|Breast)_Pooled_sample_\d+$",  "pooled_qc"),            # pooled study QC, one pool per tissue (Brain, Breast)
    (r"^\d-[A-Z]\d+-TM\d+_",                "biological"),           # tumor: <box>-<position>-<model>-<sample name>_<chromatography 001/002>
]
DDA_PATTERN = r"DDA"
ASARI_CLASSES    = {"biological", "solvent_blank", "processed_blank", "processed_blank_is", "pooled_qc"}   # injections that go through asari (all batches together)
ANALYSIS_CLASSES = {"biological"}                                                                          # injections that reach the statistics

# Sample IDs of tumors:  4-F1-TM00107_BR1936-BR1936F227 P1 ID 344_001
#                        box-position-model id-sample name (+ passage, aliquot)-_chromatography (001 = the HILIC modes, 002 = the RP modes)
SAMPLE_ID_RE = re.compile(r"^(?P<box>\d)-(?P<box_position>[A-Z]\d+)-(?P<model_id>TM\d+_(?P<code>[A-Z]+)\d+)-(?P<name>.+?)(?:_(?P<chromatography>\d{3}))?$")
POOL_RE = re.compile(r"^(?P<pool>Brain|Breast)_Pooled_sample_\d+$")
CODE_TO_TISSUE = {"BN": "Brain", "SN": "Brain", "BR": "Breast"}       # letters of the PDX model id (TM00107_BR1936 -> BR -> Breast)
TISSUE_OK = {"Brain", "Breast"}                                          # an unknown tissue stops notebook 01 (catches typos). None = do not check.


def classify_injection(file_name, sample_id, instrument_method=""):
    """Injection class from the Sample ID (and the instrument method for DDA runs)."""
    if re.search(DDA_PATTERN, str(instrument_method), re.I) or re.search(DDA_PATTERN, str(sample_id)):
        return "dda_pooled"
    sid = str(sample_id).strip()
    return next((label for pat, label in CLASS_RULES if re.search(pat, sid, re.I)), "UNCLASSIFIED")


def classify(text):
    return classify_injection(text, text)


def parse_sample_id(sample_id):
    """Dict with the identity of a tumor Sample ID, or None.
    sample_id = the ID without the chromatography suffix (the same tumor is injected under _001 in the HILIC modes and _002 in the RP modes)."""
    m = SAMPLE_ID_RE.match(str(sample_id).strip())
    if not m:
        return None
    d = m.groupdict()
    name = d["name"]
    f = re.search(r"F(\d+)", name)
    passage = re.search(r"\b(P\d+)\b", name)
    base = str(sample_id).strip()
    if d.get("chromatography"):
        base = base[: -len(d["chromatography"]) - 1]
    base = base.rstrip()
    return {"sample_id": base, "box": d["box"], "box_position": d["box_position"], "model_id": d["model_id"], "tissue": CODE_TO_TISSUE.get(d["code"], d["code"]),
            "mouse_id": str(int(f.group(1))) if f else None, "mouse": f"{d['model_id']}|{int(f.group(1))}" if f else None, "passage": passage.group(1) if passage else None, "name": name.strip()}


def pool_of(sample_id):
    m = POOL_RE.match(str(sample_id).strip())
    return m.group("pool") if m else None


# ----------------------------------------------------------------------------------------------------------------- run folders
RAW_SUBDIR    = Path("reports") / "raw"        # asari tables exactly as asari wrote them (notebook 02). NEVER modified afterwards.
COMBAT_SUBDIR = Path("reports") / "combat"     # ComBat-corrected tables, one sub-folder per correction (notebook 03)
ANNOT_SUBDIR  = Path("reports") / "annotation"   # annotation tables, one sub-folder per correction (notebook 04)


def new_run_tag():
    return datetime.now().strftime("%Y-%m-%d")


def resolve_run_dir(run_tag, needs):
    """OUTPUTS/<run_tag>, or for run_tag == "latest" the newest folder that contains the path `needs` (relative to the run folder)."""
    if run_tag != "latest":
        return OUTPUTS / run_tag
    runs = sorted(p for p in OUTPUTS.iterdir() if (p / needs).exists()) if OUTPUTS.is_dir() else []
    if not runs:
        raise FileNotFoundError(f"no run folder under {OUTPUTS} contains {needs}; run the earlier notebook first")
    return runs[-1]


def write_new(path, overwrite=False):
    """Return `path` if it can be written without destroying anything; raise if the file exists (originals are never overwritten)."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Nothing was overwritten. Use a new COMBAT_TAG (or set OVERWRITE = True for this run only).")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
