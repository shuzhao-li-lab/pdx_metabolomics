"""
Shared configuration of the PDX pipeline (notebooks 01 - 04).

Everything that belongs to the PROJECT (folders, instrument modes, file-name rules, tool locations) lives here, so that a new
PDX data set only needs this file to be edited. Settings that belong to ONE step (asari parameters, ComBat options, ...) are in
cell 2 of the notebook that uses them.

Each notebook starts with
    import importlib, pdx_pipeline_config as cfg; importlib.reload(cfg)
so a change in this file is picked up by re-running the first cells (no kernel restart needed).
Keep this file in the same folder as the notebooks.
"""
import os, re, shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------------------------------------------- project
PROJECT_NAME = "SM_Oct2026_PDX"
# PDX_PROJECT_ROOT = folder that holds the project data (see the top-level README). Default: <repository>/project_data
PROJECT   = Path(os.environ.get("PDX_PROJECT_ROOT", Path(__file__).resolve().parent.parent / "project_data"))
STANDARDS_DIR = Path(os.environ.get("PDX_STANDARDS_DIR", PROJECT / "standards"))   # authentic-standard library, MS/MS libraries, ...
DATA_ROOT = PROJECT / PROJECT_NAME                        # <Batch>/ holds the Xcalibur sequence sheets and the RAW run folders
ANALYSIS  = PROJECT / f"{PROJECT_NAME}_analysis"          # everything the notebooks write (created if missing)
META_DIR  = ANALYSIS / "data" / "metadata"               # exact copies of the sequence sheets + injection_table.csv      (notebook 01)
MZML_ROOT = ANALYSIS / "data" / "mzml"                   # <mode>/<Batch>/<File Name>.mzML, permanent                    (notebook 01)
DESIGN_DIR = ANALYSIS / "design"                         # pdx_sample_metadata.csv, design tables and figure              (notebook 01)
OUTPUTS   = ANALYSIS / "outputs"                         # one folder per asari run: outputs/<RUN_TAG>/                  (notebooks 02-04)
META_PREFIX = "pdx"                                       # sequence-sheet copies are named <prefix>_<Batch>_<sheet>.csv

# The lab's sample sheet (one worksheet per batch: "batch 1", "batch 2", ...). None = no sample sheet; the design part of notebook 01 is skipped.
SAMPLE_SHEET = PROJECT / "090226_SM_batches_randomization.xlsx"

# Authentic standard library (JSON per mode), used by the annotation notebook (04).
# v3 is the newer library (v2 is older and NOT used). Notebook 04 prints the exact files it reads and stops if they are not of this version.
AUTH_VERSION = "v3"
AUTH_ROOT = Path(os.environ.get("PDX_AUTH_LIB_ROOT", STANDARDS_DIR / "AuthStdLibrary-main"))
MS2_LIB_DIR = Path(os.environ.get("PDX_MS2_LIB_DIR", STANDARDS_DIR / "MS2"))      # MS/MS libraries (MS-DIAL VS19, MoNA) used by notebooks 06-08
AUTH_DIR = AUTH_ROOT / AUTH_VERSION

# ThermoRawFileParser (same installation and flags as for the staph project; -f=1 gives mzML)
MONO_PATH   = Path(os.environ.get("MONO_PATH") or shutil.which("mono") or "mono")      # Mono runtime (only needed to convert .raw to mzML)
PARSER_PATH = Path(os.environ.get("THERMO_RAW_FILE_PARSER", PROJECT / "software" / "ThermoRawFileParser" / "ThermoRawFileParser.exe"))   # ThermoRawFileParser.exe (v1.7.4 was used)

# ----------------------------------------------------------------------------------------------------------------- modes and batches
MODE_POLARITY = {"HILICneg": "neg", "HILICpos": "pos", "RPneg": "neg", "RPpos": "pos"}     # chromatographic mode -> ionization polarity
MODES = list(MODE_POLARITY)
AUTH_LIB = {m: AUTH_DIR / f"{AUTH_VERSION}_authlib2024_{m.lower()}.json" for m in MODES}      # e.g. .../v3/v3_authlib2024_rppos.json

BATCHES_OVERRIDE = None          # e.g. ["Batch1", "Batch2", "Batch3", "Batch4"]; None = every Batch<n> folder (or sheet copy) found
N_SHEETS_PER_BATCH = 2           # RPneg+HILICpos and RPpos+HILICneg: one sequence sheet carries two modes, interleaved


def _batch_number(name):
    return int(re.search(r"\d+", name).group())


def detect_batches():
    """Batch names in numerical order: Batch<n> folders under DATA_ROOT, plus the sheet copies already in META_DIR."""
    if BATCHES_OVERRIDE:
        return list(BATCHES_OVERRIDE)
    found = set()
    if DATA_ROOT.is_dir():
        found |= {p.name for p in DATA_ROOT.iterdir() if p.is_dir() and re.fullmatch(r"Batch\d+", p.name)}
    if META_DIR.is_dir():
        for p in META_DIR.glob(f"{META_PREFIX}_Batch*_*.csv"):
            hit = re.match(rf"{META_PREFIX}_(Batch\d+)_", p.name)
            if hit:
                found.add(hit.group(1))
    return sorted(found, key=_batch_number)


BATCHES = detect_batches()

# ----------------------------------------------------------------------------------------------------------------- file-name rules
# Every injection is assigned one class from its File Name. Ordered, first match wins (this keeps ProcessedBlank_* out of the solvent blanks).
CLASS_RULES = [
    (r"^processedblank",   "processed_blank"),    # Blank_IS: blank carried through sample preparation
    (r"^(solvent)?blank",  "solvent_blank"),      # SolventBlank_* and Blank_*
    (r"^qstd",             "standard_qstd"),      # authentic standard mix
    (r"^nist",             "reference_nist"),     # NIST SRM1950
    (r"^pooledtumor",      "pooled_qc"),          # pooled study QC
    (r"^sm_pdx",           "biological"),         # tumor sample
]
ASARI_CLASSES    = {"biological", "solvent_blank", "processed_blank", "pooled_qc"}   # injections that go through asari (all batches together)
ANALYSIS_CLASSES = {"biological"}                                                    # injections that reach the statistics

TUMOR_KEY_REGEX = r"_(\d+)$"     # injection number at the end of a tumor's File Name; the same tumor has the same number in all four modes

# Tissue codes (leading letters of the Sample ID). An unknown code stops the notebook, which catches typos. None = do not check.
TISSUE_OK = {"AP", "BL", "BN", "CN", "LG", "PA", "PCB", "SA", "SCLCPEF", "SK", "SN", "ST"}
SAMPLE_RE = re.compile(r"^(?P<model>(?P<code>[A-Za-z]+)\d+(?:[Ff]\d+)?)")


def classify(file_name):
    name = str(file_name).strip().lower()
    return next((label for pat, label in CLASS_RULES if re.search(pat, name)), "UNCLASSIFIED")


def parse_sample(sample_id):
    """(tissue code, model, replicate) from a tumor Sample ID: code = leading letters, model = code + digits (+ F<digits>), replicate = trailing _<n>.
    The model is best effort (a few IDs are written without the space before P0); the sample sheet is the authority (notebook 01)."""
    sid = str(sample_id).strip()
    m = SAMPLE_RE.match(sid)
    if not m:
        return pd.NA, pd.NA, pd.NA
    rep = re.search(r"_(\d+)$", sid)
    return m.group("code").upper(), m.group("model").upper(), int(rep.group(1)) if rep else pd.NA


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
