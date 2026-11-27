"""Paths, labels, colours and annotation-level definitions of the PDX atlas notebooks.  EDIT THIS FILE ONLY.

Layout assumed (relative to PROJECT/analysis; PROJECT is set by the environment variable PDX_PROJECT_ROOT):
  ROOT/analysis_SM/outputs/<run>/reports/{raw,combat,annotation}      ROOT/analysis_SM/outputs/ms2_lcmsms/<ms2_run>/...
  ROOT/analysis_MT/outputs/<run>/reports/{raw,combat,annotation}      ROOT/analysis_MT/outputs/ms2_dda/<ms2_run>/...
  ROOT/combined_analysis/                                             (older combined tables; only used for cross-checks)
To run on a copy of the data without editing this file, set ATLAS_OVERRIDE_JSON to a json file such as
  {"ROOT": "/tmp/copy", "OUT_DIR": "/tmp/atlas_out", "RUN_MIRROR": false, "COHORT_OUTPUTS": {"SM": "/tmp/copy/SM/outputs", "MT": "/tmp/copy/MT/outputs"}, "COHORT_UPDATE": {"MT": {"combat": "combat_7batches_v2"}}}
"""
import json, os
from pathlib import Path

# PDX_PROJECT_ROOT = folder that holds analysis/ (pipeline outputs) and data/ (external tables). Default: <repository>/project_data
PROJECT = Path(os.environ.get("PDX_PROJECT_ROOT", Path(__file__).resolve().parent.parent / "project_data"))
STANDARDS_DIR = Path(os.environ.get("PDX_STANDARDS_DIR", PROJECT / "standards"))
ROOT = PROJECT / "analysis"
OUT_DIR = Path("atlas_output")                       # figures (pdf + png) and source-data tables go here
LEGACY_SRC = Path(__file__).resolve().parent / "legacy"   # copies of pdx_combine.py, pdx_dda_viz.py, pdx_dda_lcmsms.py, pdx_dda_scorecard.py, pdx_dda_formula.py (only for the mirror plots); see legacy/README.md
RUN_MIRROR = True                                    # needs the MS/MS libraries (LIB_DIR) and the asari MS/MS projects; set False to skip panel F

# ---- the two cohorts (names used in all figures) -------------------------------------------------------------------
# MS/MS runs live in  <outputs>/<ms2_dir>/<ms2_run>/  i.e.
#   SM: ROOT/analysis_SM/outputs/ms2_lcmsms/2026-11-06      MT: ROOT/analysis_MT/outputs/ms2_dda/2026-11-09
# (set ms2_path to a full folder to use another location; panel f follows the same folder)
COHORTS = {
    "SM": dict(label="SM cohort", outputs=ROOT / "analysis_SM" / "outputs", run="2026-11-02", combat="combat_4batches_log2",
               ms2_dir="ms2_lcmsms", ms2_run="2026-11-06", ms2_path=None, ms2_kind="AcquireX on pooled tumors", n_batches_design=3),
    "MT": dict(label="MT cohort", outputs=ROOT / "analysis_MT" / "outputs", run="2026-11-03", combat="combat_7batches_v2",
               ms2_dir="ms2_dda", ms2_run="2026-11-09", ms2_path=None, ms2_kind="DDA on pooled tumors", n_batches_design=7),
}
MODES = ["HILICneg", "HILICpos", "RPneg", "RPpos"]

# ---- the paper shows ONE dataset acquired in two campaigns ----------------------------------------------------------
ATLAS_NAME = "PDX metabolomics atlas"
CAMPAIGN = {"SM": "campaign 1", "MT": "campaign 2"}   # only used in footnotes and tables; the figures merge the two
MATCH_PPM = 5.0                                       # cross-campaign matching of features: m/z tolerance
MATCH_RT_TOL_S = 20.0                                 # ... retention-time tolerance AFTER the LOWESS drift correction (advisor: 30 s; the notebook reports 10/20/30 s with decoys)
MATCH_RT_TOLS_TESTED = (10.0, 20.0, 30.0)
DECOY_SHIFT_PPM = 25.0                                # decoy: m/z of campaign 2 shifted by this much, then matched again (random matches only)

# ---- tumour types: one palette for ALL figures --------------------------------------------------------------------
MERGE_TYPES = {"Colon": "Colorectal", "Rectum": "Colorectal"}          # applied to the column cancer_type everywhere
TYPE_ORDER = ["Brain", "Breast", "Lung", "Colorectal", "Bladder", "Stomach", "Pancreas", "Appendix", "Anal", "Skin", "Soft Tissue"]
TYPE_COLORS = {"Brain": "#5E548E", "Breast": "#C9184A", "Lung": "#E69F00", "Colorectal": "#2A9D8F", "Bladder": "#3E4C59", "Stomach": "#8C6D31",
               "Pancreas": "#56B4E9", "Appendix": "#CC79A7", "Anal": "#9AA5B1", "Skin": "#D55E00", "Soft Tissue": "#A6761D"}

# ---- annotation levels --------------------------------------------------------------------------------------------
# Evidence class of the pipeline (notebooks 06-09) -> level used in the paper.  The mapping follows Schymanski et al. 2014 (levels 1-5);
# check the wording with your advisor and the journal's reporting rules.  Change the right-hand side only.
LEVEL_OF_EVIDENCE = {
    "standard + MS/MS agree": "L1a",   # authentic standard of the lab library (RT + m/z) AND MS/MS library hit for the same compound
    "standard only":          "L1b",   # authentic standard (RT + m/z), no MS/MS hit
    "MS/MS only":             "L2",    # MS/MS library spectrum match (MS-DIAL VS19 / MoNA), no standard
    "formula supported":      "L3/4",  # formula from isotopes + adducts (khipu) supported by MS/MS fragments; no structure
    "mass candidate only":    "L5",    # accurate mass matches a database candidate only
    "no annotation":          "U",     # empirical compound that passed the quality filters but has no annotation
}
LEVEL_ORDER = ["L1a", "L1b", "L2", "L3/4", "L5", "U"]
LEVEL_LABEL = {"L1a": "Level 1: standard + MS/MS", "L1b": "Level 1: standard (RT + m/z)", "L2": "Level 2: MS/MS library match",
               "L3/4": "Level 3/4: formula supported", "L5": "Level 5: m/z candidate", "U": "Unannotated, passed quality filters"}
LEVEL_COLORS = {"L1a": "#009E73", "L1b": "#5FBF9F", "L2": "#CC79A7", "L3/4": "#E69F00", "L5": "#BBBBBB", "U": "#E6E6E6"}

UNANNOTATED_COLOR = "#4C6FA5"                         # unannotated compounds that passed the filters (panel d, supplementary quality panel)
MEMBERSHIP_COLORS = {"SM only": "#8E6BBE", "both campaigns": "#E4572E", "MT only": "#17BEBB"}
MEMBERSHIP_LABELS = {"SM only": "seen in campaign 1 only", "both campaigns": "seen in both campaigns", "MT only": "seen in campaign 2 only"}
QUALITY_COLORS = {"standard (level 1)": "#009E73", "m/z candidate": "#BBBBBB", "unannotated": "#4C6FA5"}

# ---- model-level analysis (Figure 2) ---------------------------------------------------------------------------
MODEL_MIN_DETECTION = 0.5          # a compound is "present" in a PDX model if it is detected in >= 50% of the pieces of that model; otherwise the model mean is missing
EFFECT_MIN = 0.5                   # |log2 fold change| of a call (tiers A, B)
Q_CALL = 0.05                      # FDR (Benjamini-Hochberg across all compounds of the comparison) of a call in tiers A and B
TIER_C_Z = 3.0                     # tier C: robust z (median/MAD of the other models) of the single model
TIER_C_DIFF = 1.0                  # tier C: |log2 difference| of the model mean from the median of the other models
TIER_C_PIECE_DIFF = 0.5            # tier C: every piece (and every mouse) of the model must lie on the same side, at least this far from the median
N_PERM_A = 300                     # random label sets for the tier A calibration
# comparisons inside a campaign: type -> list of models is taken from the manifest; these models are left out of the tests of their type (kept in the rest)
EXCLUDE_FROM_TYPE_TESTS = {"TM00360_SA0082": "Brain"}      # rhabdomyosarcoma labeled Brain in the SM sample sheet: not a glioblastoma
TIER_OF_TYPE = {"Brain": "A", "Breast": "A", "Lung": "A", "Colorectal": "A", "Bladder": "B", "Stomach": "C", "Pancreas": "C", "Appendix": "C", "Anal": "C", "Skin": "C", "Soft Tissue": "C"}
COMBAT_DIR_OVERRIDE = {}           # e.g. {"MT": "/path/to/combat_7batches_v2"}; default: reports/combat/<combat tag>

# drugs, dietary, plant, library-tag and salt forms: left out of the heatmap rows (same list as in the earlier robust-metabolite analysis, plus common dietary isoflavones)
EXOGENOUS_REGEX = (r"penicillin|neotame|acetaminophen|hepes|tolbutamide|abietic|panthenol|fexofenadine|zearalenone|norepinephrine|lipoic|persicaxanthin|eugenol|didodecyl|valerophenone|oxipurinol|dodecylbenzene|"
                   r"hemiariensin|arecoline|indoline|tetracyclo|bitartrate|dopa$|lumichrome|riboflavin|cellobiose|trehalose|maltose|galactitol|gluconolactone|sodium salt|chloride|hcl|dihydrate|anhydrous|"
                   r"genistein|daidzein|indole-3-acetamide|piperine")

# ---- primary vs metastatic (Figure 3) -----------------------------------------------------------------------------
GEM_YML = Path(os.environ.get("PDX_GEM_YML", STANDARDS_DIR / "Human-GEM" / "model" / "Human-GEM.yml"))      # Human-GEM (downloaded from github.com/SysBioChalmers/Human-GEM, model/Human-GEM.yml, 7.5 MB)
GEM_URL = "https://raw.githubusercontent.com/SysBioChalmers/Human-GEM/main/model/Human-GEM.yml"
MT_SAMPLE_INFO = ROOT.parent / "data" / "data_MT" / "metadata" / "20240125_sample_info.xlsx"   # JAX model table of the MT campaign (Tumor Type of the implanted patient tumor); copy the file here
MCG_PERMUTATIONS = int(os.environ.get("ATLAS_MCG_PERMUTATIONS", 1000))    # mummichog permutations
MCG_FEATURE_P = 0.05               # features with a block-level p below this are the mummichog hits
MCG_MIN_OVERLAP = 3                # a mummichog pathway needs at least this many hit compounds
MCG_PPM = 5.0
RNA_DIRS = [ROOT.parent / "data" / "pdx_models" / "E-MTAB-9153", ROOT.parent / "data" / "pdx_models" / "E-MTAB-9204"]   # ArrayExpress folders: one txt per sample <model>_<sample>.txt (source_name, gene_symbol, ensembl_gene_id, normalized_expression, tpm) + sdrf
RNA_MAX_PASSAGE = 2                      # samples of passage P0-P2 only (the metabolomics samples are P0-P2); later passages are ignored
META_SEARCH_DIR = ROOT.parent                  # folder searched (recursively) for the model metadata workbooks 00_PDX_design_all_samples.xlsx and 20240125_sample_info*.xlsx
GEM_METABOLITES_TSV = ROOT.parent / "data" / "metabolites.tsv"          # Human-GEM annotation table of the metabolites (HMDB, KEGG, ChEBI, PubChem, LIPID MAPS, InChI), from the model folder of the Human-GEM repository
REFMET_FILE = ROOT.parent / "data" / "refmet.json"          # RefMet table (REST download: https://www.metabolomicsworkbench.org/rest/refmet/all/json) or the output of the RefMet name converter; if the file is missing the folder META_SEARCH_DIR is searched
CPTAC_DIR = ROOT.parent / "data" / "data_from_papers" / "Wang Cancer Cell 2021" / "ScienceDirect_files_19Nov2026_19-58-49.102"      # supplementary tables of Wang et al. 2021 Cancer Cell (CPTAC glioblastoma): the *mmc2.xlsx and *mmc3.xlsx files are searched anywhere under this folder
LIT_DIR = ROOT.parent / "literature"      # folders "Li 2019 Nat Med", "Rao Nat Metab 2025", "Abuhusain 2013 J Biol Chem" with the supplementary workbooks
GEM_PPM = 5.0                      # neutral-mass tolerance for the Human-GEM matching
MIN_CLASS_COMPOUNDS = 5            # lipid classes with fewer measured compounds are not tested
MIN_PATHWAY_COMPOUNDS = 5          # pathways with fewer matched compounds are not tested

# thresholds that define a "good quality" feature in the quality panel (they only describe; the filters of notebooks 02-03 decide)
QUALITY = dict(min_snr=10, min_tumor_detection=0.7)

# ---- iPSC atlas annotation library (MS/MS spectra with retention times; four JSON files, one per LC-MS mode) -------------
IPSC_LIB_DIR = Path(os.environ.get("PDX_IPSC_LIB_DIR", STANDARDS_DIR / "iPSC_atlas"))   # folder with v1_iPSCatlas_<hilicneg|hilicpos|rpneg|rppos>_MSMS_*.json
USE_IPSC_LIBRARY = True            # True: the notebooks read the evidence table that notebook 00 writes (pipeline evidence + iPSC library hits); False: the original pipeline evidence table
IPSC_MIN_COSINE = 0.7              # library entries are used when their own match to the public library had cosine >= this ...
IPSC_MIN_PEAKS = 2                 # ... and at least this many matched peaks (the pass criteria of the MS/MS annotation of the pipeline)
IPSC_MIN_TIER = "B"                # tier of a DDA feature hit (A best) that counts as MS/MS evidence, as in the pipeline
IPSC_RT_TOL_S = 30.0               # retention-time window (after the offset of the cohort and mode is removed) of the optional m/z + RT candidates
IPSC_PPM = 5.0                     # m/z tolerance of the optional m/z + RT candidates

# ---- optional override ---------------------------------------------------------------------------------------------
if os.environ.get("ATLAS_OVERRIDE_JSON"):
    _o = json.load(open(os.environ["ATLAS_OVERRIDE_JSON"]))
    for _k, _v in _o.items():
        if _k in ("ROOT", "OUT_DIR", "LEGACY_SRC"):
            globals()[_k] = Path(_v)
        elif _k == "RUN_MIRROR":
            RUN_MIRROR = bool(_v)
        elif _k == "COHORT_OUTPUTS":
            for _c, _p in _v.items():
                COHORTS[_c]["outputs"] = Path(_p)
        elif _k == "RNA_DIRS":
            RNA_DIRS = [Path(x) for x in _v]
        elif _k == "RNA_MAX_PASSAGE":
            RNA_MAX_PASSAGE = int(_v)
        elif _k == "LIT_DIR":
            LIT_DIR = Path(_v)
        elif _k == "CPTAC_DIR":
            CPTAC_DIR = Path(_v)
        elif _k == "REFMET_FILE":
            REFMET_FILE = Path(_v)
        elif _k == "GEM_METABOLITES_TSV":
            GEM_METABOLITES_TSV = Path(_v)
        elif _k == "META_SEARCH_DIR":
            META_SEARCH_DIR = Path(_v)
        elif _k == "MT_SAMPLE_INFO":
            MT_SAMPLE_INFO = Path(_v)
        elif _k == "GEM_YML":
            GEM_YML = Path(_v)
        elif _k == "IPSC_LIB_DIR":
            IPSC_LIB_DIR = Path(_v)
        elif _k == "USE_IPSC_LIBRARY":
            USE_IPSC_LIBRARY = bool(_v)
        elif _k == "COMBAT_DIR_OVERRIDE":
            COMBAT_DIR_OVERRIDE.update(_v)
        elif _k == "COHORT_UPDATE":          # e.g. {"MT": {"combat": "combat_7batches_log2"}}
            for _c, _d in _v.items():
                COHORTS[_c].update(_d)
