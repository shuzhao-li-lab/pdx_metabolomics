# Code for reproducing the analyses of the PDX metabolomics atlas

This repository holds the code of the paper **"A metabolomic atlas of patient-derived xenografts reveals shared and distinct metabolic phenotypes across cancer types"**.
The repository has three folders; each has its own `README.md` with the details.

| Folder | What it is | Notebooks |
|---|---|---|
| `src_SM/` | Pipeline for the **SM cohort** (AcquireX MS/MS): raw files -> mzML -> asari -> ComBat -> annotation -> MS/MS annotation | `01` ... `10` |
| `src_MT/` | Same pipeline for the **MT cohort** (DDA MS/MS of pooled tumors) | `01` ... `10` |
| `src_atlas/` | Figures, source-data tables and statistics of the paper, made from the outputs of the two pipelines | `00` ... `09` |

`src_atlas/atlas_output/` contains the figures and the `source_data/` tables that were produced for the paper, for comparison with a new run.

## Quick start
```bash
git clone <this repository> && cd <this repository>
pip install -r requirements.txt                    # Python 3.9.6 was used; versions are pinned
export PDX_PROJECT_ROOT=/path/to/project_data      # see "Where the code looks for files"

# 1. pipeline of each cohort: open the notebooks in order 01 -> 10 (jupyter lab)
cd src_MT && python check_paths.py                 # optional: shows which folders were found
# 2. figures of the paper
cd ../src_atlas && python run_figure_stack.py      # runs notebooks 00-09 in the right order
```
Run order: the pipeline of each cohort (`01` -> `10`), then `src_atlas` (notebook `00` first; see its README for the order of the others).
The first run of `src_atlas/04_fig4_glioblastoma.ipynb` is long (permutation tests and mummichog runs); `run_figure_stack.py --timeout 7200` allows more time per cell.

## Data
The raw `.raw` files, mzML files, the pipeline outputs (`analysis/`) and the spectral libraries are not in this repository.

**Raw and processed data: [TODO: repository name, accession / DOI].**

External resources needed (download them yourself): authentic standard library (v3), MS/MS libraries (MS-DIAL VS19, MoNA), Human-GEM v2.1.1 (`Human-GEM.yml`, `metabolites.tsv`),
RefMet table, the iPSC atlas MS/MS library, ArrayExpress E-MTAB-9153 / E-MTAB-9204, and the published supplementary tables listed in `src_atlas/README.md`.

## Where the code looks for files
All locations are relative to one project folder, set with an environment variable:

```bash
export PDX_PROJECT_ROOT=/path/to/project_data     # default: <this repository>/project_data
```
```
project_data/
  data/                  raw batch folders (<date>-batchNN/...), metadata copies, mzML tree, external tables
  analysis/
    analysis_MT/         written by src_MT (design/, outputs/)
    analysis_SM/         read by src_atlas (see the note below)
  standards/             AuthStdLibrary-main/, MS2/, Human-GEM/, iPSC_atlas/
  software/ThermoRawFileParser/ThermoRawFileParser.exe      (only to convert .raw files)
```
Optional variables, each overriding one location: `PDX_STANDARDS_DIR`, `PDX_AUTH_LIB_ROOT`, `PDX_MS2_LIB_DIR`, `PDX_GEM_YML`, `PDX_IPSC_LIB_DIR`,
`THERMO_RAW_FILE_PARSER`, `MONO_PATH`. In `src_MT`, `python check_paths.py` prints which folders were found and which are missing.

**Note on the SM cohort.** `src_SM/pdx_pipeline_config.py` writes to `<PROJECT>/SM_Oct2026_PDX_analysis/`, while `src_atlas` reads `<PROJECT>/analysis/analysis_SM/`.
After running the SM notebooks, move or link that folder to `analysis/analysis_SM`, or change `COHORTS["SM"]["outputs"]` in `src_atlas/atlas_config.py`.

## Software
- Python 3.9.6 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
- The `asari` command-line tool (installed with `asari-metabolomics`).
- Mono and ThermoRawFileParser v1.7.4, only if `.raw` files must be converted to mzML.
- Figures use Arial if it is installed; otherwise a substitute font is used and `src_atlas/atlas_viz.py` prints a warning.

Paths inside saved notebook outputs were replaced by placeholders such as `<PROJECT_ROOT>` and `<STANDARDS_DIR>`.

## License and citation
**[TODO: add a `LICENSE` file before making the repository public, and citation information.]**
