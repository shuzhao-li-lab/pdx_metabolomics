# src_atlas: notebooks of the PDX metabolomics atlas paper

Each notebook makes the panels of **one figure** (and its source-data tables) from the pipeline outputs of `analysis_SM` and `analysis_MT`. Nothing here reruns asari, ComBat or the MS/MS annotation of the pipeline; the only annotation step in this package is notebook 00, which adds the iPSC atlas library to the evidence tables.

## Figure stack and run order
| Run | Notebook | Paper figure |
|---|---|---|
| 1 | `00_ipsc_annotation.ipynb` | adds the iPSC atlas MS/MS library to the annotation (**run first, and again whenever the library or the pipeline outputs change**) |
| 2 | `01_fig1_design_and_annotation.ipynb` | Figure 1: dataset overview (design, funnel, annotation levels) |
| 3 | `09_fig_detection_annotation_summary.ipynb` | Figure 2: detection and annotation summary (a, b); Supplementary Figure 2 (intersection heatmap) |
| 4 | `06_fig_coverage.ipynb`, `08_fig_pathway_heatmap.ipynb` | Figure 3: pathways (a: pathway-metabolite-model heatmap from 08; b: network of subsystems and c: overlap with published resources from 06) |
| 5 | `07_fig_pathway_metabolites.ipynb` | supplement of Figure 3: reaction maps, metabolite-subsystem matrix, supplementary table of the pathway metabolites |
| 6 | `02_fig2_shared_and_differential.ipynb` | Figure 4: common and distinct metabolites across PDX models and tumor types |
| 7 | `04_fig4_glioblastoma.ipynb` | Figure 5: glioblastoma against all models (one pooled analysis) and its supplement |
| 8 | `05_fig5_integrative_map.ipynb` | Figure 6: other PDX models, transcript-metabolite covariation (and the map of all models) |

`python run_figure_stack.py` runs them in this order (options: `--only 04 05`, `--from 02`, `--timeout 7200`) and writes the executed copies to `executed/`.

## Files
| File | Purpose |
|---|---|
| `atlas_config.py` | **The only file to edit**: paths, run tags, cohort names, tumor-type palette, annotation-level mapping, iPSC library settings |
| `atlas_common.py` | data helpers: sample manifest, hierarchy counts, funnel, **combined compound universe**, evidence table selection, provenance checks |
| `atlas_ipsc.py` | iPSC atlas library: search, evidence update, optional m/z + RT candidates |
| `atlas_match.py` | cross-campaign feature matching (m/z within ppm, RT after LOWESS drift correction; decoys) |
| `atlas_models.py` | model-level tables from the ComBat tables, ICC, and the three-tier tests (A: Welch + label permutations; B: exact permutation over all subsets; C: robust z with pseudo-single calibration) |
| `atlas_gbm.py`, `atlas_mcg.py`, `atlas_origin.py`, `gem_pathways.py` | glioblastoma analyses (pooled test, replication, pathway permutation tests, transcriptome pairs), Human-GEM mass matching, mummichog runs |
| `atlas_ext.py`, `atlas_cptac.py` | external comparisons: CCLE (Li 2019), Rao 2025, Abuhusain 2013, CPTAC glioblastoma (Wang 2021) |
| `atlas_map.py`, `atlas_cov.py`, `atlas_lipids.py` | integrative map, coverage / pathway / detection-summary helpers, lipid-name parser |
| `atlas_viz.py` | plotting helpers: panels placed in mm, page assembly (vector PDF) |
| `legacy/` | unchanged copies of `pdx_combine.py` and `pdx_dda_*.py` (mirror plots and the iPSC search) |
| `figure_registry.csv`, `master_tables.md` | panel registry and the master tables |

## Run
1. Set the environment variable `PDX_PROJECT_ROOT` (see the top-level README) and, if needed, edit the run tags in `atlas_config.py`. To test on a copy of the data, set `ATLAS_OVERRIDE_JSON` (keys such as `COHORT_OUTPUTS`, `IPSC_LIB_DIR`, `USE_IPSC_LIBRARY`, `OUT_DIR`).
2. Run notebook 00, then the others in the order above (or `python run_figure_stack.py`). **Read the provenance table of each notebook first.**
3. Figures and tables are written to `atlas_output/` (`*.pdf` with editable text, `*.png`, `source_data/*.csv`).

## Requirements
Python 3.9+ (the notebooks avoid syntax that needs 3.12); pandas, numpy, scipy, matplotlib, statsmodels, pyyaml, openpyxl, networkx, scikit-learn, mummichog (human_mfn model for the pooled pathway test), pypdf (page assembly), **ms_entropy** (iPSC library search), rdkit (optional: InChIKey matching in notebook 07).