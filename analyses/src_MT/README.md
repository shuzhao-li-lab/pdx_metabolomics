
| # | Notebook | Does | Writes (under `outputs/ms2_dda/<MS2_RUN_TAG>/`) |
|---|---|---|---|
| 05 | `05_pdx_ms2_dda_asari_lcmsms` | reads the DDA injections from the injection table, converts a missing mzML, checks MS1/MS2 scans and polarity, `asari --workflow LCMSMS` per mode (all batches) | `dda_files.csv`, `<mode>/asari_asari_project_*`, `manifest.json`, `fig_ms2_coverage.png` |
| 06 | `06_pdx_ms2_dda_library_annotation` | library search (MS-DIAL VS19, MoNA) of every MS/MS cluster, link to the features of the same run, tiers, **pool provenance** | `annotation/features_annotated_<mode>.csv`, `ms2_feature_annotations_*`, `compounds_across_units.csv`, ... |
| 07 | `07_pdx_ms2_dda_confirmation_and_groups` | A: quality + mirror plots; B: bridge DDA features <-> per-tumor features, level-1 standards confirmed or not; C: heatmap, volcano, PCA per tissue (or PDX model) | `figures/` |
| 08 | `08_pdx_ms2_dda_confirmed_features` | only features confirmed by standard + MS/MS | `figures_confirmed/` |
| 09 | `09_pdx_ms2_dda_formulas_ion_forms_extended_set` | formulas of mass-annotated features supported by the MS/MS, ion forms, extended evidence set | `figures_extended/` |
| 10 | `10_pdx_ms2_dda_confirmation_scorecard` | how strong is each identity and each group difference (positive controls, 6 lines of evidence, permutation within batches, adjustment, uncorrected data) | `figures_scorecard/` |

Modules: `pdx_dda_lcmsms.py` (05, 06), `pdx_dda_viz.py` (07-10), `pdx_dda_formula.py` (09, 10), `pdx_dda_scorecard.py` (10). They have new names, so they do not collide with `pdx_ms2_*.py` of the first project.
Order: 05 -> 06 -> 07 -> 08 -> 09 -> 10. 07-10 need the per-tumor run of notebooks 02-04 (asari tables, ComBat tables, feature annotation) for parts B and C.