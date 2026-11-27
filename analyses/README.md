# Code for reproducing the analyses of the PDX metabolomics atlas

This repository holds the code of the paper **[TODO: title, authors, journal, DOI]**.
It has three folders; each has its own `README.md` with the details.

| Folder | What it is | Notebooks |
|---|---|---|
| `src_SM/` | Pipeline for the **SM cohort** (AcquireX MS/MS): raw files -> mzML -> asari -> ComBat -> annotation -> MS/MS annotation | `01` ... `10` |
| `src_MT/` | Same pipeline for the **MT cohort** (DDA MS/MS of pooled tumors) | `01` ... `10` |
| `src_atlas/` | Figures, source-data tables and statistics of the paper, made from the outputs of the two pipelines | `00` ... `09` |

Run order: the pipeline of each cohort (`01` -> `10`), then `src_atlas` (`00` first, then see its README; `python run_figure_stack.py` runs the whole figure stack).
`src_atlas/atlas_output/` contains the figures and the `source_data/` tables that were produced for the paper, for comparison with a new run.

## Data that is NOT in this repository
The raw `.raw` files, mzML files, the pipeline outputs (`analysis/`), the spectral libraries and external tables are too large or not ours to redistribute.
**[TODO: where the raw and processed data can be obtained (repository name + accession/DOI).]**

External resources needed: authentic standard library (v3), MS/MS libraries (MS-DIAL VS19, MoNA), Human-GEM (`Human-GEM.yml`, `metabolites.tsv`),
RefMet table, the iPSC atlas MS/MS library, ArrayExpress E-MTAB-9153 / E-MTAB-9204, and the published supplementary tables listed in `src_atlas/README.md`.


```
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

## Software
Python 3 with the packages in `requirements.txt`, the `asari` command-line tool, and Mono + ThermoRawFileParser if `.raw` files must be converted.


## License and citation
**[TODO: add a LICENSE file (e.g. MIT or Apache-2.0 for the code) and citation information.]**
