"""Print every folder the MT notebooks use and whether it exists.  Run from this folder:  python check_paths.py
Optional: PDX_PROJECT_ROOT=/path/to/pdx_models python check_paths.py  (to test on a copy)."""
import pandas as pd
import pdx_pipeline_config as cfg
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)
t = cfg.describe_paths(); print(t.to_string(index=False))
print()
print("batch folders found under DATA_ROOT:", list(cfg.BATCH_DIRS) or "none")
print("batches known (raw folders + metadata copies):", cfg.BATCHES or "none")
need = {"DATA_ROOT (raw batch folders)": "needed only by notebook 01 (conversion) if the mzML files do not exist yet",
        "META_DIR (injection_table.csv)": "needed by notebooks 01, 02, 05, 07", "MZML_ROOT (mzML tree)": "needed by notebooks 02 and 05 (asari reads the mzML files)"}
for w, why in need.items():
    ok = bool(t.loc[t["what"] == w, "exists"].iloc[0])
    print(("OK      " if ok else "MISSING ") + w + ": " + why)
print("\nIf one is missing or wrong: set the OVERRIDE of that path at the top of pdx_pipeline_config.py (DATA_ROOT_OVERRIDE, META_DIR_OVERRIDE, MZML_ROOT_OVERRIDE).")
