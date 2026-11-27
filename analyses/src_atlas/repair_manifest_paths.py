"""Repair the asari project paths stored in the manifest.json of MS/MS runs after the project folders were moved.

Why: notebooks 06-10 of src_MT/src_SM and the mirror plots of src_atlas read manifest["projects"][mode] = absolute path of the asari project of that mode
(<run>/<mode>/asari_asari_project_<id>). After the reorganisation these paths still point to the old folder names.

Usage (dry run: only prints what would change):
    python repair_manifest_paths.py                                  # the MS/MS runs configured in atlas_config.py
    python repair_manifest_paths.py /path/to/ms2_lcmsms/2026-11-06 /path/to/ms2_dda/2026-11-09
Apply (a copy manifest.json.bak is written first):
    python repair_manifest_paths.py --write
Only manifest["projects"] is changed, and only entries whose stored path does not exist but the project folder exists inside the run folder.
"""
import json, shutil, sys
from pathlib import Path


def rebase_projects(run, write=False):
    run = Path(run); mf = run / "manifest.json"; man = json.loads(mf.read_text()); rows = []; changed = False
    for mode, stored in man.get("projects", {}).items():
        stored = Path(stored)
        if stored.is_dir():
            rows.append((mode, "ok", str(stored))); continue
        cands = sorted((run / mode).glob(stored.name)) or sorted((run / mode).glob("asari_asari_project_*"))
        if len(cands) == 1:
            rows.append((mode, "fixed" if write else "would fix", f"{stored}  ->  {cands[0]}")); man["projects"][mode] = str(cands[0]); changed = True
        else:
            rows.append((mode, "NOT FOUND", f"{stored} (candidates in {run / mode}: {len(cands)})"))
    if changed and write:
        shutil.copy2(mf, run / "manifest.json.bak"); mf.write_text(json.dumps(man, indent=2))
    return rows, changed


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; write = "--write" in sys.argv
    if not args:                                    # run from src_atlas (atlas_config) or from src_MT / src_SM (pdx_pipeline_config)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import atlas_config as cfg, atlas_common as ac
            args = [str(ac.cohort_paths(k)["ms2"]) for k in cfg.COHORTS]
        except ImportError:
            try:
                import pdx_pipeline_config as pcfg
                args = [str(p.parent) for p in sorted(Path(pcfg.OUTPUTS).glob("ms2_*/*/manifest.json"))]
            except ImportError:
                sys.exit("give the MS/MS run folder(s) as arguments, e.g. python repair_manifest_paths.py .../outputs/ms2_lcmsms/2026-11-06")
    for run in args:
        print(f"\n{run}")
        if not (Path(run) / "manifest.json").is_file(): print("   no manifest.json here"); continue
        rows, changed = rebase_projects(run, write)
        for mode, status, txt in rows: print(f"   {mode:9s} {status:10s} {txt}")
        if changed and not write: print("   -> run again with --write to apply (a backup manifest.json.bak is made)")
