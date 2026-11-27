"""Runs the notebooks of the figure stack in order and writes the executed copies to ./executed.

    python run_figure_stack.py                 # everything, in the order of the README
    python run_figure_stack.py --only 04 05    # only these notebooks (by their number)
    python run_figure_stack.py --from 02       # from this notebook on
    python run_figure_stack.py --timeout 7200  # seconds allowed per cell (the first run of notebook 04 is long)

Notebook 00 must run first (it writes the evidence tables with the iPSC atlas library that the other notebooks read).
"""
import argparse, sys, time, traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ORDER = ["00_ipsc_annotation", "01_fig1_design_and_annotation", "09_fig_detection_annotation_summary", "06_fig_coverage", "08_fig_pathway_heatmap", "07_fig_pathway_metabolites",
         "02_fig2_shared_and_differential", "04_fig4_glioblastoma", "05_fig5_integrative_map"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*", default=None); ap.add_argument("--from", dest="start", default=None); ap.add_argument("--timeout", type=int, default=3600); a = ap.parse_args()
    here = Path(__file__).resolve().parent; sys.path.insert(0, str(here)); out = here / "executed"; out.mkdir(exist_ok=True)
    names = [n for n in ORDER if a.only is None or n[:2] in a.only]
    if a.start: names = [n for n in names if n[:2] >= a.start]
    failed = []
    for n in names:
        t = time.time(); print(f"== {n} ...", flush=True)
        try:
            nb = nbformat.read(here / f"{n}.ipynb", as_version=4); NotebookClient(nb, timeout=a.timeout, kernel_name="python3", resources={"metadata": {"path": str(here)}}).execute()
            nbformat.write(nb, out / f"{n}.ipynb"); print(f"   done in {time.time() - t:.0f} s", flush=True)
        except Exception as e:
            failed.append(n); print(f"   FAILED after {time.time() - t:.0f} s: {type(e).__name__}: {str(e)[-600:]}", flush=True); traceback.print_exc(limit=1)
            if n.startswith("00"): print("   notebook 00 failed: the other notebooks would use the original annotation; stopping."); break
    print("failed:", failed or "none")

if __name__ == "__main__":
    main()
