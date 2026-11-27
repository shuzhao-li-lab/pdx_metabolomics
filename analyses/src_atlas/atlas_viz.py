"""Plotting helpers of the PDX atlas notebooks: Nature-style panels placed in millimetres (same conventions as src_atlas_figures/atlas_common.py), donuts, sketches, page preview."""
from pathlib import Path
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import atlas_config as cfg

MM = 1 / 25.4


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "legend.frameon": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 0.9,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 130, "savefig.dpi": 300, "axes.titlepad": 3, "axes.labelpad": 2, "xtick.major.pad": 2, "ytick.major.pad": 2})


def new_fig(w_mm=183, h_mm=120):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def axmm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres from the top-left corner: x, y = top-left corner, w, h = size."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def plabel(fig, letter, x, y, size=8.5):
    W, H = fig.get_size_inches() / MM
    fig.text(x / W, 1 - y / H, letter, fontsize=size, fontweight="bold", ha="left", va="top")


def save_exact(fig, name, out_dir=None):
    """Exact figure size (no tight cropping): editable PDF + 300 dpi PNG, for panels that are assembled by hand on a page."""
    out = Path(out_dir or cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches=None); fig.savefig(out / f"{name}.png", dpi=300, bbox_inches=None)
    return out / f"{name}.png"


def donut(ax, counts, colors, centre, unit, width=0.40):
    ax.pie(counts, colors=colors, startangle=90, counterclock=False, wedgeprops=dict(width=width, edgecolor="white", linewidth=0.6))
    ax.text(0, 0.12, str(centre), ha="center", va="center", fontsize=11, fontweight="bold"); ax.text(0, -0.2, unit, ha="center", va="center", fontsize=6, color="#555555")
    ax.set(aspect="equal")


def _box(ax, x, y, w, h, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#F3F5F7", ec=ec, lw=0.7))


def _arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color="#667085", lw=0.8))


def draw_hierarchy(ax, levels, notes, color="#3E4C59"):
    """Sketch of the sample hierarchy of the WHOLE dataset (levels = [(name, total, 'a + b'), ...]); redraw in BioRender."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n = len(levels); w = 0.17; gap = (0.94 - n * w) / (n - 1); x = 0.03
    for i, (name, total, parts) in enumerate(levels):
        _box(ax, x, 0.30, w, 0.62, color)
        ax.text(x + w / 2, 0.78, f"{total:,}", ha="center", va="center", fontsize=12, fontweight="bold", color=color)
        ax.text(x + w / 2, 0.59, name, ha="center", va="center", fontsize=6.3, color="#3E4C59")
        ax.text(x + w / 2, 0.38, parts, ha="center", va="center", fontsize=5.5, color="#888888")
        if i < n - 1: _arrow(ax, x + w + 0.004, 0.61, x + w + gap - 0.004, 0.61)
        x += w + gap
    for j, t in enumerate(notes): ax.text(0.03, 0.20 - 0.10 * j, t, fontsize=5.8, color="#667085", va="center")


def draw_workflow(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    cols = ["PDX tumors\n(model > mouse > piece)", "LC-MS, 4 modes\nHILIC/RP, pos/neg", "asari + khipu\nfeatures > compounds", "quality filters\nSNR, detection, pooled QC", "ComBat\nbatch correction",
            "annotation\nL1 standards, L2 MS/MS,\nL3-5 formula / mass", "model-level\nstatistics"]
    w = 0.12; gap = (0.96 - 7 * w) / 6; x = 0.02
    for i, t in enumerate(cols):
        _box(ax, x, 0.20, w, 0.62, "#9AA5B1"); ax.text(x + w / 2, 0.51, t, ha="center", va="center", fontsize=5.8)
        if i < 6: _arrow(ax, x + w, 0.51, x + w + gap, 0.51)
        x += w + gap


def preview_page(panels, out_name, w_mm=190, h_mm=277, out_dir=None):
    """Contact sheet: panels = [(png_path, x_mm, y_mm, w_mm, h_mm)], placed on a page like the hand assembly in BioRender/Illustrator."""
    import matplotlib.image as mpimg
    fig = new_fig(w_mm, h_mm); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w_mm); ax.set_ylim(h_mm, 0); ax.axis("off")
    for p, x, y, w, h in panels:
        if Path(p).is_file():
            ax.imshow(mpimg.imread(p), extent=(x, x + w, y + h, y), aspect="auto", zorder=1); ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="#DDDDDD", lw=0.4, zorder=2))
    out = Path(out_dir or cfg.OUT_DIR); out.mkdir(parents=True, exist_ok=True); fig.savefig(out / f"{out_name}.png", dpi=200, bbox_inches=None); return out / f"{out_name}.png"


def check_arial():
    """All figures request Arial first. Prints which font file is really used and warns loudly if Arial is not installed (the PDFs would then use a substitute)."""
    from matplotlib import font_manager as fm
    try:
        p = fm.findfont("Arial", fallback_to_default=False); print("Arial found:", p); return True
    except Exception:
        used = fm.findfont(mpl.rcParams["font.sans-serif"][0], fallback_to_default=True)
        print("WARNING: Arial is not installed on this machine; figures use a substitute (" + str(used) + "). Install Arial (macOS: it is in /System/Library/Fonts/Supplemental/) and restart the kernel before making the final PDFs.")
        return False


def type_legend(ax, rows, ncol=6, fs=5.8):
    """Legend listing every tumor type: rows = [(label, color), ...] drawn as colored squares with text (no matplotlib legend, so long labels never overlap)."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    nrow = int(np.ceil(len(rows) / ncol)); cw = 1 / ncol
    for i, (label, color) in enumerate(rows):
        r, c = divmod(i, ncol); x = c * cw; y = 1 - (r + 0.5) / nrow
        ax.add_patch(plt.Rectangle((x + 0.004, y - 0.12), 0.012, 0.24, fc=color, ec="none", transform=ax.transData, clip_on=False)); ax.text(x + 0.022, y, label, fontsize=fs, va="center", ha="left")


def assemble_pdf(panels, letters, out, page_mm=(210, 297), origin_mm=(10, 10), out_dir=None, letter_size=18):
    """Vector assembly: every panel PDF (exact size) is placed at x, y mm (top-left, relative to origin) on one page; panel letters are drawn on top.
    panels = [(pdf_path, x_mm, y_mm)], letters = [(letter, x_mm, y_mm)]. Needs pypdf."""
    from pypdf import PdfReader, PdfWriter, Transformation, PageObject
    pt = 72 / 25.4; W, H = page_mm[0] * pt, page_mm[1] * pt
    w = PdfWriter(); page = w.add_blank_page(width=W, height=H); readers = []            # the page must belong to the writer; readers stay alive until the file is written
    for p, x, y in panels:
        if not Path(p).is_file(): print("missing panel:", p); continue
        rd = PdfReader(str(p)); readers.append(rd); src = rd.pages[0]; h_pt = float(src.mediabox.height)
        page.merge_transformed_page(src, Transformation().translate((origin_mm[0] + x) * pt, H - (origin_mm[1] + y) * pt - h_pt))
    fig = plt.figure(figsize=(page_mm[0] * MM, page_mm[1] * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, page_mm[0]); ax.set_ylim(page_mm[1], 0); ax.axis("off")
    for l, x, y in letters: ax.text(origin_mm[0] + x, origin_mm[1] + y, l, fontsize=letter_size, fontweight="bold", va="top", ha="left")
    ov = Path(out_dir or cfg.OUT_DIR) / "_letters_overlay.pdf"; fig.savefig(ov, bbox_inches=None, transparent=True); plt.close(fig)
    ovr = PdfReader(str(ov)); readers.append(ovr); page.merge_page(ovr.pages[0])
    w.add_metadata({"/Title": "Figure 1"}); outp = Path(out_dir or cfg.OUT_DIR) / f"{out}.pdf"
    with open(outp, "wb") as f: w.write(f)
    ov.unlink(missing_ok=True); return outp


def type_table(ax, rows, ncol=2, fs=8):
    """Legend of every tumor type as a small table: swatch, name, number of PDX models, number of pieces. The axes are in millimetres (use axmm with the width/height you want).
    rows = [(name, color, models, pieces), ...]; the rows are split into ncol blocks side by side."""
    W, H = ax.figure.get_size_inches() / MM; bb = ax.get_position(); w_mm, h_mm = bb.width * W, bb.height * H
    ax.set_xlim(0, w_mm); ax.set_ylim(h_mm, 0); ax.axis("off")
    per = int(np.ceil(len(rows) / ncol)); bw = w_mm / ncol; pitch = min(h_mm / (per + 1), 5.0)
    for c in range(ncol):
        x0 = c * bw
        ax.text(x0 + bw - 14.5, pitch * 0.5, "models", fontsize=fs, ha="right", va="center", color="#555555"); ax.text(x0 + bw - 1.5, pitch * 0.5, "pieces", fontsize=fs, ha="right", va="center", color="#555555")
        for i, (name, color, mdl, pcs) in enumerate(rows[c * per:(c + 1) * per]):
            y = pitch * (i + 1.5)
            ax.add_patch(plt.Rectangle((x0, y - pitch * 0.32), 2.6, pitch * 0.64, fc=color, ec="none"))
            ax.text(x0 + 4.2, y, name, fontsize=fs, ha="left", va="center"); ax.text(x0 + bw - 14.5, y, f"{int(mdl)}", fontsize=fs, ha="right", va="center"); ax.text(x0 + bw - 1.5, y, f"{int(pcs)}", fontsize=fs, ha="right", va="center")


def text_width_mm(labels, fs=8):
    """Width in mm of the widest label at font size fs (used to give long compound names the room they need)."""
    fig = plt.figure(figsize=(4, 1)); r = fig.canvas.get_renderer(); w = 0.0
    for s in labels:
        t = fig.text(0, 0, s, fontsize=fs); w = max(w, t.get_window_extent(r).width / fig.dpi * 25.4); t.remove()
    plt.close(fig); return w
