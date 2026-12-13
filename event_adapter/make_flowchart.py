"""Flowchart of the full model: the frozen baseline (stage 1) and the post-event residual adapter (stage 2).

    python make_flowchart.py            # writes figures/model_flowchart.png, .pdf and .svg
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
PANEL, PANEL_EDGE = "#ececec", "#b5b5b5"   # stage backgrounds
GRAY, BLUE, EDGE = "#e2e2e2", "#d3e5f5", "#222222"  # data and operations / learned modules
INK, INK_2 = "#111111", "#555555"

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "font.size": 13})


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec=PANEL_EDGE,
                                lw=1.4, zorder=0))
    ax.text(x + 3, y + h - 3.2, title, fontsize=17, color=INK, va="center", ha="left")


def box(ax, x, y, w, h, lines, fc=GRAY, sizes=None, lw=1.3, z=2):
    """A box with centred lines of text (plain text or $math$)."""
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=EDGE, lw=lw, zorder=z))
    sizes = sizes or [14] * len(lines)
    step = 3.4
    top = y + h / 2 + step * (len(lines) - 1) / 2
    for i, (t, s) in enumerate(zip(lines, sizes)):
        ax.text(x + w / 2, top - i * step, t, ha="center", va="center", fontsize=s, color=INK, zorder=z + 1)


def arrow(ax, pts, lw=1.6, small=False):
    """Polyline through pts with an arrow head at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=EDGE, lw=lw, solid_capstyle="butt", zorder=1.5)
    head = "-|>,head_length=0.55,head_width=0.28" if small else "-|>,head_length=0.9,head_width=0.45"
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops={"arrowstyle": head, "color": EDGE, "lw": lw, "shrinkA": 0, "shrinkB": 0}, zorder=4)


def label(ax, x, y, text, size=14, ha="left", va="center", color=INK, bg=None):
    kw = {"bbox": {"fc": bg, "ec": "none", "pad": 1.5}} if bg else {}
    ax.text(x, y, text, fontsize=size, ha=ha, va=va, color=color, zorder=5, **kw)


def main():
    fig, ax = plt.subplots(figsize=(20, 11.8))
    ax.set_xlim(0, 200)
    ax.set_ylim(-9, 110)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------- stage 1: the baseline (frozen) ----------------
    panel(ax, 2, 58, 196, 50, "STAGE 1: BASELINE FORECASTER (M1-CW recipe, frozen)")
    box(ax, 5, 80, 24, 16, ["Demand input", r"$\mathbf{X} \in [B, T, 3, H, W]$", "lags 0, 24 h, 168 h"],
        sizes=[14, 14, 11.5])
    box(ax, 5, 60.5, 24, 12, ["Calendar + weather", r"$\mathbf{E} \in [B, T, 12]$"])

    # CNN encoder, applied to each recent hour with shared weights
    ax.add_patch(plt.Rectangle((35, 66), 42, 36, fc="none", ec=EDGE, lw=1.3, zorder=1))
    label(ax, 56, 98.2, r"For $t = 1 \ldots T$: CNN encoder", size=14, ha="center")
    box(ax, 38, 87, 36, 6.5, ["Conv 3×3, 3 → 32, ReLU"], sizes=[13.5])
    box(ax, 38, 78, 36, 6.5, ["Conv 3×3, 32 → 32, ReLU"], sizes=[13.5])
    box(ax, 38, 69, 36, 6.5, ["Dilated conv 3×3 (d = 2), ReLU"], sizes=[13.5])
    arrow(ax, [(56, 87), (56, 84.5)], small=True)
    arrow(ax, [(56, 78), (56, 75.5)], small=True)
    arrow(ax, [(29, 90.25), (38, 90.25)])

    # calendar and weather join every cell's spatial features
    box(ax, 96, 66, 16, 12, ["Concat", "per cell"], sizes=[13.5, 13.5])
    arrow(ax, [(74, 72.25), (96, 72.25)])
    label(ax, 86, 75.6, r"$\mathbf{S}_t \in [B, 32, H, W]$", size=13, ha="center")
    arrow(ax, [(29, 63), (104, 63), (104, 66)])
    label(ax, 104, 82, r"$[\mathbf{S}_t, \mathbf{E}_t] \in [B{\cdot}HW, T, 44]$", size=13, ha="center")

    # per-cell LSTM, unrolled over the recent hours
    ax.add_patch(plt.Rectangle((120, 64), 43, 38, fc=BLUE, ec=EDGE, lw=1.3, zorder=1))
    label(ax, 141.5, 98.2, "Per-cell LSTM, 64 units", size=14, ha="center")
    label(ax, 141.5, 94.2, "(shared over cells, unrolled over T)", size=12, ha="center", color=INK_2)
    for x, t in ((124, r"$t=1$"), (137, r"$t=2$"), (154, r"$t=T$")):
        ax.add_patch(plt.Rectangle((x, 73), 6.5, 15, fc=GRAY, ec=EDGE, lw=1.1, zorder=2))
        label(ax, x + 3.25, 69.2, t, size=13, ha="center")
    arrow(ax, [(130.5, 80.5), (137, 80.5)], small=True)
    arrow(ax, [(143.5, 80.5), (146.5, 80.5)], small=True, )
    label(ax, 148.8, 80.5, r"$\ldots$", size=16, ha="center")
    arrow(ax, [(151, 80.5), (154, 80.5)], small=True)
    arrow(ax, [(112, 72), (120, 72)])

    # output head and the baseline's own forecast
    box(ax, 168, 74, 24, 12, ["1×1 conv head", "64 → 1"], fc=BLUE, sizes=[13.5, 13.5])
    arrow(ax, [(163, 80), (168, 80)])
    arrow(ax, [(180, 86), (180, 90.5)])
    label(ax, 180, 99.5, "Baseline prediction", size=14, ha="center")
    label(ax, 180, 94.2, r"$\hat{\mathbf{Y}}_{\mathrm{base}} = \mathrm{act}(\mathbf{z}) \odot \mathbf{M}$", size=14,
          ha="center")

    # ---------------- stage 2: the post-event residual adapter (trained) ----------------
    panel(ax, 2, 0, 196, 52, "STAGE 2: POST-EVENT RESIDUAL ADAPTER (trained)")
    box(ax, 5, 28, 30, 14, ["Event catalog", "venue, start, expected end,", "league, postseason"], sizes=[14, 12, 12])
    box(ax, 5, 4, 30, 19, ["LLM panel (3 LLMs)", "Phi-4-mini, Qwen3.5-9B,", "Gemma-4-E4B",
                           "median attendance, spread,", "high-stakes vote share"], fc=BLUE,
        sizes=[14, 12, 12, 12, 12])
    box(ax, 42, 10, 34, 30, ["Event inputs per cell", "cells within 1 km of the venue,", "from 1 h before to 3 h",
                             "after the expected end", "timing, venue and LLM signals", r"$K$ = 31 / 36 / 30"],
        sizes=[14, 12, 12, 12, 12, 12.5])
    arrow(ax, [(35, 35), (42, 35)])
    arrow(ax, [(35, 13.5), (42, 13.5)])

    box(ax, 87, 26, 28, 16, ["Concatenation:", r"$[\mathbf{h}_{\mathrm{last}}, \mathbf{X}_e]$",
                             r"$\in [B, 64{+}K, H, W]$"], sizes=[14, 14, 13])
    arrow(ax, [(76, 33.5), (87, 33.5)])
    label(ax, 81.5, 36.8, r"$\mathbf{X}_e$", size=14, ha="center")

    # hidden state from stage 1
    arrow(ax, [(141.5, 64), (141.5, 56), (101, 56), (101, 42)])
    label(ax, 143.5, 61.5, "Hidden state", size=14)
    label(ax, 143.5, 57.0, r"$\mathbf{h}_{\mathrm{last}} \in [B, 64, H, W]$", size=14)

    # the adapter: a small per-cell network whose first layer also sees the neighbouring cells
    ax.add_patch(plt.Rectangle((121, 6), 36, 42, fc=BLUE, ec=EDGE, lw=1.3, zorder=1))
    label(ax, 139, 44.6, "Residual adapter (per cell)", size=14, ha="center")
    label(ax, 139, 40.8, "first layer sees the 8 neighbouring cells", size=11, ha="center", color=INK_2)
    box(ax, 124.5, 30, 29, 7, ["Conv 3×3 → 16, ReLU"], sizes=[13.5])
    box(ax, 124.5, 20, 29, 7, ["Conv 1×1 → 16, ReLU"], sizes=[13.5])
    box(ax, 124.5, 10, 29, 7, ["Conv 1×1 → 1 (zero init)"], sizes=[13.5])
    arrow(ax, [(139, 30), (139, 27)], small=True)
    arrow(ax, [(139, 20), (139, 17)], small=True)
    arrow(ax, [(115, 33.5), (124.5, 33.5)])

    # final output: the residual is added before the baseline's own output activation, only in the window
    box(ax, 163, 17, 34, 16, ["Final output:",
                              r"$\hat{\mathbf{Y}} = \mathrm{act}(\mathbf{z} + \mathbf{w} \odot \Delta) \odot \mathbf{M}$",
                              r"($= \hat{\mathbf{Y}}_{\mathrm{base}}$ outside the window)"], sizes=[14, 14.5, 12])
    arrow(ax, [(153.5, 13.5), (159.5, 13.5), (159.5, 22), (163, 22)])
    label(ax, 160.5, 9.3, r"$\Delta \in [B, 1, H, W]$", size=13)
    arrow(ax, [(180, 74), (180, 33)])
    label(ax, 181.5, 62, r"$\mathbf{z}$", size=15)
    arrow(ax, [(59, 10), (59, 3), (188, 3), (188, 17)])
    label(ax, 62, 6.2, r"post-event window $\mathbf{w} \in [B, 1, H, W]$", size=13)

    # notation
    note = dict(fontsize=11.5, color=INK_2, va="center")
    ax.text(2, -3.5, r"$B$ batch, $T = 6$ hours, $H \times W$ grid cells, $\mathbf{M}$ active-cell mask, "
            r"act = ReLU (New York) or Softplus (Chicago, Toronto), $K$ = event inputs (New York / Chicago / Toronto).",
            **note)
    ax.text(2, -7.3, r"Blue: neural networks; gray: data and operations. Training: MSE on cells with $\mathbf{w} = 1$ "
            "only, the baseline stays frozen; 20 adapters (seeds) are averaged.", **note)

    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"model_flowchart.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    print("written:", *(OUT / f"model_flowchart.{e}" for e in ("png", "pdf", "svg")))


if __name__ == "__main__":
    main()
