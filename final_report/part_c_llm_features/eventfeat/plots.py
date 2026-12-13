"""Figures for the Part C report (matplotlib only)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

INK, MUTED, GRID = "#1A1D2E", "#6E7391", "#E4E6EE"
CARD = "#F1F3F8"
MODEL_COLORS = {"Qwen": "#6C63FF", "Gemma": "#1B998B", "Phi": "#C98500"}
CITY_COLORS = {"Toronto": "#3D5A80", "Chicago": "#98C1D9", "New York City": "#293241"}
KEEP, DROP = "#1B998B", "#E0444B"
SIZES = (10, 9, 8)          # base, legend/annotation, ticks (points)


def report_style():
    """One style for every figure: open frame, three font sizes, crisp output."""
    base, mid, small = SIZES
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base,
        "axes.labelsize": base, "xtick.labelsize": small, "ytick.labelsize": small,
        "legend.fontsize": mid, "legend.frameon": False, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.direction": "out", "ytick.direction": "out", "figure.dpi": 110,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


def _rbox(ax, x, y, w, h, fc, r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec="none"))


def _arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0))


def overview_diagram(path=None):
    """Figure 1: from event text to the eight features used by stage 2.
    Axes units are inches."""
    W, H = 7.6, 3.25
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    base, mid, small = SIZES
    boxes = [("Event listing", "pre-event text\nno attendance,\nno results"),
             ("Prompt", "a rule per level\n6 example events\n2 calls per event"),
             ("Open LLMs", "Qwen3.5-9B\nGemma 4 E4B\nPhi-4-mini"),
             ("Checked JSON", "reasoning first\nvalues validated\nanswers cached"),
             ("8 features", "crowd size\n+ 7 facts about\nthe crowd")]
    w, gap, y, h = 1.3, 0.275, 1.62, 1.33
    for i, (t, body) in enumerate(boxes):
        x = i * (w + gap)
        dark = i == 4
        _rbox(ax, x, y, w, h, INK if dark else CARD)
        col = "white" if dark else INK
        ax.text(x + 0.1, y + h - 0.12, t, ha="left", va="top", fontsize=base, fontweight="bold", color=col)
        ax.text(x + 0.1, y + h - 0.45, body, ha="left", va="top", fontsize=mid, color=col, linespacing=1.4)
        if i < 4:
            _arrow(ax, x + w + 0.04, y + h / 2, x + w + gap - 0.04, y + h / 2)
    ax.text(W, y + h + 0.1, "fixed inputs to the stage-2 residual model", ha="right", va="bottom",
            fontsize=mid, color=MUTED)
    ax.text(0, 1.22, "Example:", ha="left", va="center", fontsize=mid, fontweight="bold")
    ax.text(0.78, 1.22, "Taylor Swift, The Eras Tour, Rogers Centre, Toronto, Nov 14, 2024, 6:45 PM",
            ha="left", va="center", fontsize=mid)
    ax.text(0.78, 0.92, "crowd size 55,000 · high stakes: yes · audience: young · exit: all at once",
            ha="left", va="center", fontsize=mid, color=MODEL_COLORS["Qwen"])
    ax.add_patch(FancyBboxPatch((0, 0.05), W, 0.52, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="white", ec=GRID, lw=1.2))
    ax.text(0.12, 0.31, "Checks without labels:", ha="left", va="center", fontsize=mid, fontweight="bold")
    ax.text(1.95, 0.31, "same model asked 5 times (ICC) · agreement between models · 13 sanity checks",
            ha="left", va="center", fontsize=small)
    if path:
        fig.savefig(path)
    return fig


def variants_diagram(path=None):
    """Figure 3: four ways of getting the features, and which we kept. Axes units are inches."""
    W, H = 7.6, 3.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    base, mid, small = SIZES
    rows = [
        ("V1", "One model, one answer", [("Qwen", "greedy")], "Answer", True, "main table"),
        ("V2", "One model, 5 answers", [("Qwen x5", "T = 0.7")], "Median", False, "consistency\ntest only"),
        ("V3", "Panel of 3 models", "panel", "Median", True, "second table"),
        ("V4", "Critic, then revise", [("Qwen", "answer"), ("Phi", "critique"), ("Qwen", "revise")],
         "Answer", False, "worse on\nthe checks"),
    ]
    bh, step, mw = 0.62, 0.86, 0.75
    for r, (tag, name, steps, out, keep, note) in enumerate(rows):
        y = H - 0.1 - bh - r * step
        ax.text(0, y + bh - 0.08, tag, fontsize=base, fontweight="bold", va="top")
        ax.text(0, y + 0.1, name, fontsize=small, color=MUTED, va="bottom")
        x = 1.6
        _rbox(ax, x, y, 0.75, bh, CARD)
        ax.text(x + 0.375, y + bh / 2, "Event", ha="center", va="center", fontsize=mid)
        x += 0.75
        _arrow(ax, x + 0.03, y + bh / 2, x + 0.22, y + bh / 2); x += 0.25
        if steps == "panel":
            for k, m in enumerate(("Qwen", "Gemma", "Phi")):
                yy = y + bh - (k + 1) * 0.2 + 0.01
                _rbox(ax, x, yy, mw, 0.18, MODEL_COLORS[m], r=0.04)
                ax.text(x + 0.07, yy + 0.09, m, color="white", va="center", fontsize=small, fontweight="bold")
            x += mw
        else:
            for k, (m, sub) in enumerate(steps):
                if k:
                    _arrow(ax, x + 0.03, y + bh / 2, x + 0.22, y + bh / 2); x += 0.25
                _rbox(ax, x, y, mw, bh, MODEL_COLORS[m.split()[0]])
                ax.text(x + 0.07, y + bh - 0.08, m, color="white", va="top", fontsize=mid, fontweight="bold")
                ax.text(x + 0.07, y + 0.08, sub, color="white", va="bottom", fontsize=small)
                x += mw
        _arrow(ax, x + 0.03, y + bh / 2, x + 0.22, y + bh / 2); x += 0.25
        _rbox(ax, x, y, 0.75, bh, CARD)
        ax.text(x + 0.375, y + bh / 2, out, ha="center", va="center", fontsize=mid)
        col = KEEP if keep else DROP
        _rbox(ax, 6.62, y + bh - 0.27, 0.78, 0.25, col, r=0.12)
        ax.text(7.01, y + bh - 0.145, "kept" if keep else "dropped", color="white", ha="center",
                va="center", fontsize=small, fontweight="bold")
        ax.text(6.62, y + bh - 0.33, note, va="top", fontsize=small, color=INK, linespacing=1.2)
    if path:
        fig.savefig(path)
    return fig


def dataset_figure(ev: pd.DataFrame, path=None):
    """Figure 2: what is in the event table."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1, 1.55]})
    cities = ["Toronto", "Chicago", "New York City"]
    tab = ev.pivot_table(index="category", columns="city", values="event_id", aggfunc="count",
                         fill_value=0)[cities]
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index]
    shade = np.log10(tab.to_numpy() + 1)
    a.imshow(shade, cmap="Purples", aspect="auto", vmin=0, vmax=shade.max() * 1.25)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = int(tab.iat[i, j])
            a.text(j, i, f"{v:,}", ha="center", va="center", fontsize=SIZES[1],
                   color="white" if shade[i, j] > 2.2 else INK)
    a.set_xticks(range(3), ["Toronto", "Chicago", "NYC"])
    a.set_yticks(range(len(tab)), tab.index)
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(f"Events by type and city (n = {len(ev):,})")
    month = ev["start_time"].dt.to_period("M").dt.to_timestamp()
    cnt = ev.groupby([month, "city"]).size().unstack(fill_value=0)[cities]
    test0, test1 = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-01-01")
    b.axvspan(test0, test1, color=CARD, lw=0)
    b.text(test0 + pd.Timedelta(days=46), cnt.to_numpy().max() * 1.12, "test\nquarter",
           ha="center", va="top", fontsize=SIZES[2], color=MUTED)
    for c in cities:
        b.plot(cnt.index + pd.Timedelta(days=14), cnt[c], color=CITY_COLORS[c], lw=1.8, marker="o",
               ms=2.5, label="NYC" if c == "New York City" else c)
    b.set_ylabel("Events per month")
    b.set_ylim(0, cnt.to_numpy().max() * 1.18)
    b.set_xlim(pd.Timestamp("2022-12-20"), pd.Timestamp("2025-01-10"))
    b.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b\n%Y"))
    b.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    b.legend(loc="upper left", ncol=3, handlelength=1.4)
    b.set_title("Events per month: 10 to 55 per city")
    fig.tight_layout(w_pad=2.0)
    if path:
        fig.savefig(path)
    return fig


def reliability_figure(self_cons: pd.DataFrame, three: pd.DataFrame, two: pd.DataFrame, path=None):
    """Figure 4: ICC(A,1) with 95% bootstrap intervals, Koo & Li bands behind."""
    feats = list(self_cons.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True, gridspec_kw={"wspace": 0.08})
    yy = np.arange(len(feats))[::-1]
    for ax in axes:
        for lo, hi, c in ((0, 0.5, "white"), (0.5, 0.75, "#F7F8FB"), (0.75, 0.9, "#EEF0F6"),
                          (0.9, 1.0, "#E4E7F1")):
            ax.axvspan(lo, hi, color=c, lw=0, zorder=0)
        top = ax.secondary_xaxis("top")
        top.set_xticks([0.25, 0.625, 0.825, 0.95], ["poor", "moderate", "good", "exc."])
        top.tick_params(length=0, labelsize=SIZES[2], colors=MUTED)
        top.spines["top"].set_visible(False)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylim(-0.6, len(feats) - 0.4)
        ax.set_xlabel("ICC(A,1)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

    def dots(ax, t, color, dy=0.0, marker="o", label=None):
        t = t.reindex(feats)
        ax.hlines(yy + dy, t.ci_low, t.ci_high, color=color, lw=2.2, zorder=2)
        ax.plot(t.icc, yy + dy, marker, color=color, ms=6, zorder=3, label=label,
                mec="white", mew=0.8)

    dots(axes[0], self_cons, MODEL_COLORS["Qwen"])
    axes[0].set_yticks(yy, feats)
    axes[0].set_title(f"Qwen asked 5 times (pilot, {int(self_cons.n_events.iloc[0])} events)", pad=16)
    dots(axes[1], three, INK, dy=0.17, label="Qwen, Gemma, Phi")
    dots(axes[1], two, MODEL_COLORS["Gemma"], dy=-0.17, marker="s", label="Qwen, Gemma")
    axes[1].set_title(f"Different models (full run, {int(three.n_events.iloc[0]):,} events)", pad=16)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.2)
    if path:
        fig.savefig(path)
    return fig


def crowd_by_type(feat: pd.DataFrame, ev: pd.DataFrame, types: pd.Series, labels: dict, path=None):
    """Figure 5: predicted crowd size (Qwen) for every event, by type."""
    people = np.expm1(feat["expected_attendance"]).rename("people")
    d = pd.concat([people, types.rename("type")], axis=1, join="inner")
    order = d.groupby("type")["people"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rng = np.random.default_rng(1)
    for i, t in enumerate(order):
        v = d.loc[d.type == t, "people"]
        ax.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=8, color=MODEL_COLORS["Qwen"],
                   alpha=0.35, lw=0, zorder=2)
        ax.plot([v.median()] * 2, [i - 0.33, i + 0.33], color=INK, lw=2.2, zorder=3)
    ax.set_yticks(range(len(order)), [f"{t} ({(d.type == t).sum():,})" for t in order])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {1e3: "1k", 1e4: "10k", 1e5: "100k",
                                                             1e6: "1M"}.get(v, "")))
    ax.set_xlim(700, 6e6)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("Predicted crowd size (people, log scale)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    pos = {t: i for i, t in enumerate(order)}
    for eid, (text, dx, dy) in labels.items():
        if eid not in d.index:
            continue
        x, t = d.at[eid, "people"], d.at[eid, "type"]
        ax.annotate(text, xy=(x, pos[t]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=SIZES[1], color=INK, ha="right" if dx < 0 else "left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=1, shrinkB=2))
    ax.set_title("Predicted crowd size follows venue and event type (bar = median)")
    if path:
        fig.savefig(path)
    return fig
