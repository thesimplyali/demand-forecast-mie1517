"""Helpers for the final report of MIE1517 Team 5 (Beyond the Routine). The notebook calls these so that its cells
stay short: paths, data, figures, result tables and live inference with the trained models. Nothing here trains a
model; the training code is in ../event_adapter (train_adapter.py) and was run on a Colab GPU.
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

ROOT = Path(__file__).resolve().parent            # final_report/
REPO = ROOT.parent
CODE = REPO / "event_adapter"                     # the stage-2 code (and the team's stage-1 model code in m1cw/)
sys.path[:0] = [str(CODE / "m1cw"), str(CODE)]

import train_adapter as TA                          # noqa: E402  (main() only runs from the command line)
from adapter import data as D                       # noqa: E402
from adapter.cities import CELLS, CITIES            # noqa: E402
from adapter.metrics import cluster_bootstrap       # noqa: E402
from adapter.model import EventAdapter, activate, combine, load_baseline  # noqa: E402

RESULTS = ROOT / "results"
FINAL = RESULTS / "final_test"                    # the Colab run: scores, predictions and the 180 trained adapters
FIG = ROOT / "figures"
SAMPLES = ROOT / "samples"
SETUPS = [(c, s) for c in CITIES for s in CELLS]
CITY = {"nyc": "New York", "chicago": "Chicago", "toronto": "Toronto"}
GRID = {500: "500 m", 1000: "1 km", 2000: "2 km"}
TEST_START, VAL_START = pd.Timestamp("2024-10-01"), pd.Timestamp("2024-07-01")
FIT_END = pd.Timestamp("2024-04-01")              # adapter: fit before this, choose epochs on April-June 2024

# Okabe-Ito colours (colour-blind safe); every series also has its own line style or marker
C = {"actual": "#0072B2", "baseline": "#E69F00", "flag": "#CC79A7", "llm": "#009E73",
     "nyc": "#0072B2", "chicago": "#D55E00", "toronto": "#009E73"}
LABEL = {"actual": "Actual", "baseline": "Baseline", "flag": "Baseline + event flag", "llm": "LLM adapter"}
STYLE = {"actual": dict(marker="o", ls="-"), "baseline": dict(marker="s", ls="--"),
         "flag": dict(marker="^", ls=":"), "llm": dict(marker="D", ls="-")}
GRID_LS = {500: ":", 1000: "-", 2000: "--"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 110, "savefig.dpi": 160,
                     "savefig.bbox": "tight", "legend.frameon": False})


def find_data():
    """The processed inputs of all 9 setups: event_adapter/data_test in the repository (and the submission zip)."""
    p = CODE / "data_test"
    if (p / "MANIFEST.csv").exists():
        return p
    raise FileNotFoundError(f"Data not found: {p / 'MANIFEST.csv'} is missing. Run the notebook from a full clone of "
                            "the repository (or the unzipped submission), with event_adapter/ next to final_report/.")


DATA = find_data()


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


citibike = _module("citibike", REPO / "src" / "citibike.py")   # trip cleaning (our preprocessing package)


def _grid_axes(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def savefig(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)


# ----------------------------------------------------------------------------------------------------------------
# 1. Overview
# ----------------------------------------------------------------------------------------------------------------

def overview_figure():
    """One picture of the whole project: data, the two stages and what each produces."""
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333333",
                                    lw=1.2))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.8, "\n".join(lines), ha="center", va="top", fontsize=9, color="#333333",
                linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                     color="#333333"))

    def note(x, y, text, **kw):
        ax.text(x, y, text, fontsize=8.5, color="#555555", **kw)

    data, model, llm, out = "#eef2f7", "#d9e8f6", "#dff1ea", "#fdf0dc"
    for x, name in [(14, "DATA (3 cities, 2023-2024)"), (53, "STAGE 1 AND EVENT INPUTS"), (90.5, "STAGE 2"),
                    (119.5, "FORECAST")]:
        ax.text(x, 49, name, ha="center", fontsize=9.5, color="#555555", fontweight="bold")
    box(1, 31, 26, 15, "Bike-share trips", ["Citi Bike, Divvy, Bike Share", "Toronto \u2192 departures per",
                                            "cell and hour (500 m to 2 km)"], data)
    box(1, 17.5, 26, 10.5, "Calendar + weather", ["hour, weekday, holiday,", "airport weather reports"], data)
    box(1, 1, 26, 13.5, "Event catalog", ["league schedules, venue", "calendars, city permits",
                                          "(pre-event listings only)"], data)
    box(37, 26, 32, 20, "Baseline CNN-LSTM (frozen)", ["next-hour departures in every cell",
                                                        "trained on routine hours:", "event hours are left out",
                                                        "of its training loss"], model)
    box(37, 1, 32, 19, "Event inputs per cell", ["timing, venue and league from the", "catalog, plus an LLM panel:",
                                                  "3 open LLMs read each listing", "(crowd size, high stakes,",
                                                  "agreement between models)"], llm)
    box(78, 12, 25, 21, "Residual adapter", ["small CNN on the baseline's", "hidden state + event inputs;",
                                             "adds a correction only", "from 1 h before to 3 h after",
                                             "an event's expected end"], model)
    box(110, 32, 19, 14, "Routine hours", ["the baseline forecast,", "unchanged"], out)
    box(110, 1, 19, 27, "Around events", ["baseline + correction"], out)
    arrow(27, 38.5, 37, 37.5)
    arrow(27, 22.5, 37, 31)
    arrow(27, 7.5, 37, 9)
    arrow(69, 30, 78, 27)
    note(70.3, 30.2, "hidden\nstate h")
    arrow(69, 12, 78, 17)
    note(70.5, 9.2, "event inputs")
    arrow(69, 41, 110, 40.5)
    note(89.5, 41.8, "baseline forecast", ha="center")
    arrow(103, 21, 110, 17)
    # a stylised event night in the "around events" box
    t = np.linspace(0, 1, 80)
    inset = ax.inset_axes([0.858, 0.06, 0.128, 0.32])
    inset.plot(t, 0.25 + 0.75 * np.exp(-((t - 0.6) / 0.08) ** 2), color=C["actual"], lw=1.8)
    inset.plot(t, 0.25 + 0.2 * np.exp(-((t - 0.75) / 0.2) ** 2), color=C["baseline"], lw=1.6, ls="--")
    inset.plot(t, 0.25 + 0.62 * np.exp(-((t - 0.61) / 0.09) ** 2), color=C["llm"], lw=1.6)
    inset.axvspan(0.48, 0.88, color="#000000", alpha=0.07, lw=0)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_facecolor("white")
    inset.set_xlabel("one event night (sketch)", fontsize=7, labelpad=2)
    for sp in inset.spines.values():
        sp.set_color("#999999")
    ax.legend(handles=[Line2D([], [], color=C["actual"], lw=2, label="actual demand"),
                       Line2D([], [], color=C["baseline"], lw=2, ls="--", label="baseline"),
                       Line2D([], [], color=C["llm"], lw=2, label="baseline + adapter")],
              loc="upper right", bbox_to_anchor=(0.99, 0.0), ncol=3, fontsize=8.5)
    savefig(fig, "fig1_overview.png")
    return fig


# ----------------------------------------------------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------------------------------------------------

def load_demand(city, cell):
    """Hours and departures per cell (hours, H, W) for 2023-2024, with the baseline checkpoint's grid and active
    cells."""
    meta = torch.load(DATA / city / label(cell) / "baseline.pt", map_location="cpu", weights_only=True)
    grid = D.Grid(meta["grid"])
    hours, grids = D.load_demand(DATA / city / label(cell) / "demand.npz", grid.shape, allow_test=True)
    active = np.zeros(grid.n, bool)
    active[meta["active_cell_ids"]] = True
    return hours, grids, grid, active.reshape(grid.shape), meta


def label(cell):
    return {500: "500m", 1000: "1km", 2000: "2km"}[cell]


def dataset_table():
    out = []
    for city, cell in SETUPS:
        hours, grids, grid, active, meta = load_demand(city, cell)
        out.append({"city": CITY[city], "grid": GRID[cell], "rows x cols": f"{grid.shape[0]} x {grid.shape[1]}",
                    "cells with stations": int(active.sum()), "hours": len(hours),
                    "trips (millions)": round(float(grids.sum()) / 1e6, 2),
                    "max trips in one cell-hour": int(meta["target_transform"]["scale"]),
                    "mean per active cell-hour": round(float(grids[:, active].mean()), 2)})
    return pd.DataFrame(out)


def venues(city):
    ev = pd.read_csv(DATA / city / "events.csv")
    ev = ev[ev["location_type"] == "venue"]
    return ev.groupby("venue")[["lat", "lng"]].first().loc[CITIES[city]["venues"]]


def demand_maps(cell=1000):
    """Mean departures per hour in each cell before the test quarter, with the event venues."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), gridspec_kw={"width_ratios": [0.75, 1.0, 1.15]})
    for ax, city in zip(axes, CITIES):
        hours, grids, grid, active, _ = load_demand(city, cell)
        mean = grids[hours < TEST_START].mean(0)
        img = np.where(active, np.maximum(mean, 0.01), np.nan)
        extent = [grid.origin_lng, grid.origin_lng + grid.shape[1] * grid.dlng,
                  grid.origin_lat, grid.origin_lat + grid.shape[0] * grid.dlat]
        ax.set_facecolor("#f3f3f3")
        im = ax.imshow(img, origin="lower", extent=extent, cmap="Blues", norm=LogNorm(0.01, 300),
                       aspect=1 / np.cos(np.radians(grid.origin_lat)))
        v = venues(city)
        ax.scatter(v["lng"], v["lat"], marker="*", s=130, c="#D55E00", edgecolors="white", linewidths=0.6, zorder=3)
        offsets = {"toronto": [(-9, 8), (7, -12), (-14, -3), (8, 5)],
                   "chicago": [(5, 3), (5, -11), (-13, 3), (-13, -8), (7, 2), (-13, 5)]}.get(
            city, [(5, 3), (5, -11), (-13, 3), (-13, -11)])
        for k, (name, row) in enumerate(v.iterrows()):
            ax.annotate(str(k + 1), (row["lng"], row["lat"]), xytext=offsets[k % len(offsets)],
                        textcoords="offset points", fontsize=8, fontweight="bold", color="#333333")
        key = [f"{k + 1} {name}" for k, name in enumerate(v.index)]
        ax.set_xlabel("\n".join(", ".join(key[i:i + 2]) for i in range(0, len(key), 2)), fontsize=8)
        ax.set_title(f"{CITY[city]} ({grid.shape[0]} x {grid.shape[1]} cells of 1 km)")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.01)
    cb.set_label("mean departures per hour (log scale)")
    fig.suptitle("Where bikes are taken out: 1 km cells with a station (grey: no station); stars: event venues",
                 fontsize=11, y=0.98)
    savefig(fig, "fig2_demand_maps.png")
    return fig


def daily_trips():
    fig, axes = plt.subplots(3, 1, figsize=(12, 5.6), sharex=True)
    for ax, city in zip(axes, CITIES):
        hours, grids, *_ = load_demand(city, 1000)
        daily = pd.Series(grids.sum((1, 2)), index=hours).resample("D").sum() / 1000
        ax.plot(daily.index, daily.to_numpy(), color=C[city], lw=0.9)
        ax.plot(daily.rolling(28, center=True).mean(), color="#222222", lw=1.2)
        for lo, hi, name, alpha in [(pd.Timestamp("2023-01-01"), VAL_START, "train", 0.0),
                                    (VAL_START, TEST_START, "validation", 0.08), (TEST_START,
                                                                                 pd.Timestamp("2025-01-01"),
                                                                                 "test", 0.16)]:
            ax.axvspan(lo, hi, color="#000000", alpha=alpha, lw=0)
            if city == "nyc":
                ax.text(lo + (hi - lo) / 2, 1.02, name, transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=9, color="#444444")
        ax.set_ylabel("trips / day\n(thousands)")
        ax.text(0.005, 0.86, CITY[city], transform=ax.transAxes, fontweight="bold", fontsize=10)
        _grid_axes(ax)
    axes[-1].set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"))
    fig.suptitle("Daily trips (thin) and 4-week average (dark); strong seasonality, test quarter in autumn",
                 fontsize=11, y=1.0)
    fig.tight_layout()
    savefig(fig, "fig3_daily_trips.png")
    return fig


def event_effect(cell=1000, offsets=range(-5, 5)):
    """Departures within 1 km of a venue by hour from the expected end: event nights against the same clock hours
    one and two weeks before and after, on days without an event at that venue. Events before the test quarter."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
    stats = {}
    for ax, city in zip(axes, CITIES):
        hours, grids, grid, active, _ = load_demand(city, cell)
        ev = D.load_events(city, grid, DATA / city / "events.csv", DATA / city / "llm_panel_features.csv",
                           until=TEST_START)
        ev = ev[~ev["repeat_start"]]
        busy = set(zip(ev["venue"], ev["start_time"].dt.normalize()))
        flat = grids.reshape(len(hours), -1)
        index = pd.Series(np.arange(len(hours)), index=hours)
        event_rows, control_rows = [], []
        for e in ev.itertuples():
            cells = e.cells[active.ravel()[e.cells]]
            # hour whose midpoint is k hours after the expected end (as in the adapter's phase)
            first = (e.expected_end_time - pd.Timedelta(minutes=30)).ceil("h")
            pos = [index.get(first + pd.Timedelta(hours=k)) for k in offsets]
            if any(p is None for p in pos) or not len(cells):
                continue
            event_rows.append(flat[np.ix_(pos, cells)].sum(1))
            ctrl = []
            for weeks in (-2, -1, 1, 2):
                shift = pd.Timedelta(weeks=weeks)
                day = (e.start_time + shift).normalize()
                p2 = [index.get(first + shift + pd.Timedelta(hours=k)) for k in offsets]
                if (e.venue, day) in busy or any(p is None for p in p2) or day >= TEST_START:
                    continue
                ctrl.append(flat[np.ix_(p2, cells)].sum(1))
            control_rows.append(np.mean(ctrl, 0) if ctrl else np.full(len(offsets), np.nan))
        ev_mean, ctrl_mean = np.mean(event_rows, 0), np.nanmean(control_rows, 0)
        x = np.array(list(offsets)) + 0.5
        ax.axvspan(-1, 3, color="#000000", alpha=0.06, lw=0)
        ax.axvline(0, color="#777777", lw=0.8, ls=":")
        ax.plot(x, ev_mean, color=C["actual"], marker="o", ms=4, label="event nights")
        ax.plot(x, ctrl_mean, color="#777777", marker="s", ms=4, ls="--", label="same hours, no event")
        ax.set_title(f"{CITY[city]} ({len(event_rows)} events)")
        ax.set_xlabel("hours from expected end")
        _grid_axes(ax)
        stats[city] = float(ev_mean[(x > 0) & (x < 1)].item() / ctrl_mean[(x > 0) & (x < 1)].item())
    axes[0].set_ylabel("departures per hour\nwithin 1 km of the venue")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[1].text(1, 0.02, "post-event window", transform=axes[1].get_xaxis_transform(), ha="center",
                 fontsize=8.5, color="#555555")
    fig.suptitle("The post-event surge: average over all venue events before October 2024", fontsize=11, y=1.03)
    savefig(fig, "fig4_event_effect.png")
    return fig, stats


# ----------------------------------------------------------------------------------------------------------------
# 3. Stage 1: the frozen baseline
# ----------------------------------------------------------------------------------------------------------------

def shape_walkthrough(model, demand, external):
    """Run the frozen baseline on one input and print the shape after each step."""
    b, t, c, h, w = demand.shape
    lines = [("input demand maps", demand.shape), ("calendar + weather", external.shape)]
    with torch.no_grad():
        x = demand.reshape(b * t, c, h, w)
        for i, layer in enumerate(model.encoder):
            x = layer(x)
            if isinstance(layer, torch.nn.Conv2d):
                lines.append((f"CNN layer {i // 2 + 1} ({layer.kernel_size[0]}x{layer.kernel_size[1]}"
                              f"{', dilation 2' if layer.dilation[0] == 2 else ''}), 6 hours stacked", x.shape))
        s = x.reshape(b, t, -1, h, w).permute(0, 3, 4, 1, 2)
        fused = torch.cat([s, external[:, None, None].expand(-1, h, w, -1, -1)], -1).reshape(b * h * w, t, -1)
        lines.append(("per-cell sequences (cells, hours, 32 + 12)", fused.shape))
        seq, _ = model.lstm(fused)
        hidden = seq[:, -1].reshape(b, h, w, -1).permute(0, 3, 1, 2)
        lines.append(("LSTM last hidden state h, back on the map", hidden.shape))
        z = model.head(hidden)
        lines.append(("1x1 head: z", z.shape))
    for name, shape in lines:
        print(f"{name:<58} {tuple(shape)}")
    return hidden, z


def baseline_curves():
    """Training curves of the nine frozen baselines (the team's runs; Adam, early stopping on July-September)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, city in zip(axes, CITIES):
        for cell in CELLS:
            h = pd.read_csv(RESULTS / "baselines" / f"{city}_{cell}" / "history.csv")
            train = h[[c for c in h.columns if c.startswith("training")][0]]  # masked MSE (name differs by release)
            val = h["validation_full_active_mse"]
            ax.plot(h["epoch"], train, color=C[city], ls=GRID_LS[cell], lw=1.0, alpha=0.55)
            ax.plot(h["epoch"], val, color=C[city], ls=GRID_LS[cell], lw=2.0, label=GRID[cell])
            best = int(val.idxmin())
            ax.plot(h["epoch"][best], val[best], "o", color=C[city], ms=5, mec="white")
        ax.set_yscale("log")
        ax.set_title(CITY[city])
        ax.set_xlabel("epoch")
        _grid_axes(ax)
    axes[0].set_ylabel("MSE (demand / training max)")
    handles = ([Line2D([], [], color="#555555", ls=GRID_LS[c], lw=2, label=GRID[c]) for c in CELLS]
               + [Line2D([], [], color="#555555", lw=2.2, label="validation (Jul-Sep 2024)"),
                  Line2D([], [], color="#555555", lw=1, alpha=0.6, label="training, event hours masked")])
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    fig.suptitle("Stage 1 learning curves; dot = epoch kept (lowest validation MSE)", fontsize=11, y=1.03)
    savefig(fig, "fig6_baseline_curves.png")
    return fig


def reference_scores(split="test"):
    """MAE on every active cell-hour of a quarter, in departures per cell-hour: simple forecasts that need no
    training against the frozen baselines and the adapter (the last three from the Colab run)."""
    out = []
    for city, cell in SETUPS:
        hours, grids, grid, active, _ = load_demand(city, cell)
        part = D.splits(hours)[split]
        train = D.splits(hours)["train"]
        how = hours.dayofweek * 24 + hours.hour
        flat = grids.reshape(len(hours), -1)[:, active.ravel()]
        table = pd.DataFrame(flat[train]).groupby(how[train]).mean().to_numpy()
        actual = flat[part]
        prefix = "" if split == "val" else "test_"
        saved = pd.read_csv(FINAL / f"{city}_{cell}" / f"{prefix}full_grid_scores.csv").set_index("forecast")["MAE"]
        out.append({"city": CITY[city], "grid": GRID[cell],
                    "same hour last week": np.abs(actual - flat[part - 168]).mean(),
                    "hour-of-week average": np.abs(actual - table[how[part]]).mean(),
                    "baseline": saved["baseline"], "baseline + flag": saved["flag"], "LLM adapter": saved["llm"]})
    t = pd.DataFrame(out).set_index(["city", "grid"])
    return t.round(3)


# ----------------------------------------------------------------------------------------------------------------
# 4. LLM features
# ----------------------------------------------------------------------------------------------------------------

def llm_answers(event_id):
    rows = [json.loads(line) for line in open(RESULTS / "llm" / "example_answers.jsonl")]
    return [r for r in rows if r["event_id"] == event_id]


# ----------------------------------------------------------------------------------------------------------------
# 5. Stage 2: the adapter
# ----------------------------------------------------------------------------------------------------------------

def window_figure(city="chicago", cell=1000, event_id="NFL-401671869"):
    """Which cell-hours the adapter may change: the cells within 1 km of the venue (map) and the hours around the
    expected end (timeline), inside the longer window that was left out of the baseline's training loss."""
    hours, grids, grid, active, _ = load_demand(city, cell)
    ev = D.load_events(city, grid, DATA / city / "events.csv", DATA / city / "llm_panel_features.csv",
                       until=pd.Timestamp("2025-01-01"))
    e = ev.set_index("event_id").loc[event_id]
    fig, (ax, tl) = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1, 1.9]})
    vr = (e["lat"] - grid.origin_lat) / grid.dlat
    vc = (e["lng"] - grid.origin_lng) / grid.dlng
    span = int(np.ceil(5000 / cell))
    r0, r1 = max(int(vr) - span, 0), min(int(vr) + span + 1, grid.shape[0])
    c0, c1 = max(int(vc) - span, 0), min(int(vc) + span + 1, grid.shape[1])
    mean = grids[hours < TEST_START].mean(0)
    img = np.where(active, np.maximum(mean, 0.01), np.nan)[r0:r1, c0:c1]
    ax.set_facecolor("#f3f3f3")
    ax.imshow(img, origin="lower", cmap="Blues", norm=LogNorm(0.01, 300), extent=[c0, c1, r0, r1])
    for cid in e["cells"]:
        r, c = divmod(int(cid), grid.shape[1])
        if r0 <= r < r1 and c0 <= c < c1:
            ax.add_patch(Rectangle((c, r), 1, 1, fill=False, ec="#D55E00", lw=2.0, hatch="///" if not active[r, c]
                                   else None))
    ax.add_patch(Circle((vc, vr), 1000 / cell, fill=False, ec="#333333", ls="--", lw=1))
    ax.plot(vc, vr, "*", ms=14, color="#D55E00", mec="white")
    ax.set_title(f"{e['venue']}: window cells (orange)")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.02, 0.02, "dashed circle: 1 km; hatched: no station", transform=ax.transAxes, fontsize=8)

    start, end = e["start_time"], e["expected_end_time"]
    rows = [("baseline loss mask", start - pd.Timedelta(hours=2), end + pd.Timedelta(hours=3), "#bbbbbb"),
            ("adapter window w", end - pd.Timedelta(hours=1), end + pd.Timedelta(hours=3), "#D55E00")]
    t0 = start - pd.Timedelta(hours=3)
    for k, (name, lo, hi, col) in enumerate(rows):
        y = 1 - k
        tl.barh(y, (hi - lo) / pd.Timedelta(hours=1), left=(lo - t0) / pd.Timedelta(hours=1), height=0.45,
                color=col, alpha=0.85)
        tl.text(-0.2, y, name, ha="right", va="center", fontsize=9)
    for when, name in [(start, "start"), (end, "expected end")]:
        x = (when - t0) / pd.Timedelta(hours=1)
        tl.axvline(x, color="#333333", lw=1, ls=":")
        tl.text(x, 1.45, f"{name}\n{when:%H:%M}", ha="center", fontsize=8.5)
    ticks = np.arange(0, 12)
    tl.set_xticks(ticks)
    tl.set_xticklabels([(t0 + pd.Timedelta(hours=int(t))).strftime("%H:%M") for t in ticks], fontsize=8)
    tl.set_yticks([])
    tl.set_ylim(-0.6, 1.9)
    tl.set_xlim(0, 11)
    tl.spines["left"].set_visible(False)
    tl.set_title(f"{e['title']} ({start:%d %b %Y}): when the adapter is active")
    fig.tight_layout()
    savefig(fig, "fig8_window.png")
    return fig


def channel_table():
    names = {city: D.variants(city)["llm"] for city in CITIES}
    groups = {"timing (where and when in the window)": lambda n: n in ("in_window", "distance_km", "containing_cell",
                                                                           "hour_sin", "hour_cos", "weekend",
                                                                           "n_events") or n.startswith("phase_"),
              "event type (one per league or show)": lambda n: n.startswith("league_"),
              "venue (one per venue) and postseason": lambda n: n.startswith("venue_") or n == "postseason",
              "LLM panel": lambda n: n.startswith("llm_")}
    out = []
    for g, rule in groups.items():
        row = {"group": g}
        for city in CITIES:
            row[CITY[city]] = sum(rule(n) for n in names[city])
        row["example names"] = ", ".join([n for n in names["nyc"] if rule(n)][:4]) + ", ..."
        out.append(row)
    t = pd.DataFrame(out)
    total = {"group": "total K", **{CITY[c]: len(names[c]) for c in CITIES}, "example names": ""}
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


def adapter_curves():
    """Stage 2 learning curves from the Colab run. Each seed trains on January 2023 - March 2024 and is scored on
    April - June 2024 after every epoch; epoch 0 is the untrained adapter, which returns the baseline exactly."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.8))
    h = pd.read_csv(FINAL / "chicago_1000" / "training_history.csv")
    base = h[h.epoch == 0].set_index("seed")["holdout_mse"]
    for col, name, ls in [("train_mse", "training (Jan 2023 - Mar 2024)", "--"),
                          ("holdout_mse", "holdout (Apr - Jun 2024)", "-")]:
        g = h.groupby("epoch")[col]
        n = h.groupby("epoch")["seed"].size()
        keep = n.index[n >= 10]
        a.plot(keep, g.median()[keep], color=C["llm"], ls=ls, lw=2, label=name)
        a.fill_between(keep, g.min()[keep], g.max()[keep], color=C["llm"], alpha=0.15, lw=0)
    a.axhline(base.mean(), color=C["baseline"], ls=":", lw=1.5, label="baseline (holdout)")
    chosen = pd.read_csv(FINAL / "chicago_1000" / "epoch_selection.csv")["best_epoch"]
    a.plot(chosen, np.full(len(chosen), a.get_ylim()[0] * 1.02), "|", color="#333333", ms=10,
           label="epoch chosen per seed")
    a.set_xlabel("epoch")
    a.set_ylabel("MSE on post-event cells (normalised)")
    a.set_title("Chicago 1 km: 20 seeds (line: median, band: range)")
    a.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.93))
    _grid_axes(a)

    for city, cell in SETUPS:
        h = pd.read_csv(FINAL / f"{city}_{cell}" / "training_history.csv")
        rel = h.holdout_mse / h.seed.map(h[h.epoch == 0].set_index("seed")["holdout_mse"])
        g = rel.groupby(h.epoch)
        n = h.groupby("epoch")["seed"].size()
        keep = n.index[n >= 10]
        b.plot(keep, 100 * g.median()[keep], color=C[city], ls=GRID_LS[cell], lw=1.6,
               label=f"{CITY[city]} {GRID[cell]}")
    b.axhline(100, color=C["baseline"], ls=":", lw=1.5)
    b.set_xlabel("epoch")
    b.set_ylabel("holdout MSE, % of the baseline's")
    b.set_title("All 9 setups (median over seeds)")
    b.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    _grid_axes(b)
    fig.tight_layout()
    savefig(fig, "fig9_adapter_curves.png")
    return fig


# ----------------------------------------------------------------------------------------------------------------
# 6. Results
# ----------------------------------------------------------------------------------------------------------------

PREDICTIONS = {"val": "post_event_predictions_validation.csv.gz", "test": "post_event_predictions_test.csv.gz"}


def predictions(city, cell, split="test"):
    return pd.read_csv(FINAL / f"{city}_{cell}" / PREDICTIONS[split], parse_dates=["target_hour", "date"])


def change(rows, ref, cand="llm"):
    """% change in MAE from `ref` to `cand` with the 95% interval from resampling event dates (2,000 draws)."""
    c = cluster_bootstrap(rows, ref, cand)
    base = (rows["actual"] - rows[ref]).abs().mean()
    return 100 * c["delta_MAE"] / base, 100 * c["ci_low"] / base, 100 * c["ci_high"] / base


def results_table(get=predictions):
    """The main table: post-event MAE (departures per cell-hour) and the adapter's % change with 95% intervals."""
    out = []
    for city, cell in SETUPS:
        test, val = get(city, cell, "test"), get(city, cell, "val")
        mae = {k: (test["actual"] - test[k]).abs().mean() for k in ("baseline", "flag", "llm")}
        out.append({"city": CITY[city], "grid": GRID[cell], "test events": test["event"].nunique(),
                    "test cell-hours": len(test), "MAE baseline": mae["baseline"], "MAE flag": mae["flag"],
                    "MAE adapter": mae["llm"],
                    "val vs baseline": change(val, "baseline"), "test vs baseline": change(test, "baseline"),
                    "test vs flag": change(test, "flag"),
                    "test 1st hour vs baseline": change(test[test["phase"] == 0], "baseline")})
    return pd.DataFrame(out)


def fmt(t):
    """Readable copy of results_table: '-12% [-14, -10]'; * marks intervals that exclude zero."""
    t = t.copy()
    for col in t.columns:
        if isinstance(t[col].iloc[0], tuple):
            t[col] = [f"{p:+.0f}% [{lo:+.0f}, {hi:+.0f}]{'' if lo <= 0 <= hi else ' *'}" for p, lo, hi in t[col]]
        elif t[col].dtype.kind == "f":
            t[col] = t[col].round(2)
    return t.set_index(["city", "grid"])


def forest_plot(t):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    y = np.arange(len(t))[::-1]
    panels = [("test vs baseline", "val vs baseline", "Adapter vs baseline"),
              ("test vs flag", None, "Adapter vs baseline + event flag (test)"),
              ("test 1st hour vs baseline", None, "First hour after the expected end (test)")]
    for ax, (main, second, title) in zip(axes, panels):
        for k, (city, cell) in enumerate(SETUPS):
            p, lo, hi = t[main].iloc[k]
            ax.plot([lo, hi], [y[k], y[k]], color=C[city], lw=2.2)
            ax.plot(p, y[k], "o", color=C[city], ms=6, mec="white", zorder=3)
            if second:
                p2, lo2, hi2 = t[second].iloc[k]
                ax.plot([lo2, hi2], [y[k] - 0.3, y[k] - 0.3], color="#999999", lw=1.4)
                ax.plot(p2, y[k] - 0.3, "o", mfc="white", mec="#777777", ms=5, zorder=3)
        ax.axvline(0, color="#333333", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("% change in post-event MAE (negative = better)")
        ax.grid(axis="x", color="#e6e6e6")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{CITY[c]} {GRID[s]}" for c, s in SETUPS])
    axes[0].legend(handles=[Line2D([], [], color="#333333", marker="o", lw=2, label="test (Oct-Dec 2024)"),
                            Line2D([], [], color="#999999", marker="o", mfc="white", lw=1.4,
                                   label="validation (Jul-Sep 2024)")], fontsize=8.5, loc="upper center",
                   bbox_to_anchor=(1.65, -0.13), ncol=2)
    fig.suptitle("Point estimate and 95% interval (resampling event dates); an interval left of 0 means a "
                 "significant improvement", fontsize=10.5, y=1.02)
    savefig(fig, "fig10_forest.png")
    return fig


def by_phase_figure(cell=1000):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, city in zip(axes, CITIES):
        rows = predictions(city, cell, "test")
        for k in ("baseline", "flag", "llm"):
            m = (rows["actual"] - rows[k]).abs().groupby(rows["phase"]).mean()
            ax.plot(m.index, m.to_numpy(), color=C[k], label=LABEL[k], lw=2, ms=6, **STYLE[k])
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_xticklabels(["-1 to 0", "0 to 1", "1 to 2", "2 to 3"])
        ax.set_xlabel("hours from the expected end")
        ax.set_title(f"{CITY[city]}, {GRID[cell]} (test)")
        _grid_axes(ax)
    axes[0].set_ylabel("MAE (departures per cell-hour)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig11_by_hour.png")
    return fig


def league_table(cell=1000):
    out = []
    for city in CITIES:
        rows = predictions(city, cell, "test")
        for league, part in rows.groupby("league"):
            mb = (part.actual - part.baseline).abs().mean()
            ml = (part.actual - part.llm).abs().mean()
            out.append({"city": CITY[city], "event type": league, "events": part.event.nunique(),
                        "MAE baseline": round(mb, 2), "MAE adapter": round(ml, 2),
                        "change": f"{100 * (ml / mb - 1):+.0f}%"})
    return pd.DataFrame(out).set_index(["city", "event type"])


def per_event_change(cell=1000):
    """Venue-area error over each test event's window, baseline vs adapter (for picking examples fairly)."""
    out = []
    for city in CITIES:
        rows = predictions(city, cell, "test")
        g = rows.groupby(["event", "target_hour"])[["actual", "baseline", "llm"]].sum().reset_index()
        g["err_base"], g["err_llm"] = (g.actual - g.baseline).abs(), (g.actual - g.llm).abs()
        e = g.groupby("event")[["err_base", "err_llm", "actual"]].sum()
        e["city"] = city
        out.append(e.join(rows.groupby("event")[["venue_name", "league", "date"]].first()))
    e = pd.concat(out)
    e["change %"] = 100 * (e.err_llm / e.err_base - 1)
    return e


# ----------------------------------------------------------------------------------------------------------------
# 7-8. Live inference with the frozen baselines and the trained adapters (CPU, no training)
# ----------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def frozen_on_crop(model, demand, external, crop):
    """The baseline's hidden state h and head output z on the crop only. The CNN runs on the full map (so every
    cell sees its real neighbours); the per-cell LSTM then only runs for the cells in the crop. Same numbers as
    adapter.model.frozen_parts followed by cropping, but much faster on the 500 m grids."""
    b, t, c, h, w = demand.shape
    s = model.encoder(demand.reshape(b * t, c, h, w)).reshape(b, t, -1, h, w)[..., crop.r0:crop.r1,
                                                                                 crop.c0:crop.c1]
    hh, ww = s.shape[-2:]
    fused = torch.cat([s.permute(0, 3, 4, 1, 2), external[:, None, None].expand(-1, hh, ww, -1, -1)], -1)
    seq, _ = model.lstm(fused.reshape(b * hh * ww, t, -1))
    hidden = seq[:, -1].reshape(b, hh, ww, -1).permute(0, 3, 1, 2).contiguous()
    return hidden, model.head(hidden)


class Forecaster:
    """The frozen baseline and the 20 trained adapters of one setup, with everything they need from the data."""

    def __init__(self, city, cell):
        p = TA.paths(DATA, city, cell)
        self.city, self.cell = city, cell
        self.model, self.meta, self.act, _ = load_baseline(p["baseline"])
        self.scale = float(self.meta["target_transform"]["scale"])
        self.grid = D.Grid(self.meta["grid"])
        self.hours, self.grids = D.load_demand(p["demand"], self.grid.shape, allow_test=True)
        self.split = D.splits(self.hours)
        active = np.zeros(self.grid.n, bool)
        active[self.meta["active_cell_ids"]] = True
        self.active = active.reshape(self.grid.shape)
        self.external, _ = D.external_inputs(city, self.hours, p["weather"], self.meta["weather_scaler"])
        self.events = D.load_events(city, self.grid, p["events"], p["llm"], until=TA.END_OF_DATA)
        self.crop = D.Crop(self.grid, np.concatenate(self.events["cells"].to_list()))
        self.names = D.variants(city)["llm"]
        self.adapters = []
        for f in sorted((FINAL / f"{city}_{cell}" / "adapters").glob("llm_seed*.pt"),
                        key=lambda f: int(f.stem.split("seed")[1])):
            ck = torch.load(f, map_location="cpu", weights_only=True)
            m = EventAdapter(64, len(ck["channels"]), ck["width"])
            m.load_state_dict(ck["state_dict"])
            self.adapters.append((m.eval(), [self.names.index(n) for n in ck["channels"]]))

    def position(self, hour):
        return int(self.hours.get_loc(pd.Timestamp(hour)))

    def inputs(self, positions):
        return TA.demand_inputs(self.grids, positions, self.scale), TA.external_for(self.external, positions)

    @torch.no_grad()
    def forecast(self, positions, batch=48):
        """Baseline and seed-averaged adapter forecasts (departures) on the crop for the given target hours.
        Returns the baseline (n, Hc, Wc), the adapter (n, Hc, Wc; equal to the baseline outside the window) and the
        window w (n, Hc, Wc)."""
        positions = np.asarray(positions)
        pos, x, window, owner = D.post_event_inputs(self.city, self.hours, self.events, positions, self.crop)
        act_crop = self.crop(torch.from_numpy(self.active).float())[None, None]
        base, adapted = [], []
        for i in range(0, len(positions), batch):
            p = positions[i:i + batch]
            h, z = frozen_on_crop(self.model, *self.inputs(p), self.crop)
            base.append((activate(z, self.act) * act_crop)[:, 0].numpy() * self.scale)
            # event inputs and window for the hours of this batch that have post-event cells
            k = np.flatnonzero(np.isin(p, pos))
            adapted_b = base[-1].copy()
            if len(k):
                j = np.searchsorted(pos, p[k])
                w = torch.from_numpy((window[j] & self.crop(self.active))[:, None]).float()
                xs = torch.from_numpy(x[j])
                seeds = [combine(z[k], m(h[k], xs[:, ch]), w, act_crop, self.act)[:, 0].numpy() * self.scale
                         for m, ch in self.adapters]
                adapted_b[k] = np.mean(seeds, 0)
            adapted.append(adapted_b)
        full_w = np.zeros((len(positions),) + self.crop.shape, bool)
        idx = np.searchsorted(positions, pos)
        full_w[idx] = window & self.crop(self.active)
        return np.concatenate(base), np.concatenate(adapted), full_w

    def post_event_rows(self, split="test"):
        """One row per post-event cell-hour of a quarter, like the Colab predictions file (seed-averaged adapter)."""
        positions = self.split[split]
        pos, x, window, owner = D.post_event_inputs(self.city, self.hours, self.events, positions, self.crop)
        base, adapted, w = self.forecast(pos)
        i, r, c = np.nonzero(w)
        cell = self.crop.full_cell(r, c)
        rr, cc = np.divmod(cell, self.grid.shape[1])
        ev = self.events.iloc[owner[i, r, c]]
        th = self.hours[pos[i]]
        return pd.DataFrame({
            "target_hour": th, "cell": cell, "event": ev["event_id"].to_numpy(),
            "date": ev["start_time"].dt.normalize().to_numpy(), "venue_name": ev["venue"].to_numpy(),
            "league": ev["subcategory"].to_numpy(),
            "phase": np.floor((th + pd.Timedelta(minutes=30) - pd.DatetimeIndex(ev["expected_end_time"]))
                              / pd.Timedelta(hours=1)).astype(int),
            "actual": self.grids[pos[i], rr, cc], "baseline": base[i, r, c], "llm": adapted[i, r, c]})

    def event_night(self, event_id, before=5, after=5):
        """Departures per hour summed over the event's cells (within 1 km, with a station), around its expected end:
        actual, baseline and adapter."""
        e = self.events.set_index("event_id").loc[event_id]
        first = (e["expected_end_time"] - pd.Timedelta(minutes=30)).ceil("h")
        hours = [first + pd.Timedelta(hours=k) for k in range(-before, after)]
        positions = np.array([self.position(h) for h in hours])
        base, adapted, w = self.forecast(positions)
        cells = [int(c) for c in e["cells"] if self.active.ravel()[c]]
        local = self.crop.local[cells]
        rr, cc = np.divmod(np.asarray(cells), self.grid.shape[1])
        lr, lc = np.divmod(local, self.crop.shape[1])
        mid = pd.DatetimeIndex(hours) + pd.Timedelta(minutes=30)
        return pd.DataFrame({
            "target_hour": hours,
            "hours_from_end": (mid - e["expected_end_time"]) / pd.Timedelta(hours=1),
            "actual": self.grids[positions][:, rr, cc].sum(1),
            "baseline": base[:, lr, lc].sum(1), "llm": adapted[:, lr, lc].sum(1),
            "window": w[:, lr, lc].any(1)})


def plot_event_nights(nights, titles):
    fig, axes = plt.subplots(1, len(nights), figsize=(4.4 * len(nights), 3.6))
    for ax, night, (title, sub) in zip(np.atleast_1d(axes), nights, titles):
        x = night["hours_from_end"]
        ax.axvspan(-1, 3, color="#000000", alpha=0.06, lw=0)
        ax.axvline(0, color="#777777", ls=":", lw=1)
        for k in ("actual", "baseline", "llm"):
            y = night[k].where(night["window"]) if k == "llm" else night[k]
            ax.plot(x, y, color=C[k], label=LABEL[k], lw=2, ms=5, **STYLE[k])
        ax.set_title(f"{title}\n", loc="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color="#555555")
        ax.set_xlabel("hours from expected end (shaded: window)")
        _grid_axes(ax)
        ax.set_ylim(bottom=0)
    np.atleast_1d(axes)[0].set_ylabel("departures per hour within 1 km")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def forecast_maps(f, hour, event_id):
    """Actual, baseline and adapter departures for one target hour on the part of the map the adapter runs on, and
    the adapter's change to the baseline (non-zero only on window cells, outlined)."""
    from matplotlib.colors import TwoSlopeNorm
    pos = f.position(hour)
    base, adapted, window = f.forecast(np.array([pos]))
    cr = f.crop
    actual = f.grids[pos][cr.r0:cr.r1, cr.c0:cr.c1].astype(float)
    active = f.active[cr.r0:cr.r1, cr.c0:cr.c1]
    e = f.events.set_index("event_id").loc[event_id]
    vr = (e["lat"] - f.grid.origin_lat) / f.grid.dlat - cr.r0
    vc = (e["lng"] - f.grid.origin_lng) / f.grid.dlng - cr.c0
    top = max(actual.max(), adapted.max(), 1)
    diff = adapted[0] - base[0]
    lim = max(np.abs(diff).max(), 1)
    panels = [("actual", actual, "Blues", None), ("baseline", base[0], "Blues", None),
              ("LLM adapter", adapted[0], "Blues", None),
              ("adapter minus baseline", diff, "RdBu_r", TwoSlopeNorm(0, -lim, lim))]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 4.0))
    for k, (ax, (name, img, cmap, norm)) in enumerate(zip(axes, panels)):
        ax.set_facecolor("#f3f3f3")
        im = ax.imshow(np.where(active, img, np.nan), origin="lower", cmap=cmap, norm=norm,
                       vmin=None if norm else 0, vmax=None if norm else top)
        for r, c in zip(*np.nonzero(window[0])):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#333333", lw=1.2))
        ax.plot(vc - 0.5, vr - 0.5, "*", ms=13, color="#D55E00", mec="white")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if k >= 2:
            fig.colorbar(im, ax=ax, shrink=0.8, pad=0.03, label="departures" if k == 2 else "change")
    fig.suptitle(f"{e['title']}: departures in the hour from {pd.Timestamp(hour):%H:%M} on {pd.Timestamp(hour):%d %b %Y}"
                 f" \n(outlined: window cells; star: {e['venue']}; first three maps share one colour scale)", fontsize=10)
    fig.tight_layout()
    return fig
