"""Figures and tables for one finished run: actual demand, the baseline (M1-CW recipe), the LLM adapter and the
event-flag baseline on post-event cell-hours.

    python make_figures.py outputs/nyc_1000
    python make_figures.py outputs/final_test/nyc_1000 --split test --data data_test

Reads the run's predictions and run_info.json (city and grid size). For the example nights it also runs both frozen
baselines (inference only) on the hours around two events. Writes to <run>/figures/ (test files end in _test).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "m1cw"), str(HERE)]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from adapter import data as D
from adapter.cities import CITIES, label
from adapter.metrics import score
from adapter.model import load_baseline
from train_adapter import END_OF_DATA, PREDICTIONS, paths, run_frozen

# Validated categorical slots 1-4 on the light surface, in this order (adjacent pairs pass the colour-blind and
# normal-vision checks). Text and chrome stay in neutral inks.
NAMES = {"actual": "Actual", "baseline": "Baseline (M1-CW recipe)", "llm": "LLM adapter",
         "flag": "Baseline + event flag"}
COLORS = {"Actual": "#257de0", "Baseline (M1-CW recipe)": "#f47230", "LLM adapter": "#00b894",
          "Baseline + event flag": "#f2a600"}
MODELS = ["baseline", "llm", "flag"]  # the adapter sits next to its frozen base
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
PHASE_LABELS = {-1: "1 h before\nend", 0: "end\nhour", 1: "1 h\nafter", 2: "2 h\nafter"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "legend.labelcolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def line(ax, x, y, key, **kw):
    name = NAMES[key]
    ax.plot(x, y, color=COLORS[name], lw=2, solid_capstyle="round", solid_joinstyle="round", label=name, **kw)
    if "marker" in kw:  # surface ring around the markers
        ax.plot(x, y, ls="none", marker=kw["marker"], ms=kw.get("ms", 6.5) + 1.6, color="white", zorder=2.5)


def by_hour_figure(rows, out, caption):
    cols = ["actual"] + MODELS
    t = rows.groupby("phase")[cols].mean()
    mae = rows.groupby("phase").apply(lambda p: pd.Series({m: (p.actual - p[m]).abs().mean() for m in MODELS}))
    mae.loc["all"] = [(rows.actual - rows[m]).abs().mean() for m in MODELS]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"wspace": 0.3})
    x = np.arange(len(t))
    for key, z in (("actual", 4), ("baseline", 3), ("flag", 3.2), ("llm", 3.5)):
        line(a, x, t[key].to_numpy(), key, marker="o", ms=6.5, zorder=z)
    a.set_xticks(x, [PHASE_LABELS[p] for p in t.index])
    a.set_xlim(-0.3, len(t) - 0.7)
    a.set_ylim(0, 1.15 * t.to_numpy().max())
    a.set_ylabel("departures per cell-hour (mean)")
    a.set_title("Demand near the venue after an event")

    groups = list(mae.index)
    xb = np.arange(len(groups))
    w = 0.26
    for k, key in enumerate(MODELS):
        bars = b.bar(xb + (k - 1) * w, mae[key].to_numpy(), width=w, color=COLORS[NAMES[key]], edgecolor="white",
                     linewidth=1.5, label=NAMES[key])
        last = bars[-1]  # values on the overall group only
        b.annotate(f"{last.get_height():.2f}", (last.get_x() + last.get_width() / 2, last.get_height()),
                   xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=8,
                   rotation=90)  # upright labels collide when two bars are about the same height
    b.set_ylim(0, 1.2 * mae.to_numpy().max())
    b.axvline(len(groups) - 1.5, color=GRID, lw=0.8)
    b.set_xticks(xb, [PHASE_LABELS.get(g, "all four\nhours") for g in groups])
    b.set_ylabel("mean absolute error (departures)")
    b.set_title("Forecast error, lower is better")
    handles, labels = a.get_legend_handles_labels()
    keep = [labels.index(NAMES[k]) for k in ["actual"] + MODELS]  # one entry per series, no marker rings
    fig.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="lower center", ncols=4, fontsize=9,
               bbox_to_anchor=(0.5, 0.99))
    fig.text(0.0, -0.08, caption, color=INK_2, fontsize=8.5)
    fig.savefig(out)
    plt.close(fig)
    return t, mae


def example_events(rows, info, data_dir, out, allow_test):
    """One event at each of the two venues with the most post-event cell-hours: the one whose MAE gain over the
    baseline is closest to that venue's median gain."""
    city, cell = info["city"], info["cell_m"]
    gains = rows.groupby("event").apply(lambda p: pd.Series({
        "venue": p["venue_name"].iloc[0],
        "gain": (p.actual - p.baseline).abs().mean() - (p.actual - p.llm).abs().mean()}))
    picks = []
    for venue in rows["venue_name"].value_counts().index[:2]:
        g = gains[gains.venue == venue]
        picks.append((g.gain - g.gain.median()).abs().idxmin())

    p = paths(data_dir, city, cell)
    base, meta, act, _ = load_baseline(p["baseline"])
    flag, _, flag_act, _ = load_baseline(p["flag"])
    scale = float(meta["target_transform"]["scale"])
    grid = D.Grid(meta["grid"])
    hours, grids = D.load_demand(p["demand"], grid.shape, allow_test=allow_test)
    external, _ = D.external_inputs(city, hours, p["weather"], meta["weather_scaler"])
    ev = D.load_events(city, grid, p["events"], p["llm"], until=END_OF_DATA if allow_test else D.TEST_START)
    mask = D.exposure_mask(hours, ev, grid)
    ev = ev.set_index("event_id")
    active = np.zeros(grid.n, bool)
    active[meta["active_cell_ids"]] = True

    fig, axes = plt.subplots(1, len(picks), figsize=(5.5 * len(picks), 4.2), gridspec_kw={"wspace": 0.25},
                             squeeze=False)
    for ax, event_id in zip(axes[0], picks):
        e = ev.loc[event_id]
        cells = np.asarray(e.cells)[active[e.cells]]
        first = e.start_time.floor("h") - pd.Timedelta(hours=3)
        last = e.expected_end_time.floor("h") + pd.Timedelta(hours=4)
        pos = np.flatnonzero((hours >= first) & (hours <= last))
        with torch.no_grad():
            f_base = run_frozen(base, act, grids, external, pos, scale, "cpu")[2]
            f_flag = run_frozen(flag, flag_act, grids, external, pos, scale, "cpu", flag=mask)[2]
        series = {k: f[:, 0].numpy().reshape(len(pos), -1)[:, cells] * scale
                  for k, f in (("baseline", f_base), ("flag", f_flag))}
        adapter = series["baseline"].copy()
        mine = rows[rows.event == event_id]
        index = {h: i for i, h in enumerate(hours[pos])}
        col = {c: j for j, c in enumerate(cells)}
        for h, c, v in zip(mine.target_hour, mine.cell, mine.llm):
            adapter[index[h], col[c]] = v
        actual = grids[pos].reshape(len(pos), -1)[:, cells]
        t = (hours[pos] - e.expected_end_time) / pd.Timedelta(hours=1) + 0.5  # hour midpoint vs expected end
        window = (t >= -1) & (t < 3)
        ax.axvspan(-1, 3, color="#f3f3f3", zorder=0, lw=0)
        ax.axvline(0, color=INK_2, lw=1, ls=(0, (3, 2)))
        ax.annotate("expected end", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, -2),
                    textcoords="offset points", va="top", color=INK_2, fontsize=8.5)
        ax.annotate("post-event window", (1, 0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=INK_2, fontsize=8.5, zorder=5,
                    bbox={"fc": "#f3f3f3", "ec": "none", "pad": 1})  # hides the dashed line behind the label
        line(ax, t, actual.sum(1), "actual", marker="o", ms=4.5, zorder=4)
        line(ax, t, series["baseline"].sum(1), "baseline", marker="o", ms=4.5, zorder=3)
        line(ax, t, series["flag"].sum(1), "flag", marker="o", ms=4.5, zorder=3.2)
        line(ax, t[window], adapter.sum(1)[window], "llm", marker="o", ms=4.5, zorder=3.5)
        ax.set_xlim(t.min() - 0.3, t.max() + 0.3)
        top = max(actual.sum(1).max(), series["baseline"].sum(1).max(), series["flag"].sum(1).max(),
                  adapter.sum(1)[window].max())
        ax.set_ylim(0, 1.15 * top)  # room for the "expected end" label above the lines
        name = e.title.split(": ", 1)[-1]
        home = name.split(" at ")[-1] if " at " in name else name
        ax.text(0, 1.01, f"departures per hour, summed over the {len(cells)} active cell{'s' if len(cells) > 1 else ''} within 1 km", fontsize=8.5,
                color=INK_2, transform=ax.transAxes, va="bottom")
        ax.set_title(f"{home}, {e.venue}, {e.start_time:%-d %b %Y}", pad=16, fontsize=10)
        ax.set_xlabel("hours from expected end")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    keep = [labels.index(NAMES[k]) for k in ["actual"] + MODELS]
    fig.legend([handles[i] for i in keep], [labels[i] for i in keep], loc="lower center", ncols=4, fontsize=9,
               bbox_to_anchor=(0.5, 0.985))
    fig.text(0.0, -0.06, f"{CITIES[city]['name']}, {label(cell)} grid. Each night is the event whose improvement over "
             "the baseline is closest to the median for its venue. Outside the window the adapter returns the "
             "baseline's forecast.", color=INK_2, fontsize=8.5)
    fig.savefig(out)
    plt.close(fig)
    return picks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--no-examples", action="store_true", help="skip the example nights (they run the baselines)")
    args = ap.parse_args()
    test = args.split == "test"
    info = json.loads((args.run_dir / "run_info.json").read_text())
    city, cell = info["city"], info["cell_m"]
    end = "_test" if test else ""
    period = "Test, October to December 2024" if test else "Validation, July to September 2024"
    out = args.run_dir / "figures"
    out.mkdir(exist_ok=True)
    rows = pd.read_csv(args.run_dir / PREDICTIONS[args.split], parse_dates=["target_hour"])

    caption = (f"{CITIES[city]['name']}, {label(cell)} grid. {period}: {len(rows)} cell-hours within 1 km of "
               f"{rows['event'].nunique()} venue events. LLM adapter = forecast averaged over the trained seeds.")
    t, mae = by_hour_figure(rows, out / f"post_event_by_hour{end}.png", caption)
    picks = [] if args.no_examples else example_events(rows, info, args.data, out / f"example_event_nights{end}.png",
                                                        allow_test=test)

    full = pd.read_csv(args.run_dir / f"{'test_' if test else ''}full_grid_scores.csv").set_index("forecast")
    table = pd.DataFrame([{"forecast": NAMES[m], **score(rows.actual.to_numpy(), rows[m].to_numpy())}
                          for m in MODELS]).set_index("forecast")
    table["MAE, all active cell-hours"] = full.loc[MODELS, "MAE"].to_numpy()
    by_hour = t.rename(columns=NAMES).join(mae.drop("all").rename(columns=NAMES).add_prefix("MAE "))
    table.to_csv(out / f"post_event_results{end}.csv")
    by_hour.to_csv(out / f"post_event_by_hour{end}.csv")
    print(f"{city} {label(cell)}")
    print(table.round(3).to_string())
    print(by_hour.round(2).to_string())
    print("example events:", picks)


if __name__ == "__main__":
    main()
