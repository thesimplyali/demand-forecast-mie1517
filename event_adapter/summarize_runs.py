"""One table and one figure across the finished runs (3 cities x 3 grid sizes): post-event MAE of the baseline
(M1-CW recipe), the event-flag baseline and the LLM adapter, with 95% intervals.

    python summarize_runs.py outputs
    python summarize_runs.py outputs/final_test --split test

Looks for <root>/<city>_<cell>/ and skips setups that have not finished. Writes summary_all.csv, summary_all.md and
summary_all.png to <root> (test files end in _test).

Two ways to score the post-event window:
- per cell-hour: the error in each grid cell, as the adapter was trained. Values shrink with the cell size, so
  compare grid sizes through the percent change against the baseline, not the raw MAE.
- venue area: departures summed over the window cells of an event, per hour. This is closer to "how many bikes leave
  the area around the venue", and errors in neighbouring cells can cancel.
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

from adapter.cities import CELLS, CITIES, label
from adapter.metrics import cluster_bootstrap
from make_figures import COLORS, INK, INK_2, NAMES
from train_adapter import PREDICTIONS

MODELS = ["baseline", "flag", "llm"]
PAIRS = [("baseline", "llm"), ("baseline", "flag"), ("flag", "llm")]  # (reference, candidate)


def setup_row(run, split):
    info = json.loads((run / "run_info.json").read_text())
    prefix = "test_" if split == "test" else ""
    rows = pd.read_csv(run / PREDICTIONS[split], parse_dates=["target_hour", "date"])
    contrasts = pd.read_csv(run / f"{prefix}post_event_contrasts.csv")
    contrasts = contrasts[contrasts["subset"] == "all"].set_index(["kind", "reference", "candidate"])
    full = pd.read_csv(run / f"{prefix}full_grid_scores.csv").set_index("forecast")["MAE"]
    seeds = len([c for c in rows.columns if c.startswith("llm/seed")])

    out = {"city": CITIES[info["city"]]["name"], "grid": label(info["cell_m"]), "seeds": seeds,
           "events": rows["event"].nunique(), "event dates": rows["date"].nunique(), "cell-hours": len(rows),
           "mean actual per cell-hour": rows["actual"].mean()}
    for m in MODELS:
        out[f"MAE {m}"] = (rows["actual"] - rows[m]).abs().mean()
    for ref, cand in PAIRS:
        c = contrasts.loc[("seed-averaged forecast", ref, cand)]
        s = contrasts.loc[("single adapter", ref, cand)] if cand == "llm" else None
        base = out[f"MAE {ref}"]
        out[f"{cand} vs {ref}: change"] = c["delta_MAE"]
        out[f"{cand} vs {ref}: % change"] = 100 * c["delta_MAE"] / base
        out[f"{cand} vs {ref}: % low"] = 100 * c["ci_low"] / base
        out[f"{cand} vs {ref}: % high"] = 100 * c["ci_high"] / base
        if s is not None:  # one trained adapter rather than the seed average: wider interval (seeds resampled too)
            out[f"{cand} vs {ref}: % change, one adapter"] = 100 * s["delta_MAE"] / base
            out[f"{cand} vs {ref}: share of seed pairs better"] = s["share_of_seed_pairs_better"]

    area = rows.groupby(["event", "target_hour", "date"], as_index=False)[["actual"] + MODELS].sum()
    out["venue-area hours"] = len(area)
    out["mean actual per venue-area hour"] = area["actual"].mean()
    for m in MODELS:
        out[f"venue-area MAE {m}"] = (area["actual"] - area[m]).abs().mean()
    for ref, cand in PAIRS[:2]:
        c = cluster_bootstrap(area, ref, cand)
        base = out[f"venue-area MAE {ref}"]
        out[f"venue-area {cand} vs {ref}: % change"] = 100 * c["delta_MAE"] / base
        out[f"venue-area {cand} vs {ref}: % low"] = 100 * c["ci_low"] / base
        out[f"venue-area {cand} vs {ref}: % high"] = 100 * c["ci_high"] / base
    for m in MODELS:
        out[f"full-grid MAE {m}"] = full[m]
    return out


def interval(t, key):
    return t.apply(lambda r: f"{r[key + ': % change']:+.1f}% [{r[key + ': % low']:+.1f}, {r[key + ': % high']:+.1f}]",
                   axis=1)


def figure(t, out, period):
    """Percent change in post-event MAE against the baseline, per city and grid size, with 95% intervals."""
    cities = [c for c in (CITIES[k]["name"] for k in CITIES) if c in set(t["city"])]
    fig, axes = plt.subplots(1, len(cities), figsize=(3.6 * len(cities), 3.8), sharey=True, squeeze=False)
    series = (("llm", -0.12), ("flag", 0.12))
    for ax, city in zip(axes[0], cities):
        part = t[t["city"] == city].set_index("grid").reindex([label(c) for c in CELLS]).dropna(subset=["events"])
        x = np.arange(len(part))
        ax.axhline(0, color=INK_2, lw=1)
        for key, dx in series:
            col = f"{key} vs baseline"
            y = part[f"{col}: % change"].to_numpy(float)
            lo, hi = part[f"{col}: % low"].to_numpy(float), part[f"{col}: % high"].to_numpy(float)
            color = COLORS[NAMES[key]]
            ax.vlines(x + dx, lo, hi, color=color, lw=2, capstyle="round")
            ax.plot(x + dx, y, ls="none", marker="o", ms=9.5, color="white", zorder=3)  # surface ring
            ax.plot(x + dx, y, ls="none", marker="o", ms=8, color=color, zorder=4, label=NAMES[key])
        ax.set_xticks(x, part.index)
        ax.set_xlim(-0.5, len(part) - 0.5)
        ax.set_title(city)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("change in post-event MAE vs baseline (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=2, fontsize=9, bbox_to_anchor=(0.5, 0.99))
    fig.text(0.0, -0.1, f"{period}. Below zero = lower error than the baseline (M1-CW recipe). Dots: seed-averaged "
             "forecast, per cell-hour; lines: 95% interval resampling event dates.", color=INK_2, fontsize=8.5)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, nargs="?", default=HERE / "outputs")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    args = ap.parse_args()
    end = "_test" if args.split == "test" else ""
    period = "Test, October to December 2024" if args.split == "test" else "Validation, July to September 2024"
    found, missing = [], []
    for city in CITIES:
        for cell in CELLS:
            run = args.root / f"{city}_{cell}"
            (found if (run / PREDICTIONS[args.split]).exists() else missing).append(run)
    if not found:
        sys.exit(f"no finished runs under {args.root}")
    t = pd.DataFrame([setup_row(run, args.split) for run in found])
    t.to_csv(args.root / f"summary_all{end}.csv", index=False)
    figure(t, args.root / f"summary_all{end}.png", period)

    key = ["city", "grid"]
    post = t[key + ["events", "cell-hours", "mean actual per cell-hour", "MAE baseline", "MAE flag", "MAE llm"]].copy()
    post["LLM adapter vs baseline"] = interval(t, "llm vs baseline")
    post["LLM adapter vs flag"] = interval(t, "llm vs flag")
    post["flag vs baseline"] = interval(t, "flag vs baseline")
    single = t[key].assign(**{
        "% change, one adapter": t["llm vs baseline: % change, one adapter"],
        "share of seed pairs better": t["llm vs baseline: share of seed pairs better"]})
    area = t[key + ["venue-area hours", "mean actual per venue-area hour", "venue-area MAE baseline",
                    "venue-area MAE flag", "venue-area MAE llm"]].copy()
    area["LLM adapter vs baseline"] = interval(t, "venue-area llm vs baseline")
    area["flag vs baseline"] = interval(t, "venue-area flag vs baseline")
    full = t[key + ["full-grid MAE baseline", "full-grid MAE flag", "full-grid MAE llm"]]
    text = [
        f"# Post-event results across cities and grid sizes: {period}\n",
        f"{len(found)} of 9 setups finished"
        + (f" (missing: {', '.join(r.name for r in missing)})" if missing else "") + ". "
        "baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; flag = the same model with the "
        "event mask as an input; LLM adapter = the seed-averaged adapter forecast. Changes are candidate minus "
        "reference with a 95% interval that resamples event dates; negative means a lower error.\n",
        "## Per cell-hour (departures per cell-hour)\n",
        "```\n" + post.round(3).to_string(index=False) + "\n```\n",
        "## One trained adapter instead of the seed average (vs the baseline)\n",
        "```\n" + single.round(3).to_string(index=False) + "\n```\n",
        "## Venue area: departures summed over an event's window cells, per hour\n",
        "```\n" + area.round(3).to_string(index=False) + "\n```\n",
        "## All active cell-hours (outside the window the adapter returns the baseline)\n",
        "```\n" + full.round(4).to_string(index=False) + "\n```\n",
    ]
    (args.root / f"summary_all{end}.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
