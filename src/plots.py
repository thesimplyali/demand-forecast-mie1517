"""Figures for the progress report (matplotlib, static)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8985", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NO_DATA = "#f1f0ec"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def demand_map(mean_demand, active, venues, grid):
    """Mean hourly departures per cell; cells without stations in light grey; venues labelled."""
    data = np.ma.masked_where(~active, mean_demand)
    cmap = BLUES.copy()
    cmap.set_bad(NO_DATA)
    fig, ax = plt.subplots(figsize=(5.2, 7.2))
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=0, vmax=np.percentile(mean_demand[active], 99))
    for name, v in venues.iterrows():
        row, col, _ = grid.locate(v.lat, v.lng)
        ax.plot(col, row, marker="o", ms=7, mfc="none", mec=ORANGE, mew=2)
        ax.annotate(name, (col, row), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlabel("grid column (500 m cells)", color=INK_2, fontsize=9)
    ax.set_ylabel("grid row (500 m cells)", color=INK_2, fontsize=9)
    _style(ax, grid_axis=None)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.03)
    cb.set_label("mean departures per hour", color=INK_2, fontsize=9)
    cb.ax.tick_params(colors=INK_2, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_title("Average hourly departures per cell (NYC example)", loc="left", fontsize=11, color=INK)
    plt.tight_layout()
    plt.show()


def daily_demand(demand, val_start, test_start):
    """Daily citywide departures with the validation and test periods shaded."""
    daily = demand.sum(axis=1).resample("D").sum() / 1000
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for lo, hi, label in [(val_start, test_start, "validation"), (test_start, daily.index[-1], "test")]:
        ax.axvspan(lo, hi, color=NO_DATA, zorder=0)
        ax.text(lo + (hi - lo) / 2, daily.max() * 1.02, label, ha="center", va="bottom", fontsize=8.5, color=INK_2)
    ax.plot(daily.index, daily.values, color=BLUE, linewidth=1.4)
    ax.set_ylabel("departures per day (thousands)", color=INK_2, fontsize=9)
    ax.set_ylim(0, daily.max() * 1.12)
    _style(ax)
    ax.set_title("Daily departures, New York City (Citi Bike); training period unshaded", loc="left", fontsize=11, color=INK)
    plt.tight_layout()
    plt.show()


def event_profiles(profiles):
    """Small multiples: departures near each venue by hour from the scheduled start, event vs ordinary days."""
    fig, axes = plt.subplots(1, len(profiles), figsize=(max(4 * len(profiles), 6.5), 3.6))
    for ax, (venue, p) in zip(np.atleast_1d(axes), profiles.items()):
        x = p["hour_from_start"]
        ax.plot(x, p["ordinary_days"], color=MUTED, linewidth=2, label="ordinary days (same weekday and hour)")
        ax.plot(x, p["event_days"], color=BLUE, linewidth=2, marker="o", ms=4, label="game days")
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{venue}  (n = {p['n_events'].iloc[0]} games)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("hours from scheduled start", color=INK_2, fontsize=9)
        ax.set_ylim(0, max(p["event_days"].max(), p["ordinary_days"].max()) * 1.15)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("departures per hour, 3x3 cells", color=INK_2, fontsize=9)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout()
    plt.show()


def training_curve(history):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(history["epoch"], history["train_loss"], color=BLUE, linewidth=2, label="training")
    ax.plot(history["epoch"], history["val_loss"], color=ORANGE, linewidth=2, label="validation")
    for col, color in [("train_loss", BLUE), ("val_loss", ORANGE)]:
        ax.annotate(col.split("_")[0].replace("val", "validation").replace("train", "training"),
                    (history["epoch"].iloc[-1], history[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK_2)
    ax.set_xlabel("epoch", color=INK_2, fontsize=9)
    ax.set_ylabel("MSE (scaled demand)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax.set_title("CNN-LSTM training loss", loc="left", fontsize=11, color=INK)
    plt.tight_layout()
    plt.show()


def actual_vs_predicted(times, actual, predicted, title):
    """Hourly actual demand and one-hour-ahead forecast for one cell."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(times, actual, color=BLUE, linewidth=1.6, label="actual")
    ax.plot(times, predicted, color=ORANGE, linewidth=1.6, label="CNN-LSTM forecast")
    ax.set_ylabel("departures per hour", color=INK_2, fontsize=9)
    ax.set_ylim(0, max(actual.max(), predicted.max()) * 1.1)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%a %d"))
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.02))
    _style(ax)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=22)
    plt.tight_layout()
    plt.show()
