"""Hourly grid demand, forecasting samples, chronological split, reference forecasts and metrics."""
from pathlib import Path

import numpy as np
import pandas as pd

# Daylight-saving labels: spring hours that do not exist and autumn hours that occur twice in local time
DST_HOURS = pd.to_datetime(["2023-03-12 02:00", "2023-11-05 01:00", "2024-03-10 02:00", "2024-11-03 01:00"])
VAL_START = pd.Timestamp("2024-07-01")
TEST_START = pd.Timestamp("2024-10-01")
SEQ_LEN = 6                 # hours of recent history fed to the model
DAY, WEEK = 24, 168         # extra channels: the same hour one day and one week earlier


def build_hourly_demand(processed_dir, months, n_cells, start="2023-01-01", end="2024-12-31 23:00"):
    """Departures per hour and grid cell (rows: hours, columns: cell ids), from the cleaned monthly trips."""
    processed_dir = Path(processed_dir)
    station_to_cell = pd.read_parquet(processed_dir / "station_grid_500m.parquet").set_index("station_id")["cell_id"]
    counts = []
    for month in months:
        trips = pd.read_parquet(processed_dir / f"trips_{month}.parquet", columns=["started_at", "start_station_id"])
        cell = trips["start_station_id"].map(station_to_cell)
        hour = trips["started_at"].dt.floor("h")
        ok = cell.notna()
        counts.append(pd.DataFrame({"hour": hour[ok], "cell": cell[ok].astype(int)}).value_counts())
    hours = pd.date_range(start, end, freq="h")
    demand = (pd.concat(counts).groupby(level=["hour", "cell"]).sum()
                .unstack("cell", fill_value=0)
                .reindex(index=hours, columns=range(n_cells), fill_value=0)
                .astype(np.int32))
    demand.index.name, demand.columns.name = "hour", "cell_id"
    return demand


def target_positions(times, seq_len=SEQ_LEN):
    """Positions of hours that can be forecast: the target and every input hour are regular (non-DST) hours."""
    times = pd.DatetimeIndex(times)
    valid = ~times.isin(DST_HOURS)
    offsets = sorted({0} | {k + lag for k in range(1, seq_len + 1) for lag in (0, DAY, WEEK)})
    first = max(offsets)
    pos = np.arange(first, len(times))
    ok = np.all([valid[pos - o] for o in offsets], axis=0)
    return pos[ok]


def split_positions(times, positions):
    """Chronological split by target time: train < Jul 2024 <= validation < Oct 2024 <= test."""
    t = pd.DatetimeIndex(times)[positions]
    return {"train": positions[t < VAL_START],
            "val": positions[(t >= VAL_START) & (t < TEST_START)],
            "test": positions[t >= TEST_START]}


def reference_forecasts(demand, positions, train_positions):
    """Simple forecasts that need no training: zero, last hour, same hour last week, historical average."""
    X = demand.to_numpy(dtype=np.float32)
    times = demand.index
    how = times.dayofweek * 24 + times.hour                      # hour of week, 0..167
    hist_avg = pd.DataFrame(X[train_positions]).groupby(how[train_positions]).mean().to_numpy(dtype=np.float32)
    return {"Zero": np.zeros_like(X[positions]),
            "Last hour": X[positions - 1],
            "Same hour last week": X[positions - WEEK],
            "Historical average": hist_avg[how[positions]]}


def active_cells(demand, train_positions):
    """Cells with at least one departure in the training period (cells that contain stations)."""
    return demand.to_numpy()[train_positions].sum(axis=0) > 0


def metrics(predictions, actual, active):
    """MAE and RMSE in departures per cell-hour, over active cells."""
    err = predictions[:, active] - actual[:, active]
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean()))}


def results_table(forecasts, actual, active):
    return pd.DataFrame({name: metrics(p, actual, active) for name, p in forecasts.items()}).T.round(3)
