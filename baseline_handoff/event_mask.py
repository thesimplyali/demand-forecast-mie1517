"""Event mask and event flag for any grid in grids.json (the System C rule used for M1-CW).

A cell-hour is exposed to a point-venue event when:
  - the cell contains the venue, or its centre is within 1 km of the venue (haversine);
  - the target-hour midpoint is in [start - 2 h, expected end + 3 h);
  - the event is known at the forecast origin (target-hour start >= known_by).
Only location_type == "venue" events count. Overlapping events form a union.

Masked baseline: drop exposed active cell-hours from the training loss (keep them in the inputs).
Event-flag baseline: use the same array as a per-cell 0/1 input for the target hour; no mask.

    import event_mask as em
    grid = em.load_grid("grids.json", "chicago", 1000)
    exposed = em.exposure(hours, grid, "events/chicago_events_model.csv")   # (len(hours), H*W) bool
"""
import json

import numpy as np
import pandas as pd

RADIUS_KM = 1.0
BEFORE_START, AFTER_END = pd.Timedelta(hours=2), pd.Timedelta(hours=3)


def load_grid(path, city, cell_m):
    return json.load(open(path))[city][str(cell_m)]


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def cell_of(lat, lng, grid):
    """Row-major cell id (rows south to north, columns west to east); -1 outside the grid."""
    h, w = grid["shape"]
    r = np.floor((np.asarray(lat) - grid["origin_lat"]) / grid["dlat"]).astype(int)
    c = np.floor((np.asarray(lng) - grid["origin_lng"]) / grid["dlng"]).astype(int)
    return np.where((r >= 0) & (r < h) & (c >= 0) & (c < w), r * w + c, -1)


def venue_cells(lat, lng, grid):
    h, w = grid["shape"]
    r, c = np.divmod(np.arange(h * w), w)
    clat = grid["origin_lat"] + (r + 0.5) * grid["dlat"]
    clng = grid["origin_lng"] + (c + 0.5) * grid["dlng"]
    return np.flatnonzero((haversine_km(lat, lng, clat, clng) <= RADIUS_KM) | (np.arange(h * w) == cell_of(lat, lng, grid)))


def exposure(hours, grid, events_csv):
    """hours: hour starts (local civil time, naive), one per target hour."""
    hours = pd.DatetimeIndex(hours)
    ev = pd.read_csv(events_csv, parse_dates=["start_time", "expected_end_time", "known_by"])
    ev = ev[ev["location_type"] == "venue"]
    mid = hours + pd.Timedelta(minutes=30)
    out = np.zeros((len(hours), int(np.prod(grid["shape"]))), bool)
    for e in ev.itertuples():
        hit = (mid >= e.start_time - BEFORE_START) & (mid < e.expected_end_time + AFTER_END) & (hours >= e.known_by)
        out[np.ix_(np.flatnonzero(hit), venue_cells(e.lat, e.lng, grid))] = True
    return out
