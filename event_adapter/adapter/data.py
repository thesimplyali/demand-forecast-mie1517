"""Inputs for the post-event adapter, for any city and grid: demand, the baseline's calendar and weather inputs, the
event mask the baseline was trained with, the post-event window, and the event input maps."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from features import CALENDAR, CLOUD, LATENCY, STALE_LIMIT, WEATHER, calendar_features, station_observations
from src.demand import TEST_START, VAL_START, split_positions, target_positions

from .cities import CITIES, ONTARIO_HOLIDAYS

# Event exposure rule of the System C mask (team release, mask/metadata.json): point venues; cell within 1 km of
# the venue or containing it; target-hour midpoint in [start - 2 h, expected end + 3 h); known_by <= forecast origin.
RADIUS_KM = 1.0
MASK_BEFORE_START, MASK_AFTER_END = pd.Timedelta(hours=2), pd.Timedelta(hours=3)
# Post-event window the adapter works on: midpoint in [expected end - 1 h, expected end + 3 h). It lies inside the
# mask window, so the baseline never fitted these targets during training.
POST_BEFORE_END, POST_AFTER_END = pd.Timedelta(hours=1), pd.Timedelta(hours=3)
PHASES = [-1, 0, 1, 2]  # whole hours from expected end to the target-hour midpoint
LOG_ATTENDANCE_CENTER = 9.5  # about 13,000 people; keeps the log-attendance inputs near zero
REPEAT_GAP = pd.Timedelta(minutes=30)  # same-venue events starting closer than this are one crowd
LLM = (["llm_log_attendance", "llm_log_total_attendance", "llm_high_stakes", "llm_attendance_sd"]
       + [f"llm_log_attendance_x_phase_{p:+d}" for p in PHASES])


def variants(city):
    """Input channel groups. Each variant adds to the one before it, so comparisons isolate one change."""
    c = CITIES[city]
    timing = (["in_window"] + [f"phase_{p:+d}" for p in PHASES] + ["distance_km", "containing_cell"]
              + [f"league_{t}" for t in c["leagues"].values()] + ["hour_sin", "hour_cos", "weekend", "n_events"])
    venue = [venue_channel(v) for v in c["venues"]] + ["postseason"]
    # The LLM panel's exit pattern is left out: it is "spread" for conventions and shows and "burst" for games, so it
    # repeats the event-type channels.
    return {"timing": timing, "venue": timing + venue, "llm": timing + venue + LLM}


def venue_channel(name):
    return f"venue_{name.split()[0].lower()}"


class Grid:
    """Rows south to north, columns west to east, row-major cell ids (the baseline checkpoint's `grid`)."""

    def __init__(self, spec):
        self.shape = tuple(spec["shape"])
        self.origin_lat, self.origin_lng = spec["origin_lat"], spec["origin_lng"]
        self.dlat, self.dlng = spec["dlat"], spec["dlng"]
        self.n = self.shape[0] * self.shape[1]

    def centres(self):
        rows, cols = np.divmod(np.arange(self.n), self.shape[1])
        return self.origin_lat + (rows + 0.5) * self.dlat, self.origin_lng + (cols + 0.5) * self.dlng

    def cell_of(self, lat, lng):
        r = np.floor((np.asarray(lat) - self.origin_lat) / self.dlat).astype(int)
        c = np.floor((np.asarray(lng) - self.origin_lng) / self.dlng).astype(int)
        assert ((r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])).all(), "venue outside the grid"
        return r * self.shape[1] + c


class Crop:
    """The rows and columns that hold every venue's cells, plus one cell on each side (the adapter's 3x3 layer looks
    one cell away). The adapter only changes window cells, so working on this box gives the same result as working
    on the whole grid, with far less memory on the 500 m grids."""

    def __init__(self, grid, cells):
        rows, cols = np.divmod(np.asarray(sorted(cells)), grid.shape[1])
        self.r0, self.c0 = max(rows.min() - 1, 0), max(cols.min() - 1, 0)
        self.r1, self.c1 = min(rows.max() + 2, grid.shape[0]), min(cols.max() + 2, grid.shape[1])
        self.shape = (self.r1 - self.r0, self.c1 - self.c0)
        self.full_width = grid.shape[1]
        self.local = np.full(grid.n, -1)
        r, c = np.divmod(np.arange(grid.n), grid.shape[1])
        inside = (r >= self.r0) & (r < self.r1) & (c >= self.c0) & (c < self.c1)
        self.local[inside] = (r[inside] - self.r0) * self.shape[1] + (c[inside] - self.c0)

    def __call__(self, a):
        """Crop the last two axes of an array or tensor laid out on the full grid."""
        return a[..., self.r0:self.r1, self.c0:self.c1]

    def full_cell(self, r, c):
        """Full-grid cell id of crop row r, column c."""
        return (np.asarray(r) + self.r0) * self.full_width + (np.asarray(c) + self.c0)


def load_demand(path, shape, allow_test=False):
    """Hours (naive local time, one per civil hour) and departures per cell, shape (hours, H, W). The reserved test
    quarter (October-December 2024) is refused unless allow_test is set (the one-time final test)."""
    with np.load(path, allow_pickle=False) as f:
        hours = pd.DatetimeIndex(f["hours"])
        grids = f["grids"].astype(np.float32)
    assert grids.shape[1:] == tuple(shape) and len(hours) == len(grids), (grids.shape, shape)
    assert hours[0] == pd.Timestamp("2023-01-01") and (np.diff(hours.asi8) == 3_600 * 10**9).all()
    if not allow_test:
        assert hours.max() < TEST_START, ("this demand file includes the reserved test quarter (October 2024 on); "
                                          "use it only for the final test (train_adapter.py --final-test)")
    return hours, grids


def splits(hours):
    """Chronological splits of the baselines: train < July 2024 <= validation < October 2024 <= test."""
    return split_positions(hours, target_positions(hours))


def weather_names(city):
    names = list(WEATHER)
    if CITIES[city]["precipitation"] == "codes":
        names[1] = "precipitation_reported_binary"
    return names


# A METAR present-weather group that reports precipitation (intensity, vicinity and one descriptor allowed)
PRECIP_CODES = ("RA", "DZ", "SN", "SG", "PL", "GR", "GS", "IC", "UP")
PRECIP_GROUP = re.compile(r"^[+-]?(?:VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(?:(?:" + "|".join(PRECIP_CODES) + r"))+$")


def observations(city, path):
    """Station reports in UTC: temperature (C), precipitation (mm, or 0/1 reported for Toronto), sky cover proxy (%),
    wind (km/h). The same rules the baselines used."""
    if city == "nyc":
        return station_observations(path)[0]
    raw = pd.read_csv(path, dtype={"p01i": str, "wxcodes": str})
    assert raw.station.eq(CITIES[city]["station"]).all() and raw.lat.nunique() == raw.lon.nunique() == 1
    utc = pd.DatetimeIndex(pd.to_datetime(raw.valid, utc=True))
    assert not utc.hasnans
    cloud = pd.concat([raw[k].map(CLOUD) for k in ("skyc1", "skyc2", "skyc3", "skyc4")], axis=1).max(axis=1)
    temperature, wind = raw.tmpf.sub(32).mul(5 / 9), raw.sknt.mul(1.852)
    if CITIES[city]["precipitation"] == "codes":
        codes = raw.wxcodes.fillna("")
        coded = codes.map(lambda s: any(PRECIP_GROUP.fullmatch(t) for t in s.upper().split())).astype(float)
        # a blank code in an otherwise valid report means no precipitation; missing markers stay missing
        report = raw.wxcodes.notna() | temperature.notna() | wind.notna() | cloud.notna()
        precipitation = coded.where(report & ~codes.str.strip().isin(["M", "////", "NA"]))
    else:
        precipitation = pd.to_numeric(raw.p01i.replace("T", "0"), errors="coerce") * 25.4
    obs = pd.DataFrame(dict(zip(weather_names(city), (temperature, precipitation, cloud, wind)))).set_axis(utc)
    for name, (lower, upper) in zip(obs.columns, ((-45, 55), (0, 200), (0, 100), (0, 240))):
        assert obs[name].dropna().between(lower, upper).all(), name
    return obs.groupby(level=0).last().sort_index()


def align_weather(hours, obs, tz):
    """For each hour, the latest report at least one hour old and at most six hours older than that (NaN if none)."""
    utc = pd.DatetimeIndex(hours).tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    cuts = utc - LATENCY
    values = np.full((len(hours), obs.shape[1]), np.nan)
    valid = ~cuts.isna()
    for j, name in enumerate(obs.columns):
        reports = obs[name].dropna()
        pick = reports.index.get_indexer(cuts[valid], method="pad", tolerance=STALE_LIMIT)
        used = pick >= 0
        dest = np.flatnonzero(valid)[used]
        assert (reports.index[pick[used]] + LATENCY <= utc[dest]).all()
        values[dest, j] = reports.iloc[pick[used]].to_numpy()
    return values


def calendar_inputs(city, hours):
    cal = calendar_features(hours)  # last column: observed US federal holiday
    if CITIES[city]["holidays"] == "ontario":
        cal[:, -1] = pd.DatetimeIndex(hours).normalize().isin(ONTARIO_HOLIDAYS)
    return cal


def external_inputs(city, hours, weather_csv, scaler):
    """The baseline's 12 inputs per hour: 8 calendar columns, then 4 weather columns scaled with its training scaler.
    Also returns the raw weather (NaN where a report was missing and the median is used)."""
    assert scaler["names"] == weather_names(city), scaler["names"]
    raw = align_weather(hours, observations(city, weather_csv), CITIES[city]["tz"])
    filled = np.where(np.isnan(raw), scaler["median"], raw)
    weather = ((filled - np.asarray(scaler["mean"])) / np.asarray(scaler["std"])).astype(np.float32)
    out = np.column_stack((calendar_inputs(city, hours), weather)).astype(np.float32)
    assert np.isfinite(out).all() and out.shape[1] == len(CALENDAR) + len(WEATHER)
    return out, raw


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def load_events(city, grid, events_csv, llm_csv, until=TEST_START):
    """Point-venue events (the only ones in the baselines' mask) starting before `until`, with the LLM panel's
    signals joined by event_id, and the cells each one covers."""
    ev = pd.read_csv(events_csv)
    for col in ("start_time", "expected_end_time", "known_by"):
        ev[col] = pd.to_datetime(ev[col])
    ev = ev[(ev["location_type"] == "venue") & (ev["start_time"] < until)].copy()
    llm = pd.read_csv(llm_csv).set_index("event_id")
    missing = set(ev["event_id"]) - set(llm.index)
    if missing:
        raise ValueError(f"{len(missing)} events have no LLM signals, e.g. {sorted(missing)[:3]}")
    ev = ev.join(llm[["expected_attendance", "high_stakes", "expected_attendance__sd"]], on="event_id")
    unknown = set(ev["subcategory"]) - set(CITIES[city]["leagues"]) | set(ev["venue"]) - set(CITIES[city]["venues"])
    if unknown:
        raise ValueError(f"unexpected event type or venue for {city}: {sorted(unknown)}")
    lat, lng = grid.centres()
    ev["containing_cell"] = grid.cell_of(ev["lat"].to_numpy(), ev["lng"].to_numpy())
    ev["cells"] = [np.flatnonzero((haversine_km(a, b, lat, lng) <= RADIUS_KM) | (np.arange(grid.n) == c))
                   for a, b, c in zip(ev["lat"], ev["lng"], ev["containing_cell"])]
    ev["distances"] = [haversine_km(a, b, lat[c], lng[c]) for a, b, c in zip(ev["lat"], ev["lng"], ev["cells"])]
    # Doubleheaders: the catalog lists game 2 a few minutes after game 1. Both stay in the mask (as in the baselines'
    # training), but only game 1 gets a post-event window, so the crowd is not counted twice.
    ev = ev.sort_values(["venue", "start_time"])
    ev["repeat_start"] = ev.groupby("venue")["start_time"].diff() < REPEAT_GAP
    return ev.sort_index().reset_index(drop=True)


def _windows(hours, ev, before, after, anchor):
    """For each event, the hour positions whose midpoint is in [anchor - before, expected end + after) and whose
    origin is not earlier than known_by."""
    mid = hours + pd.Timedelta(minutes=30)
    out = []
    for e in ev.itertuples():
        lo = getattr(e, anchor) - before
        hit = (mid >= lo) & (mid < e.expected_end_time + after) & (hours >= e.known_by)
        out.append(np.flatnonzero(hit))
    return out


def exposure_mask(hours, ev, grid):
    """The System C training mask, rebuilt: (hours, cells) True where an event's loss window covers the cell-hour.
    It is also the event-flag baseline's input."""
    mask = np.zeros((len(hours), grid.n), bool)
    for e, pos in zip(ev.itertuples(), _windows(hours, ev, MASK_BEFORE_START, MASK_AFTER_END, "start_time")):
        mask[np.ix_(pos, e.cells)] = True
    return mask


def post_event_inputs(city, hours, ev, positions, crop):
    """Event inputs (all channels of the llm variant) for the target hours in `positions` that have at least one
    post-event cell, on the crop. Returns those positions, the input maps (n, channels, Hc, Wc), the post-event
    window (n, Hc, Wc) and, per window cell-hour, the row of `ev` that supplied its inputs (-1 outside).

    Several events can cover one cell-hour. The inputs then describe the event with the latest expected end (the
    freshest crowd); n_events and the log total attendance count all of them.
    """
    names = variants(city)["llm"]
    leagues = CITIES[city]["leagues"]
    col = {n: i for i, n in enumerate(names)}
    index = {h: i for i, h in enumerate(positions)}
    n_cells = crop.shape[0] * crop.shape[1]
    mid = hours + pd.Timedelta(minutes=30)

    # pass 1: which events cover each cell-hour, and which one supplies the inputs
    owner = np.full((len(positions), n_cells), -1, np.int64)
    owner_end = np.full((len(positions), n_cells), np.iinfo(np.int64).min, np.int64)
    count = np.zeros((len(positions), n_cells), np.float32)
    people = np.zeros((len(positions), n_cells), np.float64)
    windows = _windows(hours, ev, POST_BEFORE_END, POST_AFTER_END, "expected_end_time")
    for k, (e, pos) in enumerate(zip(ev.itertuples(), windows)):
        if e.repeat_start:
            continue
        cells = crop.local[e.cells]
        assert (cells >= 0).all(), "a venue cell is outside the crop"
        end = pd.Timestamp(e.expected_end_time).value
        for h in pos:
            i = index.get(h)
            if i is None:
                continue
            count[i, cells] += 1
            people[i, cells] += np.exp(e.expected_attendance)
            newer = owner_end[i, cells] < end
            owner[i, cells[newer]] = k
            owner_end[i, cells[newer]] = end

    # keep only target hours with a post-event cell; the rest have no event inputs at all
    keep = (owner >= 0).any(axis=1)
    positions, owner, count, people = np.asarray(positions)[keep], owner[keep], count[keep], people[keep]

    # pass 2: inputs from the owning event
    x = np.zeros((len(positions), len(names), n_cells), np.float32)
    window = owner >= 0
    target_hours = hours[positions]
    hour_sin = np.sin(2 * np.pi * target_hours.hour.to_numpy() / 24)
    hour_cos = np.cos(2 * np.pi * target_hours.hour.to_numpy() / 24)
    weekend = (target_hours.dayofweek >= 5).astype(np.float32)
    for i, c in zip(*np.nonzero(window)):
        e = ev.iloc[owner[i, c]]
        full = crop.full_cell(*divmod(c, crop.shape[1]))
        phase = int(np.floor((mid[positions[i]] - e.expected_end_time) / pd.Timedelta(hours=1)))
        assert phase in PHASES, phase
        att = e.expected_attendance - LOG_ATTENDANCE_CENTER
        values = {"in_window": 1.0, f"phase_{phase:+d}": 1.0,
                  "distance_km": float(e.distances[np.flatnonzero(e.cells == full)[0]]),
                  "containing_cell": float(full == e.containing_cell), f"league_{leagues[e.subcategory]}": 1.0,
                  "hour_sin": hour_sin[i], "hour_cos": hour_cos[i], "weekend": weekend[i], "n_events": count[i, c],
                  venue_channel(e.venue): 1.0, "postseason": float(e.stage == "postseason"),
                  "llm_log_attendance": att, "llm_log_total_attendance": np.log(people[i, c]) - LOG_ATTENDANCE_CENTER,
                  "llm_high_stakes": e.high_stakes, "llm_attendance_sd": e.expected_attendance__sd,
                  f"llm_log_attendance_x_phase_{phase:+d}": att}
        for name, value in values.items():
            x[i, col[name], c] = value
    n = len(positions)
    return (positions, x.reshape(n, len(names), *crop.shape), window.reshape(n, *crop.shape),
            owner.reshape(n, *crop.shape))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n")
