"""Citi Bike trips: loading from the downloaded zips, cleaning, station table and spatial grid."""
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

M_PER_DEG_LAT = 111_320


class CitiBikeLoader:
    """Reads one month of trips straight from the downloaded zip files (2023: one annual zip of monthly zips)."""

    TEXT_COLS = ["ride_id", "rideable_type", "started_at", "ended_at",
                 "start_station_name", "start_station_id",
                 "end_station_name", "end_station_id", "member_casual"]

    def __init__(self, raw_dir):
        self.raw_dir = Path(raw_dir)
        self.months = self._index_months()

    def _index_months(self):
        months = {}
        for path in sorted(self.raw_dir.glob("*.zip")):
            with zipfile.ZipFile(path) as zf:
                inner = [n for n in zf.namelist() if n.endswith(".zip") and not n.startswith("__MACOSX")]
            if inner:
                for name in inner:
                    months[Path(name).name[:6]] = (path, name)
            else:
                months[path.name[:6]] = (path, None)
        return dict(sorted(months.items()))

    def load_month(self, month):
        path, inner = self.months[month]
        with zipfile.ZipFile(path) as zf:
            if inner is not None:
                zf = zipfile.ZipFile(io.BytesIO(zf.read(inner)))
            parts = sorted(n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
            dtypes = {c: str for c in self.TEXT_COLS}
            return pd.concat([pd.read_csv(zf.open(n), dtype=dtypes) for n in parts], ignore_index=True)


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


@dataclass
class CleaningConfig:
    min_duration_min: float = 1.0
    max_duration_min: float = 180.0
    max_distance_km: float = 20.0
    max_speed_kmh: float = 30.0
    lat_range: tuple = (40.45, 40.95)
    lng_range: tuple = (-74.30, -73.65)


class TripCleaner:
    """Drops duplicate, incomplete and implausible trips; returns the clean trips and rows removed per step."""

    REQUIRED = ["ride_id", "started_at", "ended_at", "start_station_id", "end_station_id",
                "start_lat", "start_lng", "end_lat", "end_lng"]
    NYC_STATION_ID = r"^\d+\.\d+$"

    def __init__(self, config=None):
        self.cfg = config or CleaningConfig()

    @staticmethod
    def fix_types(df):
        return df.assign(
            started_at=pd.to_datetime(df["started_at"], format="ISO8601"),
            ended_at=pd.to_datetime(df["ended_at"], format="ISO8601"),
            start_station_id=df["start_station_id"].str.strip(),
            end_station_id=df["end_station_id"].str.strip(),
            start_station_name=df["start_station_name"].str.strip(),
            end_station_name=df["end_station_name"].str.strip(),
            rideable_type=df["rideable_type"].astype("category"),
            member_casual=df["member_casual"].astype("category"),
        )

    @staticmethod
    def add_trip_features(df):
        duration_min = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60
        distance_km = haversine_km(df["start_lat"], df["start_lng"], df["end_lat"], df["end_lng"])
        return df.assign(duration_min=duration_min, distance_km=distance_km,
                         speed_kmh=distance_km / (duration_min / 60))

    def clean(self, df):
        c = self.cfg
        report = {"raw": len(df)}

        def keep(df, mask, step):
            report[step] = int((~mask).sum())
            return df[mask]

        df = keep(df, ~df.duplicated("ride_id"), "duplicates")
        df = keep(df, df[self.REQUIRED].notna().all(axis=1), "missing_values")
        df = self.add_trip_features(self.fix_types(df))
        nyc_ids = (df["start_station_id"].str.match(self.NYC_STATION_ID)
                   & df["end_station_id"].str.match(self.NYC_STATION_ID))
        df = keep(df, nyc_ids, "non_nyc_station")
        in_box = (df["start_lat"].between(*c.lat_range) & df["end_lat"].between(*c.lat_range)
                  & df["start_lng"].between(*c.lng_range) & df["end_lng"].between(*c.lng_range))
        df = keep(df, in_box, "outside_nyc")
        df = keep(df, df["duration_min"].between(c.min_duration_min, c.max_duration_min), "duration")
        df = keep(df, df["distance_km"] <= c.max_distance_km, "distance")
        df = keep(df, df["speed_kmh"] <= c.max_speed_kmh, "speed")
        report["kept"] = len(df)
        return df.reset_index(drop=True), report


def cleaning_summary(report):
    """Totals over all months of the per-step cleaning report (rows removed by each step)."""
    totals = report.sum()
    labels = {"raw": "Raw trips", "duplicates": "Duplicate rides", "missing_values": "Missing station or coordinates",
              "non_nyc_station": "Jersey City / Hoboken / depot stations", "outside_nyc": "Coordinates outside NYC",
              "duration": "Duration outside 1–180 min", "distance": "Straight-line distance > 20 km",
              "speed": "Speed > 30 km/h", "kept": "Clean trips"}
    out = totals.rename(labels).to_frame("trips")
    out["% of raw"] = (100 * out["trips"] / totals["raw"]).round(2)
    out.index.name = "step"
    return out


def build_station_table(trips):
    """One row per station seen in `trips`: most common name and median coordinates over all trip ends."""
    cols = ["station_id", "name", "lat", "lng"]
    ends = pd.concat([
        trips[["start_station_id", "start_station_name", "start_lat", "start_lng"]].set_axis(cols, axis=1),
        trips[["end_station_id", "end_station_name", "end_lat", "end_lng"]].set_axis(cols, axis=1),
    ])
    return (ends.groupby("station_id")
                .agg(name=("name", lambda s: s.mode().iat[0]), lat=("lat", "median"),
                     lng=("lng", "median"), n_trip_ends=("lat", "size"))
                .reset_index())


def merge_station_tables(tables):
    """Combines monthly station tables (each with a `month` column) into one row per station."""
    return (pd.concat(tables)
              .groupby("station_id")
              .agg(name=("name", "last"), lat=("lat", "median"), lng=("lng", "median"),
                   n_trip_ends=("n_trip_ends", "sum"), first_month=("month", "min"), last_month=("month", "max"))
              .reset_index())


@dataclass
class Grid:
    """Regular lat/lon grid with roughly square cells. Row 0 is the southern edge; cell_id = row * n_cols + col."""
    lat_min: float
    lng_min: float
    lat_max: float
    lng_max: float
    cell_size_m: float = 500

    def __post_init__(self):
        mid_lat = np.radians((self.lat_min + self.lat_max) / 2)
        self.dlat = self.cell_size_m / M_PER_DEG_LAT
        self.dlng = self.cell_size_m / (M_PER_DEG_LAT * np.cos(mid_lat))
        self.n_rows = int(np.ceil((self.lat_max - self.lat_min) / self.dlat))
        self.n_cols = int(np.ceil((self.lng_max - self.lng_min) / self.dlng))

    @classmethod
    def around(cls, lat, lng, cell_size_m=500, pad_m=250):
        pad_lat = pad_m / M_PER_DEG_LAT
        pad_lng = pad_m / (M_PER_DEG_LAT * np.cos(np.radians(np.mean(lat))))
        return cls(float(np.min(lat) - pad_lat), float(np.min(lng) - pad_lng),
                   float(np.max(lat) + pad_lat), float(np.max(lng) + pad_lng), cell_size_m)

    @property
    def shape(self):
        return self.n_rows, self.n_cols

    def locate(self, lat, lng):
        """Row, column and cell_id of each point (-1 outside the grid)."""
        row = np.floor((np.asarray(lat) - self.lat_min) / self.dlat).astype(int)
        col = np.floor((np.asarray(lng) - self.lng_min) / self.dlng).astype(int)
        inside = (row >= 0) & (row < self.n_rows) & (col >= 0) & (col < self.n_cols)
        return (np.where(inside, row, -1), np.where(inside, col, -1),
                np.where(inside, row * self.n_cols + col, -1))


def stations_to_grid(stations, grid):
    row, col, cell_id = grid.locate(stations["lat"], stations["lng"])
    return stations.assign(row=row, col=col, cell_id=cell_id)


def cell_label(station_grid, cell_id):
    """Name of the busiest station in a cell, used to describe where the cell is."""
    in_cell = station_grid[station_grid["cell_id"] == cell_id]
    return in_cell.loc[in_cell["n_trip_ends"].idxmax(), "name"]
