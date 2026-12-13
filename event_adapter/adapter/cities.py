"""What differs between the cities and grids: venues, event types, weather station, time zone, holidays, and the
numbers each baseline was trained with (used to check that the rebuilt inputs match)."""
import pandas as pd

CELLS = (500, 1000, 2000)  # grid sizes in metres

CITIES = {
    "nyc": {
        "name": "New York",
        "tz": "America/New_York", "station": "NYC", "holidays": "us_federal", "precipitation": "mm",
        # catalog subcategory -> channel suffix (NYC order unchanged from the NYC-only runs)
        "leagues": {"MLB": "mlb", "NBA": "nba", "WNBA": "wnba", "NHL": "nhl", "MLS": "mls",
                    "college football": "ncaaf", "convention or trade show": "convention"},
        "venues": ["Yankee Stadium", "Madison Square Garden", "Barclays Center", "Javits Center"],
    },
    "chicago": {
        "name": "Chicago",
        "tz": "America/Chicago", "station": "MDW", "holidays": "us_federal", "precipitation": "mm",
        "leagues": {"MLB": "mlb", "NBA": "nba", "NHL": "nhl", "WNBA": "wnba", "MLS": "mls", "NFL": "nfl",
                    "NWSL": "nwsl", "college football": "ncaaf", "auto show": "autoshow",
                    "comic convention": "comiccon"},
        "venues": ["Wrigley Field", "Guaranteed Rate Field", "United Center", "Soldier Field", "Wintrust Arena",
                   "McCormick Place"],
    },
    "toronto": {
        "name": "Toronto",
        "tz": "America/Toronto", "station": "CYTZ", "holidays": "ontario",
        # Canadian reports carry no precipitation amount; the baseline uses 0/1 "precipitation reported"
        "precipitation": "codes",
        "leagues": {"MLB": "mlb", "NHL": "nhl", "NBA": "nba", "MLS": "mls", "CFL": "cfl", "auto show": "autoshow"},
        "venues": ["Rogers Centre", "Scotiabank Arena", "BMO Field", "Metro Toronto Convention Centre"],
    },
}

# Ontario public holidays as the baselines used them: holidays.CA(subdiv="ON") for 2023-2024. The pre-October 2024
# dates are the ones recorded in the baseline release; the last three are the same rule for October-December 2024.
ONTARIO_HOLIDAYS = pd.to_datetime([
    "2023-01-01", "2023-01-02", "2023-02-20", "2023-04-07", "2023-05-22", "2023-07-01", "2023-09-04", "2023-10-09",
    "2023-12-25", "2023-12-26", "2024-01-01", "2024-02-19", "2024-03-29", "2024-05-20", "2024-07-01", "2024-09-02",
    "2024-10-14", "2024-12-25", "2024-12-26"])

# Recorded by the baseline training runs and recomputed independently from the release files:
# masked training cell-hours (event mask on active cells), and validation MAE on all active cell-hours.
EXPECTED = {
    ("nyc", 500): {"masked_entries": 39119, "baseline_val_mae": 2.39846, "flag_val_mae": 2.38486},
    ("nyc", 1000): {"masked_entries": 11755, "baseline_val_mae": 4.92562, "flag_val_mae": 5.10764},
    ("nyc", 2000): {"masked_entries": 3339, "baseline_val_mae": 13.00564, "flag_val_mae": 13.28438},
    ("chicago", 500): {"masked_entries": 33645, "baseline_val_mae": 0.40692, "flag_val_mae": 0.41490},
    ("chicago", 1000): {"masked_entries": 10567, "baseline_val_mae": 0.59043, "flag_val_mae": 0.60513},
    ("chicago", 2000): {"masked_entries": 3755, "baseline_val_mae": 1.20531, "flag_val_mae": 1.21410},
    ("toronto", 500): {"masked_entries": 26631, "baseline_val_mae": 1.10040, "flag_val_mae": 1.12143},
    ("toronto", 1000): {"masked_entries": 6590, "baseline_val_mae": 1.53968, "flag_val_mae": 1.54529},
    ("toronto", 2000): {"masked_entries": 2570, "baseline_val_mae": 2.70963, "flag_val_mae": 2.76181},
}


def label(cell):
    return {500: "500m", 1000: "1km", 2000: "2km"}[cell]
