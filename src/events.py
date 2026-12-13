"""Event data: venue coverage filter, sports schedules with pre-event text, and event-vs-ordinary comparisons."""
import re

import numpy as np
import pandas as pd
import requests

from .citibike import haversine_km

TZ = "America/New_York"  # demand timestamps are New York local time without a time zone

# Candidate venues checked by the coverage filter (capacity above ~1,500)
CANDIDATE_VENUES = pd.DataFrame([
    ("Madison Square Garden", "arena", "Manhattan", 40.7505, -73.9934),
    ("Barclays Center", "arena", "Brooklyn", 40.6826, -73.9754),
    ("Yankee Stadium", "stadium", "Bronx", 40.8292, -73.9265),
    ("Radio City Music Hall", "theatre", "Manhattan", 40.7600, -73.9800),
    ("Beacon Theatre", "theatre", "Manhattan", 40.7805, -73.9812),
    ("Terminal 5", "music venue", "Manhattan", 40.7697, -73.9925),
    ("Javits Center", "convention centre", "Manhattan", 40.7577, -74.0027),
    ("Brooklyn Mirage", "music venue", "Brooklyn", 40.7110, -73.9265),
    ("Kings Theatre", "theatre", "Brooklyn", 40.6460, -73.9575),
    ("Randall's Island", "festival grounds", "Manhattan", 40.7954, -73.9230),
    ("Citi Field", "stadium", "Queens", 40.7571, -73.8458),
    ("USTA Tennis Center", "stadium", "Queens", 40.7500, -73.8470),
    ("Forest Hills Stadium", "stadium", "Queens", 40.7197, -73.8467),
    ("Maimonides Park", "stadium", "Brooklyn", 40.5745, -73.9845),
], columns=["venue", "kind", "borough", "lat", "lng"]).set_index("venue")

SPORTS_VENUES = CANDIDATE_VENUES.loc[["Madison Square Garden", "Barclays Center", "Yankee Stadium"],
                                     ["borough", "lat", "lng"]]

TYPICAL_DURATION_MIN = {"MLB": 160, "NHL": 150, "NBA": 135, "WNBA": 120, "MLS": 115, "NWSL": 115, "NFL": 190, "CFL": 180}


# --- Coverage filter -------------------------------------------------------------------------

def venue_coverage(stations, venues, radius_m=500, years=(2023, 2024), min_stations=3):
    """Stations within `radius_m` of each venue that were active in each year, and the keep/drop decision.

    `stations` needs lat, lng, first_month and last_month (YYYYMM strings).
    """
    rows = []
    for venue, v in venues.iterrows():
        dist_m = 1000 * haversine_km(v.lat, v.lng, stations["lat"].to_numpy(), stations["lng"].to_numpy())
        near = stations[dist_m <= radius_m]
        counts = {y: int(((near["first_month"] <= f"{y}12") & (near["last_month"] >= f"{y}01")).sum()) for y in years}
        covered = [y for y in years if counts[y] >= min_stations]
        if len(covered) == len(years):
            decision = "Keep"
        elif covered and covered == list(years[years.index(covered[0]):]):
            decision = f"Keep from {covered[0]}"
        else:
            decision = "Drop"
        rows.append({"venue": venue, "kind": v.kind, **{f"stations {y}": counts[y] for y in years}, "decision": decision})
    return pd.DataFrame(rows).set_index("venue")


# --- Sports schedules ------------------------------------------------------------------------

def utc_to_local(ts, tz=TZ):
    return pd.to_datetime(ts, utc=True).tz_convert(tz).tz_localize(None)


# Broadcast names in today's API data that did not exist under that name in 2023–24 (None = drop)
LATER_BROADCAST_NAMES = {
    "FOX ONE": None,          # launched August 2025
    "HBO MAX": None,          # the service was called Max from May 2023 to July 2025
    "APPLE TV": "Apple TV+",  # renamed October 2025
    "ESPN APP": None,         # the ESPN app; ESPN is already listed
}
BROADCAST_SPELLING = {"HULU": "Hulu", "MAX": "Max", "TRUTV": "truTV", "FOX": "FOX", "NFL NET": "NFL Network",
                      "SN": "Sportsnet", "SN1": "Sportsnet One", "SNO": "Sportsnet Ontario", "TVAS": "TVA Sports",
                      "TVAS2": "TVA Sports 2", "CBSSN": "CBS Sports Network"}


def clean_broadcasts(names):
    """National broadcasters under the names used at the time, as one comma-separated string without duplicates."""
    out = []
    for part in re.split(r"\s*[/,]\s*", ", ".join(names)):
        key = part.strip().upper()
        if key:
            name = LATER_BROADCAST_NAMES.get(key, BROADCAST_SPELLING.get(key, part.strip()))
            if name:
                out.append(name)
    return ", ".join(dict.fromkeys(out))


class LeagueSchedules:
    """One method per league; each returns games played at `venues` with pre-game facts only (no scores)."""

    MLB_ROUNDS = {"F": "Wild Card Series", "D": "Division Series", "L": "League Championship Series", "W": "World Series"}
    NBA_ROUNDS = {"NBA": {1: "First Round", 2: "Conference Semifinals", 3: "Conference Finals", 4: "NBA Finals"},
                  "WNBA": {1: "First Round", 2: "Semifinals", 3: "WNBA Finals"}}
    NBA_FEEDS = {"NBA": "https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{season}/league/00_full_schedule.json",
                 "WNBA": "https://data.wnba.com/data/5s/v2015/json/mobile_teams/wnba/{season}/league/10_full_schedule.json"}

    def __init__(self, venues, tz=TZ):
        self.venues = set(venues)
        self.tz = tz
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0"

    def _get(self, url, **params):
        r = self.session.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def _game(league, game_id, season, stage, home, away, venue, start, rnd=None, game_number=None, tv=()):
        return dict(event_id=f"{league}-{game_id}", league=league, season=str(season), stage=stage,
                    round=rnd, game_number=game_number, home_team=home, away_team=away, venue=venue,
                    start_time=start, national_tv=clean_broadcasts(tv))

    def mlb(self, team_id=147, years=(2023, 2024)):
        rows = []
        for year in years:
            data = self._get("https://statsapi.mlb.com/api/v1/schedule", sportId=1, teamId=team_id,
                             startDate=f"{year}-01-01", endDate=f"{year}-12-31", hydrate="broadcasts(all)")
            for g in (g for day in data["dates"] for g in day["games"]):
                venue, gtype = g["venue"]["name"], g["gameType"]
                if venue not in self.venues or g["status"]["detailedState"] not in ("Final", "Completed Early"):
                    continue
                post = gtype in self.MLB_ROUNDS
                tv = [b["name"] for b in g.get("broadcasts", [])
                      if b.get("isNational") and b.get("type") == "TV" and "out-of-market" not in b["name"]]
                rows.append(self._game(
                    "MLB", g["gamePk"], g["season"], "postseason" if post else ("regular" if gtype == "R" else "preseason"),
                    g["teams"]["home"]["team"]["name"], g["teams"]["away"]["team"]["name"], venue,
                    utc_to_local(g["gameDate"], self.tz), self.MLB_ROUNDS.get(gtype), g.get("seriesGameNumber") if post else None, tv))
        return rows

    def nhl(self, team="NYR", seasons=("20222023", "20232024", "20242025"), country="US"):
        stages = {1: "preseason", 2: "regular", 3: "postseason"}
        def name(t):  # "Utah" + "Utah Hockey Club" -> "Utah Hockey Club"
            place, common = t["placeName"]["default"], t["commonName"]["default"]
            return common if common.startswith(place) else f"{place} {common}"
        rows = []
        for season in seasons:
            for g in self._get(f"https://api-web.nhle.com/v1/club-schedule-season/{team}/{season}")["games"]:
                venue = g["venue"]["default"]
                if venue not in self.venues or g["gameScheduleState"] != "OK":
                    continue
                series = g.get("seriesStatus") or {}  # only round and game number are used
                tv = [b["network"] for b in g.get("tvBroadcasts", []) if b["market"] == "N" and b["countryCode"] == country]
                rows.append(self._game(
                    "NHL", g["id"], season, stages.get(g["gameType"], "other"), name(g["homeTeam"]), name(g["awayTeam"]),
                    venue, utc_to_local(g["startTimeUTC"], self.tz), series.get("seriesTitle"), series.get("gameNumberOfSeries"), tv))
        return rows

    def nba(self, league="NBA", teams=("NYK", "BKN"), seasons=(2022, 2023, 2024)):
        """NBA and WNBA share a feed format; game IDs encode the type and, for playoffs, round and game."""
        stages = {"1": "preseason", "2": "regular", "4": "postseason"}
        rows = []
        for season in seasons:
            data = self._get(self.NBA_FEEDS[league].format(season=season))
            for g in (g for month in data["lscd"] for g in month["mscd"]["g"]):
                if g["h"]["ta"] not in teams or g["an"] not in self.venues or g["stt"] != "Final":
                    continue
                gid, stage = g["gid"], stages.get(g["gid"][2], "other")
                post = stage == "postseason"
                tv = [b["disp"] for b in g.get("bd", {}).get("b", []) if b["scope"] == "natl" and b["type"] == "tv"]
                rows.append(self._game(
                    league, gid, season, stage, f"{g['h']['tc']} {g['h']['tn']}", f"{g['v']['tc']} {g['v']['tn']}",
                    g["an"], pd.Timestamp(g.get("htm") or g["etm"]),  # home-team local time
                    self.NBA_ROUNDS[league].get(int(gid[7])) if post else None, int(gid[9]) if post else None, tv))
        return rows

    def mls(self, team_id=17606, seasons=(2023, 2024), league="MLS", path="soccer/usa.1"):
        """MLS (or another ESPN soccer league, e.g. NWSL "soccer/usa.nwsl") home games."""
        rows = []
        for season in seasons:
            url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team_id}/schedule"
            for e in self._get(url, season=season)["events"]:
                c = e["competitions"][0]
                venue = c.get("venue", {}).get("fullName")
                if venue not in self.venues or not c["status"]["type"].get("completed"):
                    continue
                team = {t["homeAway"]: t["team"]["displayName"] for t in c["competitors"]}
                post = "playoff" in e["seasonType"]["name"].lower()
                rows.append(self._game(league, e["id"], season, "postseason" if post else "regular",
                                       team["home"], team["away"], venue, utc_to_local(e["date"], self.tz),
                                       e["seasonType"]["name"] if post else None))
        return rows

    def espn(self, league, path, team, seasons=(2023, 2024), season_types=(1, 2, 3)):
        """Any league on ESPN's team-schedule API (e.g. NFL "football/nfl", NWSL "soccer/usa.nwsl")."""
        stages = {1: "preseason", 2: "regular", 3: "postseason"}
        rows = []
        for season in seasons:
            for st in season_types:
                url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team}/schedule"
                for e in self._get(url, season=season, seasontype=st).get("events", []):
                    c = e["competitions"][0]
                    venue = c.get("venue", {}).get("fullName")
                    if venue not in self.venues or not c["status"]["type"].get("completed"):
                        continue
                    side = {t["homeAway"]: t["team"]["displayName"] for t in c["competitors"]}
                    tv = [b["media"]["shortName"] for b in c.get("broadcasts", [])
                          if "media" in b and (b.get("market") or {}).get("type") == "National"]
                    stage = stages.get(st, "other")
                    rows.append(self._game(league, e["id"], season, stage, side["home"], side["away"], venue,
                                           utc_to_local(e["date"], self.tz),
                                           (e.get("week", {}) or {}).get("text") if stage == "postseason" else None, None, tv))
        return rows


STAGE_TEXT = {"preseason": "preseason game", "regular": "regular-season game",
              "postseason": "playoff game", "other": "special game"}


def describe_game(g, city="New York City"):
    """Pre-event text for one game, built only from facts published before it."""
    t = g.start_time
    when = f"{t:%A}, {t:%B} {t.day}, {t.year} at {t.hour % 12 or 12}:{t:%M} {t:%p}"
    parts = [f"{g.league} {STAGE_TEXT[g.stage]}: {g.away_team} at {g.home_team}.",
             f"Venue: {g.venue}, {g.borough}, {city}.",
             f"Scheduled start: {when}."]
    if g.stage == "postseason" and pd.notna(g["round"]):
        parts.append(f"{g['round']}, Game {int(g.game_number)}." if pd.notna(g.game_number) else f"{g['round']}.")
    if g.national_tv:
        parts.append(f"National TV: {g.national_tv}.")
    return " ".join(parts)


def build_events(games, venues, start, end, city="New York City"):
    """Event table with venue location, expected end, known_by bound and pre-event text."""
    df = games.copy()
    first_home_game = df.groupby(["league", "season", "home_team"])["start_time"].transform("min")
    df["known_by"] = np.where(df["stage"].isin(["preseason", "regular"]),
                              first_home_game - pd.Timedelta(days=30), df["start_time"] - pd.Timedelta(days=1))
    df = df[(df["start_time"] >= start) & (df["start_time"] < end)].join(venues, on="venue")
    df["expected_end_time"] = df["start_time"] + pd.to_timedelta(df["league"].map(TYPICAL_DURATION_MIN), unit="min")
    df["category"] = "sports"
    df["title"] = df["league"] + ": " + df["away_team"] + " at " + df["home_team"]
    df["text"] = df.apply(describe_game, axis=1, city=city)
    cols = ["event_id", "category", "league", "season", "stage", "round", "game_number", "title",
            "home_team", "away_team", "venue", "borough", "lat", "lng",
            "start_time", "expected_end_time", "known_by", "national_tv", "text"]
    return df[cols].sort_values("start_time").reset_index(drop=True)


# --- Do events show up in demand? ------------------------------------------------------------

def venue_block(grid, lat, lng, radius_cells=1):
    """Cell ids of the (2r+1) x (2r+1) block of cells centred on a venue."""
    row, col, _ = grid.locate(lat, lng)
    rows = np.arange(max(row - radius_cells, 0), min(row + radius_cells + 1, grid.n_rows))
    cols = np.arange(max(col - radius_cells, 0), min(col + radius_cells + 1, grid.n_cols))
    return [int(r * grid.n_cols + c) for r in rows for c in cols]


def event_profile(demand, events, venue, cells, offsets=range(-3, 7), control_weeks=(-2, -1, 1, 2)):
    """Mean hourly departures near a venue by hour relative to the scheduled start.

    Event days are compared with the same weekday and clock hours 1-2 weeks before and after,
    skipping control days that had an event at the same venue.
    """
    series = demand[cells].sum(axis=1)
    ev = events[events["venue"] == venue]
    event_days = set(ev["start_time"].dt.normalize())
    event_vals, control_vals = [], []
    for start in ev["start_time"]:
        h0 = start.floor("h")
        hours = [h0 + pd.Timedelta(hours=k) for k in offsets]
        if not all(h in series.index for h in hours):
            continue
        controls = []
        for w in control_weeks:
            c_hours = [h + pd.Timedelta(weeks=w) for h in hours]
            if c_hours[0].normalize() in event_days or not all(h in series.index for h in c_hours):
                continue
            controls.append(series.loc[c_hours].to_numpy())
        if controls:
            event_vals.append(series.loc[hours].to_numpy())
            control_vals.append(np.mean(controls, axis=0))
    return pd.DataFrame({"hour_from_start": list(offsets),
                         "event_days": np.mean(event_vals, axis=0),
                         "ordinary_days": np.mean(control_vals, axis=0),
                         "n_events": len(event_vals)})


def event_window_mask(times, events, venue, hours_before=1, hours_after=2):
    """True for hours from `hours_before` before the start to `hours_after` after the expected end of each event."""
    times = pd.DatetimeIndex(times)
    mask = np.zeros(len(times), dtype=bool)
    for _, e in events[events["venue"] == venue].iterrows():
        lo = e.start_time.floor("h") - pd.Timedelta(hours=hours_before)
        hi = e.expected_end_time.floor("h") + pd.Timedelta(hours=hours_after)
        mask |= (times >= lo) & (times <= hi)
    return mask


def errors_on_event_nights(predictions, actual, times, events, venue, cells):
    """Error near a venue during event windows vs the same clock hours on days without an event there.

    predictions / actual: (time, cell) arrays aligned with `times`. Returns MAE and mean bias (predicted - actual).
    """
    times = pd.DatetimeIndex(times)
    in_event = event_window_mask(times, events, venue)
    event_days = set(events.loc[events["venue"] == venue, "start_time"].dt.normalize())
    event_hours = set(times[in_event].hour)
    ordinary = (~np.isin(times.normalize(), list(event_days))) & np.isin(times.hour, list(event_hours))
    err = predictions[:, cells].sum(axis=1) - actual[:, cells].sum(axis=1)
    return {"event hours": int(in_event.sum()),
            "MAE, event nights": float(np.abs(err[in_event]).mean()) if in_event.any() else np.nan,
            "MAE, ordinary nights": float(np.abs(err[ordinary]).mean()),
            "bias, event nights": float(err[in_event].mean()) if in_event.any() else np.nan,
            "bias, ordinary nights": float(err[ordinary].mean())}


def event_error_table(forecasts, actual, times, events, venues, grid):
    """Event-night vs ordinary-night error near each venue, for every forecast in `forecasts`."""
    rows = []
    for venue in venues:
        cells = venue_block(grid, *CANDIDATE_VENUES.loc[venue, ["lat", "lng"]])
        for name, pred in forecasts.items():
            r = errors_on_event_nights(pred, actual, times, events, venue, cells)
            rows.append({"venue": venue, "forecast": name, "event hours": r["event hours"],
                         "MAE, event nights": r["MAE, event nights"], "MAE, ordinary nights": r["MAE, ordinary nights"],
                         "increase": f"{100 * (r['MAE, event nights'] / r['MAE, ordinary nights'] - 1):+.0f}%"})
    return pd.DataFrame(rows).set_index(["venue", "forecast"]).round(1)
