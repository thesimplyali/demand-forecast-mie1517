"""Chicago event sources: Divvy stations, venues, league schedules, archived venue pages, city permits and
one-off events. Uses the shared helpers in src.events and src.event_sources."""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .event_sources import MONTHS, _day, _clock, _title_case, drop_same_day, page_lines, parse_msg, stations_near, to_local
from .events import LeagueSchedules

TZ = "America/Chicago"
CITY = "Chicago"
BBOX = ((41.64, 42.03), (-87.95, -87.52))
RADIUS_M = 750  # Divvy is sparser than Citi Bike; 750 m is about the 3x3 block of 500 m cells around a venue
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")

# --- Divvy stations ------------------------------------------------------------------------------

DIVVY_URL = "https://divvy-tripdata.s3.amazonaws.com/{month}-divvy-tripdata.zip"


def divvy_stations(raw_dir, out_path, months=None):
    """Station table from Divvy trip files: id, name, lat, lng, first and last month with a trip, trip ends.

    Coordinates are the median of classic-bike trips (docked, so exact). "Public Rack" stations are e-bike parking
    spots, not docks; they are flagged so the coverage rule can leave them out.
    """
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    months = months or [f"{y}{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
    raw_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for month in months:
        path = raw_dir / f"{month}-divvy-tripdata.zip"
        if not path.exists():
            r = requests.get(DIVVY_URL.format(month=month), timeout=600)
            r.raise_for_status()
            path.write_bytes(r.content)
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
        d = pd.read_csv(z.open(name), dtype=str, usecols=["rideable_type", "start_station_id", "start_station_name",
                                                          "start_lat", "start_lng", "end_station_id",
                                                          "end_station_name", "end_lat", "end_lng"])
        for end in ("start", "end"):
            x = d[[f"{end}_station_id", f"{end}_station_name", f"{end}_lat", f"{end}_lng", "rideable_type"]]
            x = x.dropna(subset=[f"{end}_station_id"])
            x.columns = ["station_id", "name", "lat", "lng", "rideable_type"]
            parts.append(x.assign(lat=pd.to_numeric(x["lat"], errors="coerce"),
                                  lng=pd.to_numeric(x["lng"], errors="coerce"), month=month))
    a = pd.concat(parts, ignore_index=True)
    a = a[a["lat"].between(41.5, 42.2) & a["lng"].between(-88.1, -87.4)]
    coords = (a[a["rideable_type"] == "classic_bike"].groupby("station_id")[["lat", "lng"]].median()
              .combine_first(a.groupby("station_id")[["lat", "lng"]].median()))
    st = (a.groupby("station_id").agg(name=("name", lambda s: s.value_counts().index[0]), first_month=("month", "min"),
                                      last_month=("month", "max"), n_trip_ends=("month", "size"))
          .join(coords).reset_index())
    st["public_rack"] = st["name"].str.startswith("Public Rack")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st.to_parquet(out_path, index=False)
    return st


# --- Venues --------------------------------------------------------------------------------------

# Candidate venues (capacity above ~1,500) and outdoor event sites. "borough" holds the community area.
CANDIDATE_VENUES = pd.DataFrame([
    ("United Center", "arena", "Near West Side", 41.8807, -87.6742),
    ("Wrigley Field", "stadium", "Lake View", 41.9484, -87.6553),
    ("Guaranteed Rate Field", "stadium", "Armour Square", 41.8299, -87.6338),
    ("Soldier Field", "stadium", "Near South Side", 41.8623, -87.6167),
    ("Wintrust Arena", "arena", "Near South Side", 41.8536, -87.6214),
    ("The Chicago Theatre", "theatre", "Loop", 41.8855, -87.6272),
    ("Auditorium Theatre", "theatre", "Loop", 41.8761, -87.6250),
    ("Civic Opera House", "theatre", "Loop", 41.8823, -87.6376),
    ("Credit Union 1 Arena", "arena", "Near West Side", 41.8743, -87.6564),
    ("McCormick Place", "convention centre", "Near South Side", 41.8515, -87.6170),
    ("Huntington Bank Pavilion", "amphitheatre", "Near South Side", 41.8634, -87.6091),
    ("Aragon Ballroom", "music venue", "Uptown", 41.9692, -87.6579),
    ("Riviera Theatre", "music venue", "Uptown", 41.9667, -87.6582),
    ("The Salt Shed", "music venue", "West Town", 41.9066, -87.6595),
    ("Grant Park", "festival grounds", "Loop", 41.8735, -87.6205),
    ("Millennium Park", "park", "Loop", 41.8830, -87.6240),
    ("Union Park", "festival grounds", "Near West Side", 41.8848, -87.6656),
    ("Douglass Park", "festival grounds", "North Lawndale", 41.8618, -87.6999),
    ("Navy Pier", "pier", "Near North Side", 41.8917, -87.6086),
    ("Chicago Riverwalk (Wacker Dr)", "riverfront", "Loop", 41.8873, -87.6278),
    ("North Avenue Beach", "beach", "Lincoln Park", 41.9139, -87.6250),
], columns=["venue", "kind", "borough", "lat", "lng"]).set_index("venue")

VENUE_SHORT = {"United Center": "uc", "Soldier Field": "soldier", "Wintrust Arena": "wintrust",
               "The Chicago Theatre": "chitheatre", "Huntington Bank Pavilion": "huntington"}
STREET_VENUES = ["Chicago streets"]  # permit events on streets (parades, races, street festivals)


# --- League schedules ----------------------------------------------------------------------------

# Team names that changed after 2024; the APIs show today's name for past games
TEAM_NAMES_THEN = {"Chicago Stars FC": "Chicago Red Stars"}  # renamed in 2025

SPORTS_SOURCES = {
    "MLB": ("MLB Stats API", lambda r: f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&gamePk={r.event_id.split('-', 1)[1]}"),
    "NHL": ("NHL API", lambda r: f"https://api-web.nhle.com/v1/club-schedule-season/CHI/{r.season}"),
    "NBA": ("NBA schedule feed", lambda r: f"https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{r.season}/league/00_full_schedule.json"),
    "WNBA": ("WNBA schedule feed", lambda r: f"https://data.wnba.com/data/5s/v2015/json/mobile_teams/wnba/{r.season}/league/10_full_schedule.json"),
    "MLS": ("ESPN API (MLS schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/soccer/usa.1/teams/182/schedule?season={r.season}"),
    "NWSL": ("ESPN API (NWSL schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/soccer/usa.nwsl/teams/15360/schedule?season={r.season}"),
    "NFL": ("ESPN API (NFL schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/chi/schedule?season={r.season}"),
}


def league_games(venues):
    """Home games of the Chicago pro teams at the given venues (scheduled facts only)."""
    s = LeagueSchedules(venues, tz=TZ)
    games = pd.DataFrame(
        s.mlb(team_id=112) + s.mlb(team_id=145)                     # Cubs, White Sox
        + s.nhl(team="CHI")                                          # Blackhawks
        + s.nba("NBA", teams=("CHI",), seasons=(2022, 2023, 2024))   # Bulls
        + s.nba("WNBA", teams=("CHI",), seasons=(2023, 2024))        # Sky
        + s.mls(team_id=182)                                         # Fire
        + s.mls(team_id=15360, league="NWSL", path="soccer/usa.nwsl")  # Red Stars
        + s.espn("NFL", "football/nfl", "chi", seasons=(2023, 2024))  # Bears
    )
    games[["home_team", "away_team"]] = games[["home_team", "away_team"]].replace(TEAM_NAMES_THEN)
    return games.drop_duplicates("event_id").reset_index(drop=True)


ESPN_CFB = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"


def college_football(venues, years=(2023, 2024), weeks=range(1, 16), groups=(80, 81)):
    """College football games played at the given venues, from ESPN's weekly scoreboards (schedule fields only)."""
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    rows, seen = [], set()
    for year in years:
        for week in weeks:
            for group in groups:
                data = session.get(ESPN_CFB, params={"dates": year, "week": week, "seasontype": 2, "groups": group,
                                                     "limit": 500}, timeout=120).json()
                for e in data.get("events", []):
                    c = e["competitions"][0]
                    venue = c.get("venue", {}).get("fullName")
                    if venue not in venues.index or e["id"] in seen:
                        continue
                    seen.add(e["id"])
                    side = {x["homeAway"]: x["team"]["displayName"] for x in c["competitors"]}
                    tv = ", ".join(dict.fromkeys(n for b in c.get("broadcasts", []) for n in b.get("names", [])))
                    start = to_local(e["date"], TZ)
                    v = venues.loc[venue]
                    text = (f"College football game: {side['away']} vs. {side['home']}. Venue: {venue}, {v.borough}, "
                            f"{CITY}. Scheduled start: {_day(start)} at {_clock(start)}."
                            + (f" National TV: {tv}." if tv else ""))
                    rows.append(dict(event_id=f"espn-{e['id']}", city=CITY, category="sports",
                                     subcategory="college football", title=f"College football: {side['away']} vs. {side['home']}",
                                     venue=venue, district=v.borough, location_type="venue", lat=v.lat, lng=v.lng,
                                     start_time=start, expected_end_time=start + pd.Timedelta(minutes=210),
                                     end_time_basis="typical duration (210 min)",
                                     known_by=start.normalize() - pd.Timedelta(days=30),
                                     known_by_basis="regular-season game scheduled months ahead; 30 days before as a conservative bound",
                                     stage="regular", home_team=side["home"], away_team=side["away"],
                                     national_tv=tv or None, text=text, source_name="ESPN API (college football scoreboard)",
                                     source_url=f"{ESPN_CFB}?dates={year}&week={week}&seasontype=2&groups={group}"))
    return pd.DataFrame(rows)


# --- Archived venue pages ------------------------------------------------------------------------

_MONTH_ANY = {**MONTHS, **{m[:3]: i for m, i in MONTHS.items()}, "Sept": 9}


def parse_united_center(raw):
    """United Center calendar: title, "Mon DD, YYYY" and "(HH:MM PM)"."""
    lines = page_lines(raw)
    rows = []
    for k, line in enumerate(lines):
        m = re.match(r"^([A-Z][a-z]{2}) (\d{1,2}), (\d{4})$", line)
        if not m or k == 0 or m[1] not in _MONTH_ANY:
            continue
        clock = next((re.match(r"^\((\d{1,2}:\d\d [AP]M)\)$", lines[j])[1] for j in range(k + 1, min(k + 4, len(lines)))
                      if re.match(r"^\((\d{1,2}:\d\d [AP]M)\)$", lines[j])), None)
        start = pd.Timestamp(f"{m[3]}-{_MONTH_ANY[m[1]]:02d}-{int(m[2]):02d} {clock or '00:00'}")
        rows.append(dict(venue="United Center", title=lines[k - 1], subtitle="", start_time=start, genre="",
                         categories="", on_sale=pd.NaT, status="", doors="", time_known=clock is not None))
    return rows


def parse_dates_list(raw, venue):
    """Soldier Field and Wintrust Arena calendars: month, day, ", YYYY", title (dates only)."""
    lines = page_lines(raw)
    rows = []
    for k in range(len(lines) - 3):
        year = re.match(r"^, (\d{4})$", lines[k + 2])
        if lines[k] in _MONTH_ANY and lines[k + 1].isdigit() and year:
            start = pd.Timestamp(year=int(year[1]), month=_MONTH_ANY[lines[k]], day=int(lines[k + 1]))
            title = lines[k + 3]
            if re.search(r"\bpresents?$|^presented by", title, re.I) and k + 4 < len(lines):  # a promoter line
                title = lines[k + 4]
            rows.append(dict(venue=venue, title=title, subtitle="", start_time=start, genre="", categories="",
                             on_sale=pd.NaT, status="", doors="", time_known=False))
    return rows


def parse_ld_events(raw, venue):
    """schema.org Event / MusicEvent blocks (JSON-LD) located at `venue`."""
    rows = []
    for block in re.findall(r'<script[^>]*application/ld\+json[^>]*>(.*?)</script>', raw, re.S):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        for e in data if isinstance(data, list) else [data]:
            if not isinstance(e, dict) or "Event" not in str(e.get("@type")) or not e.get("startDate"):
                continue
            place = (e.get("location") or {}).get("name", venue) if isinstance(e.get("location"), dict) else venue
            if venue.split()[0].lower() not in str(place).lower():
                continue
            start = pd.Timestamp(e["startDate"])
            start = to_local(start, TZ) if start.tzinfo else start
            rows.append(dict(venue=venue, title=str(e.get("name", "")).strip(), subtitle="", start_time=start,
                             genre="", categories="concert" if "Music" in str(e.get("@type")) else "",
                             on_sale=pd.NaT, status="cancelled" if "Cancel" in str(e.get("eventStatus")) else "",
                             doors="", time_known=True))
    return rows


VENUE_PAGES = [  # (page, read every n days, parser)
    ("www.msg.com/the-chicago-theatre", 4, lambda raw: parse_msg(raw, TZ)),
    ("www.unitedcenter.com/events/", None, parse_united_center),
    ("www.soldierfield.com/events", None, lambda raw: parse_dates_list(raw, "Soldier Field")),
    ("www.wintrustarena.com/events", None, lambda raw: parse_dates_list(raw, "Wintrust Arena")),
    ("www.huntingtonbankpavilion.com/", None, lambda raw: parse_ld_events(raw, "Huntington Bank Pavilion")),
]
TEAM_GAMES = r"Bulls|Blackhawks|White Sox|Cubs|Bears|Chicago Fire|Chicago Sky|Red Stars"
TEAM_TITLES = r"\bChicago (?:Bulls|Blackhawks|Sky|Bears|Fire)\b|^(?:Bulls|Blackhawks|Sky) vs"


def venue_listings(wb):
    """Every performance listed on every archived copy of the Chicago venue pages."""
    rows = []
    for url, every, parser in VENUE_PAGES:
        for s in wb.snapshots(url, every_days=every).itertuples():
            rows += [dict(r, seen=s.seen, snapshot=wb.link(s.timestamp, s.url), page=url)
                     for r in parser(wb.get(s.timestamp, s.url))]
    df = pd.DataFrame(rows)
    df = df[df["venue"].isin(CANDIDATE_VENUES.index)]  # the MSG page also lists shows at its New York venues
    for col in ("price_min", "price_max"):
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df["seen"] = df["seen"].dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    return df


# --- City permits (CDOT special-event permits) ----------------------------------------------------

CDOT_PERMITS = "https://data.cityofchicago.org/resource/pubx-yq2d.json"  # Transportation Department Permits
PERMIT_KINDS = {"Festival": ("festival", "street festival", (11, 22)), "Parade": ("parade", "parade", (10, 14)),
                "Athletic": ("race", "race or ride", (7, 12))}
PERMIT_RULES = {"festival": 3, "parade": 6, "race": 4}  # minimum blocks on the permit (the data lists at most 10)
PERMIT_OVERRIDES = {r"^DNC\b": ("other", "political convention")}  # permits filed as festivals that are not


def load_cdot_permits(path):
    """Festival, parade and athletic-event permits, 2023-2024 (downloaded once, then read from `path`)."""
    path = Path(path)
    if not path.exists():
        where = ("applicationtype='DOT_SE' AND worktypedescription in ('Festival','Athletic','Parade','Assembly') "
                 "AND applicationstartdate between '2023-01-01' and '2024-12-31T23:59:59'")
        r = requests.get(CDOT_PERMITS, params={"$where": where, "$limit": 50000}, timeout=300)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r.json()).to_parquet(path, index=False)
    df = pd.read_parquet(path)
    for col in ("applicationstartdate", "applicationenddate", "applicationissueddate", "applicationprocesseddate"):
        df[col] = pd.to_datetime(df[col])
    for col in ("latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def permit_events(permits, stations, years=(2023, 2024), min_stations=3, radius_m=750, skip_names=()):
    """Street festivals, parades and races from CDOT permits, one row per day; the blocks of each are its route.

    Kept: permits marked complete (not cancelled or denied), with a name, at least PERMIT_RULES blocks, and blocks
    within `radius_m` of at least `min_stations` docked stations in every year. Permits give dates but no clock times,
    so each kind gets typical hours. known_by is the date the permit was issued.
    """
    p = permits[(permits["currentmilestone"] == "Complete") & permits["worktypedescription"].isin(PERMIT_KINDS)]
    p = p.dropna(subset=["latitude", "longitude"])
    rows, route_rows = [], []
    for app, g in p.groupby("applicationnumber"):
        name = g["applicationname"].dropna()
        if not len(name) or (skip_names and re.search("|".join(skip_names), name.iloc[0], re.I)):
            continue
        cat, sub, (h0, h1) = PERMIT_KINDS[g["worktypedescription"].iloc[0]]
        for pat, (c, sb) in PERMIT_OVERRIDES.items():
            if re.search(pat, name.iloc[0]):
                cat, sub = c, sb
        blocks = g.drop_duplicates(["streetname", "streetnumberfrom", "streetnumberto"])
        if len(blocks) < PERMIT_RULES.get(cat, 3):
            continue
        pts = blocks[["latitude", "longitude"]].to_numpy()
        if any(stations_near(pts, stations, y, radius_m) < min_stations for y in years):
            continue
        issued = g["applicationissueddate"].min()
        title = _title_case(name.iloc[0]).strip()
        streets = (blocks["direction"].fillna("") + " " + blocks["streetname"].fillna("").str.title() + " "
                   + blocks["suffix"].fillna("").str.title()).str.strip()
        main = streets.value_counts().index[:5].tolist()
        days = pd.date_range(g["applicationstartdate"].min().normalize(), g["applicationenddate"].max().normalize())
        if cat == "race":
            days = days[-1:]  # earlier days on a race permit are set-up
        for day in days:
            start, end = day + pd.Timedelta(hours=h0), day + pd.Timedelta(hours=h1)
            if pd.isna(issued) or issued >= start:
                continue
            eid = f"cdot-{app}-{day:%Y%m%d}"
            kind = {"festival": "Street festival", "parade": "Parade", "race": "Race or group ride", "other": "Event"}[cat]
            text = (f"{kind} in {CITY}: {title}. {_day(start)}. Streets on the permit ({len(blocks)} blocks), "
                    f"most blocks on: {', '.join(main)}.")
            rows.append(dict(event_id=eid, city=CITY, category=cat, subcategory=sub, title=title,
                             venue="Chicago streets", district=None, location_type="route",
                             lat=round(pts[0][0], 4), lng=round(pts[0][1], 4), start_time=start, expected_end_time=end,
                             end_time_basis=f"permit gives the date only; typical hours ({h0}:00-{h1}:00)",
                             known_by=issued, known_by_basis="date the CDOT permit was issued (City of Chicago data portal)",
                             national_tv=None, text=text,
                             source_name="Transportation Department Permits (City of Chicago data portal)",
                             source_url=f"{CDOT_PERMITS}?applicationnumber={app}"))
            route_rows.append(blocks.assign(event_id=eid)[["event_id", "streetnumberfrom", "streetnumberto", "direction",
                                                           "streetname", "suffix", "latitude", "longitude"]])
    events = pd.DataFrame(rows)
    # the same event filed twice: keep the first permit for each title and day
    key = events["title"].str.upper().str.replace(r"[^A-Z0-9]", "", regex=True) + events["start_time"].dt.strftime("%Y%m%d")
    events = events[~key.duplicated()]
    routes = pd.concat(route_rows, ignore_index=True) if route_rows else pd.DataFrame()
    routes = routes[routes["event_id"].isin(events["event_id"])] if len(routes) else routes
    return events.reset_index(drop=True), routes


# --- One-off events, checked by hand ------------------------------------------------------------

def _days(first, last):
    return pd.date_range(first, last)


CURATED_EVENTS = (
    [dict(event_id=f"other-{d0[:4]}1231-{place_id}", category="other", subcategory="fireworks",
          title=f"New Year's Eve fireworks ({label})", venue=venue, location_type="area",
          start_time=f"{d0} 23:30", expected_end_time=f"{d1} 00:10",
          end_time_basis="fireworks at midnight; the show lasts about 10 minutes",
          known_by=f"{d0[:8]}24 00:00", known_by_basis="annual city show on December 31; 7 days before as a conservative bound",
          text=(f"New Year's Eve fireworks at midnight, {where}, Chicago, coordinated with the city's other show "
                f"({other}). {_day(pd.Timestamp(d0))}."),
          source_name="City of Chicago", source_url="https://www.chicago.gov/city/en/depts/dca/supp_info/nye.html")
     for d0, d1 in (("2023-12-31", "2024-01-01"), ("2024-12-31", "2025-01-01"))
     for place_id, label, venue, where, other in (
         ("river", "Chicago River", "Chicago Riverwalk (Wacker Dr)",
          "launched from the bridges over the Chicago River, best seen from Upper Wacker Drive", "Navy Pier"),
         ("navy-pier", "Navy Pier", "Navy Pier", "over Lake Michigan at Navy Pier", "Chicago River"))]
    + [dict(event_id=f"other-{d:%Y%m%d}-tree", category="other", subcategory="tree lighting",
            title="City of Chicago Christmas Tree Lighting", venue="Millennium Park", location_type="area",
            start_time=f"{d:%Y-%m-%d} 17:00", expected_end_time=f"{d:%Y-%m-%d} 18:15",
            end_time_basis="tree lit at 6 PM; the ceremony ends shortly after",
            known_by=f"{d - pd.Timedelta(days=7):%Y-%m-%d} 00:00",
            known_by_basis="date announced by the city; 7 days before as a conservative bound",
            text=(f"Annual City of Chicago Christmas Tree Lighting in Millennium Park, the Loop, Chicago: a pre-show "
                  f"with performances and the tree lit at 6:00 PM. {_day(d)}."),
            source_name=src, source_url=url)
       for d, src, url in ((pd.Timestamp("2023-11-17"), "Bucket Listers",
                            "https://bucketlisters.com/inspiration/everything-to-know-about-the-millennium-park-tree-lighting"),
                           (pd.Timestamp("2024-11-22"), "City of Chicago",
                            "https://chicago.gov/city/en/depts/dca/supp_info/millennium_park_-upcomingevents.html"))]
    + [dict(event_id=f"festival-{d:%Y%m%d}-lollapalooza", category="festival", subcategory="music festival",
            title="Lollapalooza", venue="Grant Park", location_type="area",
            start_time=f"{d:%Y-%m-%d} 11:00", expected_end_time=f"{d:%Y-%m-%d} 22:00",
            end_time_basis="published closing time (gates open 11 AM and close 10 PM)",
            known_by=f"{days[0] - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
            known_by_basis="dates and lineup announced months ahead; 30 days before as a conservative bound",
            text=(f"Lollapalooza, a four-day music festival in Grant Park, the Loop, Chicago ({span}); headliners "
                  f"include {heads}. Day {k + 1}: {_day(d)}, gates 11:00 AM to 10:00 PM."),
            source_name=src, source_url=url)
       for days, span, heads, src, url in (
           (_days("2023-08-03", "2023-08-06"), "August 3-6, 2023", "Kendrick Lamar, Billie Eilish and Red Hot Chili Peppers",
            "FOX 32 Chicago", "https://www.fox32chicago.com/news/lollapalooza-2023"),
           (_days("2024-08-01", "2024-08-04"), "August 1-4, 2024", "SZA, Tyler, the Creator and Blink-182",
            "ABC7 Chicago", "https://abc7chicago.com/post/everything-you-need-to-know-for-lollapalooza-2024/15096461/"))
       for k, d in enumerate(days)]
    + [dict(event_id=f"other-{d:%Y%m%d}-air-water-show", category="other", subcategory="air show",
            title="Chicago Air and Water Show", venue="North Avenue Beach", location_type="area",
            start_time=f"{d:%Y-%m-%d} 10:30", expected_end_time=f"{d:%Y-%m-%d} 15:00",
            end_time_basis="published closing time (show runs 10:30 AM to 3 PM)",
            known_by=f"{days[0] - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
            known_by_basis="dates announced months ahead; 30 days before as a conservative bound",
            text=(f"Chicago Air and Water Show, a free air show over the lakefront from Fullerton to Oak Street, "
                  f"centred on North Avenue Beach ({span}). {_day(d)}, 10:30 AM to 3:00 PM."),
            source_name=src, source_url=url)
       for days, span, src, url in (
           (_days("2023-08-19", "2023-08-20"), "August 19-20, 2023", "ABC7 Chicago",
            "https://abc7chicago.com/post/chicago-air-and-water-show-2023-events-news/13600692/"),
           (_days("2024-08-10", "2024-08-11"), "August 10-11, 2024", "City of Chicago",
            "https://www.chicago.gov/city/en/depts/dca/supp_info/chicago_air_and_watershow.html"))
       for d in days]
    + [dict(event_id=f"race-{d:%Y%m%d}-marathon", category="race", subcategory="marathon",
            title="Bank of America Chicago Marathon", venue="Grant Park", location_type="route",
            start_time=f"{d:%Y-%m-%d} 07:20", expected_end_time=f"{d:%Y-%m-%d} 16:00",
            end_time_basis="finish line closes at 4 PM (as published for 2024)",
            known_by=f"{d - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
            known_by_basis="annual race date announced a year ahead; 30 days before as a conservative bound",
            text=(f"Bank of America Chicago Marathon, starting and finishing in Grant Park, with a course through 29 "
                  f"neighbourhoods. {_day(d)}, wheelchair start 7:20 AM and Wave 1 at 7:30 AM."),
            source_name="FOX 32 Chicago", source_url="https://fox32chicago.com/news/2023-chicago-marathon")
       for d in (pd.Timestamp("2023-10-08"), pd.Timestamp("2024-10-13"))]
    + [dict(event_id=f"sports-{d.replace('-', '')}-nascar", category="sports", subcategory="NASCAR",
            title=f"NASCAR Cup Series: {race}", venue="Grant Park", location_type="route",
            start_time=f"{d} {t}", expected_end_time=f"{d} {e}", end_time_basis="typical race length (3 hours)",
            known_by=f"{pd.Timestamp(d) - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
            known_by_basis="race scheduled months ahead; 30 days before as a conservative bound",
            text=(f"NASCAR Cup Series {race} on the Chicago Street Course around Grant Park, the Loop, Chicago. "
                  f"{_day(pd.Timestamp(d))}, scheduled start {_clock(pd.Timestamp(d + ' ' + t))}."),
            source_name=src, source_url=url)
       for d, t, e, race, src, url in (
           ("2023-07-02", "16:30", "19:30", "Grant Park 220", "NASCAR", "https://www.nascar.com/2023/grant-park-220"),
           ("2024-07-07", "15:30", "18:30", "Grant Park 165", "NBC Chicago",
            "https://www.nbcchicago.com/nascar-chicago-street-race/what-time-is-the-2024-nascar-chicago-street-race-how-and-when-to-watch-on-tv-streaming-and-more/3481898/"))]
)
# Large parades: the parade permits give neither names nor routes
CURATED_EVENTS += [
    dict(event_id=f"parade-{d.replace('-', '')}-{slug}", category="parade", subcategory="parade", title=title,
         venue="Chicago streets", district=area, location_type="route", lat=lat, lng=lng, start_time=f"{d} {t0}",
         expected_end_time=f"{d} {t1}", end_time_basis=basis, known_by=f"{pd.Timestamp(d) - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
         known_by_basis="annual parade on a fixed day; 30 days before as a conservative bound",
         text=f"{title}, {route}, Chicago. {_day(pd.Timestamp(d))}, stepping off at {_clock(pd.Timestamp(d + ' ' + t0))}.{extra}",
         source_name=src, source_url=url)
    for d, slug, title, t0, t1, basis, area, lat, lng, route, extra, src, url in (
        ("2023-03-11", "st-patricks", "Chicago St. Patrick's Day Parade", "12:30", "15:30", "typical length (3 hours)",
         "Loop", 41.8735, -87.6205, "north along Columbus Drive in Grant Park",
         " The Chicago River is dyed green at 10:00 AM the same morning.", "FOX 32 Chicago",
         "https://fox32chicago.com/news/st-patricks-day-chicago-2023"),
        ("2024-03-16", "st-patricks", "Chicago St. Patrick's Day Parade", "12:15", "15:15", "typical length (3 hours)",
         "Loop", 41.8735, -87.6205, "north along Columbus Drive from Balbo Avenue in Grant Park",
         " The Chicago River is dyed green at 10:00 AM the same morning.", "NBC Chicago",
         "https://www.nbcchicago.com/news/local/chicago-st-patricks-day-parades-2024-full-list-of-events/3383625/"),
        ("2023-06-25", "pride", "Chicago Pride Parade", "12:00", "17:00", "typical length (5 hours)", "Uptown",
         41.9614, -87.6517, "from Broadway and Montrose through Lakeview", "", "ABC7 Chicago",
         "https://abc7chicago.com/post/pride-chicago-2023-parade-things-to-do-in-when-is/13402902/"),
        ("2024-06-30", "pride", "Chicago Pride Parade", "11:00", "16:00", "typical length (5 hours)", "Lake View",
         41.9530, -87.6500, "from Sheridan Road and Broadway through Lakeview", "", "NBC Chicago",
         "https://www.nbcchicago.com/chicago-pride-lgbtq/2024-chicago-pride-parade-timing-route-closures-and-more/3472636/"),
        ("2023-11-23", "thanksgiving", "Chicago Thanksgiving Parade", "08:00", "11:00", "published finish time (8:00 AM to 11:00 AM; Time Out Chicago)",
         "Loop", 41.8756, -87.6277, "north on State Street from Ida B. Wells Drive to Randolph Street", "", "Time Out Chicago",
         "https://www.timeout.com/chicago/news/chicago-thanksgiving-parade-2023-start-time-route-and-best-places-to-watch-112123"),
        ("2024-11-28", "thanksgiving", "Chicago Thanksgiving Parade", "08:00", "11:00", "published finish time (8:00 AM to 11:00 AM; Time Out Chicago)",
         "Loop", 41.8756, -87.6277, "north on State Street from Ida B. Wells Drive to Randolph Street", "", "Time Out Chicago",
         "https://www.timeout.com/chicago/news/chicago-thanksgiving-parade-start-time-route-and-best-places-to-watch-112524"))
]
# Conventions and a festival with daily hours published by the organisers: (event id stem, category, subcategory,
# title, venue, description, span, days as (date, open, close), source name, source url)
_SCHEDULES = [
    ("chicago-auto-show", "convention", "auto show", "Chicago Auto Show", "McCormick Place",
     "the annual public auto show, with new models and indoor test tracks", "February 11-20, 2023",
     [(f"2023-02-{d}", "10:00", "22:00") for d in range(11, 20)] + [("2023-02-20", "10:00", "20:00")],
     "ABC7 Chicago", "https://abc7chicago.com/post/chicago-auto-show-2023-cas-cas2023/484621/"),
    ("chicago-auto-show", "convention", "auto show", "Chicago Auto Show", "McCormick Place",
     "the annual public auto show, with new models and indoor test tracks", "February 10-19, 2024",
     [("2024-02-10", "10:00", "21:00"), ("2024-02-11", "10:00", "18:00")]
     + [(f"2024-02-{d}", "10:00", "21:00") for d in range(12, 19)] + [("2024-02-19", "10:00", "20:00")],
     "ABC7 Chicago", "https://abc7chicago.com/post/chicago-auto-show-2024-hours-mccormick-place/14401840/"),
    ("c2e2", "convention", "comic convention", "C2E2 (Chicago Comic & Entertainment Expo)", "McCormick Place",
     "a comics and pop-culture convention", "March 31-April 2, 2023",
     [("2023-03-31", "10:00", "19:00"), ("2023-04-01", "10:00", "19:00"), ("2023-04-02", "10:00", "17:00")],
     "C2E2 exhibitor quick facts",
     "https://www.c2e2.com/content/dam/sitebuilder/rna/c2e2/2023/_pdfs/emanual/C2E223-ExhMan-FREEMAN-Quick-Facts.pdf.coredownload.758658356.pdf"),
    ("c2e2", "convention", "comic convention", "C2E2 (Chicago Comic & Entertainment Expo)", "McCormick Place",
     "a comics and pop-culture convention", "April 26-28, 2024",
     [("2024-04-26", "10:00", "19:00"), ("2024-04-27", "10:00", "19:00"), ("2024-04-28", "10:00", "17:00")],
     "NBC Chicago", "https://www.nbcchicago.com/news/local/tickets-special-guests-more-what-to-know-about-c2e2s-return-chicago/3396999/"),
    ("taste-of-chicago", "festival", "food festival", "Taste of Chicago", "Grant Park",
     "the city's free food festival, with restaurant booths and concerts", "September 6-8, 2024",
     [("2024-09-06", "11:00", "21:00"), ("2024-09-07", "11:00", "21:00"), ("2024-09-08", "11:00", "21:00")],
     "City of Chicago", "https://chicago.gov/city/en/depts/dca/supp_info/taste_of_chicago0.html"),
]
CURATED_EVENTS += [
    dict(event_id=f"{cat}-{day.replace('-', '')}-{stem}", category=cat, subcategory=sub, title=title, venue=venue,
         location_type="venue" if cat == "convention" else "area", start_time=f"{day} {t0}",
         expected_end_time=f"{day} {t1}",
         end_time_basis=f"published closing time ({_clock(pd.Timestamp(day + ' ' + t0))} to {_clock(pd.Timestamp(day + ' ' + t1))}; {src})",
         known_by=f"{pd.Timestamp(days[0][0]) - pd.Timedelta(days=30):%Y-%m-%d} 00:00",
         known_by_basis="dates and daily hours published by the organiser; 30 days before the first day as a conservative bound",
         text=(f"{title}, {desc}, at {venue}, Chicago ({span}). Day {k + 1} of {len(days)}: {_day(pd.Timestamp(day))}, "
               f"open {_clock(pd.Timestamp(day + ' ' + t0))} to {_clock(pd.Timestamp(day + ' ' + t1))}."),
         source_name=src, source_url=url)
    for stem, cat, sub, title, venue, desc, span, days, src, url in _SCHEDULES
    for k, (day, t0, t1) in enumerate(days)
]
CURATED_NAMES = (r"Lollapalooza", r"Air (?:and|&) Water", r"NASCAR", r"Chicago Marathon")  # skipped in the permits


def drop_permit_duplicates(permit_rows, curated_rows):
    """Permit rows for an event that is also added by hand on the same day (e.g. Taste of Chicago 2024)."""
    norm = lambda t: re.sub(r"[^a-z0-9]", "", str(t).lower())
    taken = {(norm(t), d) for t, d in zip(curated_rows["title"], curated_rows["start_time"].dt.normalize())}
    dup = [any(norm(t).startswith(c) and d == day for c, day in taken)
           for t, d in zip(permit_rows["title"], permit_rows["start_time"].dt.normalize())]
    return permit_rows[~np.array(dup, bool)]  # skipped in the permits
