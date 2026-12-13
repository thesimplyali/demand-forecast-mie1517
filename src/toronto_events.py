"""Toronto event sources: Bike Share Toronto stations, venues, league schedules, archived venue pages and one-off
events. Uses the shared helpers in src.events and src.event_sources."""
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .event_sources import _clock, _day, page_lines, to_local
from .events import LeagueSchedules

TZ = "America/Toronto"
CITY = "Toronto"
BBOX = ((43.58, 43.86), (-79.64, -79.11))
START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")

# --- Bike Share Toronto stations -----------------------------------------------------------------

RIDERSHIP_URL = ("https://opendata.toronto.ca/toronto.parking.authority/bike-share-toronto-ridership-data/"
                 "bikeshare-ridership-{year}.zip")
GBFS_STATIONS = "https://tor.publicbikesystem.net/customer/gbfs/v2/en/station_information"


def _read_csv_any(f):
    raw = f.read()
    for enc in ("utf-8", "cp1252"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str)
        except UnicodeDecodeError:
            continue
    raise ValueError("unreadable file")


def bikeshare_stations(raw_dir, out_path, years=(2023, 2024)):
    """Station table from the Bike Share Toronto ridership files: id, name, first and last month with a trip, trip ends.

    The trip files have no coordinates, so locations come from the station feed (GBFS). Stations that have since been
    removed are matched by name where possible; the rest have no location and are left out of the coverage counts.
    """
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for year in years:
        path = raw_dir / f"bikeshare-ridership-{year}.zip"
        if not path.exists():
            r = requests.get(RIDERSHIP_URL.format(year=year), timeout=1200)
            r.raise_for_status()
            path.write_bytes(r.content)
        z = zipfile.ZipFile(path)
        for name in (n for n in z.namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n):
            d = _read_csv_any(z.open(name))
            d.columns = [re.sub(r"[\s_]+", " ", c).strip().lower() for c in d.columns]
            t = pd.to_datetime(d["start time"], format="mixed", dayfirst=False, errors="coerce")
            for end in ("start", "end"):
                x = pd.DataFrame({"station_id": d[f"{end} station id"].str.replace(r"\.0$", "", regex=True),
                                  "name": d[f"{end} station name"], "month": t.dt.strftime("%Y%m")}).dropna()
                parts.append(x)
    a = pd.concat(parts, ignore_index=True)
    st = (a.groupby("station_id").agg(name=("name", lambda s: s.value_counts().index[0]), first_month=("month", "min"),
                                      last_month=("month", "max"), n_trip_ends=("month", "size")).reset_index())
    feed_path = raw_dir / "station_information.json"
    if not feed_path.exists():
        feed_path.write_text(requests.get(GBFS_STATIONS, timeout=60).text)
    feed = pd.DataFrame(json.loads(feed_path.read_text())["data"]["stations"])[["station_id", "name", "lat", "lon"]]
    feed["station_id"] = feed["station_id"].astype(str)
    st = st.merge(feed[["station_id", "lat", "lon"]], on="station_id", how="left")
    by_name = feed.assign(key=feed["name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)).drop_duplicates("key")
    missing = st["lat"].isna()
    key = st.loc[missing, "name"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    st.loc[missing, ["lat", "lon"]] = key.map(by_name.set_index("key")[["lat", "lon"]].to_dict("index")).apply(
        lambda v: pd.Series(v) if isinstance(v, dict) else pd.Series({"lat": np.nan, "lon": np.nan})).to_numpy()
    st = st.rename(columns={"lon": "lng"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st.to_parquet(out_path, index=False)
    return st


# --- Venues --------------------------------------------------------------------------------------

# Candidate venues (capacity above ~1,500) and outdoor event sites. "borough" holds the neighbourhood.
CANDIDATE_VENUES = pd.DataFrame([
    ("Scotiabank Arena", "arena", "South Core", 43.6435, -79.3791),
    ("Rogers Centre", "stadium", "Entertainment District", 43.6414, -79.3894),
    ("BMO Field", "stadium", "Exhibition Place", 43.6332, -79.4186),
    ("Coca-Cola Coliseum", "arena", "Exhibition Place", 43.6363, -79.4152),
    ("Enercare Centre", "convention centre", "Exhibition Place", 43.6338, -79.4141),
    ("Exhibition Place", "fair grounds", "Exhibition Place", 43.6334, -79.4179),
    ("Metro Toronto Convention Centre", "convention centre", "Entertainment District", 43.6430, -79.3870),
    ("Budweiser Stage", "amphitheatre", "Ontario Place", 43.6293, -79.4153),
    ("Massey Hall", "concert hall", "Downtown Yonge", 43.6542, -79.3787),
    ("Roy Thomson Hall", "concert hall", "Entertainment District", 43.6466, -79.3863),
    ("Meridian Hall", "theatre", "St. Lawrence", 43.6467, -79.3760),
    ("Princess of Wales Theatre", "theatre", "Entertainment District", 43.6470, -79.3893),
    ("Ed Mirvish Theatre", "theatre", "Downtown Yonge", 43.6556, -79.3803),
    ("History", "music venue", "The Beaches", 43.6650, -79.3196),
    ("Rebel", "music venue", "Port Lands", 43.6407, -79.3546),
    ("Nathan Phillips Square", "public square", "Downtown", 43.6526, -79.3838),
    ("Yonge-Dundas Square", "public square", "Downtown Yonge", 43.6561, -79.3802),
    ("Harbourfront Centre", "waterfront", "Harbourfront", 43.6387, -79.3817),
    ("Woodbine Park", "festival grounds", "The Beaches", 43.6633, -79.3150),
    ("Fort York (Garrison Common)", "festival grounds", "Fort York", 43.6375, -79.4064),
    ("Ashbridges Bay Park", "park", "The Beaches", 43.6625, -79.3105),
], columns=["venue", "kind", "borough", "lat", "lng"]).set_index("venue")
RADIUS_M = 750  # as for Chicago; at 500 m BMO Field (Toronto FC, Argonauts) has only 2 stations

# --- League schedules ----------------------------------------------------------------------------

SPORTS_SOURCES = {
    "MLB": ("MLB Stats API", lambda r: f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&gamePk={r.event_id.split('-', 1)[1]}"),
    "NHL": ("NHL API", lambda r: f"https://api-web.nhle.com/v1/club-schedule-season/TOR/{r.season}"),
    "NBA": ("NBA schedule feed", lambda r: f"https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{r.season}/league/00_full_schedule.json"),
    "MLS": ("ESPN API (MLS schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/soccer/usa.1/teams/7318/schedule?season={r.season}"),
    "CFL": ("ESPN API (CFL schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/football/cfl/teams/85/schedule?season={r.season}"),
}


def league_games(venues):
    """Home games of the Toronto pro teams at the given venues (scheduled facts only)."""
    s = LeagueSchedules(venues, tz=TZ)
    games = pd.DataFrame(
        s.mlb(team_id=141)                                           # Blue Jays
        + s.nhl(team="TOR", country="CA")                            # Maple Leafs (Canadian national TV)
        + s.nba("NBA", teams=("TOR",), seasons=(2022, 2023, 2024))   # Raptors
        + s.mls(team_id=7318)                                        # Toronto FC
        + cfl_games(venues)                                          # Argonauts
    )
    return games.drop_duplicates("event_id").reset_index(drop=True)


WIKI_SEASON = "https://en.wikipedia.org/api/rest_v1/page/html/{year}_Toronto_Argonauts_season"


def cfl_games(venues, years=(2023, 2024)):
    """Argonauts home games from the Wikipedia season pages (ESPN has no CFL data).

    Only the schedule columns are read (date, kickoff, opponent, TV, venue); scores, records and attendance are
    dropped before anything else is done with the table.
    """
    from .events import clean_broadcasts
    session = requests.Session()
    session.headers["User-Agent"] = "university-research-project (event data)"
    rows = []
    for year in years:
        html = session.get(WIKI_SEASON.format(year=year), timeout=60).text
        for t in pd.read_html(io.StringIO(html)):
            cols = [c[0] if isinstance(c, tuple) else c for c in t.columns]
            if "Kickoff" not in cols or "Venue" not in cols:
                continue
            t.columns = cols
            t = t.loc[:, ~pd.Index(cols).duplicated()][[c for c in ("Week", "Game", "Date", "Kickoff", "Opponent", "TV", "Venue") if c in cols]]
            post = not t["Game"].astype(str).str.fullmatch(r"\d+|Bye|nan").all()
            for r in t.itertuples(index=False):
                if r.Venue not in venues or "Bye" in str(r.Date) or not isinstance(r.Kickoff, str):
                    continue
                day = re.sub(r"Sept\b", "Sep", str(r.Date).split(", ", 1)[1])
                clock = re.search(r"(\d{1,2}:\d\d)\s*([ap])\.?\s*m", r.Kickoff)
                if not clock:
                    continue
                start = pd.Timestamp(f"{day} {year} {clock[1]} {clock[2].upper()}M")
                opponent = re.sub(r"^(?:vs\.|at)\s+", "", str(r.Opponent)).strip()
                stage = "postseason" if post else ("preseason" if str(r.Week).startswith("P") else "regular")
                tv = [x.strip() for x in str(getattr(r, "TV", "")).split("/") if x.strip() and x.strip() != "nan"]
                rows.append(dict(event_id=f"CFL-{start:%Y%m%d}", league="CFL", season=str(year), stage=stage,
                                 round=str(r.Game) if post else None, game_number=None, home_team="Toronto Argonauts",
                                 away_team=opponent, venue=r.Venue, start_time=start, national_tv=clean_broadcasts(tv)))
    return rows


# --- Archived venue pages ------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                       "September", "October", "November", "December"], start=1)}
_MONTHS.update({m[:3]: i for m, i in list(_MONTHS.items())})
_MONTHS["Sept"] = 9


def parse_event_starts(raw, venue, seen):
    """Event calendars on the arena/stadium site template used by Scotiabank Arena, Coca-Cola Coliseum, BMO Field
    and History: a date, the title, any supporting acts, then "Event Starts" and the time.

    Dates come as "Weekday /, Month, DD, , YYYY" or "DD, Mon., YYYY" or (BMO Field) "Mon, DD, at H:MM PM" without a
    year, which is then taken from the archived copy's date.
    """
    lines = page_lines(raw)
    rows = []
    for k in range(len(lines) - 4):
        a, b, c = lines[k], lines[k + 1], lines[k + 2]
        if a in _MONTHS and b.isdigit() and re.match(r"^, \d{4}$", c):
            year, month, day, at = int(c[2:]), _MONTHS[a], int(b), k + 3
        elif a.isdigit() and b.rstrip(".") in _MONTHS and re.match(r"^\d{4}$", c):
            year, month, day, at = int(c), _MONTHS[b.rstrip(".")], int(a), k + 3
        elif a in _MONTHS and b.isdigit() and re.match(r"^at\s+\d{1,2}:\d\d [AP]M$", c):
            month, day, at = _MONTHS[a], int(b), k + 3
            year = seen.year + (1 if month < seen.month - 1 else 0)
        else:
            continue
        stop = next((j for j in range(at + 1, min(at + 8, len(lines))) if lines[j] == "Event Starts"), None)
        clock = lines[stop + 1] if stop is not None and re.match(r"^\d{1,2}:\d\d [AP]M$", lines[stop + 1]) else None
        names = lines[at:stop] if stop is not None else lines[at:at + 1]
        if len(names) > 1 and re.search(PROMOTERS, names[0]):  # a promoter line comes before the headliner
            names = names[1:]
        title, support = names[0], " / ".join(names[1:])
        try:
            start = pd.Timestamp(year=year, month=month, day=day)
        except ValueError:
            continue
        if clock:
            start = pd.Timestamp(f"{start:%Y-%m-%d} {clock}")
        rows.append(dict(venue=venue, title=title, subtitle=support, start_time=start, genre="", categories="",
                         on_sale=pd.NaT, status="", doors="", time_known=clock is not None))
    return rows


PROMOTERS = r"(?i)\b(?:presents?|live nation|collective concerts|embrace|promotions?|productions?|entertainment)\b"
VENUE_PAGES = [  # (page, read every n days, venue)
    ("www.scotiabankarena.com/events", None, "Scotiabank Arena"),
    ("www.coca-colacoliseum.com/events", None, "Coca-Cola Coliseum"),
    ("www.bmofield.com/events", None, "BMO Field"),
    ("www.historytoronto.com/", 5, "History"),
]
VENUE_SHORT = {"Scotiabank Arena": "scotiabank", "Coca-Cola Coliseum": "coliseum", "BMO Field": "bmo", "History": "history"}
TEAM_GAMES = r"Raptors|Maple Leafs|Blue Jays|Toronto FC|Argonauts|Marlies"
TEAM_TITLES = r"Maple Leafs|\bToronto Raptors\b|^Raptors vs|Argonauts|\bArgos\b|Marlies|\bToronto FC\b"


def venue_listings(wb):
    """Every performance listed on every archived copy of the Toronto venue pages."""
    rows = []
    for url, every, venue in VENUE_PAGES:
        for s in wb.snapshots(url, every_days=every).itertuples():
            rows += [dict(r, seen=s.seen, snapshot=wb.link(s.timestamp, s.url), page=url)
                     for r in parse_event_starts(wb.get(s.timestamp, s.url), venue, s.seen)]
    df = pd.DataFrame(rows)
    df["price_min"] = df["price_max"] = np.nan
    df["seen"] = df["seen"].dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)
    return df


# --- One-off events, checked by hand ------------------------------------------------------------

def _row(event_id, category, subcategory, title, venue, start, end, end_basis, known_by, known_basis, text, source,
         url, location_type="area", **extra):
    return dict(event_id=event_id, category=category, subcategory=subcategory, title=title, venue=venue,
                location_type=location_type, start_time=start, expected_end_time=end, end_time_basis=end_basis,
                known_by=known_by, known_by_basis=known_basis, text=text, source_name=source, source_url=url, **extra)


def _days_before(day, n):
    return f"{pd.Timestamp(day) - pd.Timedelta(days=n):%Y-%m-%d} 00:00"


CURATED_EVENTS = []

# Fireworks with a fixed start and a short show: New Year's Eve over the inner harbour, Victoria Day and Canada Day
# at Ashbridges Bay Park
for d0, d1, minutes, src, url in (
        ("2023-12-31", "2024-01-01", 10, "City of Toronto",
         "https://www.toronto.ca/news/city-of-torontos-new-years-eve-celebrations-return-to-the-waterfront-with-fireworks-and-pop-up-performances"),
        ("2024-12-31", "2025-01-01", 10, "CBC News", "https://www.cbc.ca/1.7420076")):
    CURATED_EVENTS.append(_row(
        f"other-{d0.replace('-', '')}-nye-fireworks", "other", "fireworks", "New Year's Eve fireworks (waterfront)",
        "Harbourfront Centre", f"{d0} 23:30", f"{d1} 00:{minutes:02d}",
        f"fireworks at midnight; the show lasts about {minutes} minutes", _days_before(d0, 7),
        "annual city show on December 31; 7 days before as a conservative bound",
        f"New Year's Eve in Toronto: a free {minutes}-minute high-altitude fireworks show at midnight over the inner "
        f"harbour, best seen from the waterfront around Harbourfront Centre. {_day(pd.Timestamp(d0))}.", src, url))
for day, title, sub_src, url in (
        ("2023-05-22", "Victoria Day fireworks", "Global News",
         "https://globalnews.ca/tag/toronto-victoria-day-fireworks"),
        ("2024-05-20", "Victoria Day fireworks", "Global News",
         "https://globalnews.ca/news/10500251/toronto-victoria-day-fireworks-2024"),
        ("2023-07-01", "Canada Day fireworks", "Beach Metro Community News",
         "https://beachmetro.com/2023/07/01/canada-day-2023-fireworks-display-at-ashbridges-bay-set-for-night-of-saturday-july-1/"),
        ("2024-07-01", "Canada Day fireworks", "City of Toronto",
         "https://www.toronto.ca/news/city-of-toronto-celebrates-canada-day-with-local-love-fireworks-and-free-festivities/")):
    canada = title.startswith("Canada")
    CURATED_EVENTS.append(_row(
        f"other-{day.replace('-', '')}-ashbridges-fireworks", "other", "fireworks", title, "Ashbridges Bay Park",
        f"{day} 21:30", f"{day} 22:15",
        "fireworks at 10 PM; the show lasts about 14 minutes" if canada else "fireworks at 10 PM; city shows last about 15 minutes",
        _days_before(day, 7), "annual city show on the holiday; 7 days before as a conservative bound",
        f"The City of Toronto's {title} at Ashbridges Bay Park, "
        f"1561 Lake Shore Blvd. E, starting at 10:00 PM. {_day(pd.Timestamp(day))}.", sub_src, url))

# Daily hours published by the organisers: Canadian International AutoShow (Metro Toronto Convention Centre) and the
# CNE (Exhibition Place). (id stem, category, subcategory, title, venue, description, span, days, source, url)
AUTO23, AUTO24 = ("AutoTrader.ca", "https://editorialsui.autotrader.ca/editorial/20230216/top-8-things-to-see-at-the-2023-canadian-international-auto-show-in-toronto"), \
                 ("Canadian International AutoShow", "https://autoshow.ca/info/")
_SCHEDULES = [
    ("autoshow", "convention", "auto show", "Canadian International AutoShow", "Metro Toronto Convention Centre",
     "Canada's largest auto show", "February 17-26, 2023",
     [("2023-02-17", "12:00", "22:00")] + [(f"2023-02-{d}", "10:30", "22:00") for d in range(18, 26)], *AUTO23),
    ("autoshow", "convention", "auto show", "Canadian International AutoShow", "Metro Toronto Convention Centre",
     "Canada's largest auto show", "February 16-25, 2024",
     [("2024-02-16", "12:00", "22:00")] + [(f"2024-02-{d}", "10:30", "22:00") for d in range(17, 25)]
     + [("2024-02-25", "10:30", "18:00")], *AUTO24),
    ("cne", "festival", "fair", "Canadian National Exhibition (CNE)", "Exhibition Place",
     "the annual fair at Exhibition Place, with rides, food, shows and the air show", "August 16-September 2, 2024",
     [(f"{d:%Y-%m-%d}", "10:00", "24:00") for d in pd.date_range("2024-08-16", "2024-09-01")] + [("2024-09-02", "10:00", "21:00")],
     "CNE 2024 event guide", "https://theex.com/wp-content/uploads/2024/08/CNE2024_EVENTGUIDE_DL.pdf"),
]
for stem, cat, sub, title, venue, desc, span, days, src, url in _SCHEDULES:
    for k, (day, t0, t1) in enumerate(days):
        start = pd.Timestamp(f"{day} {t0}")
        end = pd.Timestamp(day) + pd.Timedelta(hours=int(t1[:2]), minutes=int(t1[3:]))
        CURATED_EVENTS.append(_row(
            f"{cat}-{day.replace('-', '')}-{stem}", cat, sub, title, venue, start, end,
            f"published closing time ({_clock(start)} to {_clock(end)}; {src})", _days_before(days[0][0], 30),
            "dates and daily hours published by the organiser; 30 days before the first day as a conservative bound",
            f"{title}, {desc}, at {venue}, Toronto ({span}). Day {k + 1} of {len(days)}: {_day(start)}, open "
            f"{_clock(start)} to {_clock(end)}.", src, url, location_type="venue" if cat == "convention" else "area"))

# Large events kept in the full table only (no reliable end time)
CURATED_EVENTS += [
    _row("convention-20230226-autoshow", "convention", "auto show", "Canadian International AutoShow",
         "Metro Toronto Convention Centre", "2023-02-26 10:30", "2023-02-26 18:00",
         "closing-day hours not confirmed (assumed 10:30 AM to 6 PM, as in 2024)", _days_before("2023-02-17", 30),
         "dates published by the organiser; 30 days before the first day as a conservative bound",
         "Canadian International AutoShow, Canada's largest auto show, at the Metro Toronto Convention Centre, Toronto "
         "(February 17-26, 2023). Closing day: Sunday, February 26, 2023.", *AUTO23, location_type="venue"),
] + [
    _row("other-20231125-cavalcade", "other", "holiday festival", "Cavalcade of Lights", "Nathan Phillips Square",
         "2023-11-25 15:00", "2023-11-25 23:00", "published hours (3 PM to 11 PM)", _days_before("2023-11-25", 7),
         "date announced by the city; 7 days before as a conservative bound",
         "Cavalcade of Lights at Nathan Phillips Square: performances from 3 PM, the Christmas tree lit at 6:30 PM, "
         "skating until 11 PM. Saturday, November 25, 2023.", "City of Toronto",
         "https://www.toronto.ca/news/cavalcade-of-lights-festivities-begin-tomorrow-at-nathan-phillips-square/"),
    _row("other-20241130-cavalcade", "other", "holiday festival", "Cavalcade of Lights", "Nathan Phillips Square",
         "2024-11-30 18:00", "2024-11-30 21:00", "typical hours around the 6:40 PM lighting", _days_before("2024-11-30", 7),
         "date announced by the city; 7 days before as a conservative bound",
         "Cavalcade of Lights at Nathan Phillips Square: performances and the Christmas tree lit at 6:40 PM. "
         "Saturday, November 30, 2024.", "City of Toronto",
         "https://www.toronto.ca/news/cavalcade-of-lights-kicks-off-tomorrow-at-nathan-phillips-square/"),
] + [
    _row(f"concert-{d}-taylor-swift", "concert", "pop", "Taylor Swift: The Eras Tour", "Rogers Centre",
         f"{d} 18:45", f"{d} 22:15", "typical duration (210 min)", "2024-10-01 00:00",
         "tour dates announced in 2023; 30 days before the first show as a conservative bound",
         f"Concert at Rogers Centre, Entertainment District, Toronto: Taylor Swift, The Eras Tour (six shows, "
         f"November 14-23, 2024). {_day(pd.Timestamp(d))}; gates 4:30 PM, show 6:45 PM.", "City of Toronto",
         "https://www.toronto.ca/news/taylor-swift-the-eras-tour-torontos-version/", location_type="venue")
    for d in ("2024-11-14", "2024-11-15", "2024-11-16", "2024-11-21", "2024-11-22", "2024-11-23")
] + [
    _row("parade-20241124-santa-claus", "parade", "parade", "The Original Santa Claus Parade", "Toronto streets",
         "2024-11-24 12:30", "2024-11-24 16:30", "typical length (4 hours)", _days_before("2024-11-24", 30),
         "annual parade date announced months ahead; 30 days before as a conservative bound",
         "The Original Santa Claus Parade, from Bloor St. and Christie St. east along Bloor and south to St. Lawrence "
         "Market, Toronto. Sunday, November 24, 2024, starting at 12:30 PM.", "CTV News",
         "https://toronto.ctvnews.ca/santa-claus-parade-coming-to-toronto-on-nov-24-1.7092905",
         location_type="route", district="Annex", lat=43.6644, lng=-79.4183),
    _row("parade-20240630-pride", "parade", "parade", "Pride Toronto Parade", "Toronto streets",
         "2024-06-30 14:00", "2024-06-30 18:00", "typical hours (2 PM to 6 PM)", _days_before("2024-06-30", 30),
         "annual parade on the last Sunday of June; 30 days before as a conservative bound",
         "Pride Toronto Parade, from Bloor and Church Streets along Yonge Street to Nathan Phillips Square, Toronto. "
         "Sunday, June 30, 2024.", "CTV News",
         "https://toronto.ctvnews.ca/peace-love-unity-and-respect-thousands-celebrate-pride-in-downtown-toronto-1.6946727",
         location_type="route", district="Church-Wellesley", lat=43.6710, lng=-79.3812),
] + [
    _row(f"parade-{d.replace('-', '')}-caribbean-carnival", "parade", "parade", "Toronto Caribbean Carnival Grand Parade",
         "Exhibition Place", f"{d} 08:00", f"{d} 20:00", basis, _days_before(d, 30),
         "annual parade on the first Saturday of August; 30 days before as a conservative bound",
         f"Toronto Caribbean Carnival Grand Parade, from Exhibition Place west along Lake Shore Boulevard West and back. "
         f"{_day(pd.Timestamp(d))}, from 8:00 AM.", src, url, location_type="route")
    for d, basis, src, url in (
        ("2023-08-05", "typical hours (8 AM to 8 PM, as published for 2024)", "CTV News",
         "https://toronto.ctvnews.ca/toronto-caribbean-carnival-grand-parade-road-closures-1.6505856"),
        ("2024-08-03", "published hours (8 AM to 8 PM)", "Toronto Caribbean Carnival",
         "https://www.caribanatoronto.com/event/caribanaparade"))
] + [
    _row(f"race-{d.replace('-', '')}-waterfront-marathon", "race", "marathon", "TCS Toronto Waterfront Marathon",
         "Toronto streets", f"{d} {t}", f"{d} 15:00", "typical course time (about 6 hours)", _days_before(d, 30),
         "annual race date announced a year ahead; 30 days before as a conservative bound",
         f"TCS Toronto Waterfront Marathon and half marathon, starting on University Avenue and finishing at Nathan "
         f"Phillips Square, Toronto. {_day(pd.Timestamp(d))}, start {_clock(pd.Timestamp(d + ' ' + t))}.", src, url,
         location_type="route", district="Downtown", lat=43.6510, lng=-79.3870)
    for d, t, src, url in (("2023-10-15", "08:45", "Race Roster",
                            "https://raceroster.com/events/2023/65909/2023-tcs-toronto-waterfront-marathon"),
                           ("2024-10-20", "08:15", "TCS Toronto Waterfront Marathon",
                            "https://torontowaterfrontmarathon.com/?p=8036"))
]
STREET_VENUES = ["Toronto streets"]
