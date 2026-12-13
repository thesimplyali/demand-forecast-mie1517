"""Event sources beyond league schedules: archived venue calendars and city street-event permits.

Venue calendars are read from Wayback Machine copies saved *before* each event, so every event comes with
evidence that it was public by that date. Street events come from the city's permit records.
"""
import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TZ = "America/New_York"


# --- Wayback Machine ---------------------------------------------------------------------------

class Wayback:
    """Lists and downloads archived copies of a page, caching each download on disk."""

    CDX = "https://web.archive.org/cdx/search/cdx"

    def __init__(self, cache_dir, pause=1.5):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.pause = pause
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "university-research-project (event data)"

    def _request(self, endpoint, **params):
        for attempt in range(6):
            try:
                r = self.session.get(endpoint, params=params, timeout=120)
                if r.status_code == 200:
                    time.sleep(self.pause)
                    return r
                if r.status_code == 404:
                    return None
            except requests.RequestException:
                pass
            time.sleep(min(30 * 2 ** attempt, 300))
        return None

    def snapshots(self, url, start="20220601", end="20241231", every_days=None, prefix=False):
        """Archived copies of `url` (or of every page under it when `prefix`), one row per copy.

        With `prefix`, only the first copy of each page is kept. `every_days` thins the copies of a single page.
        """
        params = dict(url=url + ("*" if prefix else ""), output="json", filter="statuscode:200",
                      collapse="urlkey" if prefix else "timestamp:8", **{"from": start, "to": end})
        path = self.cache / ("cdx_" + hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest() + ".csv")
        if path.exists():
            df = pd.read_csv(path, dtype=str)
        else:
            r = self._request(self.CDX, **params)
            rows = r.json()[1:] if r is not None and r.text.strip() else []
            df = pd.DataFrame([(x[1], x[2]) for x in rows], columns=["timestamp", "url"])
            if r is not None:
                df.to_csv(path, index=False)
        df["seen"] = pd.to_datetime(df["timestamp"], format="%Y%m%d%H%M%S")
        if every_days and len(df):
            keep, last = [], None
            for t in df["seen"]:
                keep.append(last is None or (t - last).days >= every_days)
                last = t if keep[-1] else last
            df = df[keep]
        return df.reset_index(drop=True)

    def get(self, timestamp, url):
        """Raw HTML of one archived copy (cached)."""
        path = self.cache / (hashlib.sha1(f"{timestamp} {url}".encode()).hexdigest() + ".html")
        if path.exists():
            return path.read_text(encoding="utf-8", errors="ignore")
        r = self._request(f"https://web.archive.org/web/{timestamp}id_/{url}")
        text = r.text if r is not None else ""
        path.write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def link(timestamp, url):
        return f"https://web.archive.org/web/{timestamp}/{url}"


def page_lines(raw):
    """Visible text of an HTML page, one line per text node."""
    raw = re.sub(r"<script.*?</script>|<style.*?</style>", "", raw, flags=re.S)
    text = html.unescape(re.sub(r"<[^>]+>", "\n", raw))
    return [line.strip() for line in text.split("\n") if line.strip()]


def to_local(ts, tz=TZ):
    """ISO time with a UTC offset -> local time in `tz` without a time zone."""
    return pd.Timestamp(ts).tz_convert(tz).tz_localize(None)


# --- Venue calendar parsers (one row per performance seen on one archived copy) -----------------

def _names(x):
    """A name, or a list of names or {name: ...} items, as one comma-separated string."""
    if isinstance(x, dict):
        return str(x.get("name") or "")
    if isinstance(x, list):
        return ", ".join(n for n in (_names(v) for v in x) if n)
    return str(x or "")


def parse_msg(raw, tz=TZ):
    """MSG Entertainment venue pages (Madison Square Garden, Radio City, Beacon Theatre): the APP_STATE JSON."""
    m = re.search(r"window\.APP_STATE=(\{.*?\});?</script>", raw, re.S)
    if not m:
        return []
    found = []

    def walk(o):
        if isinstance(o, dict):
            if "event_detail" in o and "name" in o:
                found.append(o)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(json.loads(m.group(1)))
    rows = []
    for e in found:
        venue = (e.get("venue") or {}).get("name")
        sale = e.get("on_sale_date") if isinstance(e.get("on_sale_date"), dict) else {}
        sale_starts = [(sale.get("public") or {}).get("startDateTime")] + [p.get("startDateTime") for p in sale.get("presales") or []]
        sale_starts = [to_local(s, tz) for s in sale_starts if s]
        categories = [c.get("name") for c in e.get("category") or [] if isinstance(c, dict)]
        price = e.get("price") if isinstance(e.get("price"), dict) else {}
        for d in e["event_detail"]:
            if not d.get("startDateTime"):
                continue
            local = to_local(d["startDateTime"], tz)
            if local.hour == 0 and local.minute == 0 or local.time() == pd.Timestamp("23:59:59").time():
                continue  # placeholder times
            rows.append(dict(venue=venue, title=e["name"].strip(), subtitle=(d.get("sub_title") or e.get("sub_title") or "").strip(),
                             start_time=to_local(d["startDateTime"], tz), genre=_names(e.get("sub_category")),
                             categories=", ".join(c for c in categories if c and "Chase" not in c and "Presale" not in c),
                             on_sale=min(sale_starts) if sale_starts else pd.NaT,
                             price_min=price.get("min"), price_max=price.get("max"),
                             status=d.get("status") or e.get("status") or "", sales_status=e.get("sales_status") or "",
                             doors=d.get("doors_open_time") or ""))
    return rows


def parse_terminal5(raw):
    """Terminal 5 home page: schema.org Event microdata, plus age limit, doors and on-sale date in the text.

    From 2024 the page also recommends shows at other venues; only shows located at Terminal 5 are kept.
    startDate is the show time ("Doors 7:00 PM, Show: 8:00 PM").
    """
    rows = []
    for block in raw.split('itemtype="http://schema.org/Event"')[1:]:
        start = re.search(r'itemprop="startDate" content="([^"]+)"', block)
        name = re.search(r'itemprop="name">([^<]+)<', block)
        place = re.search(r'itemprop="location".*?itemprop="name" content="([^"]*)"', block, re.S)
        if not (start and name) or (place and html.unescape(place.group(1)).strip() != "Terminal 5"):
            continue
        text = " ".join(page_lines(block[:6000]))
        doors = re.search(r"Doors (\d{1,2}:\d\d [AP]M)", text)
        on_sale = re.search(r"On sale: \w+, (\w+ \d+, \d{4})", text)
        age = re.search(r"(All Ages|\d\d & Over)", text)
        support = re.search(r'itemprop="performer" content="">\s*([^<]*?)\s*<', block)
        rows.append(dict(venue="Terminal 5", title=html.unescape(name.group(1)).strip(),
                         subtitle=html.unescape(support.group(1)).strip() if support else "",
                         start_time=pd.Timestamp(start.group(1)), genre="", categories="concert",
                         on_sale=pd.Timestamp(on_sale.group(1)) if on_sale else pd.NaT,
                         status="", doors=doors.group(1) if doors else "", age=age.group(1) if age else ""))
    return rows


MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], start=1)}


def parse_barclays_detail(raw):
    """One Barclays Center event page: title, date, time, on-sale date and the event description."""
    lines = page_lines(raw)
    try:
        i = lines.index("Date")
    except ValueError:
        return []
    month, day, year = lines[i + 1], lines[i + 2], re.sub(r"\D", "", lines[i + 3])
    clock = lines[i + 4] if re.match(r"\d{1,2}:\d\d\s?[AP]M", lines[i + 4]) else None
    if month not in MONTHS or not year or not day.isdigit():
        return []
    crumb = [l[2:].strip() for l in lines[:i] if l.startswith("> ") and len(l) > 2]
    title = crumb[-1] if crumb else lines[i - 1]
    if title.endswith("…"):  # the breadcrumb shortens long titles
        title = next((l for l in lines[:i] if l.startswith(title[:-1]) and len(l) > len(title)), title[:-1])
    start = pd.Timestamp(f"{year}-{MONTHS[month]:02d}-{int(day):02d} {clock or '00:00'}")
    on_sale = pd.NaT
    if "On Sale" in lines[i:i + 12]:
        m = re.match(r"(\w+) (\d{1,2}) at (\d{1,2})(?::(\d\d))?\s*([AP]M)", lines[lines.index("On Sale", i) + 1])
        if m and m[1] in MONTHS:
            y = start.year - (1 if MONTHS[m[1]] > start.month else 0)
            on_sale = pd.Timestamp(f"{y}-{MONTHS[m[1]]:02d}-{int(m[2]):02d} {m[3]}:{m[4] or '00'} {m[5]}")
    doors = ""
    if "Doors" in lines[i:i + 14]:
        d = lines[lines.index("Doors", i) + 1]
        doors = d if re.match(r"\d{1,2}(?::\d\d)?\s?[AP]M$", d) else ""
    info = ""
    if "Event Information" in lines:
        j = lines.index("Event Information")
        stop = next((k for k in range(j + 1, len(lines)) if lines[k] in ("Buy Tickets", "Claim Tickets", "VIEW MORE",
                                                                        "SHARE THIS EVENT")), j + 1)
        info = " ".join(lines[j + 1:stop])
    cancelled = any(re.search(r"\b(?:cancel+ed|postponed)\b", l, re.I) for l in lines[max(0, i - 6):i + 12])
    title = re.sub(r"\s*\|\s*Barclays Center\s*$", "", title)
    return [dict(venue="Barclays Center", title=title, subtitle="", start_time=start, genre="", categories="",
                 on_sale=on_sale, status="cancelled" if cancelled else "", doors=doors, time_known=clock is not None,
                 info=info)]


def parse_javits(raw, seen):
    """Javits Center events list: name, date range and description; one row per day."""
    lines = page_lines(raw)
    rows = []
    date_re = re.compile(r"^(\w{3}) (\d\d)(?: (\d{4}))? - (\w{3}) (\d\d) (\d{4})$|^(\w{3}) (\d\d) (\d{4})$")
    for k, line in enumerate(lines):
        m = date_re.match(line)
        if not m or k == 0:
            continue
        if m.group(7):
            first = last = pd.Timestamp(f"{m.group(7)} {m.group(8)} {m.group(9)}")
        else:
            last = pd.Timestamp(f"{m.group(4)} {m.group(5)} {m.group(6)}")
            first = pd.Timestamp(f"{m.group(1)} {m.group(2)} {m.group(3) or m.group(6)}")
            if first > last:
                first = first - pd.DateOffset(years=1)
        stop = next((j for j in range(k + 1, min(k + 12, len(lines))) if lines[j].startswith("Navigate to Event")), k + 2)
        info = " ".join(lines[k + 1:stop])
        for day in pd.date_range(first, last, freq="D"):
            rows.append(dict(venue="Javits Center", title=lines[k - 1].strip(), subtitle="", start_time=day, genre="",
                             categories="convention", on_sale=pd.NaT, status="", doors="", time_known=False,
                             info=info, n_days=len(pd.date_range(first, last))))
    return rows


def parse_avant_gardner(raw, seen):
    """Avant Gardner listings (Brooklyn Mirage and its halls): date, room, title and, where shown, start time."""
    lines = page_lines(raw)
    rows = []
    month_abbr = {m[:3]: i for m, i in MONTHS.items()}
    rooms = ("The Brooklyn Mirage", "The Great Hall", "The Kings Hall", "Avant Gardner")
    for k in range(len(lines) - 8):
        if not (lines[k] in month_abbr and lines[k + 1].isdigit()):
            continue
        month, day = month_abbr[lines[k]], int(lines[k + 1])
        year = seen.year + (1 if month < seen.month - 1 else 0)
        clock = end_clock = None
        if lines[k + 2] == "Avant Gardner" and lines[k + 3] == "," and lines[k + 4] in rooms:  # events page
            room, title = lines[k + 4], lines[k + 5]
            m = re.match(r"\w+, (\w+) (\d{1,2}), (\d{4})$", lines[k + 6])
            if m and m[1] in MONTHS:
                year = int(m[3])
            if re.match(r"\d{1,2}:\d\d [AP]M$", lines[k + 7]):
                clock = lines[k + 7]
                if re.match(r"\d{1,2}:\d\d [AP]M$", lines[k + 8]):
                    end_clock = lines[k + 8]
            age = ""
        elif lines[k + 2] in rooms:  # shows page
            room = lines[k + 2]
            age = lines[k + 3] if lines[k + 3].endswith("+") else ""
            title = lines[k + 4] if age else lines[k + 3]
        else:
            continue
        sold_out = "SOLD OUT" in title.upper()
        title = re.sub(r"\s*-\s*SOLD OUT\s*$", "", title, flags=re.I).strip()
        start = pd.Timestamp(year=year, month=month, day=day)
        if clock:
            start = pd.Timestamp(f"{start:%Y-%m-%d} {clock}")
        rows.append(dict(venue="Brooklyn Mirage", room=room, title=title, subtitle="", start_time=start, genre="",
                         categories="concert", on_sale=pd.NaT, status="sold out" if sold_out else "", doors="",
                         time_known=clock is not None, end_clock=end_clock or "", age=age))
    return rows


# --- City event permits ------------------------------------------------------------------------

PERMITS_API = "https://data.cityofnewyork.us/resource/bkfu-528j.json"  # NYC Permitted Event Information - Historical
STREETS_API = "https://data.cityofnewyork.us/resource/inkn-q76z.json"  # NYC Street Centerline (CSCL)
PERMIT_TYPES = ["Parade", "Athletic Race / Tour", "Marathon", "Street Festival", "Open Street Event", "Street Event",
                "Special Event", "Rally"]


def _socrata(url, params, page=50000):
    rows, offset = [], 0
    while True:
        r = requests.get(url, params={**params, "$limit": page, "$offset": offset}, timeout=300)
        r.raise_for_status()
        rows += r.json()
        if len(r.json()) < page:
            return pd.DataFrame(rows)
        offset += page
        time.sleep(1)


def load_permits(path, start="2023-01-01", end="2024-12-31"):
    """Permitted events from NYC Open Data (downloaded once, then read from `path`)."""
    path = Path(path)
    if not path.exists():
        where = (f"start_date_time between '{start}T00:00:00' and '{end}T23:59:59' AND event_type in ("
                 + ",".join(f"'{t}'" for t in PERMIT_TYPES) + ")")
        path.parent.mkdir(parents=True, exist_ok=True)
        _socrata(PERMITS_API, {"$where": where, "$order": "event_id"}).to_parquet(path, index=False)
    df = pd.read_parquet(path)
    for col in ("start_date_time", "end_date_time"):
        df[col] = pd.to_datetime(df[col])
    return df


def load_streets(path):
    """Street centreline segments: street names, borough code and vertex list ([lng, lat] pairs)."""
    path = Path(path)
    if not path.exists():
        df = _socrata(STREETS_API, {"$select": "physicalid,full_street_name,stname_label,boroughcode,rw_type,the_geom",
                                    "$order": "objectid"})
        df["coords"] = df["the_geom"].map(lambda g: [p for line in g["coordinates"] for p in line] if isinstance(g, dict) else [])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.drop(columns="the_geom").to_parquet(path, index=False)
    return pd.read_parquet(path)


# --- Street geocoder: "MAIN between FROM and TO" -> two intersection points ----------------------

_WORDS = {"STREET": "ST", "STR": "ST", "AVENUE": "AVE", "AV": "AVE", "BOULEVARD": "BLVD", "BLVD": "BLVD",
          "PARKWAY": "PKWY", "PLACE": "PL", "ROAD": "RD", "DRIVE": "DR", "TERRACE": "TER", "COURT": "CT",
          "LANE": "LN", "SQUARE": "SQ", "CONCOURSE": "CONC", "PLAZA": "PLZ", "HIGHWAY": "HWY", "TURNPIKE": "TPKE",
          "EXPRESSWAY": "EXPY", "BRIDGE": "BRG", "CIRCLE": "CIR", "DOUGLAS": "DOUGLASS", "WEST": "W", "EAST": "E", "NORTH": "N", "SOUTH": "S",
          "SAINT": "ST", "MOUNT": "MT", "FORT": "FT", "JUNIOR": "JR", "LEX": "LEXINGTON",
          "FIRST": "1", "SECOND": "2", "THIRD": "3", "FOURTH": "4", "FIFTH": "5", "SIXTH": "6", "SEVENTH": "7",
          "EIGHTH": "8", "NINTH": "9", "TENTH": "10", "ELEVENTH": "11", "TWELFTH": "12"}
_DROP = {"THE", "OF"}
# Other names of the same street; the city's street file uses the names on the right.
STREET_ALIASES = {"6 AVE": ["AVE AMERICAS", "LENOX AVE"], "AVE AMERICAS": ["6 AVE"], "MALCOLM X BLVD": ["LENOX AVE"],
                  "7 AVE": ["ADAM CLAYTON POWELL JR BLVD"], "ACP BLVD": ["ADAM CLAYTON POWELL JR BLVD"],
                  "8 AVE": ["FREDERICK DOUGLASS BLVD"], "FDR DR": ["FRANKLIN D ROOSEVELT DR"],
                  "CPW": ["CENTRAL PARK W"], "CPS": ["CENTRAL PARK S"], "W 59 ST": ["CENTRAL PARK S"],
                  "CENTRAL PARK S": ["W 59 ST"], "W 125 ST": ["MARTIN LUTHER KING JR BLVD"], "MLK BLVD": ["W 125 ST"],
                  "W 110 ST": ["CATHEDRAL PKWY", "CENTRAL PARK N"], "VERRAZANO BRG": ["VERRAZZANO BRG"],
                  "QUEENSBORO BRG": ["ED KOCH QUEENSBORO BRG"], "FDR": ["FRANKLIN D ROOSEVELT DR"],
                  "ADAM CLAYTON POWELL BLVD": ["ADAM CLAYTON POWELL JR BLVD"],
                  "W SIDE HWY": ["W ST", "12 AVE", "JOE DIMAGGIO HWY"], "WSH": ["W ST", "12 AVE", "JOE DIMAGGIO HWY"]}
BOROUGH_CODES = {"Manhattan": "1", "Bronx": "2", "Brooklyn": "3", "Queens": "4", "Staten Island": "5"}


def street_key(name):
    """Normalised street name, so the permit spelling and the street file's spelling match."""
    s = re.sub(r"[.'’]", "", str(name).upper())
    s = re.sub(r"\b(\d+)(?:ST|ND|RD|TH)\b", r"\1", s)
    tokens = [_WORDS.get(t, t) for t in s.split() if t not in _DROP]
    return " ".join(tokens)


class StreetGeocoder:
    """Finds where two named streets meet, using the vertices of the city's street centreline."""

    def __init__(self, streets, max_gap_m=60):
        self.max_gap = max_gap_m
        self.vertices, self._cache = {}, {}
        rows = []
        for s in streets.itertuples(index=False):
            keys = {street_key(s.stname_label), street_key(s.full_street_name)} - {""}
            for key in keys:
                rows.append((key, s.boroughcode, s.coords))
        df = pd.DataFrame(rows, columns=["key", "boro", "coords"])
        for (key, boro), g in df.groupby(["key", "boro"]):
            ll = np.array([p for c in g.coords for p in c], dtype=float)  # [lng, lat]
            self.vertices[(key, boro)] = np.unique(np.round(ll, 6), axis=0)

    @staticmethod
    def _xy(ll):
        return np.c_[ll[:, 0] * 84_300.0, ll[:, 1] * 111_000.0]  # metres near 40.7 N

    def names(self, name):
        key = street_key(name)
        return list(dict.fromkeys([key] + STREET_ALIASES.get(key, [])))

    def crossings(self, a, b, boro):
        """Points where street a meets street b in one borough (lng, lat), with the gap in metres."""
        ck = (a, b, boro)
        if ck in self._cache:
            return self._cache[ck]
        out = []
        for ka in self.names(a):
            for kb in self.names(b):
                va, vb = self.vertices.get((ka, boro)), self.vertices.get((kb, boro))
                if va is None or vb is None:
                    continue
                xa, xb = self._xy(va), self._xy(vb)
                lo, hi = xa.min(0) - self.max_gap, xa.max(0) + self.max_gap
                keep = ((xb >= lo) & (xb <= hi)).all(1)
                xb, vb = xb[keep], vb[keep]
                if not len(xb):
                    continue
                for i in range(0, len(xa), 2000):
                    d = np.sqrt(((xa[i:i + 2000, None, :] - xb[None, :, :]) ** 2).sum(-1))
                    j = d.argmin(1)
                    gap = d[np.arange(len(j)), j]
                    for k in np.where(gap <= self.max_gap)[0]:
                        out.append((*((va[i + k] + vb[j[k]]) / 2), gap[k]))
        self._cache[ck] = out = np.array(out).reshape(-1, 3)
        return out

    def intersection(self, a, b, boroughs, near=None):
        """(lat, lng) where streets a and b meet; with several crossings, the one nearest `near` (lat, lng)."""
        for boro in boroughs:
            c = self.crossings(a, b, boro)
            if len(c):
                if (c[:, 2] <= 15).any():
                    c = c[c[:, 2] <= 15]
                if near is None:
                    best = c[c[:, 2].argmin()]
                else:
                    d = (c[:, 1] - near[0]) ** 2 + ((c[:, 0] - near[1]) * 0.76) ** 2
                    best = c[d.argmin()]
                return round(best[1], 6), round(best[0], 6)
        return None


_PART = re.compile(r"^(?P<main>.+?) between (?P<a>.+?) and (?P<b>.+)$")


def route_parts(location):
    """Split a permit location into (main street, from street, to street) parts; other parts are skipped."""
    out = []
    for part in re.split(r",\s+", location or ""):
        m = _PART.match(part.strip())
        if m:
            out.append((m["main"].strip(), m["a"].strip(), m["b"].strip()))
    return out


def geocode_route(geocoder, location, borough, max_part_km=5):
    """Route segments as rows (part, main, from, to, lat1, lng1, lat2, lng2); unplaced ends are NaN."""
    boros = [BOROUGH_CODES.get(borough)] + [c for c in BOROUGH_CODES.values() if c != BOROUGH_CODES.get(borough)]
    boros = [b for b in boros if b]
    rows, last = [], None
    for k, (main, a, b) in enumerate(route_parts(location)):
        p1 = geocoder.intersection(main, a, boros, near=last)
        p2 = geocoder.intersection(main, b, boros, near=p1 or last)
        if p1 is None and p2 is not None:
            p1 = geocoder.intersection(main, a, boros, near=p2)
        if p1 and p2 and np.hypot((p2[0] - p1[0]) * 111.0, (p2[1] - p1[1]) * 84.3) > max_part_km:
            p1 = p2 = None  # one block-to-block part this long means a wrong match
        last = p2 or p1 or last
        rows.append((k, main, a, b, *(p1 or (np.nan, np.nan)), *(p2 or (np.nan, np.nan))))
    return pd.DataFrame(rows, columns=["part", "main", "from", "to", "lat1", "lng1", "lat2", "lng2"])


def route_points(route, step_m=100):
    """Points every `step_m` metres along the placed route segments, as an (n, 2) array of lat, lng."""
    pts = []
    for r in route.dropna(subset=["lat1", "lat2"]).itertuples():
        n = max(int(np.hypot((r.lat2 - r.lat1) * 111_000, (r.lng2 - r.lng1) * 84_300) // step_m), 1)
        t = np.linspace(0, 1, n + 1)
        pts.append(np.c_[r.lat1 + t * (r.lat2 - r.lat1), r.lng1 + t * (r.lng2 - r.lng1)])
    ends = route[["lat1", "lng1"]].dropna().to_numpy().tolist() + route[["lat2", "lng2"]].dropna().to_numpy().tolist()
    if ends:
        pts.append(np.array(ends))
    return np.vstack(pts) if pts else np.empty((0, 2))


def route_length_km(route):
    r = route.dropna(subset=["lat1", "lat2"]).drop_duplicates(["lat1", "lng1", "lat2", "lng2"])
    return float(np.hypot((r.lat2 - r.lat1) * 111.0, (r.lng2 - r.lng1) * 84.3).sum())


def stations_near(points, stations, year, radius_m=500):
    """Stations active in `year` within `radius_m` of any of the points."""
    if not len(points):
        return 0
    st = stations[(stations["first_month"] <= f"{year}12") & (stations["last_month"] >= f"{year}01")]
    lat, lng = st["lat"].to_numpy(), st["lng"].to_numpy()
    near = np.zeros(len(st), bool)
    for i in range(0, len(points), 500):
        p = points[i:i + 500]
        d = np.hypot((lat[None] - p[:, :1]) * 111_000, (lng[None] - p[:, 1:]) * 84_300)
        near |= (d <= radius_m).any(0)
    return int(near.sum())


# --- Venue calendars from archived pages ---------------------------------------------------------

# (venue page, how often to read it, parser). Parsers return one row per listed performance.
VENUE_PAGES = [
    ("www.msg.com/madison-square-garden", 3, "msg"),
    ("www.msg.com/radio-city-music-hall", 3, "msg"),
    ("www.msg.com/beacon-theatre", 3, "msg"),
    ("www.terminal5nyc.com/", 3, "terminal5"),
    ("www.javitscenter.com/events", None, "javits"),
    ("javitscenter.com/events/", None, "javits"),
    ("www.avant-gardner.com/shows", None, "avant_gardner"),
    ("www.avant-gardner.com/events", None, "avant_gardner"),
    ("www.avant-gardner.com/", None, "avant_gardner"),
]
BARCLAYS_DETAIL = "www.barclayscenter.com/events/detail/"
BARCLAYS_TEAMS = r"^(?:brooklyn-nets|new-york-liberty|new-york-islanders)"  # games are in the sports table


def barclays_pages(wb):
    """First archived copy of each Barclays Center event page from 2022-2024 (team games left out)."""
    d = wb.snapshots(BARCLAYS_DETAIL, prefix=True)
    slug = d["url"].str.split("detail/").str[1].str.split("?").str[0].str.strip("/")
    old = (slug.str.contains(r"(?:19|20)(?:0\d|1\d|2[01]|25)\b|20(?:0\d|1\d|2[01]|25)\d{4}|2025")
           & ~slug.str.contains(r"202[234]"))
    games = slug.str.contains(BARCLAYS_TEAMS)
    return d[~old & ~games & ~d["url"].str.contains(r"\?")].drop_duplicates("url").reset_index(drop=True)


def venue_listings(wb):
    """Every performance listed on every archived venue page, with the time that copy was saved (`seen`)."""
    rows = []
    for url, every, parser in VENUE_PAGES:
        for s in wb.snapshots(url, every_days=every).itertuples():
            raw = wb.get(s.timestamp, s.url)
            if parser == "msg":
                found = parse_msg(raw)
            elif parser == "terminal5":
                found = parse_terminal5(raw)
            elif parser == "javits":
                found = parse_javits(raw, s.seen)
            else:
                found = parse_avant_gardner(raw, s.seen)
            rows += [dict(r, seen=s.seen, snapshot=wb.link(s.timestamp, s.url), page=url) for r in found]
    for s in barclays_pages(wb).itertuples():
        raw = wb.get(s.timestamp, s.url)
        rows += [dict(r, seen=s.seen, snapshot=wb.link(s.timestamp, s.url), page=s.url) for r in parse_barclays_detail(raw)]
    df = pd.DataFrame(rows)
    for col in ("price_min", "price_max"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["seen"] = df["seen"].dt.tz_localize("UTC").dt.tz_convert(TZ).dt.tz_localize(None)  # archive times are UTC
    return df


VENUE_SHORT = {"Madison Square Garden": "msg", "Radio City Music Hall": "rcmh", "Beacon Theatre": "beacon",
               "Terminal 5": "t5", "Barclays Center": "barclays", "Javits Center": "javits",
               "Brooklyn Mirage": "mirage"}
TEAM_GAMES = r"Knicks|Rangers|Liberty|\bNets\b|Islanders|\bNBA\b|\bNHL\b|WNBA"  # already in the sports table
CONVENTION_HOURS = (10, 17)   # typical trade-show hours when a listing gives only dates
SHOW_MINUTES = 180            # typical duration of a concert or show


def _norm_title(t):
    return re.sub(r"[^A-Z0-9]", "", str(t).upper())


def venue_events(listings, start="2023-01-01", end="2025-01-01", drop_venues=("The Chicago Theatre",),
                 team_games=None, team_titles=r"^(?:New York|Brooklyn) (?:Knicks|Rangers|Nets|Liberty)\b"):
    """One row per performance, built from the archived listings seen before it.

    known_by is the first archived copy listing the performance, or the ticket on-sale date when that is earlier and
    the listing is for that performance alone. The details come from the last copy saved before the performance.
    Left out: performances marked cancelled or postponed in any copy; dates dropped from a show that is still listed
    in later copies (moved or cancelled); date ranges over 10 days (these include set-up and take-down days).
    """
    L = listings.copy()
    L = L[~L["venue"].isin(list(drop_venues))]
    team_games = team_games or TEAM_GAMES
    L["room"] = np.where(L["venue"] == "The Theater at MSG", "The Theater at MSG", L.get("room", pd.Series("", index=L.index)).fillna(""))
    L["venue"] = L["venue"].replace({"The Theater at MSG": "Madison Square Garden"})
    L = L[(L["start_time"] >= start) & (L["start_time"] < end) & (L["seen"] < L["start_time"])]
    games = (L["genre"].fillna("").str.contains(team_games) | L["categories"].fillna("").str.contains(team_games)
             | L["title"].str.contains(team_titles))
    L = L[~games & (L["title"].str.strip().str.len() > 1) & ~(L.get("n_days", pd.Series(np.nan, index=L.index)) > 10)]
    L["title"] = L["title"].str.replace(r"\s*[-|]\s*(?:low ticket warning|few tickets left|on sale now)\s*$", "",
                                        regex=True, case=False).str.strip()
    L["day"] = L["start_time"].dt.normalize()
    L["key"] = L["title"].map(_norm_title)
    # one title extending another on the same day and room ("X" and "X Presented By Y") is the same event
    for _, g in L.groupby(["venue", "room", "day"]):
        keys = sorted(g["key"].unique(), key=len)
        for i, k in enumerate(keys):
            base = next((b for b in keys[:i] if len(b) >= 8 and k.startswith(b)), None)
            if base:
                L.loc[g.index[g["key"] == k], "key"] = base
    L["timed"] = L["time_known"].map(lambda v: True if pd.isna(v) else bool(v))
    timed = L["timed"]
    # the same performance listed under slightly different titles: same venue, room and exact start time
    L["event_key"] = np.where(timed, L["venue"] + "|" + L["room"] + "|" + L["start_time"].astype(str),
                              L["venue"] + "|" + L["room"] + "|" + L["day"].astype(str) + "|" + L["key"])
    # a date-only listing of a performance that also has a timed listing joins the timed one
    t = L[timed].drop_duplicates(["venue", "day", "key"]).set_index(["venue", "day", "key"])["event_key"]
    alias = L[~timed].join(t.rename("timed_key"), on=["venue", "day", "key"])["timed_key"]
    L.loc[alias.dropna().index, "event_key"] = alias.dropna()
    L = L.sort_values("seen")

    dates_per_title = L.groupby(["venue", "key"])["start_time"].nunique()
    production_seen = L.groupby(["venue", "key"])["seen"].apply(lambda x: np.sort(x.unique()))
    rows = []
    for k, g in L.groupby("event_key", sort=False):
        last = g.iloc[-1]
        if (str(last.get("status", "")).lower() in ("cancelled", "canceled", "postponed")
                or g["title"].str.contains(r"cancel+ed|postponed", case=False).any()):
            continue
        timed_rows = g[g["timed"]]
        last = timed_rows.iloc[-1] if len(timed_rows) else last
        later = production_seen[(last["venue"], last["key"])]
        if ((later > g["seen"].max()) & (later < last["start_time"])).sum() >= 2:
            continue  # the show is still listed, but no longer on this date
        first_seen = g["seen"].min()
        on_sale = g["on_sale"].dropna()
        on_sale = on_sale[(on_sale < last["start_time"]) & (on_sale > last["start_time"] - pd.Timedelta(days=800))]
        single = dates_per_title.get((last["venue"], last["key"]), 1) == 1 or last["venue"] in ("Terminal 5", "Barclays Center")
        if len(on_sale) and single and on_sale.min() < first_seen:
            known_by, basis = on_sale.min(), "ticket on-sale date shown on an archived venue page"
        else:
            known_by, basis = first_seen, "first archived copy of the venue page listing the event (Wayback Machine)"
        prices = g[["price_min", "price_max"]].dropna(how="all") if "price_min" in g else pd.DataFrame()
        rows.append(dict(last.drop(labels=["seen", "snapshot"]), known_by=known_by, known_by_basis=basis,
                         first_snapshot=g.iloc[0]["snapshot"], last_snapshot=last["snapshot"],
                         price_min=prices.iloc[-1]["price_min"] if len(prices) else np.nan,
                         price_max=prices.iloc[-1]["price_max"] if len(prices) else np.nan,
                         n_days=last.get("n_days", np.nan), info=last.get("info", "")))
    return pd.DataFrame(rows).sort_values(["start_time", "venue"]).reset_index(drop=True)


# --- The shared event table ------------------------------------------------------------------------

EVENT_COLUMNS = ["event_id", "city", "category", "subcategory", "title", "venue", "district", "location_type", "lat",
                 "lng", "start_time", "expected_end_time", "end_time_basis", "known_by", "known_by_basis", "stage",
                 "round", "game_number", "home_team", "away_team", "national_tv", "text", "source_name", "source_url",
                 "attendance"]
VENUE_COLUMNS = ["venue", "kind", "district", "lat", "lng", "stations_2023", "stations_2024", "decision"]
CITY = "New York City"
POST_EVENT_WORDS = r"\b(?:won|lost|beat|beats|score[sd]?|final score|attendance|sold[ -]out|record crowd|recap)\b"

# Locations added to the candidate venues in src.events (outdoor sites of one-off events)
EXTRA_VENUES = pd.DataFrame([
    ("Times Square", "public square", "Manhattan", 40.7580, -73.9855),
    ("Rockefeller Center", "plaza", "Manhattan", 40.7587, -73.9787),
    ("Central Park Great Lawn", "festival grounds", "Manhattan", 40.7812, -73.9665),
    ("East River waterfront (Midtown)", "waterfront", "Manhattan", 40.7440, -73.9700),
    ("Hudson River waterfront (W 14-34 St)", "waterfront", "Manhattan", 40.7505, -74.0085),
    ("Flushing Meadows Corona Park", "festival grounds", "Queens", 40.7440, -73.8440),
], columns=["venue", "kind", "borough", "lat", "lng"]).set_index("venue")
STREET_VENUES = [f"{b} streets" for b in BOROUGH_CODES]  # parades, races and street festivals


def _clock(t):
    return f"{t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"


def _day(t):
    return f"{t:%A}, {t:%B} {t.day}, {t.year}"


def _first_sentences(text, limit=300):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[:stop + 1] if stop > 80 else cut.rsplit(" ", 1)[0] + "..."


def _slug(text, n=24):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:n].strip("-")


ACRONYMS = {"UFC", "WWE", "USA", "NYC", "PBR", "PSAL", "TCS", "RBC", "AIDS", "EDM", "NYU", "UN", "AI", "ICE", "VIP"}


def _title_case(text):
    """Title case for names written in capitals; acronyms (no vowels, or in brackets) stay as they are."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text.isupper():
        return text
    words = []
    for w in text.split(" "):
        letters = re.sub(r"[^A-Z]", "", w)
        keep = ((w.startswith("(") and len(letters) <= 5) or (letters and not re.search(r"[AEIOU]", letters))
                or letters in ACRONYMS)
        words.append(w if keep else w[:1] + w[1:].lower() if w[:1].isalpha() else w[:2] + w[2:].lower())
    return " ".join(words)


def _doors(value, start):
    """Doors-open time from a listing ("19:00:00", "7:00 PM", "6:30PM"), if it is before the start."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        t = pd.Timestamp(f"{start:%Y-%m-%d} {value.strip()}")
    except ValueError:
        return None
    return t if start - pd.Timedelta(hours=4) <= t < start else None


def classify_venue_event(r, convention_venues=("Javits Center",)):
    """(category, subcategory, typical minutes) for one venue listing."""
    cats, genre, title = str(r.get("categories") or ""), str(r.get("genre") or ""), str(r["title"])
    if r["venue"] in convention_venues:
        return "convention", "convention or trade show", None
    if re.search(r"graduation|commencement", title, re.I):
        return "other", "graduation ceremony", 180
    if re.search(r"job fair|conference|convention|expo\b", title, re.I):
        return "convention", "convention or fair", 180
    sport = re.search(r"Sport|College|Wrestling|WWE|Rodeo|Bull|Martial|Boxing", cats + " " + genre) or (
        not cats and re.search(r"\bvs\.?\b|Boxing|Basketball|Championship|Classic|Draft|BIG3|"
                                                      r"UFC|WWE|PBR|Fight|Bout", title))
    if sport:
        text = " ".join([cats, genre, title, str(r.get("info") or "")])
        for pat, sub, minutes in [(r"NBA Draft", "NBA Draft", 180), (r"WWE|Wrestl", "wrestling", 180), (r"Rodeo|Bull|PBR", "bull riding", 180),
                                  (r"Martial|UFC", "mixed martial arts", 180),
                                  (r"Boxing|Bout|Title Fight|\bWB[CAO]\b|\bIBF\b", "boxing", 180),
                                  (r"Hockey|Frozen Apple", "college hockey", 150),
                                  (r"Basketball|BIG3|Draft|Hoops", "basketball", 135),
                                  (r"College|Classic|Super Saturday", "college sports", 150)]:
            if re.search(pat, text, re.I):
                if sub == "basketball":
                    sub = "college basketball" if re.search(r"College|St\. John|Classic|Big|Holiday Festival|PSAL|DePaul|"
                                                            r"Men's Basketball|Women's Basketball|NCAA", text) else "basketball"
                    if "Draft" in title:
                        sub = "NBA Draft"
                return "sports", sub, minutes
        return "sports", "other sports", 180
    for pat, sub in [(r"Comedy", "comedy"), (r"Podcast", "podcast"), (r"Family", "family show"),
                     (r"Theat", "theatre")]:
        if re.search(pat, cats) or (sub in ("comedy", "podcast") and re.search(pat, title, re.I)):
            return "concert", sub, SHOW_MINUTES
    first = genre.split(",")[0].replace(" Concerts", "").strip()
    return "concert", (first.lower() if first and first.lower() not in ("other", "miscellaneous") else "music"), SHOW_MINUTES


def venue_events_to_schema(ev, venues, city=CITY, short_names=None, convention_venues=("Javits Center",)):
    """Venue performances in the shared columns, with pre-event text."""
    short_names = short_names or VENUE_SHORT
    timed_hours = ev[ev["timed"]].groupby("venue")["start_time"].apply(lambda t: int(t.dt.hour.median()))
    rows = []
    for r in ev.to_dict("records"):
        category, sub, minutes = classify_venue_event(r, convention_venues)
        start, end_basis = r["start_time"], None
        usual = int(timed_hours.get(r["venue"], 19))
        if r["venue"] in convention_venues:
            start = start.normalize() + pd.Timedelta(hours=CONVENTION_HOURS[0])
            end = start.normalize() + pd.Timedelta(hours=CONVENTION_HOURS[1])
            end_basis = f"typical convention hours ({CONVENTION_HOURS[0]}:00-{CONVENTION_HOURS[1]}:00)"
        elif not r["timed"]:
            start = start.normalize() + pd.Timedelta(hours=usual)
            end = start.normalize() + pd.Timedelta(hours=23, minutes=55)
            end_basis = (f"typical hours from the venue's listings with times ({usual}:00-23:55)" if r["venue"] in timed_hours
                         else f"typical evening hours ({usual}:00-23:55)")
        elif isinstance(r.get("end_clock"), str) and r["end_clock"]:
            end = pd.Timestamp(f"{start:%Y-%m-%d} {r['end_clock']}")
            end += pd.Timedelta(days=1) if end <= start else pd.Timedelta(0)
            end_basis = "published end time"
        else:
            end = start + pd.Timedelta(minutes=minutes)
            end_basis = f"typical duration ({minutes} min)"
        doors = _doors(r.get("doors"), start)
        room = r.get("room") or ""
        place = f"{room}, {r['venue']}" if room and room not in (r["venue"], "The " + r["venue"]) else r["venue"]
        district = venues.loc[r["venue"], "borough"]
        title = _title_case(r["title"])
        sub_title = str(r.get("subtitle") or "").strip()
        name = f"{title}: {sub_title}" if sub_title and sub_title.lower() not in title.lower() else title
        if category == "convention" and r["venue"] in convention_venues:
            text = [f"{name}, a convention or trade show at the {r['venue']}, {district}, {city}."]
            n = r.get("n_days")
            if pd.notna(n) and n > 1:
                text.append(f"A {int(n)}-day event; this row is {_day(start)}.")
            else:
                text.append(f"Date: {_day(start)}.")
        else:
            label = {"concert": "Show" if sub in ("comedy", "podcast", "family show", "theatre") else "Concert",
                     "sports": "Sports event", "other": "Event", "convention": "Event"}[category]
            if sub in ("comedy", "podcast", "family show", "theatre"):
                label = {"comedy": "Comedy show", "podcast": "Live podcast show", "family show": "Family show",
                         "theatre": "Theatre show"}[sub]
            text = [f"{label} at {place}, {district}, {city}: {name}."]
            text.append(f"{_day(start)} at {_clock(start)}." if r["timed"] else f"Date: {_day(start)}.")
            if doors is not None:
                text.append(f"Doors open {_clock(doors)}.")
            genre = str(r.get("genre") or "").strip()
            if genre and category == "concert":
                text.append(f"Genre: {', '.join(dict.fromkeys(g.strip() for g in genre.split(',') if g.strip()))}.")
            if pd.notna(r.get("price_min")) and r.get("price_min", 0) > 0:
                hi = r.get("price_max")
                text.append(f"Tickets from ${r['price_min']:.0f}" + (f" to ${hi:.0f}." if pd.notna(hi) and hi > r["price_min"] else "."))
            if isinstance(r.get("age"), str) and r["age"]:
                text.append("All ages." if r["age"].lower() == "all ages" else f"Ages {r['age'].replace(' & Over', '+')}.")
        info = _first_sentences(r.get("info"))
        if info and not re.search(POST_EVENT_WORDS, info, re.I):
            text.append(info)
        short = short_names[r["venue"]]
        eid = f"{short}-{start:%Y%m%d}-" + (f"{start:%H%M}" if r["timed"] and r["venue"] not in convention_venues else _slug(r["title"]))
        source = "Wayback Machine copy of the venue's event page"
        rows.append(dict(event_id=eid, city=city, category=category, subcategory=sub, title=title, venue=r["venue"],
                         district=district, location_type="venue", lat=venues.loc[r["venue"], "lat"],
                         lng=venues.loc[r["venue"], "lng"], start_time=start, expected_end_time=end,
                         end_time_basis=end_basis, known_by=r["known_by"], known_by_basis=r["known_by_basis"],
                         national_tv=None, text=" ".join(text), source_name=source, source_url=r["first_snapshot"]))
    out = pd.DataFrame(rows)
    dup = out["event_id"].duplicated(keep=False)
    out.loc[dup, "event_id"] += "-" + out.loc[dup, "title"].map(lambda t: _slug(t, 12))
    return out


PERMIT_CATEGORY = {"Parade": ("parade", "parade"), "Athletic Race / Tour": ("race", "race or ride"),
                   "Marathon": ("race", "marathon"), "Street Festival": ("festival", "street festival")}
# street events kept by name: (name pattern, category, subcategory)
NAMED_STREET_EVENTS = [(r"Summer Streets.*(?:Route|- (?:Manhattan|Queens|Brooklyn|Bronx|Staten Island))", "festival",
                        "open streets")]
PERMIT_RULES = {"parade": dict(min_km=2.0, min_hours=1.0), "race": dict(min_km=3.0, min_hours=0.0),
                "festival": dict(min_km=0.5, min_hours=0.0)}
PERMIT_KNOWN_DAYS = 7
PERMIT_SOURCE = "NYC Permitted Event Information - Historical (NYC Open Data)"


def _street_name(name):
    s = re.sub(r"\s+", " ", str(name)).strip().title()
    s = re.sub(r"(?<=\w )(Of|The|And)\b", lambda m: m[1].lower(), s)
    return re.sub(r"\b(\d+)(St|Nd|Rd|Th)\b", lambda m: m[1] + m[2].lower(), s)


def permit_events(permits, geocoder, stations, years=(2023, 2024), min_stations=3):
    """Parades, races and street festivals from the city's permits, with the route of each.

    Kept: routes within 500 m of at least `min_stations` stations in every year, and long enough to be a large event
    (PERMIT_RULES). Permits spanning several days get one row per day.
    """
    p = permits.copy()
    p["category"] = p["event_type"].map(lambda t: PERMIT_CATEGORY.get(t, (None, None))[0])
    p["sub"] = p["event_type"].map(lambda t: PERMIT_CATEGORY.get(t, (None, None))[1])
    for pat, cat, sub in NAMED_STREET_EVENTS:
        named = (p["event_type"] == "Street Event") & p["event_name"].str.contains(pat, case=False, na=False)
        p.loc[named, ["category", "sub"]] = cat, sub
    p = p[p["category"].notna()].copy()
    routes, stats = {}, {}
    for r in p.drop_duplicates("event_id").itertuples():
        route = geocode_route(geocoder, r.event_location, r.event_borough)
        pts = route_points(route)
        routes[r.event_id] = route
        stats[r.event_id] = (route_length_km(route), *[stations_near(pts, stations, y) for y in years])
    p[["route_km"] + [f"st_{y}" for y in years]] = [stats[e] for e in p["event_id"]]
    p["hours"] = (p["end_date_time"] - p["start_date_time"]).dt.total_seconds() / 3600
    covered = np.all([p[f"st_{y}"] >= min_stations for y in years], axis=0)
    big = np.zeros(len(p), bool)
    for cat, rule in PERMIT_RULES.items():
        big |= (p["category"] == cat) & (p["route_km"] >= rule["min_km"]) & (p["hours"] >= rule["min_hours"])
    p = p[covered & big]
    # a festival permit for a parade that also has a parade permit that day
    parade_days = set(zip(p.loc[p["category"] == "parade", "start_date_time"].dt.date, p.loc[p["category"] == "parade", "event_borough"]))
    same_day = np.array([(d, b) in parade_days for d, b in zip(p["start_date_time"].dt.date, p["event_borough"])], bool)
    dup = (p["category"] == "festival") & p["event_name"].str.contains("parade", case=False) & same_day
    p = p[~dup]
    rows, route_rows = [], []
    for r in p.itertuples():
        days = [(r.start_date_time, r.end_date_time)]
        if r.hours > 16:  # one row per day, with the daily hours
            first, last = r.start_date_time.normalize(), r.end_date_time.normalize()
            open_at, close_at = r.start_date_time - first, r.end_date_time - last
            if close_at <= open_at:
                close_at = pd.Timedelta(hours=23, minutes=59)
            days = [(d + open_at, d + close_at) for d in pd.date_range(first, last)]
        route = routes[r.event_id]
        placed = route.dropna(subset=["lat1"])
        lat, lng = (placed.iloc[0]["lat1"], placed.iloc[0]["lng1"]) if len(placed) else (np.nan, np.nan)
        length = np.hypot((route["lat2"] - route["lat1"]) * 111.0, (route["lng2"] - route["lng1"]) * 84.3).fillna(0)
        order = length.groupby(route["main"].map(_street_name)).sum().sort_values(ascending=False)
        mains = list(order.index)
        streets = ", ".join(mains[:6]) + (f" and {len(mains) - 6} more streets" if len(mains) > 6 else "")
        cat, sub = r.category, r.sub
        title = _title_case(r.event_name)
        for start, end in days:
            eid = f"permit-{r.event_id}-{start:%Y%m%d}"
            kind = {"parade": "Parade", "race": "Race or group ride", "festival": "Street festival"}[cat]
            if sub == "open streets":
                kind = "Car-free open streets event"
            text = (f"{kind} in {r.event_borough}, New York City: {title}. {_day(start)}, {_clock(start)} to "
                    f"{_clock(end)}. Streets on the permit, longest first: {streets}.")
            if isinstance(r.street_closure_type, str) and r.street_closure_type:
                text += f" {r.street_closure_type}."
            rows.append(dict(event_id=eid, city=CITY, category=cat, subcategory=sub, title=title,
                             venue=f"{r.event_borough} streets", district=r.event_borough, location_type="route",
                             lat=round(lat, 4), lng=round(lng, 4), start_time=start, expected_end_time=end,
                             end_time_basis=(f"published finish time (streets reopen at {_clock(end)}; city permit)"
                                             if sub == "open streets" else "permit end time"),
                             known_by=start - pd.Timedelta(days=PERMIT_KNOWN_DAYS),
                             known_by_basis=(f"approved city event permit (listed on NYC Open Data for events in the "
                                             f"coming month); {PERMIT_KNOWN_DAYS} days before the start as a "
                                             f"conservative bound"),
                             national_tv=None, text=text, source_name=PERMIT_SOURCE,
                             source_url=f"https://data.cityofnewyork.us/resource/bkfu-528j.json?event_id={r.event_id}"))
            route_rows.append(route.assign(event_id=eid))
    events = pd.DataFrame(rows)
    events = events.drop_duplicates("event_id")
    route_table = pd.concat(route_rows, ignore_index=True).drop_duplicates(["event_id", "part"])
    return events, route_table[["event_id", "part", "main", "from", "to", "lat1", "lng1", "lat2", "lng2"]]


# One-off events checked by hand (date, time and announcement date from the sources listed)
CURATED_EVENTS = [
    dict(event_id="other-20231231-times-square", category="other", subcategory="New Year's Eve celebration",
         title="New Year's Eve in Times Square", venue="Times Square", location_type="area",
         start_time="2023-12-31 18:00", expected_end_time="2024-01-01 00:00", end_time_basis="ball drop at midnight",
         known_by="2023-12-01 00:00", known_by_basis="annual event on December 31; 30 days before as a conservative bound",
         text="New Year's Eve celebration in Times Square, Manhattan, New York City, with live performances and the ball drop at midnight. Sunday, December 31, 2023, from 6:00 PM.",
         source_name="Times Square Alliance", source_url="https://www.timessquarenyc.org/times-square-new-years-eve"),
    dict(event_id="other-20241231-times-square", category="other", subcategory="New Year's Eve celebration",
         title="New Year's Eve in Times Square", venue="Times Square", location_type="area",
         start_time="2024-12-31 18:00", expected_end_time="2025-01-01 00:00", end_time_basis="ball drop at midnight",
         known_by="2024-12-01 00:00", known_by_basis="annual event on December 31; 30 days before as a conservative bound",
         text="New Year's Eve celebration in Times Square, Manhattan, New York City, with live performances and the ball drop at midnight. Tuesday, December 31, 2024, from 6:00 PM.",
         source_name="Times Square Alliance", source_url="https://www.timessquarenyc.org/times-square-new-years-eve"),
    dict(event_id="other-20231129-rockefeller", category="other", subcategory="tree lighting",
         title="Rockefeller Center Christmas Tree Lighting", venue="Rockefeller Center", location_type="area",
         start_time="2023-11-29 20:00", expected_end_time="2023-11-29 22:00", end_time_basis="tree lit just before the broadcast ends at 10 PM",
         known_by="2023-11-22 00:00", known_by_basis="date announced by Rockefeller Center; 7 days before as a conservative bound",
         text="Annual Christmas tree lighting at Rockefeller Center, Midtown Manhattan, New York City, broadcast live on NBC with musical performances. Wednesday, November 29, 2023, 8:00 PM to 10:00 PM.",
         source_name="NBC New York", source_url="https://www.nbcnewyork.com/holidays/rockefeller-center-tree-lighting-2023-what-time-is-the-tree-lit-and-how-to-watch/4897791/"),
    dict(event_id="other-20241204-rockefeller", category="other", subcategory="tree lighting",
         title="Rockefeller Center Christmas Tree Lighting", venue="Rockefeller Center", location_type="area",
         start_time="2024-12-04 20:00", expected_end_time="2024-12-04 22:00", end_time_basis="tree lit just before the broadcast ends at 10 PM",
         known_by="2024-11-27 00:00", known_by_basis="date announced by Rockefeller Center; 7 days before as a conservative bound",
         text="Annual Christmas tree lighting at Rockefeller Center, Midtown Manhattan, New York City, broadcast live on NBC with musical performances. Wednesday, December 4, 2024, 8:00 PM to 10:00 PM.",
         source_name="MTA", source_url="https://away.mta.info/events/rockefeller-center-christmas-tree-lighting"),
    dict(event_id="other-20230704-fireworks", category="other", subcategory="fireworks",
         title="Macy's 4th of July Fireworks", venue="East River waterfront (Midtown)", location_type="area",
         start_time="2023-07-04 21:25", expected_end_time="2023-07-04 22:00", end_time_basis="published start (about 9:25 PM); the show runs about 25-30 minutes",
         known_by="2023-06-27 00:00", known_by_basis="annual show; location announced by Macy's and the city permit; 7 days before as a conservative bound",
         text="Macy's 4th of July Fireworks, the city's largest fireworks show, launched from barges on the East River with viewing along the Manhattan and Queens waterfronts. Tuesday, July 4, 2023, from about 9:25 PM.",
         source_name=PERMIT_SOURCE, source_url="https://data.cityofnewyork.us/resource/bkfu-528j.json?event_name=47th%20Annual%20Macys%204th%20of%20July%20Fireworks"),
    dict(event_id="other-20240704-fireworks", category="other", subcategory="fireworks",
         title="Macy's 4th of July Fireworks", venue="Hudson River waterfront (W 14-34 St)", location_type="area",
         start_time="2024-07-04 21:25", expected_end_time="2024-07-04 22:00", end_time_basis="published start (about 9:25 PM); the show runs about 25-30 minutes",
         known_by="2024-06-27 00:00", known_by_basis="annual show; location announced by Macy's and the city permit; 7 days before as a conservative bound",
         text="Macy's 4th of July Fireworks, the city's largest fireworks show, launched from barges on the Hudson River between West 14th and 34th Streets, its first year back on the Hudson in a decade. Thursday, July 4, 2024, from about 9:25 PM.",
         source_name="CBS New York", source_url="https://www.cbsnews.com/newyork/news/macys-4th-of-july-fireworks-returns-to-hudson-river"),
    dict(event_id="festival-20230923-great-lawn", category="festival", subcategory="music festival",
         title="Global Citizen Festival", venue="Central Park Great Lawn", location_type="area",
         start_time="2023-09-23 15:00", expected_end_time="2023-09-23 23:00", end_time_basis="typical festival hours (15:00-23:00)",
         known_by="2023-09-07 00:00", known_by_basis="date and headliners announced July 11, 2023; last headliner (Jung Kook) September 6, 2023",
         text="Global Citizen Festival, a free ticketed concert on the Great Lawn of Central Park, Manhattan, New York City. Headliners: Red Hot Chili Peppers and Ms. Lauryn Hill, with Jung Kook, Megan Thee Stallion, Anitta, Conan Gray and Stray Kids. Saturday, September 23, 2023.",
         source_name="Global Citizen", source_url="https://www.globalcitizen.org/en/content/global-citizen-festival-nyc-2023-lineup-headliners/"),
    dict(event_id="festival-20240928-great-lawn", category="festival", subcategory="music festival",
         title="Global Citizen Festival", venue="Central Park Great Lawn", location_type="area",
         start_time="2024-09-28 15:00", expected_end_time="2024-09-28 23:00", end_time_basis="typical festival hours (15:00-23:00)",
         known_by="2024-06-19 00:00", known_by_basis="headliners announced June 18, 2024",
         text="Global Citizen Festival, a free ticketed concert on the Great Lawn of Central Park, Manhattan, New York City. Headliners: Post Malone, Doja Cat, Lisa, Rauw Alejandro and Jelly Roll. Saturday, September 28, 2024.",
         source_name="Global Citizen", source_url="https://www.globalcitizen.org/en/enquiries/press/2024/post-malone-doja-cat-jelly-roll-and-rauw-alejandro-to-headline-2"),
] + [
    dict(event_id=f"festival-{d:%Y%m%d}-randalls-island", category="festival", subcategory="electronic music festival",
         title="Electric Zoo", venue="Randall's Island", location_type="venue",
         start_time=f"{d:%Y-%m-%d} 12:00", expected_end_time=f"{d:%Y-%m-%d} 23:00", end_time_basis="typical festival hours (12:00-23:00)",
         known_by="2023-06-08 00:00", known_by_basis="lineup announced June 7, 2023",
         text=f"Electric Zoo, a three-day electronic music festival on Randall's Island, New York City (September 1-3, 2023). {_day(d)}.",
         source_name="Time Out New York", source_url="https://www.timeout.com/newyork/news/electric-zoo-nycs-massive-electronic-music-festival-promises-a-genre-defying-lineup-for-2023-060723")
    for d in pd.to_datetime(["2023-09-02", "2023-09-03"])  # day one (September 1) was cancelled
] + [
    dict(event_id="msg-20240122-2030", category="concert", subcategory="pop",
         title="Madonna: The Celebration Tour", venue="Madison Square Garden", location_type="venue",
         start_time="2024-01-22 20:30", expected_end_time="2024-01-22 23:30", end_time_basis="typical duration (180 min)",
         known_by="2023-08-16 00:00", known_by_basis="rescheduled dates announced August 15, 2023",
         text="Concert at Madison Square Garden, Manhattan, New York City: Madonna, The Celebration Tour (rescheduled from August 23, 2023). Monday, January 22, 2024 at 8:30 PM.",
         source_name="Madison Square Garden", source_url="https://www.msg.com/calendar/madison-square-garden-august-2023-madonna"),
    dict(event_id="msg-20240123-2030", category="concert", subcategory="pop",
         title="Madonna: The Celebration Tour", venue="Madison Square Garden", location_type="venue",
         start_time="2024-01-23 20:30", expected_end_time="2024-01-23 23:30", end_time_basis="typical duration (180 min)",
         known_by="2023-08-16 00:00", known_by_basis="rescheduled dates announced August 15, 2023",
         text="Concert at Madison Square Garden, Manhattan, New York City: Madonna, The Celebration Tour (rescheduled from August 24, 2023). Tuesday, January 23, 2024 at 8:30 PM.",
         source_name="Madison Square Garden", source_url="https://www.msg.com/calendar/madison-square-garden-august-2023-madonna"),
    dict(event_id="msg-20240129-2030", category="concert", subcategory="pop",
         title="Madonna: The Celebration Tour", venue="Madison Square Garden", location_type="venue",
         start_time="2024-01-29 20:30", expected_end_time="2024-01-29 23:30", end_time_basis="typical duration (180 min)",
         known_by="2023-08-16 00:00", known_by_basis="rescheduled dates announced August 15, 2023",
         text="Concert at Madison Square Garden, Manhattan, New York City: Madonna, The Celebration Tour (rescheduled from August 26, 2023). Monday, January 29, 2024 at 8:30 PM.",
         source_name="Madison Square Garden", source_url="https://www.msg.com/calendar/madison-square-garden-august-2023-madonna"),
]
# Archived listings later moved or cancelled, found by hand: (venue, title pattern, dates)
NOT_HELD = [("Madison Square Garden", r"Madonna", ["2023-08-23", "2023-08-24", "2023-08-26", "2023-08-27"])]


def curated_events(venues, events=None, city=CITY):
    df = pd.DataFrame(CURATED_EVENTS if events is None else events)
    for col in ("start_time", "expected_end_time", "known_by"):
        df[col] = pd.to_datetime(df[col])
    df["city"] = city
    for col, src in (("district", "borough"), ("lat", "lat"), ("lng", "lng")):  # rows away from a venue give their own
        mapped = df["venue"].map(venues[src])
        df[col] = df[col].fillna(mapped) if col in df else mapped
    return df


# Daily hours published by the organisers, for rows already in the table: (title pattern, venue, day, open, close,
# kind, source). "closing" for conventions and festivals, "finish" for a parade.
NYCC = "NYCC schedule (newyorkcomiccon.com/en-us/explore/maps.html)"
NYIAS = "New York Auto Show calendar of events (autoshowny.com)"
MACYS = "NBC (nbc.com/nbc-insider)"
PUBLISHED_HOURS = (
    [(r"New York Comic Con", "Javits Center", f"{d:%Y-%m-%d}", "10:00", "17:00" if d.dayofweek == 6 else "19:00",
      "closing", NYCC) for d in list(pd.date_range("2023-10-12", "2023-10-15")) + list(pd.date_range("2024-10-17", "2024-10-20"))]
    + [(r"New York International Auto Show", "Javits Center", f"{d:%Y-%m-%d}", "10:00",
        "19:00" if d.dayofweek == 6 else "22:00", "closing", NYIAS)
       for d in list(pd.date_range("2023-04-07", "2023-04-16")) + list(pd.date_range("2024-03-29", "2024-04-07"))]
    + [(r"Macys Thanksgiving Day Parade", "Manhattan streets", d, "08:30", "12:00", "finish", MACYS)
       for d in ("2023-11-23", "2024-11-28")]
)
FIRST_DAYS = {r"New York Comic Con": ("2023-10-12", "2024-10-17"),
              r"New York International Auto Show": ("2023-04-07", "2024-03-29")}


def apply_published_hours(events, hours=PUBLISHED_HOURS, first_days=FIRST_DAYS):
    """Replace assumed hours with the organiser's published daily hours for the matching rows.

    The text gains the hours. known_by stays the first archived listing (or permit bound) unless that is less than
    7 days before the event's first day, in which case it is 7 days before the first day: the hours were published
    with the show schedule, before the show.
    """
    ev = events.copy()
    for pattern, venue, day, t_open, t_close, kind, source in hours:
        hit = (ev["title"].str.contains(pattern, case=False) & (ev["venue"] == venue)
               & (ev["start_time"].dt.strftime("%Y-%m-%d") == day))
        if hit.sum() != 1:
            raise ValueError(f"{hit.sum()} rows match {pattern} on {day}")
        i = ev.index[hit][0]
        start, end = pd.Timestamp(f"{day} {t_open}"), pd.Timestamp(f"{day} {t_close}")
        first = min((pd.Timestamp(f) for f in first_days.get(pattern, (day,)) if pd.Timestamp(f) <= start), default=start)
        hours_text = f"{_clock(start)} to {_clock(end)}"
        text = ev.at[i, "text"]
        new_text = re.sub(r"\d{1,2}:\d\d [AP]M to \d{1,2}:\d\d [AP]M", hours_text, text, count=1)
        ev.at[i, "text"] = new_text if new_text != text else f"{text} Open {hours_text}."
        ev.at[i, "start_time"], ev.at[i, "expected_end_time"] = start, end
        ev.at[i, "end_time_basis"] = f"published {kind} time ({hours_text}; {source})"
        ev.at[i, "known_by"] = min(max(ev.at[i, "known_by"], first.normalize() - pd.Timedelta(days=7)),
                                   start - pd.Timedelta(days=1))
    return ev.sort_values(["start_time", "venue", "event_id"]).reset_index(drop=True)


def drop_not_held(ev):
    keep = np.ones(len(ev), bool)
    for venue, pat, dates in NOT_HELD:
        keep &= ~((ev["venue"] == venue) & ev["title"].str.contains(pat) & ev["start_time"].dt.strftime("%Y-%m-%d").isin(dates))
    return ev[keep]


ESPN_CFB = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
BOWL_SELECTION_DAY = {2023: "2023-12-03", 2024: "2024-12-08"}


def college_football(dates, venue="Yankee Stadium", venue_row=None, tz=TZ, city=CITY, district="Bronx"):
    """College football games at a venue from ESPN's scoreboard (schedule fields only, never scores)."""
    rows = []
    for d in dates:
        r = requests.get(ESPN_CFB, params={"dates": d, "groups": 80, "limit": 300}, timeout=60).json()
        for e in r.get("events", []):
            c = e["competitions"][0]
            if venue not in c.get("venue", {}).get("fullName", ""):
                continue
            teams = {x["homeAway"]: x["team"]["displayName"] for x in c["competitors"]}
            tv = ", ".join(dict.fromkeys(n for b in c.get("broadcasts", []) for n in b.get("names", [])))
            bowl = next((n["headline"] for n in c.get("notes", []) if n.get("headline")), "")
            start = pd.Timestamp(e["date"]).tz_convert(tz).tz_localize(None)
            if bowl:
                known_by = pd.Timestamp(BOWL_SELECTION_DAY[start.year]) + pd.Timedelta(hours=20)
                basis = "bowl matchups announced on selection day"
            else:
                known_by = start.normalize() - pd.Timedelta(days=30)
                basis = "game scheduled years ahead; 30 days before as a conservative bound"
            what = bowl or "College football game"
            text = (f"{what}: {teams['away']} vs. {teams['home']}. Venue: {venue}, {district}, {city}. "
                    f"Scheduled start: {_day(start)} at {_clock(start)}." + (f" National TV: {tv}." if tv else ""))
            rows.append(dict(event_id=f"espn-{e['id']}", city=city, category="sports", subcategory="college football",
                             title=f"{what}: {teams['away']} vs. {teams['home']}", venue=venue, district=district,
                             location_type="venue", lat=venue_row["lat"], lng=venue_row["lng"], start_time=start,
                             expected_end_time=start + pd.Timedelta(minutes=210), end_time_basis="typical duration (210 min)",
                             known_by=known_by, known_by_basis=basis, stage="postseason" if bowl else "regular",
                             home_team=teams["home"], away_team=teams["away"], national_tv=tv or None, text=text,
                             source_name="ESPN API (college football scoreboard)",
                             source_url=f"{ESPN_CFB}?dates={start:%Y%m%d}&groups=80"))
    return pd.DataFrame(rows)


SPORTS_SOURCES = {
    "MLB": ("MLB Stats API", lambda r: f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&gamePk={r.event_id.split('-', 1)[1]}"),
    "NHL": ("NHL API", lambda r: f"https://api-web.nhle.com/v1/club-schedule-season/NYR/{r.season}"),
    "NBA": ("NBA schedule feed", lambda r: f"https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{r.season}/league/00_full_schedule.json"),
    "WNBA": ("WNBA schedule feed", lambda r: f"https://data.wnba.com/data/5s/v2015/json/mobile_teams/wnba/{r.season}/league/10_full_schedule.json"),
    "MLS": ("ESPN API (MLS schedule)", lambda r: f"https://site.api.espn.com/apis/site/v2/sports/soccer/usa.1/teams/17606/schedule?season={r.season}"),
}


def sports_to_schema(ev, durations, city=CITY, sources=None):
    """League games (src.events.build_events output) in the shared columns."""
    sources = sources or SPORTS_SOURCES
    return pd.DataFrame({
        "event_id": ev.event_id, "city": city, "category": ev.category, "subcategory": ev.league, "title": ev.title,
        "venue": ev.venue, "district": ev.borough, "location_type": "venue", "lat": ev.lat, "lng": ev.lng,
        "start_time": ev.start_time, "expected_end_time": ev.expected_end_time,
        "end_time_basis": ev.league.map(lambda l: f"typical duration ({durations[l]} min)"),
        "known_by": ev.known_by,
        "known_by_basis": np.where(ev.stage == "postseason", "1 day before the game",
                                   "30 days before the team's first home game of the season"),
        "stage": ev.stage, "round": ev["round"], "game_number": ev.game_number.astype("Int64"),
        "home_team": ev.home_team, "away_team": ev.away_team, "national_tv": ev.national_tv.replace("", None),
        "text": ev.text, "source_name": ev.league.map(lambda l: sources[l][0]),
        "source_url": ev.apply(lambda r: sources[r.league][1](r), axis=1),
    })


LEAGUES = {"MLB", "NBA", "NHL", "WNBA", "MLS", "NFL", "NWSL", "CFL", "college football"}
FINALES = {"New Year's Eve celebration", "tree lighting", "fireworks"}


def end_is_known(events):
    """Rows whose end time is reliable enough to forecast demand after the event ends.

    League and college football games (scheduled start plus a steady game length), one-off events that end at a
    fixed finale (ball drop, tree lighting, fireworks), and events with a published closing or finish time that was
    checked against the organiser's schedule (conventions, festivals, a parade's end, streets reopening).
    """
    return (events["subcategory"].isin(LEAGUES) | events["subcategory"].isin(FINALES)
            | events["end_time_basis"].str.startswith(("published closing time", "published finish time"), na=False))


def covered(events, coverage, street_venues=None):
    """Rows at locations the coverage filter keeps (for "Keep from <year>", only events from that year on)."""
    decision = events["venue"].map(coverage["decision"]).fillna("")
    since = pd.to_numeric(decision.str.extract(r"Keep from (\d{4})")[0], errors="coerce")
    street_venues = STREET_VENUES if street_venues is None else street_venues
    return (decision == "Keep") | (since.notna() & (events["start_time"].dt.year >= since)) | events["venue"].isin(street_venues)


def combine(parts, start="2023-01-01", end="2025-01-01"):
    df = pd.concat(parts, ignore_index=True)
    for col in EVENT_COLUMNS:
        if col not in df:
            df[col] = None
    df = df[EVENT_COLUMNS]
    df["game_number"] = df["game_number"].astype("Int64")
    df[["lat", "lng"]] = df[["lat", "lng"]].astype(float).round(4)
    df = df[(df["start_time"] >= start) & (df["start_time"] < end)]
    return df.sort_values(["start_time", "venue", "event_id"]).reset_index(drop=True)


def check_events(df, venues, bbox=((40.49, 40.92), (-74.27, -73.68)), city=CITY):
    """The checks from the extraction prompt; returns a list of problems (empty when all pass)."""
    problems = []
    if not df["event_id"].is_unique:
        problems.append(f"{df['event_id'].duplicated().sum()} duplicate event_id")
    timed = df[(df["location_type"] == "venue") & ~df["end_time_basis"].str.contains("hours", na=False)
               & (df["venue"] != "Brooklyn Mirage")]  # several rooms
    same = timed.duplicated(["venue", "start_time"], keep=False)  # date-only listings share typical hours
    if same.any():
        problems.append(f"{same.sum()} rows share a venue and start_time: {timed.loc[same, 'event_id'].head(6).tolist()}")
    if not (df["known_by"] < df["start_time"]).all():
        problems.append(f"{(df['known_by'] >= df['start_time']).sum()} rows with known_by >= start_time")
    if not (df["start_time"] < df["expected_end_time"]).all():
        problems.append(f"{(df['start_time'] >= df['expected_end_time']).sum()} rows end before they start")
    missing = set(df["venue"]) - set(venues["venue"])
    if missing:
        problems.append(f"venues missing from the venue table: {sorted(missing)}")
    ok = df["lat"].between(*bbox[0]) & df["lng"].between(*bbox[1])
    if not ok.all():
        problems.append(f"{(~ok).sum()} rows outside {city}")
    body = df["text"].str.split(r"(?<=\.) ", n=1, regex=True).str[1].fillna("")  # after the sentence naming the event
    bad = body.str.contains(POST_EVENT_WORDS, case=False, regex=True)
    if bad.any():
        problems.append(f"{bad.sum()} texts with post-event words: {df.loc[bad, 'event_id'].head(5).tolist()}")
    return problems


COLUMN_NOTES = pd.DataFrame([
    ("event_id", "Unique ID: source prefix and the source's own ID, or venue and date"),
    ("city", "City"),
    ("category", "sports, concert, festival, parade, race, convention, other"),
    ("subcategory", "League for sports; otherwise genre or type"),
    ("title", "Short name"),
    ("venue", "Venue name, as in the venues sheet; '<borough> streets' for parades, races and street festivals"),
    ("district", "Borough"),
    ("location_type", "venue, route or area"),
    ("lat, lng", "Location (4 decimals); for a route, its first point (the whole route is in nyc_event_routes.parquet)"),
    ("start_time", "Scheduled local start"),
    ("expected_end_time", "Published local end, or start plus a typical duration"),
    ("end_time_basis", "How the end time was set"),
    ("known_by", "Earliest local date and time the event was public; before start_time"),
    ("known_by_basis", "How known_by was set"),
    ("stage", "Sports only: preseason, regular, postseason"),
    ("round", "Sports playoffs only"),
    ("game_number", "Sports playoffs only: game in the series"),
    ("home_team, away_team", "Sports only"),
    ("national_tv", "National broadcasters announced before the event"),
    ("text", "Pre-event description; no post-event facts"),
    ("source_name, source_url", "Where the row came from"),
    ("attendance", "Optional; post-event; only for checking LLM estimates"),
], columns=["column", "content"])


def write_event_workbook(events, venues, columns, path):
    """Excel copy of the event table in the shared format (events, venues and columns sheets)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    head_font, head_fill = Font(name="Arial", bold=True, color="FFFFFF", size=10), PatternFill("solid", fgColor="1F3A5F")
    body, link = Font(name="Arial", size=10), Font(name="Arial", size=10, color="2A5DB0", underline="single")
    border = Border(bottom=Side(style="thin", color="D9D9D9"))

    def sheet(ws, df, widths, wrap=(), formats=None, links=()):
        formats = formats or {}
        ws.append(list(df.columns))
        for row in df.itertuples(index=False):
            ws.append([None if (v is None or (not isinstance(v, str) and pd.isna(v))) else
                       (v.to_pydatetime() if isinstance(v, pd.Timestamp) else v) for v in row])
        for j, col in enumerate(df.columns, start=1):
            ws.column_dimensions[ws.cell(1, j).column_letter].width = widths.get(col, 14)
            h = ws.cell(1, j)
            h.font, h.fill, h.alignment = head_font, head_fill, Alignment(vertical="center", wrap_text=True)
            for i in range(2, len(df) + 2):
                c = ws.cell(i, j)
                c.font = link if col in links and c.value else body
                c.border = border
                c.alignment = Alignment(vertical="top", wrap_text=col in wrap)
                if col in formats:
                    c.number_format = formats[col]
                if col in links and c.value:
                    c.hyperlink = c.value
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 22

    wb = Workbook()
    dt = "yyyy-mm-dd hh:mm"
    sheet(wb.active, events,
          widths={"event_id": 24, "category": 10, "subcategory": 16, "title": 40, "venue": 24, "district": 11,
                  "location_type": 12, "lat": 9, "lng": 9, "start_time": 17, "expected_end_time": 17,
                  "end_time_basis": 26, "known_by": 17, "known_by_basis": 34, "stage": 11, "round": 22,
                  "game_number": 12, "home_team": 22, "away_team": 22, "national_tv": 18, "text": 80,
                  "source_name": 24, "source_url": 40, "attendance": 12},
          wrap={"text", "title", "known_by_basis", "end_time_basis", "national_tv"},
          formats={"start_time": dt, "expected_end_time": dt, "known_by": dt, "lat": "0.0000", "lng": "0.0000"},
          links={"source_url"})
    wb.active.title = "events"
    sheet(wb.create_sheet("venues"), venues, widths={"venue": 34, "kind": 18, "district": 14, "lat": 9, "lng": 9,
                                                       "stations_2023": 14, "stations_2024": 14, "decision": 12},
          formats={"lat": "0.0000", "lng": "0.0000"})
    ws = wb.create_sheet("columns")
    sheet(ws, columns, widths={"column": 24, "content": 80}, wrap={"content"})
    ws.freeze_panes = "A2"
    wb.save(path)


def drop_league_games(venue_rows, games):
    """Venue-calendar rows at the same venue and start time as a league game (the game row is kept)."""
    taken = set(zip(games["venue"], games["start_time"]))
    return venue_rows[[(v, t) not in taken for v, t in zip(venue_rows["venue"], venue_rows["start_time"])]]


def drop_same_day(venue_rows, games):
    """Date-only venue rows on a day when the venue also hosts a game from the schedule tables (same event)."""
    taken = set(zip(games["venue"], games["start_time"].dt.normalize()))
    untimed = venue_rows["end_time_basis"].str.contains("hours", na=False)
    same = [u and (v, t.normalize()) in taken for u, v, t in zip(untimed, venue_rows["venue"], venue_rows["start_time"])]
    return venue_rows[~np.array(same, bool)]
