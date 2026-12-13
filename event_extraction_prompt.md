# Event data collection prompt

Fill in the values in braces, attach `nyc_events_sample.xlsx`, and give everything below the line to the agent.

---

```
City:          {CITY}, {COUNTRY}
Time zone:     {TIMEZONE}
Period:        {START_DATE} to {END_DATE}
Mobility data: {MOBILITY_SYSTEM}
Station file:  {STATION_FILE or "none"}   (columns: station_id, lat, lng, first_month, last_month as YYYYMM)
```

## Goal

You are building an event table for a research project that forecasts hourly mobility demand ({MOBILITY_SYSTEM}) on a 500 m grid in {CITY}. Each event will be described by text that was public **before** the event. An LLM will turn that text into features, which will be used to adjust the demand forecast near the venue. Collect every large planned event in {CITY} between {START_DATE} and {END_DATE}, together with the information that was available before it happened.

The attached `nyc_events_sample.xlsx` shows the expected output for New York City, with a few rows of each category. Match its sheets, columns and formats exactly.

## Step 1: Venues

1. List candidate venues with a capacity of about 1,500 or more: arenas, stadiums, theatres, concert halls, music venues, convention centres and festival grounds. Also list recurring outdoor locations: parade routes, marathon courses and festival sites.
2. For each venue give: `venue`, `kind`, `district`, `lat`, `lng` (main entrance or centre, 4 decimals).
3. If a station file is attached, count the stations within 500 m of each venue that were active in each year of the period (`first_month` ≤ December of that year and `last_month` ≥ January of that year). Keep a venue only if it has at least 3 stations in every year; otherwise mark it `Drop`. If there is no station file, leave the counts and the decision blank, and we will apply the filter ourselves.

## Step 2: Events

For every kept venue and outdoor location, collect each event in the period:

| category | include |
|---|---|
| sports | professional and major college home games: preseason, regular season, playoffs |
| concert | concerts and touring shows |
| festival | music, food and cultural festivals: one row per day |
| parade | parades and other street events |
| race | marathons, runs and cycling events |
| convention | conventions, expos and trade shows: one row per day |
| other | large one-off events, such as rallies and ceremonies |

- Include only events that took place. Skip cancelled events. For a postponed event, use the date it was actually held.
- Doubleheaders and multi-show days get one row per game or show.
- Skip small, private and permanent events, such as tours, exhibitions and regular museum hours.

## Step 3: Pre-event rule (most important)

Every column except `attendance` must contain only information that was public before `known_by`, and `known_by` must be earlier than `start_time`.

Set `known_by` to the earliest date the event was public, and explain it in `known_by_basis`:

- **Sports, preseason and regular season:** the schedule release date. If that is unknown, use 30 days before the team's first home game of the season.
- **Playoffs:** 1 day before the game, because matchups are decided late.
- **Concerts and shows:** the announcement date or the ticket on-sale date.
- **Parades, races, festivals and conventions:** the date of the official announcement or the permit.

`text` is 1–3 sentences describing the event as it would have been described beforehand: what it is, who is performing or playing, where and when, its stage or importance, any national broadcast, and any expected crowd that was announced in advance. Build the text from schedule and listing facts, or paraphrase an announcement published before `known_by`.

Never include any of the following in `text` or in any other column except `attendance`:

- scores, winners or results;
- actual attendance;
- "sold out" reported after the fact;
- the actual weather;
- reviews or recaps;
- anything else learned after the event.

Today's APIs and pages can show names that were changed or added after the event, such as broadcasters or streaming services (FOX One, for example, launched in 2025). Use the names as they were when the event was announced, and drop any that didn't exist yet.

## Step 4: Sources

Use these sources, in this order of preference:

1. official league, team or venue APIs and schedules;
2. city open-data portals (special-event permits, street closures);
3. official event websites and press releases;
4. Wikipedia pages for recurring events;
5. archived pages (Wayback Machine) dated before the event.

Do not use:

- sites whose terms forbid scraping, automated access or machine-learning use (for example, Sports-Reference);
- paywalled or login-only pages.

Respect robots.txt and rate limits. Give a `source_name` and `source_url` for every row. When a source has an API or a structured feed, write a short script to pull the data and return the script with the data.

## Step 5: Times and locations

- All times are local ({TIMEZONE}), formatted `YYYY-MM-DD HH:MM`, with no UTC offset.
- `expected_end_time` is the published end time if there is one. Otherwise it is the start time plus a typical duration: MLB 160 min, NHL 150, NBA 135, WNBA 120, soccer 115, concerts and shows 180. Record which you used in `end_time_basis`.
- `location_type` is `venue`, `route` or `area`. For a route, `lat`/`lng` is the start point, `venue` is `<district> streets` (listed in venues.csv with the decision `Per route`), and `text` names the streets along the route. Keep a route only if it passes within 500 m of at least 3 stations in every year.

## Output

Return two CSV files (UTF-8, comma-separated, with a header row), using the exact column names and order of the sample's `venues` and `events` sheets.

**venues.csv:** `venue, kind, district, lat, lng, stations_<year> (one column per year), decision`

**events.csv:**

| column | content |
|---|---|
| event_id | unique: `<source prefix>-<id from the source>`, or `<category>-<YYYYMMDD>-<venue short name>` if the source has no ID |
| city | {CITY} |
| category | one of the categories in Step 2 |
| subcategory | the league for sports, otherwise the genre or type |
| title | short name |
| venue | name exactly as it appears in venues.csv |
| district | borough, ward or neighbourhood |
| location_type | venue, route or area |
| lat, lng | location, 4 decimals |
| start_time | scheduled local start |
| expected_end_time | local end (see Step 5) |
| end_time_basis | "published", or the typical duration used |
| known_by | earliest local date and time the event was public |
| known_by_basis | how `known_by` was set |
| stage | sports only: preseason, regular or postseason |
| round | sports playoffs only: round name |
| game_number | sports playoffs only: game in the series |
| home_team, away_team | sports only |
| national_tv | national broadcasters announced before the event; otherwise blank |
| text | the pre-event description (Step 3) |
| source_name, source_url | where the row came from |
| attendance | optional; post-event; used only to check the LLM's estimates |

## Checks before returning

- `event_id` is unique, and no two rows share both a venue and a `start_time`.
- `known_by` < `start_time` < `expected_end_time`, and `start_time` falls inside the period.
- Every `venue` in events.csv appears in venues.csv, and every `lat`/`lng` falls inside {CITY}.
- `text` contains no post-event facts. Search it for: won, lost, beat, score, final, attendance, sold out.
- The counts look complete. For example, a team plays about 41 home games per regular season in the NBA and NHL, about 81 in MLB and about 17 in MLS.
- Report the number of rows per category, venue and year, and list any gaps you could not fill.
