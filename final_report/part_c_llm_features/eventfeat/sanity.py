"""Coarse direction checks on a feature table (no ground truth needed).

Each check compares groups of events where the right direction is not in
doubt (e.g. parades close streets, indoor arenas are not open-air). The
thresholds are our own choices; a failed check means "look at these rows",
not "the model is wrong" by definition. Checks whose events are missing from
the table are reported as skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OPEN_AIR_VENUES = ["Yankee Stadium", "Wrigley Field", "Guaranteed Rate Field", "Soldier Field",
                   "BMO Field"]
INDOOR_VENUES = ["Madison Square Garden", "Barclays Center", "United Center", "Scotiabank Arena",
                 "Wintrust Arena", "Coca-Cola Coliseum", "Javits Center", "McCormick Place",
                 "Metro Toronto Convention Centre"]


def _check(name, desc, values, expected, ok_fn, n):
    if n == 0 or values is None or (isinstance(values, float) and np.isnan(values)):
        return dict(check=name, description=desc, n_events=n, value=np.nan, expected=expected,
                    result="skipped")
    return dict(check=name, description=desc, n_events=n, value=values, expected=expected,
                result="pass" if ok_fn(values) else "FAIL")


def run_checks(events: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    d = events.set_index("event_id").join(table, how="inner")
    out = []
    text = d["text"].fillna("")
    sports = d[d.category == "sports"]

    def share(mask, col):
        s = d.loc[mask, col].dropna()
        return (float(s.mean()) if len(s) else np.nan), int(len(s))

    # 1. a global stadium tour should be bigger than any small-club show
    ts = d[text.str.contains("Taylor Swift", case=False)]["expected_attendance"].dropna()
    hist = d[(d.category == "concert") & (d.venue == "History")]["expected_attendance"].dropna()
    if len(ts) and len(hist):
        out.append(_check("swift_vs_club", "Taylor Swift (Rogers Centre) attendance > every History concert",
                          float(ts.min() - hist.max()), "> 0", lambda v: v > 0, len(ts) + len(hist)))
    else:
        out.append(_check("swift_vs_club", "Taylor Swift vs History concerts", None, "> 0", None, 0))

    # 2. ballpark/stadium games draw more than arena games (median, log scale)
    st = sports[sports.venue.isin(OPEN_AIR_VENUES)]["expected_attendance"].dropna()
    ar = sports[sports.venue.isin(INDOOR_VENUES)]["expected_attendance"].dropna()
    out.append(_check("stadium_vs_arena", "median log-attendance: open-air stadium games minus arena games",
                      float(st.median() - ar.median()) if len(st) and len(ar) else None, "> 0",
                      lambda v: v > 0, len(st) + len(ar)))

    # 3-4. street closures
    v, n = share(d.location_type == "route", "street_closure")
    out.append(_check("closure_routes", "share street_closure among route events (parades, races, open streets)",
                      v, ">= 0.8", lambda x: x >= 0.8, n))
    v, n = share((d.category == "sports") & (d.location_type == "venue"), "street_closure")
    out.append(_check("closure_sports", "share street_closure among sports games in venues",
                      v, "<= 0.1", lambda x: x <= 0.1, n))

    # 5-6. free entry
    free_mask = d.category.isin(["parade"]) | d.subcategory.isin(["fireworks", "open streets"])
    v, n = share(free_mask, "free_public")
    out.append(_check("free_public_events", "share free_public among parades, fireworks, open streets",
                      v, ">= 0.8", lambda x: x >= 0.8, n))
    v, n = share(d.category == "sports", "free_public")
    out.append(_check("free_sports", "share free_public among sports games", v, "<= 0.1",
                      lambda x: x <= 0.1, n))

    # 7-8. open air
    v, n = share(d.venue.isin(OPEN_AIR_VENUES), "outdoor")
    out.append(_check("outdoor_open_air", "share outdoor at open-air stadiums", v, ">= 0.8",
                      lambda x: x >= 0.8, n))
    v, n = share(d.venue.isin(INDOOR_VENUES), "outdoor")
    out.append(_check("outdoor_indoor", "share outdoor at indoor arenas and convention centres", v, "<= 0.2",
                      lambda x: x <= 0.2, n))

    # 9-10. exit pattern (1 burst, 2 gradual, 3 spread)
    multi_hour = d.category.isin(["convention"]) | d.subcategory.isin(["fair", "auto show"])
    v, n = share(multi_hour, "exit_pattern")
    out.append(_check("exit_spread", "mean exit_pattern code for conventions, auto shows, fairs (3 = spread)",
                      v, ">= 2.5", lambda x: x >= 2.5, n))
    v, n = share(d.category == "sports", "exit_pattern")
    out.append(_check("exit_burst", "mean exit_pattern code for sports games (1 = burst)", v, "<= 1.5",
                      lambda x: x <= 1.5, n))

    # 11. postseason games should be flagged as high stakes more often
    if "stage" in d:
        post, n1 = share((d.category == "sports") & (d.stage == "postseason"), "high_stakes")
        reg, n2 = share((d.category == "sports") & (d.stage == "regular"), "high_stakes")
        out.append(_check("high_stakes_postseason", "share high_stakes: postseason minus regular season",
                          (post - reg) if n1 and n2 else None, "> 0.3", lambda x: x > 0.3, n1 + n2))

    # 12-13. formality
    boc = d[text.str.contains("Bocelli", case=False)]["formality"].dropna()
    out.append(_check("formality_bocelli", "formality code for Andrea Bocelli with symphony orchestra",
                      float(boc.mean()) if len(boc) else None, ">= 2", lambda x: x >= 2, len(boc)))
    v, n = share(d.category == "sports", "formality")
    out.append(_check("formality_sports", "mean formality code for sports games (1 = casual)", v, "<= 1.2",
                      lambda x: x <= 1.2, n))
    return pd.DataFrame(out)
