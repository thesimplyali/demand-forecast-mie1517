"""Stratified pilot sample.

Strata: city x category x subcategory; Toronto concerts are split by venue
(club vs arena vs stadium). From each stratum we take a few events, plus a
fixed list of events that the sanity checks rely on. Deterministic for a
given seed.
"""
from __future__ import annotations

import pandas as pd

MUST_INCLUDE_PATTERNS = ["Taylor Swift", "Bocelli", "Trans-siberian Orchestra"]


def stratum(row) -> str:
    if row["category"] == "concert":
        return f"{row['city']}|concert|{row['venue']}"
    return f"{row['city']}|{row['category']}|{row['subcategory']}"


def pilot_sample(events: pd.DataFrame, per_sports_stratum: int = 3, per_concert_venue: int = 4,
                 per_other_stratum: int = 2, postseason_per_city: int = 2,
                 seed: int = 42) -> pd.DataFrame:
    ev = events.sort_values("event_id").reset_index(drop=True).copy()
    ev["stratum"] = ev.apply(stratum, axis=1)
    picked = []
    for s, g in ev.groupby("stratum", sort=True):
        cat = g["category"].iloc[0]
        if cat == "sports":
            k = per_sports_stratum
            g = g[g["stage"].fillna("regular") != "postseason"]   # postseason added below
        elif cat == "concert":
            k = per_concert_venue
        else:
            k = per_other_stratum
            g = g.drop_duplicates("title")                        # distinct events first
        picked.append(g.sample(min(k, len(g)), random_state=seed))
    post = ev[(ev["category"] == "sports") & (ev["stage"] == "postseason")]
    for _, g in post.groupby("city", sort=True):
        picked.append(g.sample(min(postseason_per_city, len(g)), random_state=seed))
    for pat in MUST_INCLUDE_PATTERNS:
        hit = ev[ev["text"].str.contains(pat, case=False, na=False)]
        if len(hit):
            picked.append(hit.head(1))
    out = pd.concat(picked).drop_duplicates("event_id").sort_values(["city", "stratum", "event_id"])
    return out.reset_index(drop=True)
