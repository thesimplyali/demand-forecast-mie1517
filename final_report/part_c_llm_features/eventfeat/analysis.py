"""Analysis helpers for the Part C report (no GPU, no network)."""
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from .reliability import icc
from .schema import FEATURES, FEATURE_BY_NAME

EVENT_FILES = ["chicago_events_model.csv", "nyc_events_model.csv", "toronto_events.csv"]
FEATURE_NAMES = [f.name for f in FEATURES]
LABELS = {  # short, readable names for tables and figures
    "expected_attendance": "Crowd size", "high_stakes": "High stakes", "free_public": "Free entry",
    "audience_age": "Audience age", "formality": "Dress code", "exit_pattern": "Exit pattern",
    "outdoor": "Outdoor", "street_closure": "Street closure",
}


def load_events(folder) -> pd.DataFrame:
    """The three city event tables, with times parsed."""
    folder = Path(folder)
    ev = pd.concat([pd.read_csv(folder / f) for f in EVENT_FILES], ignore_index=True)
    for col in ("start_time", "expected_end_time", "known_by"):
        ev[col] = pd.to_datetime(ev[col])
    return ev


def event_type(ev: pd.DataFrame) -> pd.Series:
    """A readable type for figures: league for games, venue size for concerts."""
    t = ev["subcategory"].astype(str).copy()
    conc = ev["category"].eq("concert")
    t[conc & ev["venue"].eq("History")] = "Club concert"
    t[conc & ev["venue"].eq("Coca-Cola Coliseum")] = "Mid-size concert"
    t[conc & ev["venue"].eq("Scotiabank Arena")] = "Arena concert"
    t[conc & ev["venue"].isin(["Rogers Centre", "BMO Field"])] = "Stadium show"
    t[ev["category"].eq("convention")] = "Convention or expo"
    t[ev["category"].isin(["festival", "parade", "race", "other"])] = "Street event or festival"
    small = ["other sports", "NWSL", "college hockey", "wrestling", "college football"]
    t[t.isin(small)] = "Other sports"
    return t


# ------------------------------------------------------------------ reliability
def matrix(long: pd.DataFrame, feature: str, by: str, keep=None) -> pd.DataFrame:
    sub = long[long.feature == feature]
    m = sub.pivot_table(index="event_id", columns=by, values="encoded", aggfunc="first")
    if keep is not None:
        m = m[[c for c in keep if c in m.columns]]
    return m.dropna()


def icc_ci(mat: pd.DataFrame, which: str = "icc_a1", n_boot: int = 1000, seed: int = 0):
    """Point estimate and 95% percentile bootstrap interval, resampling events."""
    x = mat.to_numpy(dtype=float)
    est = icc(x)[which]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        b = icc(x[rng.integers(0, len(x), len(x))])[which]
        if np.isfinite(b):
            boots.append(b)
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return float(est), float(lo), float(hi)


def band(v: float) -> str:
    """Koo & Li (2016) wording for an ICC value."""
    if not np.isfinite(v):
        return "n/a"
    return "poor" if v < 0.5 else "moderate" if v < 0.75 else "good" if v < 0.9 else "excellent"


def reliability(long: pd.DataFrame, by: str, keep=None, n_boot: int = 1000) -> pd.DataFrame:
    """ICC(A,1) with a bootstrap CI for every feature.
    by="sample": repeated answers of one model; by="model": several models."""
    rows = []
    for f in FEATURE_NAMES:
        m = matrix(long, f, by, keep)
        if m.shape[1] < 2 or len(m) < 3:
            continue
        est, lo, hi = icc_ci(m, n_boot=n_boot)
        rows.append(dict(feature=LABELS[f], n_events=len(m), raters=m.shape[1],
                         icc=est, ci_low=lo, ci_high=hi, band=band(est)))
    return pd.DataFrame(rows).set_index("feature")


def pairwise_agreement(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For every pair of feature tables: share of events with the same label
    (Spearman correlation for the crowd-size count)."""
    out = {}
    for (a, ta), (b, tb) in combinations(tables.items(), 2):
        idx = ta.index.intersection(tb.index)
        col = {}
        for f in FEATURE_NAMES:
            x, y = ta.loc[idx, f], tb.loc[idx, f]
            col[LABELS[f]] = (x.corr(y, method="spearman") if f == "expected_attendance"
                              else float((x == y).mean()))
        out[f"{a} vs {b}"] = col
    return pd.DataFrame(out)


def label_shares(tables: Dict[str, pd.DataFrame], feature: str) -> pd.DataFrame:
    """Share of events given each level of an ordinal feature, per model."""
    f = FEATURE_BY_NAME[feature]
    rows = {}
    for name, t in tables.items():
        s = t[feature].round().map(lambda v: f.levels[int(v) - 1]).value_counts(normalize=True)
        rows[name] = s.reindex(f.levels).fillna(0.0)
    return pd.DataFrame(rows).T


# ------------------------------------------------------------------ other summaries
def run_times(log_path) -> pd.DataFrame:
    """Per-model run time from the full-run log."""
    rows = []
    for line in Path(log_path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\S+) finished in ([\d.]+) h", line)
        if m:
            rows.append(dict(model=m.group(1), hours=float(m.group(2))))
    t = pd.DataFrame(rows).drop_duplicates("model", keep="last").set_index("model")
    t["minutes"] = (t["hours"] * 60).round().astype(int)
    return t


def gpu_line(log_path) -> str:
    lines = [l for l in Path(log_path).read_text(encoding="utf-8").splitlines() if l.startswith("GPU:")]
    return lines[-1] if lines else ""


def precision_effect(before: pd.DataFrame, after: pd.DataFrame) -> pd.Series:
    """Same model and prompt on two set-ups: share of identical labels per feature
    (Spearman for crowd size)."""
    idx = before.index.intersection(after.index)
    out = {}
    for f in FEATURE_NAMES:
        x, y = before.loc[idx, f], after.loc[idx, f]
        out[LABELS[f]] = (x.corr(y, method="spearman") if f == "expected_attendance"
                          else float((x == y).mean()))
    return pd.Series(out, name=f"{len(idx)} events")


def information_content(features: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """How much of each feature is explained by event type x venue, and how often
    an event departs from its group's most common value."""
    g = ev.set_index("event_id").loc[features.index]
    group = g["category"] + "|" + g["subcategory"].astype(str) + "|" + g["venue"]
    rows = []
    for f in FEATURE_NAMES:
        y = features[f].astype(float)
        tot = ((y - y.mean()) ** 2).sum()
        within = (y - y.groupby(group).transform("mean")).pow(2).sum()
        mode = y.round(3).groupby(group).transform(lambda s: s.mode().iloc[0])
        rows.append(dict(feature=LABELS[f], share_explained_by_group=1 - within / tot,
                         events_off_group_mode=float((y.round(3) != mode).mean())))
    return pd.DataFrame(rows).set_index("feature")


def paired_agreement(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Two feature tables for the same events (e.g. named vs masked teams):
    per feature, the share of identical labels (Spearman for crowd size),
    over the events that both tables answered."""
    rows = []
    for f in FEATURE_NAMES:
        if f not in a or f not in b:
            continue
        both = pd.concat([a[f], b[f]], axis=1, join="inner").dropna()
        if both.empty:
            continue
        x, y = both.iloc[:, 0], both.iloc[:, 1]
        crowd = f == "expected_attendance"
        rows.append(dict(feature=LABELS[f], measure="Spearman" if crowd else "same label",
                         value=x.corr(y, method="spearman") if crowd else float((x == y).mean()),
                         n_events=len(both)))
    return pd.DataFrame(rows).set_index("feature")


def stage_effect(features: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Sports only: predicted crowd size by game stage, compared within each venue
    (so a venue mix that differs between stages does not drive the result)."""
    d = features.join(ev.set_index("event_id")[["category", "stage", "venue"]], how="inner")
    d = d[(d.category == "sports") & d.stage.isin(["preseason", "regular", "postseason"])]
    d = d.assign(people=np.expm1(d["expected_attendance"]))
    med = d.groupby(["venue", "stage"]).people.median().unstack()
    rows = []
    for st in ("preseason", "postseason"):
        m = med[[st, "regular"]].dropna()
        ratio = m[st] / m["regular"]
        rows.append(dict(stage=st, venues_with_both=len(m), venues_higher=int((ratio > 1).sum()),
                         venues_lower=int((ratio < 1).sum()),
                         median_ratio_to_regular=float(ratio.median()),
                         high_stakes_share=float(d.loc[d.stage == st, "high_stakes"].mean())))
    rows.append(dict(stage="regular", venues_with_both=np.nan, venues_higher=np.nan,
                     venues_lower=np.nan, median_ratio_to_regular=1.0,
                     high_stakes_share=float(d.loc[d.stage == "regular", "high_stakes"].mean())))
    out = pd.DataFrame(rows).set_index("stage").loc[["preseason", "regular", "postseason"]]
    cols = ["venues_with_both", "venues_higher", "venues_lower"]
    out[cols] = out[cols].astype("Int64")
    return out


def capacity_copying(tables: Dict[str, pd.DataFrame], ev: pd.DataFrame) -> pd.Series:
    """Share of events whose predicted crowd equals the venue capacity written in
    the prompt (venues.py), per model."""
    from .venues import capacity_text
    e = ev.set_index("event_id")
    cap = e.apply(lambda r: capacity_text(r["venue"], r["subcategory"]), axis=1).dropna()
    cap = cap.map(lambda s: float(re.search(r"([\d,]+)", s).group(1).replace(",", "")))
    out = {}
    for name, t in tables.items():
        people = np.expm1(t["expected_attendance"]).reindex(cap.index)
        out[name] = float((people.round() == cap).mean())
    return pd.Series(out, name=f"share of {len(cap):,} events at venues with a capacity line")
