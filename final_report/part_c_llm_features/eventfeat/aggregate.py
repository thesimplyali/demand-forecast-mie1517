"""Turn cached answers into feature tables, one per variant.

Encoding (schema.Feature.encode): count -> log1p(people), ordinal -> 1..k,
binary -> 0/1. When several answers are combined (samples or models):
  - count and ordinal: median of the encoded values
  - binary: mean (the share of "true"), which keeps the disagreement
  - "<feature>__sd": standard deviation across answers (an uncertainty feature)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .schema import DEFAULT_GROUPS, FEATURE_BY_NAME, FEATURES

FEATURE_NAMES = [f.name for f in FEATURES]


def records_frame(cache, prompt_version: Optional[str] = None) -> pd.DataFrame:
    recs = list(cache.records.values()) if hasattr(cache, "records") else list(cache)
    df = pd.DataFrame(recs)
    if prompt_version is not None and len(df):
        df = df[df["prompt_version"] == prompt_version]
    return df.reset_index(drop=True)


def long_values(records: pd.DataFrame) -> pd.DataFrame:
    """One row per (record, feature) with the raw and encoded value.
    Uses every field that passed validation, also from records where another
    field failed."""
    rows = []
    for r in records.itertuples(index=False):
        vals = getattr(r, "values", None)
        if not isinstance(vals, dict):
            continue
        for name, v in vals.items():
            f = FEATURE_BY_NAME.get(name)
            if f is None:
                continue
            rows.append(dict(event_id=r.event_id, model=r.model, tag=r.tag, stage=r.stage,
                             group=r.group, sample=r.sample, feature=name, value=v,
                             encoded=f.encode(v)))
    return pd.DataFrame(rows, columns=["event_id", "model", "tag", "stage", "group",
                                       "sample", "feature", "value", "encoded"])


def _combine(sub: pd.DataFrame, by: str) -> pd.DataFrame:
    """sub: rows of one event set; combine encoded values across `by`."""
    out = {}
    for feat, g in sub.groupby("feature"):
        kind = FEATURE_BY_NAME[feat].kind
        piv = g.pivot_table(index="event_id", columns=by, values="encoded", aggfunc="first")
        out[feat] = piv.mean(axis=1) if kind == "binary" else piv.median(axis=1)
        out[feat + "__sd"] = piv.std(axis=1, ddof=0)
        out[feat + "__n"] = piv.notna().sum(axis=1)
    return pd.DataFrame(out)


def _order(df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for n in FEATURE_NAMES:
        for suffix in ("", "__sd", "__n"):
            if n + suffix in df.columns:
                cols.append(n + suffix)
    return df[cols]


def single(long: pd.DataFrame, model: str, tag: str = "greedy", stage: str = "answer") -> pd.DataFrame:
    sub = long[(long.model == model) & (long.tag == tag) & (long.stage == stage) & (long["sample"] == 0)]
    wide = sub.pivot_table(index="event_id", columns="feature", values="encoded", aggfunc="first")
    return _order(wide)


def over_samples(long: pd.DataFrame, model: str, tag: str = "sample") -> pd.DataFrame:
    sub = long[(long.model == model) & (long.tag == tag) & (long.stage == "answer")]
    return _order(_combine(sub, "sample"))


def over_models(long: pd.DataFrame, models: List[str], tag: str = "greedy") -> pd.DataFrame:
    sub = long[long.model.isin(models) & (long.tag == tag) & (long.stage == "answer")
               & (long["sample"] == 0)]
    return _order(_combine(sub, "model"))


def revised(long: pd.DataFrame, author: str, critic: str, author_tag: str = "greedy") -> pd.DataFrame:
    return single(long, author, tag=f"revise|{critic}|{author_tag}", stage="revise")


def attendance_people(table: pd.DataFrame) -> pd.Series:
    """Back-transform the attendance column to people (for reading tables)."""
    return np.expm1(table["expected_attendance"]).round()
