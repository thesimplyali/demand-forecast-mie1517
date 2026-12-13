"""Consistency measures that need no ground truth.

ICC formulas follow McGraw & Wong (1996) / Shrout & Fleiss (1979):
  ICC(1)   one-way random, single measure: repeated samples of one model
           (the "raters" are interchangeable runs)
  ICC(A,1) two-way random, absolute agreement, single measure: several models
           (the same models rate every event)
Interpretation bands often used (Koo & Li 2016): <0.5 poor, 0.5-0.75 moderate,
0.75-0.9 good, >0.9 excellent.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd

from .schema import FEATURE_BY_NAME, FEATURES


def icc(matrix) -> Dict[str, float]:
    """matrix: items x raters, no missing values. Returns ICC1 and ICC_A1."""
    x = np.asarray(matrix, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    n, k = x.shape if x.ndim == 2 else (0, 0)
    res = {"n_items": int(n), "k_raters": int(k), "icc1": np.nan, "icc_a1": np.nan}
    if n < 2 or k < 2:
        return res
    grand = x.mean()
    row_m, col_m = x.mean(axis=1), x.mean(axis=0)
    ss_rows = k * ((row_m - grand) ** 2).sum()
    ss_cols = n * ((col_m - grand) ** 2).sum()
    ss_tot = ((x - grand) ** 2).sum()
    ss_within = ss_tot - ss_rows
    ss_err = ss_tot - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msw = ss_within / (n * (k - 1))
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    d1 = msr + (k - 1) * msw
    d2 = msr + (k - 1) * mse + k * (msc - mse) / n
    res["icc1"] = (msr - msw) / d1 if d1 > 0 else np.nan
    res["icc_a1"] = (msr - mse) / d2 if d2 > 0 else np.nan
    return res


def _matrix(long: pd.DataFrame, feature: str, by: str) -> pd.DataFrame:
    sub = long[long.feature == feature]
    return sub.pivot_table(index="event_id", columns=by, values="encoded", aggfunc="first")


def _agreement(mat: pd.DataFrame) -> Dict[str, float]:
    m = mat.dropna()
    if len(m) == 0 or m.shape[1] < 2:
        return {"all_equal": np.nan, "pairwise_equal": np.nan}
    vals = m.to_numpy()
    all_eq = (vals == vals[:, :1]).all(axis=1).mean()
    pairs = [(vals[:, a] == vals[:, b]).mean() for a, b in combinations(range(vals.shape[1]), 2)]
    return {"all_equal": float(all_eq), "pairwise_equal": float(np.mean(pairs))}


def reliability_table(long: pd.DataFrame, by: str) -> pd.DataFrame:
    """One row per feature. by="sample" for repeated runs of one model,
    by="model" for agreement between models."""
    rows = []
    for f in FEATURES:
        mat = _matrix(long, f.name, by)
        if mat.empty:
            continue
        r = icc(mat.to_numpy())
        row = {"feature": f.name, "kind": f.kind, **r}
        if f.kind != "count":
            row.update(_agreement(mat))
        else:
            # Spearman between raters, averaged over pairs
            m = mat.dropna()
            cors = [m.iloc[:, a].corr(m.iloc[:, b], method="spearman")
                    for a, b in combinations(range(m.shape[1]), 2)] if m.shape[1] > 1 else []
            row["mean_spearman"] = float(np.nanmean(cors)) if cors else np.nan
        row["sd_of_values"] = float(np.nanstd(mat.to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def validity_summary(records: pd.DataFrame) -> pd.DataFrame:
    """How often answers were valid at once, after repair, or never."""
    r = records.copy()
    r["status"] = np.where(~r["valid"], "failed",
                           np.where(r["n_repairs"] > 0, "valid_after_repair", "valid_first_try"))
    if "skipped" in r:
        r.loc[r["skipped"].fillna(False).astype(bool), "status"] = "no_call_needed"
    t = r.groupby(["model", "tag", "stage", "status"]).size().unstack(fill_value=0)
    t["total"] = t.sum(axis=1)
    return t


def revision_summary(records: pd.DataFrame) -> pd.DataFrame:
    """For V4: how often the critic raised issues and how often the author changed values."""
    rev = records[records.stage == "revise"]
    if rev.empty:
        return pd.DataFrame()
    rows = []
    for (model, tag), g in rev.groupby(["model", "tag"]):
        n = len(g)
        with_issues = (~g["skipped"].fillna(False).astype(bool)).sum()
        n_len = lambda col: g[col].apply(lambda c: len(c) if isinstance(c, list) else 0).sum()
        issues, changed, adopted = n_len("issues"), n_len("changed"), n_len("adopted")
        rows.append(dict(author=model, tag=tag, answers=n, with_issues=int(with_issues),
                         issues_raised=int(issues), suggestions_adopted=int(adopted),
                         values_changed=int(changed),
                         adopt_rate=float(adopted / issues) if issues else np.nan))
    return pd.DataFrame(rows)
