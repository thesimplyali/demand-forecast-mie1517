"""Write every pilot table to one folder (CSV), plus a short text summary.

Variants:
  V1  author model, greedy
  V2  author model, median over samples
  V3  median over all models (greedy)
  V4  author model after critique by the critic model
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import aggregate, prompts, reliability, sanity
from .schema import DEFAULT_GROUPS


def build_report(cache, events: pd.DataFrame, models: List[str], out_dir,
                 groups=DEFAULT_GROUPS, critic: Optional[str] = None,
                 sample_tag: str = "sample", extra_models=()) -> dict:
    """models: the open models (author first) used for V1-V4.
    extra_models: (model, tag) pairs reported on their own, e.g.
    [("gemini-3.8-flash", "api_default")]; their samples (tag + "_sample") give a V2 table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pv = prompts.prompt_version(groups)
    recs = aggregate.records_frame(cache, pv)
    recs = recs[recs.event_id.isin(set(events.event_id))]
    long = aggregate.long_values(recs)
    author = models[0]
    critic = critic or (models[1] if len(models) > 1 else None)

    tables = {}
    for m in models:
        t = aggregate.single(long, m)
        if len(t):
            tables[f"V1_{m.split('/')[-1]}"] = t
    t = aggregate.over_samples(long, author, sample_tag)
    if len(t):
        tables["V2_samples"] = t
    if len(models) > 1:
        tables["V3_panel"] = aggregate.over_models(long, models)
    if critic:
        t = aggregate.revised(long, author, critic)
        if len(t):
            tables["V4_critique_revise"] = t
    extra_agree = []
    for m, tag in extra_models:
        short = m.split("/")[-1]
        t = aggregate.single(long, m, tag=tag)
        if len(t):
            tables[f"V1_{short}"] = t
            # agreement of this model with the author model, same events
            pair = long[(long.stage == "answer") & (long["sample"] == 0) & (
                ((long.model == author) & (long.tag == "greedy")) | ((long.model == m) & (long.tag == tag)))]
            pair = pair.assign(model=pair.model.where(pair.model != m, short))
            a = reliability.reliability_table(pair, by="model")
            a.insert(0, "pair", f"{author.split('/')[-1]} vs {short}")
            extra_agree.append(a)
        t = aggregate.over_samples(long, m, tag + "_sample")
        if len(t):
            tables[f"V2_samples_{short}"] = t
            samp_m = long[(long.model == m) & (long.tag == tag + "_sample") & (long.stage == "answer")]
            reliability.reliability_table(samp_m, by="sample").to_csv(
                out / f"reliability_samples_{short}.csv", index=False)
    if extra_agree:
        pd.concat(extra_agree).to_csv(out / "agreement_with_extra_models.csv", index=False)

    for name, t in tables.items():
        t.to_csv(out / f"features_{name}.csv")

    summary = {"prompt_version": pv, "n_events": int(events.event_id.nunique()),
               "n_records": int(len(recs)), "variants": list(tables)}
    vs = reliability.validity_summary(recs)
    vs.to_csv(out / "validity.csv")

    samp = long[(long.model == author) & (long.tag == sample_tag) & (long.stage == "answer")]
    if len(samp):
        reliability.reliability_table(samp, by="sample").to_csv(out / "reliability_samples.csv", index=False)
    greedy = long[(long.tag == "greedy") & (long.stage == "answer") & (long["sample"] == 0)
                  & long.model.isin(models)]
    if greedy.model.nunique() > 1:
        reliability.reliability_table(greedy, by="model").to_csv(out / "agreement_models.csv", index=False)
    rv = reliability.revision_summary(recs)
    if len(rv):
        rv.to_csv(out / "revision_summary.csv", index=False)

    # leakage test: same author model with team names hidden (sports only)
    named_masked = long[(long.model == author) & (long.stage == "answer") & (long["sample"] == 0)
                        & long.tag.isin(["greedy", "greedy_masked"])]
    if named_masked.tag.nunique() == 2:
        both = named_masked[named_masked.event_id.isin(
            set(named_masked.loc[named_masked.tag == "greedy_masked", "event_id"]))]
        reliability.reliability_table(both, by="tag").to_csv(out / "leakage_named_vs_masked.csv",
                                                             index=False)

    checks = []
    for name, t in tables.items():
        c = sanity.run_checks(events, t)
        c.insert(0, "variant", name)
        checks.append(c)
    if checks:
        pd.concat(checks).to_csv(out / "sanity_checks.csv", index=False)

    # readable answers of the author model next to the event text
    v1 = tables.get(f"V1_{author.split('/')[-1]}")
    if v1 is not None:
        r = recs[(recs.model == author) & (recs.tag == "greedy") & (recs.stage == "answer")]
        reasons = r.pivot_table(index="event_id", columns="group", values="reasoning", aggfunc="first")
        reasons.columns = [f"reasoning_{c}" for c in reasons.columns]
        look = (events.set_index("event_id")[["city", "category", "venue", "text"]]
                .join(v1[[c for c in v1.columns if "__" not in c]], how="inner").join(reasons))
        look.insert(4, "attendance_people", aggregate.attendance_people(look))
        look.to_csv(out / "author_answers_readable.csv")
    pd.Series(summary).to_json(out / "summary.json", indent=2)
    return summary
