"""Post-event comparisons and the summary tables, from the validation predictions (one row per post-event
cell-hour, one column per forecast)."""
import numpy as np
import pandas as pd

from .metrics import breakdown, cluster_bootstrap, seed_bootstrap

META = ["target_hour", "cell", "event", "date", "venue_name", "league", "phase", "actual"]
BASELINES = ["baseline", "flag"]  # the masked baseline (M1-CW recipe) and the event-flag baseline
PAIRS = [("timing", "venue"), ("venue", "llm"), ("timing", "llm")]  # (reference, candidate)
SUBSETS = {"all": None, "without WNBA": ("league", "WNBA")}  # sensitivity: drop the league with the largest NYC gains


def seed_columns(rows, variant):
    return [c for c in rows.columns if c.startswith(variant + "/seed")]


def comparisons(rows, variants):
    """The flag baseline vs the baseline, each adapter vs both baselines, and the nested pairs, on all rows and on
    each sensitivity subset (when it removes something). 'single adapter' resamples seeds and event dates;
    'seed-averaged forecast' resamples event dates only."""
    out = []
    pairs = ([("baseline", "flag")] + [(b, v) for b in BASELINES for v in variants]
             + [(a, b) for a, b in PAIRS if a in variants and b in variants])
    for subset, rule in SUBSETS.items():
        part = rows if rule is None else rows[rows[rule[0]] != rule[1]]
        if rule is not None and len(part) == len(rows):
            continue
        for ref, cand in pairs:
            cols = {name: [name] if name in BASELINES else seed_columns(part, name) for name in (ref, cand)}
            out.append({"subset": subset, "reference": ref, "candidate": cand, "kind": "single adapter",
                        **seed_bootstrap(part, cols[ref], cols[cand])})
            out.append({"subset": subset, "reference": ref, "candidate": cand, "kind": "seed-averaged forecast",
                        **cluster_bootstrap(part, ref, cand)})
    return pd.DataFrame(out)


def summary(rows, variants, seeds, title="validation (July-September 2024)"):
    """Breakdown table, comparisons table and the post-event part of summary.md."""
    forecasts = BASELINES + [c for v in variants for c in seed_columns(rows, v)] + variants
    table = breakdown(rows, forecasts)
    comp = comparisons(rows, variants)

    overall = table[table["scope"] == "all"].set_index("forecast")
    per_seed = pd.DataFrame({v: overall.loc[seed_columns(rows, v), "MAE"].agg(["mean", "std", "min", "max"])
                             for v in variants}).T
    post = pd.DataFrame({"MAE per seed (mean)": per_seed["mean"], "sd": per_seed["std"], "min": per_seed["min"],
                         "max": per_seed["max"]}).reindex(BASELINES + variants)
    post.loc[BASELINES, "MAE per seed (mean)"] = overall.loc[BASELINES, "MAE"].to_numpy()
    post["MAE of seed-averaged forecast"] = overall.loc[BASELINES + variants, "MAE"]
    post["bias (seed-averaged)"] = overall.loc[BASELINES + variants, "bias"]

    def by(scope):
        t = table[(table["scope"] == scope) & table["forecast"].isin(BASELINES + variants)]
        t = t.pivot_table(index="group", columns="forecast", values="MAE", sort=False)[BASELINES + variants]
        n = table[(table["scope"] == scope) & (table["forecast"] == "baseline")].set_index("group")["n"]
        return t.assign(n=n)

    show = ["delta_MAE", "ci_low", "ci_high", "share_of_seed_pairs_better"]
    single = comp[comp["kind"] == "single adapter"].set_index(["subset", "reference", "candidate"])[show]
    averaged = comp[comp["kind"] == "seed-averaged forecast"].set_index(["subset", "reference", "candidate"])
    text = [
        f"# Post-event adapter: {title}\n",
        f"Post-event cell-hours: {len(rows)} from {rows['event'].nunique()} events on {rows['date'].nunique()} dates. "
        f"{len(seeds)} seeds per variant. baseline = the masked baseline (M1-CW recipe), the adapter's frozen base; "
        f"flag = the same model with the event mask as an input, trained on all cell-hours.\n",
        "## Post-event MAE (departures per cell-hour)\n",
        "```\n" + post.round(3).to_string() + "\n```\n",
        "## Change in post-event MAE: one trained adapter (candidate - reference)\n",
        "Mean over seeds. The 95% interval resamples event dates and seeds. share_of_seed_pairs_better is the share "
        "of (candidate seed, reference seed) pairs where the candidate has the lower MAE.\n",
        "```\n" + single.round(3).to_string() + "\n```\n",
        "## Change in post-event MAE: seed-averaged forecasts (interval resamples event dates only)\n",
        "```\n" + averaged[["delta_MAE", "ci_low", "ci_high"]].round(3).to_string() + "\n```\n",
        "## MAE by hour from the expected end (seed-averaged forecasts)\n",
        "```\n" + by("phase").round(2).to_string() + "\n```\n",
        "## MAE by league (seed-averaged forecasts)\n",
        "```\n" + by("league").round(2).to_string() + "\n```\n",
    ]
    return table, comp, "\n".join(text)
