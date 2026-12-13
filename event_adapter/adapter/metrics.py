"""Scores on post-event cell-hours, in departures."""
import numpy as np
import pandas as pd


def score(actual, predicted):
    err = actual - predicted
    return {"n": int(len(err)), "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean())}  # bias = actual - forecast; positive means the forecast is too low


def cluster_bootstrap(rows, a, b, cluster="date", draws=2000, seed=1517):
    """MAE(b) - MAE(a) over post-event cell-hours and its 95% interval, resampling whole clusters. The default
    cluster is the event date, so events on the same night (which share citywide conditions) are drawn together.
    The draws depend only on the clusters and the seed, so intervals for different pairs use the same draws."""
    g = rows.assign(ea=(rows["actual"] - rows[a]).abs(), eb=(rows["actual"] - rows[b]).abs()).groupby(cluster)
    s = g[["ea", "eb"]].sum().to_numpy()
    n = g.size().to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(n), size=(draws, len(n)))
    diff = (s[pick, 1].sum(1) - s[pick, 0].sum(1)) / n[pick].sum(1)
    point = (s[:, 1].sum() - s[:, 0].sum()) / n.sum()
    return {"delta_MAE": float(point), "ci_low": float(np.percentile(diff, 2.5)),
            "ci_high": float(np.percentile(diff, 97.5)), "clusters": int(len(n))}


def breakdown(rows, forecasts):
    """Scores of each forecast column overall and by phase, league and venue."""
    out = []
    groups = [("all", None), ("phase", "phase"), ("league", "league"), ("venue", "venue_name")]
    for scope, col in groups:
        parts = [("all", rows)] if col is None else list(rows.groupby(col))
        for value, part in parts:
            for name in forecasts:
                out.append({"scope": scope, "group": str(value), "forecast": name,
                            **score(part["actual"].to_numpy(), part[name].to_numpy())})
    return pd.DataFrame(out)


def seed_bootstrap(rows, ref, cand, cluster="date", draws=2000, seed=1517):
    """MAE change of a single trained adapter: mean over seeds of MAE(candidate) minus mean over seeds of
    MAE(reference). `ref` and `cand` are lists of forecast columns, one per seed (a baseline is a list of one). The 95%
    interval resamples both the clusters (event dates) and, independently, the seeds of each forecast, so it covers
    the variation between training runs as well as between nights."""
    cols = list(ref) + list(cand)
    err = pd.DataFrame({c: (rows["actual"] - rows[c]).abs() for c in cols})
    s = err.groupby(rows[cluster]).sum().to_numpy()  # (clusters, columns)
    n = rows.groupby(cluster).size().to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(n), size=(draws, len(n)))
    counts = np.zeros((draws, len(n)))
    np.add.at(counts, (np.arange(draws)[:, None], pick), 1)
    mae = (counts @ s) / (counts @ n)[:, None]  # (draws, columns)
    i = np.arange(draws)[:, None]
    r = rng.integers(0, len(ref), size=(draws, len(ref)))
    c = rng.integers(0, len(cand), size=(draws, len(cand))) + len(ref)
    diff = mae[i, c].mean(1) - mae[i, r].mean(1)
    full = s.sum(0) / n.sum()
    return {"delta_MAE": float(full[len(ref):].mean() - full[:len(ref)].mean()),
            "ci_low": float(np.percentile(diff, 2.5)), "ci_high": float(np.percentile(diff, 97.5)),
            "clusters": int(len(n)),
            "share_of_seed_pairs_better": float((full[len(ref):, None] < full[None, :len(ref)]).mean())}
