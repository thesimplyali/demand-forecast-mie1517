"""Verify the frozen matched-capacity fits and measure the value of the event block."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ADDENDUM = Path(__file__).resolve().parents[1]
ROOT = ADDENDUM.parents[2]
REF = ROOT / "outputs/nyc_stage1/event_masked_pipeline_001"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REF))
from run_pipeline import ABL, DIAG, HGB, SPATIAL, core, digest, forecasts, old_hgb, read, write

VARIANTS = ("baseline", "calendar", "structured", "gated")
METRICS = ("MAE", "RMSE", "bias")
CELL_UNITS = "departures per active 1,000 m cell-hour"
CITY_UNITS = "departures per hour on the 247-cell footprint"
SEED = 1517
DRAWS = 10_000


def byte_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def components(error):
    return np.abs(error), error ** 2, error


def aggregate(matrix):
    values = np.asarray(matrix, dtype=np.float64).reshape(-1, 3).mean(axis=0)
    values[1] = np.sqrt(values[1])
    return dict(zip(METRICS, values, strict=True))


def metrics(err):
    return aggregate(np.column_stack(components(np.asarray(err, dtype=np.float64).ravel())))


def week(time):
    return pd.DatetimeIndex(time).to_period("W-SUN")


def schedule_and_training_audit():
    plan = read(REF / "fit_plan.json")
    source = read(REF / "mask/metadata.json")
    features = pd.read_parquet(REF / "mask/event_features_heuristic.parquet")
    with np.load(REF / "mask/event_exposure.npz", allow_pickle=False) as f:
        hours = pd.DatetimeIndex(f["hours"])
        mask = f["exposed"]
    assert hours[-1] < core.TEST_START
    with TemporaryDirectory(prefix="nyc-event-feature-replay-") as tmp:
        regenerated, catalog = core.schedule_features(Path(tmp), plan["grid"], tuple(plan["shape"]), hours,
                                                     source["event_sha256"])
        pd.testing.assert_frame_equal(regenerated, features)
    keys = hours.get_indexer(features.target_hour)
    assert (keys >= 0).all() and features.latest_known_by.le(features.target_hour).all()
    assert not features.duplicated(["target_hour", "cell_id"]).any()
    reconstructed = np.zeros_like(mask)
    reconstructed[keys, features.cell_id.to_numpy()] = True
    np.testing.assert_array_equal(mask, reconstructed)
    assert not catalog.strict_eligible.any()
    assert pd.read_parquet(REF / "mask/event_features_strict.parquet").empty
    assert set(old_hgb.EVENTS) == set(core.EVENT_FEATURES) | {"strict_schedule_verified"}

    meta = read(REF / "correction/model_provenance.json")
    plan = read(REF / "forward_folds.json")
    blocks, stitched = core.load_training_folds(REF, plan)
    assert stitched[-1] < core.VAL_START
    archive = HGB / "1000m/sampling_keys.npz"
    assert digest(archive) == read(ABL / "sampling_provenance.json")["sample_keys_sha256"]
    combined = []
    details = []
    with np.load(archive, allow_pickle=False) as sample:
        for i, (fold, clock, active, baseline, actual) in enumerate(blocks):
            x, exposed, _ = old_hgb.design(clock, active, baseline, features)
            independently_built, _ = core.event_matrix(features, clock, active)
            np.testing.assert_array_equal(x[:, :old_hgb.WIDTH][:, -1], baseline)
            np.testing.assert_array_equal(x[:, old_hgb.WIDTH:-1], independently_built)
            assert not x[:, -1].any() and not x[~exposed, old_hgb.WIDTH:].any()
            chosen, weights, counts = old_hgb.sample_rows(exposed, "1000m", i)
            np.testing.assert_array_equal(chosen, sample[f"{fold}_active_row"])
            np.testing.assert_array_equal(weights, sample[f"{fold}_inverse_probability_weight"])
            row = np.column_stack((clock.asi8[chosen // active.sum()],
                                   np.flatnonzero(active)[chosen % active.sum()]))
            labels = (actual - baseline)[chosen]
            proof = meta["folds"][i]
            assert proof["fold"] == fold and all(proof[k] == v for k,v in counts.items())
            assert proof["sample_row_keys_sha256"] == byte_hash(row)
            assert proof["masked_targets_sha256"] == byte_hash(labels)
            details.append({"fold": fold, "first": str(clock[0]), "last": str(clock[-1]), **counts,
                            "row_keys_sha256": byte_hash(row), "target_sha256": byte_hash(labels),
                            "shared_feature_matrix_sha256": byte_hash(x[chosen, :old_hgb.WIDTH]),
                            "structured_matrix_sha256": byte_hash(x[chosen])})
            combined.append({"x": x[chosen], "residual": labels, "weights": weights})
    x, y, weights = old_hgb.joined_sample(combined)
    assert len(y) == meta["sampled_forward_rows"] == 366070
    assert byte_hash(weights) == meta["normalised_weight_sha256"]
    assert sum(row["sample_exposed"] for row in details) == 6070

    paths = {tag: REF / "correction" / f"hgb_{tag}.joblib" for tag in ("calendar","structured")}
    models = {tag: joblib.load(p) for tag, p in paths.items()}
    cal, structured = models["calendar"], models["structured"]
    assert cal.get_params() == structured.get_params() == meta["models"]["calendar"]["parameters"]
    assert cal.n_iter_ == structured.n_iter_ == cal.max_iter == 100 and cal.max_leaf_nodes == 31
    assert cal.n_features_in_ == old_hgb.WIDTH and structured.n_features_in_ == x.shape[1]
    usage = []
    for key, model in models.items():
        model_meta = meta["models"][key]
        assert digest(paths[key]) == model_meta["sha256"] and model.get_params() == model_meta["parameters"]
        names = (old_hgb.FEATURES + old_hgb.EVENTS)[:model.n_features_in_]
        assert model_meta["feature_names"] == names
        counts = np.zeros(len(names), dtype=int)
        gains = np.zeros(len(names), dtype=float)
        for boosting_round in model._predictors:  # Inspect the pinned sklearn fitted tree arrays.
            nodes = boosting_round[0].nodes
            assert int(nodes["is_leaf"].sum()) <= model.max_leaf_nodes
            split = nodes[~nodes["is_leaf"].astype(bool)]
            np.add.at(counts, split["feature_idx"], 1)
            np.add.at(gains, split["feature_idx"], split["gain"])
        for i, name in enumerate(names):
            usage.append({"variant": key, "feature": name, "block": "event" if name in old_hgb.EVENTS else "shared",
                          "split_nodes": counts[i], "gain_share_all_nodes": gains[i] / gains.sum(),
                          "nonzero_sampled_rows": int(np.count_nonzero(x[:, i]))})
    audit = {
        "matched_capacity_parameters": cal.get_params(), "training_rows_for_both_models": len(y), "folds": details,
        "training_labels_sha256": byte_hash(y), "normalised_training_weights_sha256": byte_hash(weights),
        "catalog_rows": len(catalog), "catalog_sha256": source["event_sha256"],
        "distinct_schedule_rows_reproduced": len(features), "strict_schedule_rows": 0,
        "schedule_alignment": "Rebuilt from schedule-only columns on the original grid and confirmed exactly by hour and cell.",
        "availability": "All contributors have known_by <= forecast origin under heuristic policy; strict coverage zero.",
        "inputs": {"calendar": old_hgb.FEATURES, "additional_event_block": old_hgb.EVENTS},
        "expected_end_bases_of_point_events": sorted(catalog.loc[catalog.heuristic_eligible,"end_time_basis"].unique()),
        "leakage_check": ("Event block reproduced independently of trip demand and residuals. Forward target labels "
                          "equal actual minus frozen pre-origin forecasts. Attendance, text, game outcomes and "
                          "realized trip outcomes are not in either design matrix."),
    }
    return features, models, pd.DataFrame(usage), audit


def matched_data(hours, actual, active, exposure):
    matched = pd.read_parquet(DIAG / "primary_cell_hour_errors.parquet", filters=[("model","==","1000m_direct")])
    h, c = hours.get_indexer(matched.target_hour), matched.cell_id.to_numpy()
    assert (h >= 0).all() and active[c].all()
    np.testing.assert_array_equal(actual[h,c], matched.actual)
    assert not exposure[h[matched.kind.eq("control")], c[matched.kind.eq("control")]].any()
    assert matched.event_id.nunique() == 56
    assert matched.kind.value_counts().to_dict() == {"control": 3567, "event": 1631}
    assert matched[["event_id", "shift_days"]].drop_duplicates().shift_days.ne(0).sum() == 123
    assert not matched.duplicated(["event_id", "shift_days", "target_hour", "cell_id"]).any()
    return matched, h, c


def paired_blocks(start, finish, groups, weights=None):
    """Percentile intervals for a paired estimator, clustering both sides jointly."""
    components_pair = np.column_stack((*components(start), *components(finish))) if weights is None else (
        np.concatenate([start, finish], axis=1))
    weights = np.ones(len(start)) if weights is None else weights
    by_week = pd.DataFrame(components_pair).assign(week=groups, n=weights).groupby("week").sum()
    n = len(by_week)
    if n < 2:
        return []
    counts = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    draws = counts @ by_week.to_numpy()
    draws = draws[:, :6] / draws[:, 6:]
    draws[:, [1,4]] = np.sqrt(draws[:, [1,4]])
    point = by_week.to_numpy().sum(axis=0)
    point = point[:6] / point[6]
    point[[1,4]] = np.sqrt(point[[1,4]])
    difference = draws[:, 3:] - draws[:, :3]
    return [{"metric": m, "first": point[k], "second": point[k+3], "second_minus_first": point[k+3]-point[k],
             "lower_95": np.quantile(difference[:,k], .025), "upper_95": np.quantile(difference[:,k], .975),
             "week_blocks": n, "bootstrap_draws": DRAWS, "seed": SEED} for k, m in enumerate(METRICS)]


def matched_components(obs, err, scope):
    v = pd.DataFrame(dict(zip(("ae","se","bias"), components(err), strict=True)))
    v["event_id"], v["event_start"] = obs.event_id.to_numpy(), obs.event_start.to_numpy()
    return v.loc[scope].groupby(["event_id","event_start"]).mean()


def matched_slices(obs):
    for kind in ("event","control"):
        sample = obs.kind.eq(kind).to_numpy()
        yield f"matched_{kind}", "all", "all", sample
        for by in ("venue","phase"):
            for name in sorted(obs.loc[sample,by].unique()):
                yield f"matched_{kind}", by, name, sample & obs[by].eq(name).to_numpy()


def score_rows(hours, active, exposure, obs, ih, ic, error):
    sizes = []
    for scope, support in (("overall", np.broadcast_to(active, error.shape)), ("event_exposed", exposure),
                           ("outside_event", active & ~exposure)):
        sizes.append(dict(scope=scope, group_type="all", group="all", observations=int(support.sum()),
                          events=None, units=CELL_UNITS, **metrics(error[support])))
    city = error[:,active].sum(axis=1)
    sizes.append(dict(scope="citywide_totals", group_type="all", group="all", observations=len(hours),
                      events=None, units=CITY_UNITS, **metrics(city)))
    for scope, by, group, keep in matched_slices(obs):
        m = matched_components(obs, error[ih,ic], keep)
        sizes.append(dict(scope=scope, group_type=by, group=group, observations=int(keep.sum()),
                          events=len(m), units=CELL_UNITS, **aggregate(m)))
    return sizes


def contrasts(scores):
    keys = ["scope","group_type","group"]
    pairs = []
    for system in ("A","B"):
        score = scores[scores.system.eq(system)].set_index(keys+["variant"])
        for first, second in (("baseline","calendar"), ("calendar","structured"), ("baseline","structured")):
            a,b = (score.xs(name,level="variant") for name in (first,second))
            for i, before, after in zip(a.index,a.itertuples(),b.itertuples(),strict=True):
                for m in METRICS:
                    x,y = getattr(before,m),getattr(after,m)
                    pairs.append({"system": system, "first": first, "second": second, **dict(zip(keys,i,strict=True)),
                                  "metric": m, "first_value": x, "second_value": y, "second_minus_first": y-x,
                                  "improvement_pct": (x-y)*100/x if m != "bias" and x else None,
                                  "observations": before.observations, "events": before.events, "units": before.units})
    return pd.DataFrame(pairs)


def event_ablation_uncertainty(hours, active, exposure, obs, ih, ic, errors):
    rows, concentration = [], []
    for system in ("A","B"):
        cal = errors[system]["calendar"]
        evt = errors[system]["structured"]
        for scope, support in (("overall", np.broadcast_to(active, cal.shape)), ("event_exposed", exposure),
                               ("outside_event", active & ~exposure)):
            a,b = [np.column_stack([(v*support).sum(axis=1) for v in components(e)]) for e in (cal,evt)]
            n = support.sum(axis=1)
            keep = n != 0
            for r in paired_blocks(a[keep], b[keep], week(hours[keep]), n[keep]):
                rows.append(dict(system=system, scope=scope, group_type="all", group="all", **r))
        for r in paired_blocks(cal[:,active].sum(axis=1),evt[:,active].sum(axis=1),week(hours)):
            rows.append(dict(system=system, scope="citywide_totals", group_type="all", group="all", **r))
        for scope, by, name, i in matched_slices(obs):
            a,b = [matched_components(obs, err[ih,ic], i) for err in (cal,evt)]
            pd.testing.assert_index_equal(a.index,b.index)
            for r in paired_blocks(a.to_numpy(), b.to_numpy(), week(a.index.get_level_values("event_start")), np.ones(len(a))):
                rows.append(dict(system=system, scope=scope, group_type=by, group=name, **r))
            if scope == "matched_event":
                delta = b.ae - a.ae
                concentration.append(dict(system=system, group_type=by, group=name, events=len(a),
                                          improved=int(delta.lt(0).sum()), worsened=int(delta.gt(0).sum()),
                                          tied=int(delta.eq(0).sum()), median_delta_MAE=delta.median(),
                                          mean_delta_MAE=delta.mean()))
        event = obs.kind.eq("event").to_numpy()
        for site in sorted(obs.loc[event,"venue"].unique()):
            i = event & obs.venue.ne(site).to_numpy()
            a,b = [matched_components(obs, err[ih,ic], i) for err in (cal,evt)]
            delta = b.ae - a.ae
            concentration.append(dict(system=system, group_type="exclude_venue", group=site, events=len(a),
                                      improved=int(delta.lt(0).sum()), worsened=int(delta.gt(0).sum()),
                                      tied=int(delta.eq(0).sum()), median_delta_MAE=delta.median(),
                                      mean_delta_MAE=delta.mean()))
    return pd.DataFrame(rows), pd.DataFrame(concentration)


def summarize_distribution(errors, hour, scope):
    rows = []
    for system, err in errors.items():
        flat = err.ravel()
        ae = np.abs(flat)
        tails = {f"abs_q{int(q*100):02d}":np.quantile(ae,q) for q in (.5,.9,.95,.99)}
        rows.append(dict(system=system, hour=hour, scope=scope, observations=len(flat), **metrics(flat), **tails,
                         underprediction_pct=100*np.mean(flat>0), overprediction_pct=100*np.mean(flat<0),
                         exact_pct=100*np.mean(flat==0), max_abs=ae.max()))
    return rows


def calendar_errors(hours, active, exposure, errors):
    cal = {s: errors[s]["calendar"] for s in ("A","B")}
    strata = {"cell": np.broadcast_to(active,exposure.shape), "event_exposed": exposure,
              "outside_event": active & ~exposure}
    daily = {s: e[:,active].sum(axis=1) for s,e in cal.items()}
    dist = []
    for name, support in strata.items():
        dist.extend(summarize_distribution({s: e[support] for s,e in cal.items()},"all",name))
    dist.extend(summarize_distribution(daily,"all","citywide"))
    for h in range(24):
        keep = hours.hour == h
        cell = {s:e[keep][:,active] for s,e in cal.items()}
        dist.extend(summarize_distribution(cell,h,"cell"))
        dist.extend(summarize_distribution({s:e[keep] for s,e in daily.items()},h,"citywide"))

    decomposition, changes = [], []
    for scope, (a,b) in {"cell":tuple(e[:,active].ravel() for e in cal.values()),
                         "citywide":tuple(daily.values())}.items():
        n = len(a)
        worst = np.maximum(np.abs(a), np.abs(b))
        q95,q99 = np.quantile(worst,[.95,.99])
        diff_abs = np.abs(b)-np.abs(a)
        diff_sq = b**2-a**2
        for label, take in (("below joint p95",worst<q95), ("joint p95–p99",(worst>=q95)&(worst<q99)),
                            ("at or above joint p99",worst>=q99)):
            decomposition.append(dict(scope=scope, tail_bin=label, observations=int(take.sum()),
                                      joint_p95=q95,joint_p99=q99, B_minus_A_abs_per_row=diff_abs[take].mean(),
                                      B_minus_A_MAE_contribution=diff_abs[take].sum()/n,
                                      B_minus_A_MSE_contribution=diff_sq[take].sum()/n))
        changes.append(dict(scope=scope, observations=n, B_lower_abs=int((diff_abs<0).sum()),
                            B_higher_abs=int((diff_abs>0).sum()), equal_abs=int((diff_abs==0).sum()),
                            median_abs_change=np.median(diff_abs), median_abs_change_magnitude=np.median(np.abs(diff_abs)),
                            B_minus_A_MAE=diff_abs.mean(), B_minus_A_MSE=diff_sq.mean()))
    return pd.DataFrame(dist), pd.DataFrame(decomposition), pd.DataFrame(changes)


def read_validation():
    path = REF / "validation_predictions.npz"
    with np.load(path, allow_pickle=False) as v:
        hours = pd.DatetimeIndex(v["hours"])
        assert hours.equals(pd.date_range(core.VAL_START, core.TEST_START-core.HOUR, freq="h"))
        a, active, exposure = v["actual"], v["active_mask"], v["native_exposure"]
        assert a.shape == (2208,464) and active.sum() == 247 and exposure.sum() == 1673
        assert not exposure[:,~active].any()
        predictions = {system:{v_name:v[f"{system}_{v_name}"] for v_name in VARIANTS} for system in ("A","B")}
    return hours,a,active,exposure,predictions


def archive_verify(scores):
    old = pd.read_csv(REF / "validation_metrics.csv")
    old = old[old.subset.isin(("overall","event_exposed","outside_event","citywide_totals"))]
    select = scores[scores.scope.isin(old.subset.unique())].rename(columns={"scope":"subset"})
    keys = ["system","variant","subset"]
    for col in (*METRICS, "observations"):
        np.testing.assert_allclose(select.set_index(keys)[col].sort_index(),old.set_index(keys)[col].sort_index(),
                                   atol=2e-6,rtol=1e-6)
    old = pd.read_csv(REF / "matched_venue_metrics.csv")
    old["scope"] = "matched_" + old.window
    select = scores[scores.scope.str.startswith("matched_")]
    keys = ["system","variant","scope","group_type","group"]
    for target,source in [(m,m) for m in METRICS]+[("observations","cell_hours"),("events","cases")]:
        np.testing.assert_allclose(select.set_index(keys)[target].sort_index(),old.set_index(keys)[source].sort_index(),
                                   atol=2e-6,rtol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ADDENDUM)
    out = parser.parse_args().output.resolve() / "analysis"
    features, models, usage, audit = schedule_and_training_audit()
    hours,actual,active,exposure,pred = read_validation()
    obs,ih,ic = matched_data(hours, actual, active, exposure)
    corr,_ = forecasts(hours,actual,pred["B"]["baseline"],active,exposure,features,models)
    for v in VARIANTS:
        np.testing.assert_array_equal(corr[v],pred["B"][v])
    np.testing.assert_array_equal(pred["A"]["baseline"][ih,ic],obs.prediction)
    errors = {s:{v: actual.astype(np.float64)-p for v,p in forecasts_.items()} for s,forecasts_ in pred.items()}
    scores = pd.DataFrame([dict(system=s,variant=v,**row) for s in errors for v in VARIANTS
                          for row in score_rows(hours,active,exposure,obs,ih,ic,errors[s][v])])
    archive_verify(scores)
    comparisons = contrasts(scores)
    intervals, concentration = event_ablation_uncertainty(hours,active,exposure,obs,ih,ic,errors)
    dist, tail, change = calendar_errors(hours,active,exposure,errors)
    out.mkdir(parents=True,exist_ok=False)
    for name,frame in [("validation_scores",scores),("score_contrasts",comparisons),("paired_event_intervals",intervals),
                       ("event_concentration",concentration),("fitted_feature_usage",usage),("calendar_error_distribution",dist),
                       ("calendar_tail_decomposition",tail),("calendar_paired_changes",change)]:
        frame.to_csv(out / f"{name}.csv",index=False)
    audited_paths = [Path(__file__).resolve(), REF/"validation_predictions.npz", REF/"experiment.json", ABL/"sampling_provenance.json",
                     HGB/"1000m/sampling_keys.npz", REF/"correction/model_provenance.json",
                     REF/"mask/event_features_heuristic.parquet", REF/"mask/event_features_strict.parquet",
                     REF/"mask/event_exposure.npz", SPATIAL/"validation_common_grid.npz", core.CSV_EVENTS,
                     DIAG/"primary_cell_hour_errors.parquet"]
    audit.update({"source_hashes":{str(p.relative_to(ROOT)):digest(p) for p in audited_paths},
                  "archived_masked_forecasts_replay_exact":True, "archived_main_metrics_reproduced":True,
                  "matched_events":56, "matched_controls":123, "validation_hours":len(hours),
                  "first_validation_hour":str(hours[0]), "last_validation_hour":str(hours[-1]),
                  "holdout_opened":False})
    write(out / "feature_and_support_verification.json",audit)
    print(f"Verified {audit['training_rows_for_both_models']:,} shared training rows, all archived masked forecasts, and 56 cases.")


if __name__ == "__main__":
    with threadpool_limits(limits=6,user_api="openmp"),threadpool_limits(limits=4,user_api="blas"):
        main()
