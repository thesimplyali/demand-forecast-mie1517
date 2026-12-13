"""Compare weighted HistGradientBoosting residual models on frozen NYC forecasts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RIDGE = HERE.parent / "residual_correction_comparison_001"
OLDER = HERE.parent / "residual_correction_001"
DIAGNOSTIC = HERE.parent / "event_analysis_001"
sys.dont_write_bytecode = True
sys.path.insert(0, str(RIDGE))
import run_comparison as compare
from src.demand import target_positions

core = compare.core
SCALES = ("500m", "1000m")
FEATURES = ["local_hour", "day_of_week", "weekend", "month_sin", "month_cos", "stage1_forecast"]
EVENTS = core.EVENT_FEATURES + ["strict_schedule_verified"]
WIDTH = len(FEATURES)
CANDIDATES = [(15, 1.0), (31, 1.0), (15, 10.0)]
COMMON_PARAMS = dict(loss="squared_error", max_iter=100, max_bins=128, min_samples_leaf=40,
                     learning_rate=.07, early_stopping=False, categorical_features=None, random_state=1517)
SAMPLE_CAP = 120000
NAMES = ["uncorrected", "ridge_calendar", "ridge_structured", "ridge_gated",
         "hgb_calendar", "hgb_structured", "hgb_gated"]


def emit_json(path, obj):
    core.write_json(path, obj)


def design(hours, active, base, heuristic):
    known = np.column_stack((hours.hour, hours.dayofweek, hours.dayofweek >= 5, core.calendar(hours)[:, -2:]))
    calendar = np.column_stack((np.repeat(known, int(active.sum()), axis=0), base)).astype(np.float32)
    event, coverage = core.event_matrix(heuristic, hours, active)
    x = np.column_stack((calendar, event, np.zeros(len(base), dtype=np.float32)))
    exposed = event[:, 0] > 0
    if x.shape[1] != len(FEATURES) + len(EVENTS) or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    return x, exposed, coverage


def load_features(scale, event_sha):
    root = RIDGE / scale
    source, strict = (root / f"event_features_{kind}.parquet" for kind in ("heuristic", "strict"))
    if core.digest(core.CSV_EVENTS) != event_sha:
        raise ValueError("Event catalog hash changed")
    table = pd.read_parquet(source)
    if (not pd.read_parquet(strict).empty or table.duplicated(["target_hour", "cell_id"]).any()
            or not table.latest_known_by.le(table.target_hour).all()
            or table.target_hour.max() >= core.TEST_START):
        raise ValueError("Invalid archived availability or feature keys")
    features = json.loads((root / "feature_report.json").read_text())
    return table, features


def verify_forward(scale, root, meta, fold_blocks):
    if scale == "500m":
        source = WORKSPACE / "repo/data/processed/citibike/hourly_demand_2023_2024.parquet"
    else:
        source = compare.STAGE1 / "spatial_resolution_001/hourly_demand_1000m.parquet"
    if core.digest(source) != meta["provenance"][str(source.relative_to(WORKSPACE))]:
        raise ValueError("Source hourly demand changed")
    demand = pd.read_parquet(source, filters=[("hour","<",core.VAL_START)])
    eligible = target_positions(demand.index)
    hours = demand.index[eligible]
    values = demand.to_numpy()
    paths = [source, root / "forward_folds.json"]
    for record, (fold_id, clock, mask, base, actual) in zip(meta["folds"], fold_blocks, strict=True):
        train_end, selection_end, last = map(pd.Timestamp, (
            record["parameter_end_exclusive"], record["selection_end_exclusive"], record["forecast_end_exclusive"]))
        train_idx = eligible[hours < train_end]
        tail_idx = eligible[(hours >= train_end) & (hours < selection_end)]
        pred_idx = eligible[(hours >= selection_end) & (hours < last)]
        if (len(train_idx), len(tail_idx), len(pred_idx)) != (record["fit_targets"], record["selection_targets"], record["forward_targets"]):
            raise ValueError("Unexpected forward target counts")
        assert train_idx[-1] < tail_idx[0] <= tail_idx[-1] < pred_idx[0]
        assert fold_id == record["fold_id"]
        fold = root / "folds" / fold_id
        with np.load(fold / "forward_index.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["positions"], pred_idx)
        with np.load(fold / "validation_predictions.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["positions"], tail_idx)
            np.testing.assert_array_equal(data["active_mask"], mask)
        np.testing.assert_array_equal(clock, demand.index[pred_idx])
        np.testing.assert_array_equal(actual, values[pred_idx][:, mask].ravel())
        np.testing.assert_array_equal(mask, values[train_idx].sum(axis=0) > 0)
        assert float(values[demand.index < train_end].max()) == record["scale"]
        assert np.isfinite(base).all() and (base >= 0).all()
        paths.extend(fold / name for name in ("checkpoint.pt","forward_residuals.parquet","forward_index.npz",
                                              "validation_predictions.npz","config.json"))
    return paths


def sample_rows(exposure, scale, fold_index):
    seed = 1517 + 10 * int(scale.removesuffix("m")) + fold_index
    event_idx, rest = np.flatnonzero(exposure), np.flatnonzero(~exposure)
    size = min(SAMPLE_CAP, len(rest))
    chosen = np.sort(np.concatenate((event_idx, np.random.default_rng(seed).choice(rest, size=size, replace=False))))
    weight = np.where(exposure[chosen], 1.0, len(rest) / size)
    return chosen, weight, {"seed": seed, "source_rows": len(exposure), "source_exposed": len(event_idx),
                           "sample_rows": len(chosen), "sample_exposed": len(event_idx),
                           "sample_unexposed": size, "unexposed_inverse_probability_weight": len(rest) / size,
                           "represented_rows": float(weight.sum())}


def joined_sample(blocks):
    x, y, weights = [np.concatenate([b[k] for b in blocks]) for k in ("x","residual","weights")]
    return x, y, weights / weights.mean()


def train_resolution(out, scale, root, heuristic, expected_coverage):
    meta = json.loads((root / "forward_folds.json").read_text())
    folds, hours = core.load_training_folds(root, meta)
    if hours.max() >= core.VAL_START or [f[0] for f in folds] != ["2023Q4","2024Q1","2024Q2"]:
        raise ValueError("Unexpected correction training chronology")
    sources = verify_forward(scale, root, meta, folds)
    folder = out / scale
    folder.mkdir()
    samples, sampling, validation = [], {}, None
    keys = {}
    for k, (fold_id, clock, active, base, actual) in enumerate(folds):
        x, exposed, cover = design(clock, active, base, heuristic)
        if cover != expected_coverage["training_folds"][fold_id]:
            raise ValueError(f"Exposure or active rows changed for {scale} {fold_id}")
        idx, weights, rec = sample_rows(exposed, scale, k)
        keys.update({f"{fold_id}_active_row": idx, f"{fold_id}_inverse_probability_weight": weights})
        sampling[fold_id] = {**rec, "first": str(clock[0]), "last": str(clock[-1])}
        samples.append({"x": x[idx], "residual": (actual - base)[idx], "weights": weights})
        if k == len(folds) - 1:
            validation = (x, actual, base, exposed)
    np.savez_compressed(folder / "sampling_keys.npz", **keys)
    emit_json(folder / "sampling.json", sampling)
    x_tune, y_tune, w_tune = joined_sample(samples[:-1])
    x_full, y_full, w_full = joined_sample(samples)
    x_val, actual, base, exposed = validation
    rows, models, fit_records = [], {}, {}
    for label, cols in [("calendar", WIDTH), ("structured", x_full.shape[1])]:
        outcomes = []
        for index, (leaves, l2) in enumerate(CANDIDATES):
            params = {**COMMON_PARAMS, "max_leaf_nodes": leaves, "l2_regularization": l2}
            model = HistGradientBoostingRegressor(**params)
            started = perf_counter()
            model.fit(x_tune[:, :cols], y_tune, sample_weight=w_tune)
            duration = perf_counter() - started
            scored = np.maximum(0, base + model.predict(x_val[:, :cols]))
            outcomes.append({"candidate": index+1, "max_leaf_nodes": leaves, "l2_regularization": l2,
                             "fit_seconds": duration, **core.score(actual, scored),
                             "exposed_RMSE": core.score(actual[exposed], scored[exposed])["RMSE"]})
        best = min(outcomes, key=lambda x: (x["RMSE"],x["MAE"],x["candidate"]))
        rows.extend(dict(resolution=scale, model=label, **r, selected=r["candidate"] == best["candidate"])
                    for r in outcomes)
        config = {**COMMON_PARAMS, "max_leaf_nodes": best["max_leaf_nodes"], "l2_regularization": best["l2_regularization"]}
        model = HistGradientBoostingRegressor(**config)
        started = perf_counter()
        model.fit(x_full[:, :cols], y_full, sample_weight=w_full)
        elapsed = perf_counter() - started
        dest = folder / f"hgb_{label}.joblib"
        joblib.dump(model, dest, compress=3)
        models[label] = joblib.load(dest)
        np.testing.assert_array_equal(model.predict(x_full[:256, :cols]), models[label].predict(x_full[:256, :cols]))
        fit_records[label] = {"parameters": model.get_params(), "features": (FEATURES + EVENTS)[:cols],
                              "chosen_candidate": best["candidate"], "fit_seconds": elapsed,
                              "iterations": model.n_iter_, "sha256": core.digest(dest)}
        print(f"{scale} {label}: candidate {best['candidate']}, selection RMSE {best['RMSE']:.6f}, fit {elapsed:.1f}s", flush=True)
    emit_json(folder / "model_config.json", fit_records)
    return models, rows, sources, meta


def prediction_grid(hours, ridge, models, features, expected_coverage):
    actual, base, active, exposure = (ridge[k] for k in ("actual","uncorrected","active_mask","heuristic_exposure"))
    x, exposed, coverage = design(hours, active, base[:,active].ravel(), features)
    np.testing.assert_array_equal(exposed, exposure[:,active].ravel())
    assert coverage == expected_coverage["validation"]
    cal = models["calendar"].predict(x[:, :WIDTH])
    struct = models["structured"].predict(x)
    variants = dict(uncorrected=base, ridge_calendar=ridge["calendar_only"],
                    ridge_structured=ridge["structured_heuristic"], ridge_gated=ridge["gated_incremental"])
    for label, correction in [("hgb_calendar",cal), ("hgb_structured",struct),
                              ("hgb_gated",np.where(exposed,struct-cal,0))]:
        p = base.copy()
        p[:,active] = np.maximum(0, base[:,active] + correction.reshape(len(hours),-1)).astype(np.float32)
        np.testing.assert_array_equal(p[:,~active],base[:,~active])
        variants[label] = p
    assert all(np.isfinite(a).all() and (a >= 0).all() for a in variants.values())
    np.testing.assert_array_equal(variants["hgb_gated"][~exposure],base[~exposure])
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE / "outputs/nyc_stage2") or (out/"500m").exists():
        parser.error("Choose a fresh Stage 2 directory")
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    previous = json.loads((RIDGE/"metadata.json").read_text())
    event_sha = previous["event_sha256"]
    folders = {"500m": RIDGE/"500m", "1000m": OLDER}
    fitted, selections, coverage, reservations, sources = {}, [], {}, {}, []
    for scale in SCALES:
        features, reference = load_features(scale,event_sha)
        print(f"{scale}: verify and fit both nonlinear variants",flush=True)
        m, rows, paths, meta = train_resolution(out,scale,folders[scale],features,reference)
        assert meta["source_commit"] == previous["git_commit"]
        fitted[scale], coverage[scale], reservations[scale] = m, reference, features
        selections.extend(rows)
        sources.extend(paths)
    pd.DataFrame(selections).to_csv(out/"selection_results.csv",index=False)

    # Both models at both scales have been selected and persisted before reading Q3 outcomes.
    hours, original, baseline_hashes = compare.load_validation()
    common_path = RIDGE/"common_validation_predictions.npz"
    with np.load(common_path,allow_pickle=False) as a:
        old_common = dict(a.items())
    native, exposures, supports = {}, {}, {}
    for scale in SCALES:
        saved = RIDGE/scale/"validation_predictions.npz"
        with np.load(saved,allow_pickle=False) as x:
            a = dict(x.items())
        for name, expected in zip(("actual","uncorrected","active_mask"),original[scale]):
            np.testing.assert_array_equal(a[name],expected)
        np.testing.assert_array_equal(a["hours"],hours)
        native[scale] = prediction_grid(hours,a,fitted[scale],reservations[scale],coverage[scale])
        exposures[scale],supports[scale] = a["heuristic_exposure"],a["active_mask"]
        np.savez_compressed(out/scale/"validation_predictions.npz",hours=hours.to_numpy(),
                            actual=a["actual"],active_mask=a["active_mask"],heuristic_exposure=exposures[scale],**native[scale])
    shape = tuple(json.loads((folders["500m"]/"forward_folds.json").read_text())["shape"])
    common_actual, _, common_active = original["1000m"]
    np.testing.assert_array_equal(compare.aggregate(original["500m"][0],shape),common_actual)
    np.testing.assert_array_equal(old_common["actual"],common_actual)
    np.testing.assert_array_equal(old_common["hours"],hours)
    np.testing.assert_array_equal(old_common["active_mask"],common_active)
    union = compare.group_children(exposures["500m"],shape).any((2,4)).reshape(len(hours),-1) | exposures["1000m"]
    np.testing.assert_array_equal(union,old_common["exposure_union"])
    shared = {"500m":{k:compare.aggregate(v,shape) for k,v in native["500m"].items()},"1000m":native["1000m"]}
    drift = {}
    for label, fine in native["500m"].items():
        total = fine.sum(axis=1,dtype=np.float64)
        summed = shared["500m"][label].sum(axis=1,dtype=np.float64)
        np.testing.assert_allclose(total,summed,rtol=2e-7)
        drift[label] = float(np.max(np.abs(total-summed)))
    old_labels = {"uncorrected":"uncorrected","ridge_calendar":"calendar_only","ridge_structured":"structured_heuristic","ridge_gated":"gated_incremental"}
    for scale in SCALES:
        for new,old in old_labels.items():
            np.testing.assert_array_equal(shared[scale][new],old_common[f"{scale}_{old}"])
        np.testing.assert_array_equal(shared[scale]["hgb_gated"][~union],shared[scale]["uncorrected"][~union])
    np.savez_compressed(out/"common_validation_predictions.npz",hours=hours.to_numpy(),actual=common_actual,active_mask=common_active,
                        exposure_union=union,**{f"{s}_{k}":a for s,by in shared.items() for k,a in by.items()})
    metrics = []
    for scale in SCALES:
        metrics.extend(compare.metrics_rows("native",scale,original[scale][0],native[scale],supports[scale],exposures[scale]))
        metrics.extend(compare.metrics_rows("common_1000m",scale,common_actual,shared[scale],common_active,union))
    results = pd.DataFrame(metrics)
    results.to_csv(out/"validation_metrics.csv",index=False)

    obs_path = DIAGNOSTIC/"primary_cell_hour_errors.parquet"
    obs = pd.read_parquet(obs_path)
    local, profile, checks = [], [], {}
    for scope, scale, source, actual, forecasts, exposed in [
        ("native_500m","500m","500m_native",original["500m"][0],native["500m"],exposures["500m"]),
        ("common_1000m","500m","500m_summed",common_actual,shared["500m"],union),
        ("common_1000m","1000m","1000m_direct",common_actual,shared["1000m"],union),
    ]:
        subset = obs[obs.model.eq(source)]
        controls = subset[subset.kind.eq("control")]
        i, j = hours.get_indexer(controls.target_hour), controls.cell_id.to_numpy()
        no_event = ~exposed[i,j]
        np.testing.assert_array_equal(forecasts["hgb_gated"][i[no_event],j[no_event]],forecasts["uncorrected"][i[no_event],j[no_event]])
        checks[f"{scope}/{scale}"] = {"control_cell_hours":len(controls),"zero_exposure":int(no_event.sum())}
        a,b = compare.local_rows(scope,scale,subset,hours,actual,forecasts)
        local.extend(a)
        profile.extend(b)
    pd.DataFrame(local).to_csv(out/"matched_window_metrics.csv",index=False)
    pd.concat(profile,ignore_index=True).to_csv(out/"signed_event_profiles.csv",index=False)
    sources.extend([common_path, core.CSV_EVENTS, obs_path, RIDGE/"metadata.json", HERE/"protocol.md", Path(__file__).resolve(),
                    RIDGE/"run_comparison.py", OLDER/"run_corrections.py"])
    for scale in SCALES:
        sources.extend(RIDGE/scale/n for n in ("feature_report.json","event_features_heuristic.parquet",
                                              "event_features_strict.parquet","validation_predictions.npz"))
    emit_json(out/"metadata.json", {
        "created_utc":datetime.now(timezone.utc).isoformat(),"git_commit":previous["git_commit"],"event_sha256":event_sha,
        "input_and_code_sha256":{**baseline_hashes,**{str(x.relative_to(WORKSPACE)):core.digest(x) for x in sources}},
        "validation":{"hours":len(hours),"active_common_cells":int(common_active.sum()),"first":str(hours[0]),"last":str(hours[-1]),
                      "union_exposed_cell_hours":int(union.sum()),"matched_controls":checks},
        "coverage":coverage,"aggregation_max_hourly_float32_drift":drift,
        "selection":{"fit_folds":["2023Q4","2024Q1"],"selection_fold":"2024Q2","refit_folds":["2023Q4","2024Q1","2024Q2"],
                     "candidates":CANDIDATES,"fixed":COMMON_PARAMS,"unexposed_per_fold_cap":SAMPLE_CAP},
        "environment":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,
                       "scikit_learn":sklearn.__version__,"joblib":joblib.__version__,"threadpools":threadpool_info()},
        "runtime":{"elapsed_seconds_before_metadata":perf_counter()-start,
                   "peak_process_rss_MiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},
    })
    print(results.query("evaluation_grid == 'common_1000m' and subset == 'all_active'").to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=6,user_api="openmp"), threadpool_limits(limits=4,user_api="blas"):
        main()
