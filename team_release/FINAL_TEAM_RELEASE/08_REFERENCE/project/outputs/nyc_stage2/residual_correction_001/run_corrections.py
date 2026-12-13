"""Build as-of schedule features, tune ridge on forward folds, and score frozen validation forecasts."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import pyarrow

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE / "repo"))
from src.citibike import haversine_km
from src.demand import TEST_START, VAL_START

HOUR = pd.Timedelta(hours=1)
CATEGORIES = ("sports", "convention", "festival", "other", "parade")
EVENT_FEATURES = [
    "near_event", "event_count", "nearest_distance_km", "hours_since_start",
    "hours_since_expected_end", "expected_end_uncertain", "window_before", "window_during", "window_after",
    *[f"category_{name}" for name in CATEGORIES],
]
CALENDAR_FEATURES = [f"{kind}_{h:02d}" for kind in ("weekday_hour", "weekend_hour") for h in range(24)]
CALENDAR_FEATURES += [f"weekday_{i}" for i in range(7)] + ["month_sin", "month_cos"]
ALPHAS = (0.0001, 0.001, 0.01, 0.1)
MODEL_NAMES = ["uncorrected", "calendar_only", "structured_strict", "structured_heuristic"]
STAGE1 = WORKSPACE / "outputs/nyc_stage1/spatial_resolution_001"
DIAGNOSTIC = WORKSPACE / "outputs/nyc_stage2/event_analysis_001"
CSV_EVENTS = WORKSPACE / "inputs/events_model/nyc_events_model_569.csv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def calendar(hours):
    h = hours.hour.to_numpy()
    weekday = hours.dayofweek.to_numpy()
    month_phase = (hours.month.to_numpy() - 1) * (2 * np.pi / 12)
    return np.column_stack([
        np.eye(48, dtype=np.float32)[h + 24 * (weekday >= 5)],
        np.eye(7, dtype=np.float32)[weekday], np.sin(month_phase), np.cos(month_phase),
    ]).astype(np.float32)


def schedule_features(out, grid, shape, hours, event_sha256):
    required = ["event_id", "category", "location_type", "lat", "lng", "start_time", "expected_end_time",
                "known_by", "known_by_basis", "end_time_basis", "source_url"]
    if digest(CSV_EVENTS) != event_sha256:
        raise ValueError("Event source differs from the diagnostic")
    events = pd.read_csv(CSV_EVENTS, usecols=required)
    if len(events) != 569 or events.event_id.isna().any() or not events.event_id.is_unique:
        raise ValueError("Different event catalog")
    for column in ("start_time", "expected_end_time", "known_by"):
        events[column] = pd.to_datetime(events[column], format="%Y-%m-%d %H:%M")
    points = events.location_type.eq("venue")
    consistent = (
        events.known_by.lt(events.start_time) & events.start_time.lt(events.expected_end_time) &
        events.lat.between(-90, 90) & events.lng.between(-180, 180) & events.category.isin(CATEGORIES)
    )
    geometric = points & consistent
    # The supplied CSV has no dated, field-level schedule snapshot. Archive citations alone do not
    # establish which exact start/finish values were visible in the cited capture.
    events["strict_eligible"] = False
    events["archive_citation_candidate"] = events.known_by_basis.str.contains("archive", case=False, na=False)
    events["heuristic_eligible"] = geometric
    events["strict_status"] = np.where(geometric, "exact_schedule_version_unverified", "not_a_valid_point_venue")
    events.to_csv(out / "event_availability.csv", index=False)

    r, c = np.indices(shape)
    lat = grid["origin_lat"] + (r.ravel() + .5) * grid["dlat"]
    lng = grid["origin_lng"] + (c.ravel() + .5) * grid["dlng"]
    midpoints = hours + HOUR / 2
    contributions = []
    for event in events[geometric].itertuples(index=False):
        in_window = (midpoints >= event.start_time - 2 * HOUR) & (midpoints < event.expected_end_time + 3 * HOUR)
        eligible_hours = hours[in_window & (hours >= event.known_by)]
        if eligible_hours.empty:
            continue
        row = int(np.floor((event.lat - grid["origin_lat"]) / grid["dlat"]))
        col = int(np.floor((event.lng - grid["origin_lng"]) / grid["dlng"]))
        distance = haversine_km(event.lat, event.lng, lat, lng)
        near = distance <= 1
        if 0 <= row < shape[0] and 0 <= col < shape[1]:
            near[row * shape[1] + col] = True
        cells = np.flatnonzero(near)
        if not len(cells):
            continue
        t = eligible_hours.repeat(len(cells))
        centers = t + HOUR / 2
        contributions.append(pd.DataFrame({
            "target_hour": t, "cell_id": np.tile(cells, len(eligible_hours)),
            "event_id": event.event_id, "category": event.category, "known_by": event.known_by,
            "nearest_distance_km": np.tile(distance[cells], len(eligible_hours)),
            "hours_since_start": (t - event.start_time) / HOUR,
            "hours_since_expected_end": (t - event.expected_end_time) / HOUR,
            "expected_end_uncertain": not str(event.end_time_basis).startswith("published"),
            "window_before": centers < event.start_time,
            "window_during": (centers >= event.start_time) & (centers < event.expected_end_time),
            "window_after": centers >= event.expected_end_time,
        }))
    links = pd.concat(contributions, ignore_index=True)
    keys = ["target_hour", "cell_id"]
    grouped = links.groupby(keys, sort=True)
    features = grouped.agg(
        event_count=("event_id", "nunique"), latest_known_by=("known_by", "max"),
        expected_end_uncertain=("expected_end_uncertain", "max"), window_before=("window_before", "max"),
        window_during=("window_during", "max"), window_after=("window_after", "max"),
        contributing_event_ids=("event_id", lambda x: "|".join(sorted(set(x)))),
    )
    nearest = links.sort_values(["nearest_distance_km", "event_id"]).drop_duplicates(keys).set_index(keys)
    features = features.join(nearest[["event_id", "nearest_distance_km", "hours_since_start", "hours_since_expected_end"]])
    features = features.rename(columns={"event_id": "nearest_event_id"})
    for category in CATEGORIES:
        feats = links[links.category.eq(category)].groupby(keys).size()
        features[f"category_{category}"] = feats.reindex(features.index, fill_value=0).gt(0)
    features["near_event"] = True
    heuristic = features.reset_index()
    if heuristic.duplicated(keys).any() or not heuristic.latest_known_by.le(heuristic.target_hour).all():
        raise ValueError("Duplicate or future-availability feature row")
    if not heuristic.target_hour.isin(hours).all():
        raise ValueError("Feature hours outside the frozen forecast set")
    heuristic.to_parquet(out / "event_features_heuristic.parquet", index=False)
    heuristic.iloc[:0].to_parquet(out / "event_features_strict.parquet", index=False)
    return heuristic, events


def event_matrix(events, hours, active):
    cells = np.flatnonzero(active)
    eligible = events[events.target_hour.isin(hours) & events.cell_id.isin(cells)]
    h = hours.get_indexer(eligible.target_hour)
    c = np.searchsorted(cells, eligible.cell_id.to_numpy())
    positions = h * len(cells) + c
    x = np.zeros((len(hours) * len(cells), len(EVENT_FEATURES)), dtype=np.float32)
    x[positions] = eligible[EVENT_FEATURES].to_numpy(dtype=np.float32)
    count = np.count_nonzero(x[:, 0])
    if count != len(eligible):
        raise ValueError("A duplicate or missing schedule feature key was found")
    coverage = {
        "active_rows": len(x), "heuristic_exposed_active_rows": int(count),
        "heuristic_exposed_event_ids": len({e for chain in eligible.contributing_event_ids for e in chain.split("|")}),
        "strict_exposed_active_rows": 0, "strict_exposed_event_ids": 0,
    }
    return x, coverage


def block_design(hours, active, heuristic, baseline, actual):
    x_event, coverage = event_matrix(heuristic, hours, active)
    x_cal = np.repeat(calendar(hours), int(active.sum()), axis=0)
    return {
        "calendar": x_cal, "structured": np.column_stack((x_cal, x_event)),
        "actual": actual, "baseline": baseline, "residual": actual - baseline, "coverage": coverage,
    }


def load_training_folds(out, forward):
    folds = []
    for record in forward["folds"]:
        directory = out / "folds" / record["fold_id"]
        p = directory / "forward_residuals.parquet"
        if digest(p) != record["forward_residuals_sha256"] or digest(directory / "checkpoint.pt") != record["checkpoint_sha256"]:
            raise ValueError("Forward artifact checksum changed")
        with np.load(directory / "forward_index.npz", allow_pickle=False) as data:
            hours = pd.DatetimeIndex(data["hours"])
            active = data["active_mask"]
        frame = pd.read_parquet(p, columns=["target_hour", "forecast_origin", "fit_end_exclusive", "cell_id", "active",
                                           "prediction_kind", "checkpoint_sha256", "actual", "stage1_prediction", "residual"])
        width = len(active)
        np.testing.assert_array_equal(frame.target_hour, hours.repeat(width))
        np.testing.assert_array_equal(frame.forecast_origin, frame.target_hour)
        np.testing.assert_array_equal(frame.cell_id, np.tile(np.arange(width), len(hours)))
        np.testing.assert_array_equal(frame.active, np.tile(active, len(hours)))
        np.testing.assert_array_equal(frame.residual, frame.actual - frame.stage1_prediction)
        if (
            not frame.prediction_kind.eq("forward_training").all() or
            not frame.checkpoint_sha256.eq(record["checkpoint_sha256"]).all() or
            not frame.fit_end_exclusive.eq(pd.Timestamp(record["selection_end_exclusive"])).all() or
            not frame.fit_end_exclusive.le(frame.forecast_origin).all() or hours[-1] >= VAL_START
        ):
            raise ValueError("Forward rows violate the prediction provenance contract")
        if not pd.Timestamp(record["last_training_target"]) < pd.Timestamp(record["selection_start"]) <= pd.Timestamp(
            record["last_selection_target"]
        ) < hours[0]:
            raise ValueError("Checkpoint uses labels from its own forecast block")
        active_frame = frame[frame.active]
        folds.append((record["fold_id"], hours, active, active_frame.stage1_prediction.to_numpy(),
                      active_frame.actual.to_numpy()))
    stitched = folds[0][1].append([fold[1] for fold in folds[1:]])
    if not stitched.is_unique or not stitched.is_monotonic_increasing:
        raise ValueError("Forward blocks must be disjoint and chronological")
    return folds, stitched


def sufficient_stats(blocks, feature_key):
    width = blocks[0][feature_key].shape[1]
    gram, cross, xsum = np.zeros((width, width)), np.zeros(width), np.zeros(width)
    ysum = 0.0
    size = 0
    for block in blocks:
        x, y = block[feature_key], block["residual"]
        for i in range(0, len(y), 32768):
            part = x[i:i+32768].astype(np.float64)
            target = y[i:i+32768].astype(np.float64)
            gram += part.T @ part
            cross += part.T @ target
            xsum += part.sum(axis=0)
            ysum += target.sum()
            size += len(target)
    mean = xsum / size
    ymean = ysum / size
    covariance = gram / size - np.outer(mean, mean)
    std = np.sqrt(np.maximum(0, covariance.diagonal()))
    std[std < 1e-10] = 1.0
    return covariance / np.outer(std, std), (cross / size - mean * ymean) / std, mean, std, ymean


def ridge(stats, alpha, feature_names):
    covariance, cross, mean, std, ymean = stats
    w = np.linalg.solve(covariance + alpha * np.eye(len(cross)), cross) / std
    return {"alpha": alpha, "features": feature_names, "coef_raw": w.tolist(),
            "intercept_raw": float(ymean - mean @ w), "feature_mean": mean.tolist(), "feature_scale": std.tolist()}


def corrected(baseline, features, model):
    delta = features @ np.asarray(model["coef_raw"]) + model["intercept_raw"]
    return np.maximum(0, baseline + delta)


def score(actual, pred):
    err = actual - pred
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt(np.mean(err ** 2))), "bias": float(err.mean())}


def choose_models(blocks, fold_ids, out):
    choices, tune_results = {}, []
    for name, key, features in [
        ("calendar_only", "calendar", CALENDAR_FEATURES),
        ("structured_heuristic", "structured", CALENDAR_FEATURES + EVENT_FEATURES),
    ]:
        stats = sufficient_stats(blocks[:-1], key)
        tuning = blocks[-1]
        rows = []
        for alpha in ALPHAS:
            candidate = ridge(stats, alpha, features)
            pred = corrected(tuning["baseline"], tuning[key], candidate)
            rows.append({"model": name, "alpha": alpha, **score(tuning["actual"], pred)})
        best = min(rows, key=lambda row: (row["RMSE"], row["MAE"], row["alpha"]))
        tune_results.extend([{**row, "chosen": row["alpha"] == best["alpha"]} for row in rows])
        choices[name] = ridge(sufficient_stats(blocks, key), best["alpha"], features)
    choices["structured_strict"] = {**choices["calendar_only"], "equivalent_to": "calendar_only",
                                    "reason": "No exact dated schedule versions in the supplied catalog"}
    pd.DataFrame(tune_results).to_csv(out / "correction_tuning.csv", index=False)
    record = {
        "models": choices, "tuning_fit_folds": fold_ids[:-1], "regularization_selection_fold": fold_ids[-1],
        "final_refit_folds": fold_ids, "objective": "average standardized-feature ridge squared loss with unpenalized intercept",
        "selection_metric": "RMSE on the last forward residual fold after nonnegative clipping, with MAE then alpha tie breaks",
        "postprocessing": "max(0, frozen Stage 1 prediction + linear residual correction), active cells only",
    }
    write_json(out / "correction_models.json", record)
    return choices


def event_local_metrics(out, hours, act, baseline, forecasts, active, expected_matched_events):
    source = DIAGNOSTIC / "primary_cell_hour_errors.parquet"
    obs = pd.read_parquet(source, filters=[("model", "==", "1000m_direct")])
    i = hours.get_indexer(obs.target_hour)
    j = obs.cell_id.to_numpy()
    if (i < 0).any() or not active[j].all():
        raise ValueError("Diagnostic target outside validation or its frozen support")
    np.testing.assert_array_equal(obs.actual, act[i, j])
    np.testing.assert_array_equal(obs.prediction, baseline[i, j])
    if not np.allclose(obs.error, obs.actual - obs.prediction):
        raise ValueError("Original diagnostic error sign changed")
    rows = []
    for name, grid in forecasts.items():
        err = obs.actual.to_numpy() - grid[i, j]
        item = obs[["event_id", "venue", "phase", "kind", "shift_days"]].assign(error=err, abs_error=np.abs(err), sq_error=err**2)
        subsets = [("all", "all", item)]
        for key in ("venue", "phase"):
            subsets.extend((key, label, subset) for label, subset in item.groupby(key))
        for group, group_name, frame in subsets:
            per_event = frame.groupby(["event_id", "kind"]).agg(
                MAE=("abs_error", "mean"), MSE=("sq_error", "mean"), bias=("error", "mean"),
                observations=("error", "size"), windows=("shift_days", "nunique"),
            ).reset_index()
            for role, group_data in per_event.groupby("kind"):
                rows.append({"model": name, "group_type": group, "group": group_name, "window": role,
                             "event_cases": len(group_data), "window_count": int(group_data.windows.sum()),
                             "cell_hour_observations": int(group_data.observations.sum()),
                             "MAE": group_data.MAE.mean(), "RMSE": np.sqrt(group_data.MSE.mean()),
                             "bias": group_data.bias.mean()})
    result = pd.DataFrame(rows)
    result.to_csv(out / "event_local_metrics.csv", index=False)
    if len(obs.event_id.unique()) != expected_matched_events:
        raise ValueError("Matched event cohort changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE / "outputs/nyc_stage2") or (out / "correction_models.json").exists():
        parser.error("Choose a completed forward-fold directory without a correction run")
    forward_path = out / "forward_folds.json"
    forward = json.loads(forward_path.read_text())
    diagnostic_path = DIAGNOSTIC / "metadata.json"
    diagnostic = json.loads(diagnostic_path.read_text())
    coarse = json.loads((STAGE1 / "experiment.json").read_text())
    if forward["source_commit"] != diagnostic["git_commit"] or coarse["git_commit"] != diagnostic["git_commit"]:
        raise ValueError("Reference source commit changed")
    if forward["grid"] != coarse["grid"]:
        raise ValueError("Forward and validation grids differ")
    train_folds, train_hours = load_training_folds(out, forward)
    val_hours = pd.date_range(VAL_START, TEST_START - HOUR, freq="h")
    heuristic, event_catalog = schedule_features(out, forward["grid"], tuple(forward["shape"]),
                                                train_hours.append(val_hours), diagnostic["event_sha256"])
    fit_blocks = [block_design(hours, mask, heuristic, base, actual) for _, hours, mask, base, actual in train_folds]
    fold_ids = [fold[0] for fold in train_folds]
    choices = choose_models(fit_blocks, fold_ids, out)

    # Fit and selection are complete before opening the prior validation outcomes.
    saved = STAGE1 / "validation_common_grid.npz"
    checkpoint = STAGE1 / "cnn_lstm_1000m.pt"
    ref_digest = diagnostic["checkpoint_identifiers"]["1000m"]["sha256"]
    if digest(checkpoint) != ref_digest or digest(saved) != diagnostic["input_sha256"][str(saved.relative_to(WORKSPACE))]:
        raise ValueError("Frozen validation baseline changed")
    with np.load(saved, allow_pickle=False) as data:
        act, baseline, active, hours = (data[k] for k in ("actual", "pred_1000m", "active_mask", "hours"))
    np.testing.assert_array_equal(hours, val_hours)
    val = block_design(val_hours, active, heuristic, baseline[:, active].ravel(), act[:, active].ravel())
    forecasts = {"uncorrected": baseline}
    for model, key in (("calendar_only", "calendar"), ("structured_heuristic", "structured")):
        predictions = corrected(val["baseline"], val[key], choices[model])
        if not np.isfinite(predictions).all():
            raise ValueError("Nonfinite correction forecast")
        grid = baseline.astype(np.float64)
        grid[:, active] = predictions.reshape(len(hours), -1)
        forecasts[model] = grid
    forecasts["structured_strict"] = forecasts["calendar_only"]
    np.testing.assert_array_equal(
        forecasts["structured_heuristic"][:, ~active], baseline[:, ~active],
    )
    # Publish both Q3 forecast references and corrected arrays as one aligned artifact.
    np.savez_compressed(out / "validation_predictions.npz", hours=hours, active_mask=active, actual=act, **forecasts)
    summaries = []
    exposure = val["structured"][:, len(CALENDAR_FEATURES)] > 0
    for model in MODEL_NAMES:
        pred = forecasts[model][:, active].ravel()
        for subset, mask in (("all_active", np.ones(len(pred), dtype=bool)), ("heuristic_exposed", exposure),
                             ("no_heuristic_exposure", ~exposure)):
            summaries.append({"model": model, "subset": subset, "cell_hours": int(mask.sum()),
                              **score(val["actual"][mask], pred[mask])})
    result = pd.DataFrame(summaries)
    result.to_csv(out / "overall_validation_metrics.csv", index=False)
    uncorrected = result.query("model == 'uncorrected' and subset == 'all_active'").iloc[0]
    np.testing.assert_allclose([uncorrected.MAE, uncorrected.RMSE],
                               [coarse["common_grid"]["CNN–LSTM 1,000 m"][k] for k in ("MAE", "RMSE")])
    coverage_path = DIAGNOSTIC / "coverage.json"
    diagnostic_coverage = json.loads(coverage_path.read_text())
    matches = diagnostic_coverage["analysis"]["primary_status"]["matched"]
    event_stat = event_local_metrics(out, val_hours, act, baseline, forecasts, active, matches)

    cover = {
        "folds": {fold: block["coverage"] for fold, block in zip(fold_ids, fit_blocks)},
        "q3_validation": val["coverage"],
        "catalog": {"rows": len(event_catalog), "point_heuristic_eligible": int(event_catalog.heuristic_eligible.sum()),
                    "strict_eligible": 0, "archive_citation_candidates": int(event_catalog.archive_citation_candidate.sum())},
        "checks": ["one sparse row per exposed cell-hour", "known_by <= origin for every contributor",
                   "training eligibility checked from frozen fold checkpoints", "no test hours",
                   "frozen baseline equals diagnostic actual and prediction on matched rows"],
    }
    write_json(out / "feature_report.json", cover)
    paths = [CSV_EVENTS, forward_path, diagnostic_path, coverage_path, saved, checkpoint,
             DIAGNOSTIC / "primary_cell_hour_errors.parquet", Path(__file__).resolve()]
    write_json(out / "metadata.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_commit": forward["source_commit"],
        "event_sha256": diagnostic["event_sha256"], "baseline_checkpoint_sha256": ref_digest,
        "inputs_and_code_sha256": {str(p.relative_to(WORKSPACE)): digest(p) for p in paths},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
        "validation_dates": {"first": str(val_hours[0]), "last": str(val_hours[-1]), "hours": len(val_hours)},
        "units": "departures per active 1,000 m cell-hour", "bias_sign": "actual minus prediction",
    })
    print(result.query("subset == 'all_active'").to_string(index=False))
    print(event_stat.query("group_type == 'all'").to_string(index=False))
    print(cover)


if __name__ == "__main__":
    main()
