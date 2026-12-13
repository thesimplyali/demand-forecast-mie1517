"""Shared Ridge training and native/common validation for matched NYC resolutions."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
OLD = HERE.parent / "residual_correction_001"
DIAGNOSTIC = HERE.parent / "event_analysis_001"
sys.dont_write_bytecode = True
sys.path.insert(0, str(OLD))
import run_corrections as core
from src.citibike import haversine_km

ALPHAS = (0.0001, 0.001, 0.01, 0.1, 0.3, 1.0)
NAMES = ("uncorrected", "calendar_only", "structured_heuristic", "gated_incremental")
STAGE1 = WORKSPACE / "outputs/nyc_stage1"
digest = core.digest
write_json = core.write_json


def group_children(array, shape):
    rows, cols = shape
    return array.reshape(len(array), rows // 2, 2, cols // 2, 2)


def aggregate(array, shape):
    return group_children(array, shape).sum((2, 4)).reshape(len(array), -1)


def geometry_details(catalog, grid, shape):
    meta = catalog[catalog.heuristic_eligible]
    rr, cc = np.indices(shape)
    lat = grid["origin_lat"] + (rr.ravel() + .5) * grid["dlat"]
    lng = grid["origin_lng"] + (cc.ravel() + .5) * grid["dlng"]
    rows = []
    for item in meta.itertuples(index=False):
        r = int(np.floor((item.lat - grid["origin_lat"]) / grid["dlat"]))
        c = int(np.floor((item.lng - grid["origin_lng"]) / grid["dlng"]))
        inside = 0 <= r < shape[0] and 0 <= c < shape[1]
        cell = r * shape[1] + c if inside else -1
        distance = haversine_km(item.lat, item.lng, lat, lng)
        containing_only = bool(inside and distance[cell] > 1)
        rows.append({"event_id": item.event_id, "containing_cell": cell, "center_matches": int((distance <= 1).sum()),
                     "containing_only_addition": containing_only,
                     "containing_center_distance_m": float(distance[cell] * 1000) if inside else None,
                     "starts_in_validation": core.VAL_START <= item.start_time < core.TEST_START})
    return pd.DataFrame(rows)


def train_resolution(root, fold_root, meta, event_sha, val_hours):
    started = perf_counter()
    root.mkdir(exist_ok=True)
    folds, training_hours = core.load_training_folds(fold_root, meta)
    heuristic, catalog = core.schedule_features(root, meta["grid"], tuple(meta["shape"]),
                                                training_hours.append(val_hours), event_sha)
    geometry = geometry_details(catalog, meta["grid"], tuple(meta["shape"]))
    geometry.to_csv(root / "schedule_geometry.csv", index=False)
    blocks = [core.block_design(hours, mask, heuristic, base, actual) for _, hours, mask, base, actual in folds]
    ids = [row[0] for row in folds]
    if ids != ["2023Q4", "2024Q1", "2024Q2"] or training_hours.max() >= val_hours[0]:
        raise ValueError("Unexpected forward chronology")
    # Reuse the exact sufficient-statistics Ridge implementation, including its chronological split.
    core.ALPHAS = ALPHAS
    model = core.choose_models(blocks, ids, root)
    feature_report = {
        "training_folds": {key: block["coverage"] for key, block in zip(ids, blocks)},
        "strict_event_rows": 0, "archival_citation_candidates": int(catalog.archive_citation_candidate.sum()),
        "containing_only_point_events": int(geometry.containing_only_addition.sum()),
        "validation_points": int(geometry.starts_in_validation.sum()),
        "ridge_fit_seconds_including_feature_generation": perf_counter() - started,
        "ridge_alphas": list(ALPHAS),
    }
    return model, heuristic, feature_report


def load_validation():
    rpath = STAGE1 / "baseline_replay_001"
    cpath = STAGE1 / "spatial_resolution_001"
    replay = json.loads((rpath / "replay.json").read_text())
    coarse = json.loads((cpath / "experiment.json").read_text())
    # Validate both demand matrices against provenance before opening the Q3 slice.
    demand500 = WORKSPACE / "repo" / replay["inputs"]["demand"]["path"]
    demand1000 = cpath / "hourly_demand_1000m.parquet"
    checkpoint500 = WORKSPACE / "repo" / replay["inputs"]["checkpoint"]["path"]
    checkpoint1000 = cpath / "cnn_lstm_1000m.pt"
    provenance = [(demand500, replay["inputs"]["demand"]["sha256"]),
                  (demand1000, coarse["coarse_data_sha256"]),
                  (checkpoint500, replay["inputs"]["checkpoint"]["sha256"]),
                  (checkpoint1000, coarse["coarse_checkpoint_sha256"])]
    for p, expected in provenance:
        if digest(p) != expected:
            raise ValueError(f"Reference artifact changed: {p}")
    fsrc = rpath / "validation_predictions.npz"
    csrc = cpath / "validation_common_grid.npz"
    with np.load(fsrc, allow_pickle=False) as a, np.load(csrc, allow_pickle=False) as b:
        for key in ("hours", "positions"):
            np.testing.assert_array_equal(a[key], b[key])
        h = pd.DatetimeIndex(a["hours"])
        a_pred, a_active, b_pred, b_active, b_actual, b_summed = (
            a["predictions"], a["active_mask"], b["pred_1000m"], b["active_mask"], b["actual"], b["pred_500m_summed"],
        )
    filters = [("hour", ">=", core.VAL_START), ("hour", "<", core.TEST_START)]
    frames = [pd.read_parquet(p, filters=filters) for p in (demand500, demand1000)]
    for f, mask in zip(frames, (a_active, b_active)):
        np.testing.assert_array_equal(f.index, h)
        np.testing.assert_array_equal(f.columns.astype(int), np.arange(len(mask)))
    a_actual, coarse_actual = (frame.to_numpy(dtype=np.float32) for frame in frames)
    np.testing.assert_array_equal(b_actual, coarse_actual)
    np.testing.assert_array_equal(aggregate(a_actual, replay["grid_shape"]), b_actual)
    np.testing.assert_array_equal(aggregate(a_pred, replay["grid_shape"]), b_summed)
    np.testing.assert_array_equal(aggregate(a_active[None], replay["grid_shape"])[0] > 0, b_active)
    return h, {"500m": (a_actual, a_pred, a_active), "1000m": (b_actual, b_pred, b_active)}, {
        str(p.relative_to(WORKSPACE)): digest(p) for p in (fsrc, csrc, *[item[0] for item in provenance])
    }


def raw_adjustment(features, model):
    return features @ np.asarray(model["coef_raw"]) + model["intercept_raw"]


def forecasts(root, hours, native, models, heuristic):
    actual, base, active = native
    design = core.block_design(hours, active, heuristic, base[:, active].ravel(), actual[:, active].ravel())
    exposed = np.zeros_like(base, dtype=bool)
    exposed[:, active] = design["structured"][:, len(core.CALENDAR_FEATURES)].reshape(len(hours), -1) > 0
    calendar = raw_adjustment(design["calendar"], models["calendar_only"]).reshape(len(hours), -1)
    structured = raw_adjustment(design["structured"], models["structured_heuristic"]).reshape(len(hours), -1)
    prediction = {"uncorrected": base}
    for name, change in (("calendar_only", calendar), ("structured_heuristic", structured),
                         ("gated_incremental", np.where(exposed[:, active], structured - calendar, 0.0))):
        result = base.copy()
        result[:, active] = np.maximum(0, base[:, active] + change).astype(np.float32)
        prediction[name] = result
    for array in prediction.values():
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError("Validation forecast is invalid")
        np.testing.assert_array_equal(array[:, ~active], base[:, ~active])
    np.testing.assert_array_equal(prediction["gated_incremental"][~exposed], base[~exposed])
    np.savez_compressed(root / "validation_predictions.npz", hours=hours.to_numpy(),
                        actual=actual, active_mask=active, heuristic_exposure=exposed, **prediction)
    return prediction, exposed, design["coverage"]


def metrics_rows(scope, scale, actual, predictions, active, exposure):
    rows = []
    all_mask = np.broadcast_to(active, actual.shape)
    for name, p in predictions.items():
        for subset, mask in [("all_active", all_mask), ("event_exposed", all_mask & exposure),
                             ("outside_exposure", all_mask & ~exposure)]:
            rows.append({"evaluation_grid": scope, "forecast_resolution": scale, "model": name, "subset": subset,
                         "observations": int(mask.sum()), "units": "departures per active cell-hour",
                         **core.score(actual[mask], p[mask])})
        rows.append({"evaluation_grid": scope, "forecast_resolution": scale, "model": name, "subset": "citywide_totals",
                     "observations": len(actual), "units": "departures per hour summed over active footprint",
                     **core.score(actual[:, active].sum(axis=1, dtype=np.float64), p[:, active].sum(axis=1, dtype=np.float64))})
    return rows


def local_rows(scope, resolution, observations, hours, actual, predictions):
    i = hours.get_indexer(observations.target_hour)
    j = observations.cell_id.to_numpy()
    if (i < 0).any():
        raise ValueError("Matched case is outside validation")
    np.testing.assert_array_equal(observations.actual, actual[i, j])
    np.testing.assert_array_equal(observations.prediction, predictions["uncorrected"][i, j])
    metrics, profiles = [], []
    for name, grid in predictions.items():
        error = observations.actual.to_numpy() - grid[i, j]
        case = observations.assign(error=error, absolute=np.abs(error), squared=error**2)
        cuts = [("all", "all", case)]
        cuts.extend((key, label, subset) for key in ("venue", "phase") for label, subset in case.groupby(key))
        for group, label, cut in cuts:
            per_event = cut.groupby(["kind", "event_id"]).agg(
                MAE=("absolute", "mean"), MSE=("squared", "mean"), bias=("error", "mean"),
                observations=("error", "size"), windows=("shift_days", "nunique"),
            ).reset_index()
            for window, selected in per_event.groupby("kind"):
                metrics.append({"evaluation_grid": scope, "forecast_resolution": resolution, "model": name,
                                "group_type": group, "group": label, "window": window, "cases": len(selected),
                                "windows": int(selected.windows.sum()), "cell_hours": int(selected.observations.sum()),
                                "MAE": selected.MAE.mean(), "RMSE": np.sqrt(selected.MSE.mean()), "bias": selected.bias.mean()})
        for anchor in ("start", "end"):
            bin_name = f"relative_{anchor}_bin"
            detail = case.groupby(["kind", bin_name, "event_id"]).error.agg(["mean", "size"]).reset_index()
            profile = detail.groupby(["kind", bin_name]).agg(
                bias=("mean", "mean"), events=("event_id", "nunique"), cell_hours=("size", "sum"),
            ).reset_index().rename(columns={bin_name: "relative_hour"})
            profiles.append(profile.assign(evaluation_grid=scope, forecast_resolution=resolution, model=name,
                                           anchor="scheduled_start" if anchor == "start" else "expected_end"))
    return metrics, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE / "outputs/nyc_stage2") or (out / "metadata.json").exists():
        parser.error("Use a fresh completed-fold directory")
    run_roots = {"500m": out / "500m", "1000m": OLD}
    forward = {scale: json.loads((path / "forward_folds.json").read_text()) for scale,path in run_roots.items()}
    prior_meta = json.loads((OLD / "metadata.json").read_text())
    event_meta = json.loads((DIAGNOSTIC / "metadata.json").read_text())
    if len({record["source_commit"] for record in forward.values()} | {event_meta["git_commit"]}) != 1:
        raise ValueError("Reference source commit mismatch")
    if prior_meta["event_sha256"] != event_meta["event_sha256"]:
        raise ValueError("The prior experiment has a different event catalog")
    if not all(a[key] == b[key] for a,b in zip(forward["500m"]["folds"], forward["1000m"]["folds"], strict=True)
               for key in ("fold_id", "fit_targets", "selection_targets", "forward_targets",
                           "parameter_end_exclusive", "forecast_start", "forecast_end_exclusive")):
        raise ValueError("Forward folds differ across resolutions")
    val_hours = pd.date_range(core.VAL_START, core.TEST_START - core.HOUR, freq="h")
    selected = {}
    for scale, fold_root in run_roots.items():
        root = out / scale
        print(f"Selecting {scale} penalties from the forward residuals", flush=True)
        selected[scale] = train_resolution(root, fold_root, forward[scale], prior_meta["event_sha256"], val_hours)
    # Open the Q3 forecast and labels only after both sets of coefficients have been saved.
    h, native, reference_hashes = load_validation()
    np.testing.assert_array_equal(h, val_hours)
    prediction, exposure, feature_reports = {}, {}, {}
    for scale, (model, sparse, feature) in selected.items():
        prediction[scale], exposure[scale], coverage = forecasts(out / scale, h, native[scale], model, sparse)
        feature_reports[scale] = {**feature, "validation": coverage}
        write_json(out / scale / "feature_report.json", feature_reports[scale])

    shape500 = tuple(forward["500m"]["shape"])
    if tuple(n // 2 for n in shape500) != tuple(forward["1000m"]["shape"]):
        raise ValueError("Forecast grids must be exactly nested")
    fine_grid, coarse_grid = (forward[scale]["grid"] for scale in ("500m", "1000m"))
    assert tuple(fine_grid[k] for k in ("origin_lat", "origin_lng")) == tuple(
        coarse_grid[k] for k in ("origin_lat", "origin_lng"))
    assert tuple(2 * fine_grid[k] for k in ("dlat", "dlng")) == tuple(coarse_grid[k] for k in ("dlat", "dlng"))
    common_actual, _, common_active = native["1000m"]
    common = {"500m": {name: aggregate(p, shape500) for name,p in prediction["500m"].items()},
              "1000m": prediction["1000m"]}
    union_fine = group_children(exposure["500m"], shape500).any((2, 4)).reshape(len(h), -1)
    direct = exposure["1000m"]
    union = union_fine | direct
    aggregation_drift = {}
    for model, fine in prediction["500m"].items():
        coarse = common["500m"][model]
        delta = fine.sum(axis=1, dtype=np.float64) - coarse.sum(axis=1, dtype=np.float64)
        np.testing.assert_allclose(fine.sum(axis=1, dtype=np.float64), coarse.sum(axis=1, dtype=np.float64), rtol=2e-7)
        aggregation_drift[model] = float(np.abs(delta).max())
    for scale, variant in common.items():
        np.testing.assert_array_equal(variant["gated_incremental"][~union], variant["uncorrected"][~union])
    np.savez_compressed(out / "common_validation_predictions.npz", hours=h.to_numpy(), actual=common_actual,
                        active_mask=common_active, exposure_union=union, exposure_500m_child=union_fine,
                        exposure_1000m=direct, **{f"{scale}_{model}": p for scale, variants in common.items()
                                                 for model,p in variants.items()})

    table = []
    for scale, (actual, _, support) in native.items():
        table.extend(metrics_rows("native", scale, actual, prediction[scale], support, exposure[scale]))
        table.extend(metrics_rows("common_1000m", scale, common_actual, common[scale], common_active, union))
    pd.DataFrame(table).to_csv(out / "validation_metrics.csv", index=False)
    obs_path = DIAGNOSTIC / "primary_cell_hour_errors.parquet"
    all_obs = pd.read_parquet(obs_path)
    local, profiles = [], []
    for grid_label, rate, source, actual, variants in [
        ("native_500m", "500m", "500m_native", native["500m"][0], prediction["500m"]),
        ("common_1000m", "500m", "500m_summed", common_actual, common["500m"]),
        ("common_1000m", "1000m", "1000m_direct", common_actual, common["1000m"]),
    ]:
        obs = all_obs[all_obs.model.eq(source)]
        a, b = local_rows(grid_label, rate, obs, h, actual, variants)
        local.extend(a)
        profiles.extend(b)
    pd.DataFrame(local).to_csv(out / "matched_window_metrics.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(out / "signed_event_profiles.csv", index=False)
    # Link the exact old correction summaries for interpretation, preserving their original files.
    prior_overall = pd.read_csv(OLD / "overall_validation_metrics.csv")
    prior_event = pd.read_csv(OLD / "event_local_metrics.csv")
    current = pd.DataFrame(table)
    old_metrics = {
        "overall": prior_overall.query("subset == 'all_active'").set_index("model")[["MAE","RMSE","bias"]].to_dict("index"),
        "matched_events": prior_event.query("group_type == 'all' and window == 'event'").set_index("model")[
            ["MAE","RMSE","bias"]
        ].to_dict("index"),
    }
    sources = [core.CSV_EVENTS, obs_path, DIAGNOSTIC/"metadata.json", OLD/"metadata.json", OLD/"correction_models.json",
               OLD/"overall_validation_metrics.csv", OLD/"event_local_metrics.csv",
               *[path/"forward_folds.json" for path in run_roots.values()],
               Path(__file__).resolve(), HERE/"comparison_protocol.md", OLD/"run_corrections.py"]
    write_json(out / "metadata.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": event_meta["git_commit"],
        "input_and_code_sha256": {**reference_hashes, **{str(p.relative_to(WORKSPACE)): digest(p) for p in sources}},
        "event_sha256": event_meta["event_sha256"], "checkpoint_identifiers": event_meta["checkpoint_identifiers"],
        "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                        "pyarrow": core.pyarrow.__version__},
        "selection": {"alphas": ALPHAS, "fit_folds": ["2023Q4", "2024Q1"], "select_on_fold": "2024Q2",
                      "refit_folds": ["2023Q4", "2024Q1", "2024Q2"], "metric": "clipped forecast RMSE"},
        "reuse": {"prior_1000m_forward_root": str(OLD.relative_to(WORKSPACE)), "earlier_1000m_results": old_metrics},
        "coverage": feature_reports,
        "common_validation": {
            "hours": len(h), "active_cells": int(common_active.sum()), "first": str(h[0]), "last": str(h[-1]),
            "union_exposed_cell_hours": int(union.sum()), "shared_exposed_cell_hours": int((union_fine & direct).sum()),
            "fine_child_only_cell_hours": int((union_fine & ~direct).sum()),
            "direct_coarse_only_cell_hours": int((direct & ~union_fine).sum()),
        },
        "aggregation_max_hourly_float32_drift": aggregation_drift,
        "gate": "native max(0, Stage 1 + raw structural adjustment minus raw calendar adjustment) on exposure; exact Stage 1 elsewhere",
        "strict_policy": "No dated exact schedule versions; strict structured predictions equal calendar-only",
        "bias_sign": "actual minus forecast",
    })
    print(current.query("evaluation_grid == 'common_1000m'").to_string(index=False))
    print(pd.DataFrame(local).query("evaluation_grid == 'common_1000m' and group_type == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
