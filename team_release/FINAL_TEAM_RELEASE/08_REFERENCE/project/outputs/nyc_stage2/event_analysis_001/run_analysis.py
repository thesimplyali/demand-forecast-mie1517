"""Validation-only, schedule-based event error analysis using frozen NYC forecasts."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE / "repo"))
from src.citibike import Grid, haversine_km
from src.demand import TEST_START, VAL_START

TZ = "America/New_York"
TIMES = ("start_time", "expected_end_time", "known_by")
SCENARIOS = {
    "primary": (1000, 2, 3),
    "radius_500m": (500, 2, 3),
    "radius_1500m": (1500, 2, 3),
    "window_short": (1000, 1, 2),
    "window_long": (1000, 3, 4),
}
SHIFTS = (-14, -7, 7, 14)
MODELS = {"500m_native": "500m", "500m_summed": "1000m", "1000m_direct": "1000m"}
HOUR = pd.Timedelta(hours=1)


def write_json(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_events(path):
    raw = pd.read_csv(path, dtype={"event_id": "string"})
    if len(raw) != 569 or raw.event_id.isna().any() or raw.event_id.str.strip().eq("").any() or not raw.event_id.is_unique:
        raise ValueError("Expected 569 rows with distinct populated event IDs")
    fields = ["event_id", "category", "subcategory", "title", "venue", "district", "location_type",
              "lat", "lng", *TIMES, "known_by_basis", "end_time_basis"]
    ev = raw[fields].copy()
    flags = {}
    for name in TIMES:
        # Strict local clock contract. Offset-bearing or malformed values are flagged.
        ev[name] = pd.to_datetime(raw[name], format="%Y-%m-%d %H:%M", errors="coerce")
        ambiguity = ev[name].dt.tz_localize(TZ, ambiguous="NaT", nonexistent="NaT").isna() & ev[name].notna()
        flags[f"{name}_unreadable"] = ev[name].isna()
        flags[f"{name}_dst_ambiguous_or_nonexistent"] = ambiguity
    for name in ("lat", "lng"):
        ev[name] = pd.to_numeric(ev[name], errors="coerce")
    flags["invalid_coordinate"] = ~(ev.lat.between(-90, 90) & ev.lng.between(-180, 180))
    flags["missing_venue"] = ev.venue.fillna("").str.strip().eq("")
    flags["invalid_location_type"] = ~ev.location_type.isin(["venue", "route", "area"])
    flags["nonpositive_duration"] = ev.expected_end_time.le(ev.start_time)
    flags["duration_at_least_24h"] = (ev.expected_end_time - ev.start_time).ge(pd.Timedelta(days=1))
    flags["known_by_at_or_after_start"] = ev.known_by.ge(ev.start_time)
    flags["outside_study_start"] = ~ev.start_time.between("2023-01-01", "2025-01-01", inclusive="left")
    flags["expected_end_at_or_after_study_boundary"] = ev.expected_end_time.ge("2025-01-01")
    flags["missing_provenance"] = raw[["known_by_basis", "end_time_basis", "source_url"]].isna().any(axis=1)
    candidates = ["venue", "start_time", "title"]
    flags["same_venue_start_title_rows"] = ev.duplicated(candidates, keep=False)
    flags["same_point_venue_start_rows"] = ev.duplicated(["venue", "start_time"], keep=False) & ev.location_type.eq("venue")
    coord_counts = ev[ev.location_type.eq("venue")].groupby("venue")[["lat", "lng"]].nunique()
    flags["point_venue_coordinate_variants"] = ev.venue.isin(coord_counts.index[coord_counts.gt(1).any(axis=1)])
    flags["attendance_present"] = raw.attendance.notna()
    flags["outcome_language_review_signal"] = raw.text.fillna("").str.contains(
        r"\b(?:won|lost|beat|beats|scored|final score|attendance|sold[ -]out|record crowd|recap)\b",
        case=False, regex=True,
    )
    ev["starts_in_validation"] = ev.start_time.ge(VAL_START) & ev.start_time.lt(TEST_START)
    ev["location_uncertainty"] = np.where(ev.location_type.eq("venue"), "point venue", "approximate anchor only")
    basis = ev.known_by_basis.fillna("").str.lower()
    ev["known_by_class"] = np.select(
        [basis.str.contains(r"archived|on-sale"), basis.str.contains("selection day"), basis.str.strip().eq("")],
        ["archive-listed or on-sale basis, unverified", "stated selection day, unverified", "missing basis"],
        default="schedule or announcement heuristic",
    )
    ev["expected_end_class"] = np.where(
        ev.end_time_basis.fillna("").str.startswith("typical duration"), "typical duration", "published or estimated finish basis",
    )
    ev["usable_clock"] = ~(
        flags["start_time_unreadable"] | flags["expected_end_time_unreadable"] |
        flags["start_time_dst_ambiguous_or_nonexistent"] | flags["expected_end_time_dst_ambiguous_or_nonexistent"] |
        flags["nonpositive_duration"]
    )
    ev["usable_geo"] = ~(flags["invalid_coordinate"] | flags["missing_venue"] | flags["invalid_location_type"])
    for name, column in flags.items():
        ev[name] = column
    quality = {
        "records": len(ev), "columns": len(raw.columns), "unique_event_ids": ev.event_id.nunique(),
        "category_counts": ev.category.value_counts().to_dict(),
        "validation_category_counts": ev.loc[ev.starts_in_validation, "category"].value_counts().to_dict(),
        "location_type_counts": ev.location_type.value_counts().to_dict(),
        "validation_location_type_counts": ev.loc[ev.starts_in_validation, "location_type"].value_counts().to_dict(),
        "missing_values": {k: int(v) for k, v in raw.isna().sum().items() if v},
        "time_ranges": {k: [str(ev[k].min()), str(ev[k].max())] for k in TIMES},
        "flags": {k: int(v.sum()) for k, v in flags.items()},
        "flagged_ids": {k: ev.loc[v, "event_id"].tolist() for k, v in flags.items() if v.any()},
        "expected_end_basis": ev.expected_end_class.value_counts().to_dict(),
        "known_by_basis": ev.known_by_class.value_counts().to_dict(),
        "validation_known_by_basis": ev.loc[ev.starts_in_validation, "known_by_class"].value_counts().to_dict(),
        "temporal_policy": "Keep naive local labels. Localize only to flag ambiguous/nonexistent times. Stored expected ends may be estimates.",
        "availability_policy": "Provenance text and reported known_by are not independently verified. The diagnostic uses schedule fields retrospectively and no text, attendance, or realized outcomes as features.",
    }
    return ev, quality


def flat_sum(values, shape):
    h, w = shape
    return values.reshape(len(values), h // 2, 2, w // 2, 2).sum((2, 4)).reshape(len(values), -1)


def load_baseline():
    stage1 = WORKSPACE / "outputs/nyc_stage1"
    base_dir, coarse_dir = (stage1 / name for name in ("baseline_replay_001", "spatial_resolution_001"))
    files = {
        "replay": base_dir / "replay.json", "coarse": coarse_dir / "experiment.json",
        "fine_predictions": base_dir / "validation_predictions.npz",
        "coarse_predictions": coarse_dir / "validation_common_grid.npz",
        "grid_500m": WORKSPACE / "repo/data/processed/citibike/grid_500m.json",
        "demand": WORKSPACE / "repo/data/processed/citibike/hourly_demand_2023_2024.parquet",
    }
    replay, coarse = (json.loads(files[k].read_text()) for k in ("replay", "coarse"))
    for name, input_key in (("grid_500m", "grid"), ("demand", "demand")):
        if digest(files[name]) != replay["inputs"][input_key]["sha256"]:
            raise ValueError(f"Reference input changed: {name}")
    checkpoint_paths = {
        "500m": WORKSPACE / "repo" / replay["inputs"]["checkpoint"]["path"],
        "1000m": coarse_dir / "cnn_lstm_1000m.pt",
    }
    checkpoints = {}
    for scale, expected in [("500m", replay["inputs"]["checkpoint"]["sha256"]),
                            ("1000m", coarse["coarse_checkpoint_sha256"])]:
        cp = checkpoint_paths[scale]
        if digest(cp) != expected:
            raise ValueError(f"Checkpoint hash differs: {scale}")
        checkpoints[scale] = {"path": str(cp.relative_to(WORKSPACE)), "sha256": expected}
    with np.load(files["fine_predictions"], allow_pickle=False) as fine_data, np.load(
        files["coarse_predictions"], allow_pickle=False
    ) as coarse_data:
        fine, common = (dict(data.items()) for data in (fine_data, coarse_data))
    for key in ("hours", "positions"):
        np.testing.assert_array_equal(fine[key], common[key])
    hours = pd.DatetimeIndex(common["hours"], name="hour")
    if not hours.equals(pd.date_range(VAL_START, TEST_START - HOUR, freq="h")):
        raise ValueError("Saved predictions are not on the exact validation clock")

    demand = pd.read_parquet(files["demand"], filters=[("hour", "<", TEST_START)])
    np.testing.assert_array_equal(demand.index[fine["positions"]], hours)
    act500 = demand.iloc[fine["positions"]].to_numpy(dtype=np.float32)
    grid500 = Grid(**json.loads(files["grid_500m"].read_text()))
    config1000 = coarse["grid"]
    shape1000 = tuple(coarse["config"]["grid_shape"])
    assert tuple(grid500.shape) == tuple(2 * n for n in shape1000)
    assert (grid500.lat_min, grid500.lng_min, grid500.dlat * 2, grid500.dlng * 2) == (
        config1000["origin_lat"], config1000["origin_lng"], config1000["dlat"], config1000["dlng"]
    )
    np.testing.assert_array_equal(flat_sum(act500, grid500.shape), common["actual"])
    np.testing.assert_array_equal(flat_sum(fine["predictions"], grid500.shape), common["pred_500m_summed"])
    np.testing.assert_array_equal(flat_sum(fine["active_mask"][None], grid500.shape)[0] > 0, common["active_mask"])
    grids = {
        "500m": geometry(grid500.shape, grid500.lat_min, grid500.lng_min, grid500.dlat, grid500.dlng, fine["active_mask"]),
        "1000m": geometry(shape1000, config1000["origin_lat"], config1000["origin_lng"],
                          config1000["dlat"], config1000["dlng"], common["active_mask"]),
    }
    arrays = {
        "500m_native": (act500, fine["predictions"]),
        "500m_summed": (common["actual"], common["pred_500m_summed"]),
        "1000m_direct": (common["actual"], common["pred_1000m"]),
    }
    if not all(np.isfinite(a).all() for pair in arrays.values() for a in pair):
        raise ValueError("Non-finite validation demand or predictions")
    return hours, grids, arrays, files, checkpoints, replay["git_commit"]


def geometry(shape, lat0, lng0, dlat, dlng, active):
    r, c = np.indices(shape)
    lat, lng = lat0 + (r.ravel() + .5) * dlat, lng0 + (c.ravel() + .5) * dlng
    return dict(shape=tuple(shape), origin_lat=lat0, origin_lng=lng0, dlat=dlat, dlng=dlng,
                lat=lat, lng=lng, active=active)


def map_events(ev, grids):
    maps, support = [], {}
    for event in ev.itertuples(index=False):
        if not event.usable_geo:
            continue
        for scale, g in grids.items():
            nr, nc = g["shape"]
            r = int(np.floor((event.lat - g["origin_lat"]) / g["dlat"]))
            c = int(np.floor((event.lng - g["origin_lng"]) / g["dlng"]))
            inside = 0 <= r < nr and 0 <= c < nc
            cell = r * nc + c if inside else -1
            distance = haversine_km(event.lat, event.lng, g["lat"], g["lng"]) * 1000
            for radius in (500, 1000, 1500):
                in_buffer = distance <= radius
                if inside:
                    in_buffer[cell] = True
                ids = np.flatnonzero(in_buffer & g["active"])
                support[(event.event_id, scale, radius)] = ids
                maps.append({
                    "event_id": event.event_id, "category": event.category, "subcategory": event.subcategory,
                    "venue": event.venue, "lat": event.lat, "lng": event.lng,
                    "location_type": event.location_type, "location_uncertainty": event.location_uncertainty,
                    "starts_in_validation": event.starts_in_validation, "grid": scale, "radius_m": radius,
                    "inside_footprint": inside, "anchor_row": r if inside else None, "anchor_col": c if inside else None,
                    "anchor_cell_id": cell if inside else None, "anchor_cell_training_active": bool(inside and g["active"][cell]),
                    "nearby_active_cells": len(ids), "active_cell_ids": ids.tolist(),
                    "active_center_distances_m": np.round(distance[ids], 2).tolist(),
                })
    return pd.DataFrame(maps), support


def window(midpoints, start, end, before, after):
    lo, hi = start - before * HOUR, end + after * HOUR
    start_pos = midpoints.searchsorted(lo)
    stop_pos = midpoints.searchsorted(hi)
    return np.arange(start_pos, stop_pos), lo, hi


def analyze(events, support, grids, arrays, hours):
    midpoints = hours + HOUR / 2
    observations, matches, attempts = [], [], []
    scales = tuple(grids)
    for scenario, (radius, before, after) in SCENARIOS.items():
        spans, footprints = {}, {}
        occupancy = {scale: np.zeros((len(hours), len(g["active"])), dtype=np.uint16) for scale, g in grids.items()}
        for e in events[events.usable_clock & events.usable_geo].itertuples(index=False):
            idx, lo, hi = window(midpoints, e.start_time, e.expected_end_time, before, after)
            if not len(idx):
                continue
            spans[e.event_id] = (idx, lo, hi)
            footprints[e.event_id] = {scale: support[(e.event_id, scale, radius)] for scale in scales}
            for scale in scales:
                occupancy[scale][np.ix_(idx, footprints[e.event_id][scale])] += 1

        for e in events[events.starts_in_validation].itertuples(index=False):
            record = dict(scenario=scenario, event_id=e.event_id, venue=e.venue, location_type=e.location_type,
                          category=e.category, subcategory=e.subcategory, start_time=e.start_time,
                          expected_end_time=e.expected_end_time, event_hours=0, available_pre_hours=0,
                          available_during_hours=0, available_after_hours=0, known_by_late_hours=0,
                          case_overlap=False, overlapping_ids="", accepted_controls=0,
                          active_cells_500m=0, active_cells_1000m=0)
            matches.append(record)
            if e.location_type != "venue":
                record["status"] = "approximate_anchor_excluded"
                continue
            if e.event_id not in spans:
                record["status"] = "invalid_or_empty_window"
                continue
            idx, lo, hi = spans[e.event_id]
            cells = footprints[e.event_id]
            record.update(event_hours=len(idx), active_cells_500m=len(cells["500m"]),
                          active_cells_1000m=len(cells["1000m"]))
            if lo < VAL_START or hi > TEST_START:
                record["status"] = "window_outside_validation"
                continue
            if any(not len(ids) for ids in cells.values()):
                record["status"] = "no_active_support"
                continue
            phase = np.where(midpoints[idx] < e.start_time, "before",
                             np.where(midpoints[idx] < e.expected_end_time, "during", "after"))
            for phase_label in ("before", "during", "after"):
                record[f"available_{'pre' if phase_label == 'before' else phase_label}_hours"] = int(np.sum(phase == phase_label))
            record["known_by_late_hours"] = int((hours[idx] < e.known_by).sum())
            overlaps = [
                others for others, (oidx, _, _) in spans.items()
                if others != e.event_id and idx[0] <= oidx[-1] and oidx[0] <= idx[-1] and
                any(np.intersect1d(cells[scale], footprints[others][scale]).size for scale in scales)
            ]
            record.update(case_overlap=bool(overlaps), overlapping_ids="|".join(sorted(overlaps)))
            controls = []
            for days in SHIFTS:
                shift = pd.Timedelta(days=days)
                shifted = idx + 24 * days
                status = "accepted"
                if lo + shift < VAL_START or hi + shift > TEST_START or shifted[0] < 0 or shifted[-1] >= len(hours):
                    status = "outside_validation"
                elif any(occupancy[scale][np.ix_(shifted, cells[scale])].any() for scale in scales):
                    status = "nearby_listed_event"
                else:
                    np.testing.assert_array_equal(hours[shifted], hours[idx] + shift)
                    controls.append((days, shifted))
                attempts.append({"scenario": scenario, "event_id": e.event_id, "shift_days": days,
                                 "status": status, "window_start": lo + shift, "window_end": hi + shift})
            record["accepted_controls"] = len(controls)
            record["status"] = "matched" if controls else "no_uncontaminated_control"
            if not controls:
                continue

            start_bin = np.floor((midpoints[idx] - e.start_time) / HOUR).astype(int)
            end_bin = np.floor((midpoints[idx] - e.expected_end_time) / HOUR).astype(int)
            for model, scale in MODELS.items():
                ids = cells[scale]
                actual, pred = arrays[model]
                for days, shifted in [(0, idx), *controls]:
                    a = actual[np.ix_(shifted, ids)].ravel()
                    p = pred[np.ix_(shifted, ids)].ravel()
                    error = a - p
                    observations.append(pd.DataFrame({
                        "scenario": scenario, "event_id": e.event_id, "venue": e.venue, "category": e.category,
                        "subcategory": e.subcategory, "event_start": e.start_time,
                        "model": model, "grid": scale, "kind": "event" if days == 0 else "control",
                        "shift_days": days, "target_hour": hours[shifted].repeat(len(ids)),
                        "aligned_event_hour": hours[idx].repeat(len(ids)), "cell_id": np.tile(ids, len(idx)),
                        "phase": np.repeat(phase, len(ids)), "relative_start_bin": np.repeat(start_bin, len(ids)),
                        "relative_end_bin": np.repeat(end_bin, len(ids)), "actual": a,
                        "prediction": p, "error": error, "absolute_error": np.abs(error), "squared_error": error ** 2,
                    }))
    return pd.concat(observations, ignore_index=True), pd.DataFrame(matches), pd.DataFrame(attempts)


def paired_ci(events, column):
    # Resample whole event-start calendar weeks. Preserve same-week event dependence.
    clusters = events.groupby("event_week")[column].agg(["sum", "size"])
    if len(clusters) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(1517)
    picks = rng.integers(0, len(clusters), (2000, len(clusters)))
    draws = clusters["sum"].to_numpy()[picks].sum(axis=1) / clusters["size"].to_numpy()[picks].sum(axis=1)
    return np.quantile(draws, [.025, .975])


def summarize(observations):
    detail_keys = ["scenario", "model", "event_id", "event_start", "category", "subcategory", "phase", "kind"]
    detail = pd.concat([observations, observations.assign(phase="all")], ignore_index=True)
    event_metrics = detail.groupby(detail_keys, sort=False).agg(
        mean_error=("error", "mean"), MAE=("absolute_error", "mean"), MSE=("squared_error", "mean"),
        observations=("error", "size"), control_windows=("shift_days", "nunique"),
    ).reset_index()
    keys = detail_keys[:-1]
    paired = event_metrics.pivot(index=keys, columns="kind",
                                 values=["mean_error", "MAE", "MSE", "observations", "control_windows"])
    paired.columns = [f"{metric}_{kind}" for metric, kind in paired.columns]
    paired = paired.reset_index()
    paired["event_week"] = paired.event_start.dt.to_period("W-SUN").astype(str)
    paired["delta_MAE"] = paired["MAE_event"] - paired["MAE_control"]
    summaries = []
    for (scenario, model, phase), sample in paired.groupby(["scenario", "model", "phase"], sort=False):
        slices = [("all", "all", sample)]
        if scenario == "primary" and phase == "all":
            slices.extend((kind, name, group) for kind in ("category", "subcategory")
                          for name, group in sample.groupby(kind) if len(group) >= 5)
        for kind, name, group in slices:
            lo, hi = paired_ci(group, "delta_MAE")
            row = {"scenario": scenario, "model": model, "phase": phase, "group_type": kind, "group": name,
                   "events": len(group), "event_start_weeks": group.event_week.nunique(),
                   "control_windows": int(group.control_windows_control.sum()),
                   "MAE_difference": group.delta_MAE.mean(), "MAE_difference_CI95_low": lo,
                   "MAE_difference_CI95_high": hi}
            for role in ("event", "control"):
                row[f"{role}_observations"] = int(group[f"observations_{role}"].sum())
                row[f"{role}_MAE"] = group[f"MAE_{role}"].mean()
                row[f"{role}_RMSE"] = np.sqrt(group[f"MSE_{role}"].mean())
                row[f"{role}_bias"] = group[f"mean_error_{role}"].mean()
                for q in (10, 50, 90):
                    row[f"{role}_event_MAE_p{q}"] = group[f"MAE_{role}"].quantile(q / 100)
            summaries.append(row)
    return paired, pd.DataFrame(summaries)


def temporal_profile(primary):
    parts = []
    for anchor, column in (("start", "relative_start_bin"), ("expected_end", "relative_end_bin")):
        one = primary.rename(columns={column: "relative_hour"})
        one = one[one.relative_hour.between(-4, 5)]
        event_binned = one.groupby(["model", "kind", "relative_hour", "event_id"]).error.agg(["mean", "size"]).reset_index()
        pool = event_binned.groupby(["model", "kind", "relative_hour"]).agg(
            signed_error=("mean", "mean"), event_count=("event_id", "nunique"), observations=("size", "sum"),
        ).reset_index()
        parts.append(pool.assign(anchor=anchor))
    return pd.concat(parts, ignore_index=True)


def venue_detail(primary, maps, arrays, grids, hours):
    case = primary[(primary.kind == "event") & (primary.model == "500m_native")]
    anchors = maps[(maps.radius_m == 1000) & (maps.grid == "1000m")].set_index("event_id")
    fine_anchors = maps[(maps.radius_m == 1000) & (maps.grid == "500m")].set_index("event_id")
    a, p = arrays["500m_native"]
    fine_cols = grids["500m"]["shape"][1]
    records = []
    for venue, group in case.groupby("venue"):
        ids = group.event_id.unique()
        r, c = anchors.loc[ids, ["anchor_row", "anchor_col"]].iloc[0].astype(int)
        if len(anchors.loc[ids, ["anchor_row", "anchor_col"]].drop_duplicates()) != 1:
            continue
        children = np.array([(2*r + dr) * fine_cols + 2*c + dc for dr in range(2) for dc in range(2)])
        idx = hours.get_indexer(pd.DatetimeIndex(group.target_hour.unique()))
        target = a[np.ix_(idx, children)]
        error = target - p[np.ix_(idx, children)]
        mapped_cell = int(fine_anchors.loc[ids, "anchor_cell_id"].iloc[0])
        total = target.sum()
        records.append({
            "venue": venue, "matched_events": len(ids), "unique_event_hours": len(idx),
            "native_local_active_cells": int(fine_anchors.loc[ids, "nearby_active_cells"].iloc[0]),
            "coarse_local_active_cells": int(anchors.loc[ids, "nearby_active_cells"].iloc[0]),
            "active_500m_children_of_anchor_1000m": int(grids["500m"]["active"][children].sum()),
            "departures_in_anchor_parent_on_event_hours": float(total),
            "fraction_of_parent_departures_in_anchor_500m": float(target[:, children == mapped_cell].sum() / total) if total else np.nan,
            "fraction_hours_with_both_over_and_under_prediction_within_parent": float(
                ((error.min(axis=1) < 0) & (error.max(axis=1) > 0)).mean()
            ),
        })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(WORKSPACE / "outputs/nyc_stage2") or (out / "metadata.json").exists():
        parser.error("Use a fresh versioned output directory under outputs/nyc_stage2")
    out.mkdir(parents=True, exist_ok=True)
    event_path = WORKSPACE / "inputs/events_model/nyc_events_model_569.csv"
    events, quality = load_events(event_path)
    hours, grids, arrays, inputs, checkpoints, commit = load_baseline()
    code_commit = subprocess.check_output(["git", "--no-optional-locks", "-C", str(WORKSPACE / "repo"),
                                           "rev-parse", "HEAD"], text=True).strip()
    if commit != code_commit:
        raise ValueError("Reference source commit differs from the checked-out grid source")
    mapped, support = map_events(events, grids)
    observations, matches, attempts = analyze(events, support, grids, arrays, hours)
    paired, metrics = summarize(observations)
    primary = observations[observations.scenario == "primary"]
    cohort = matches[matches.scenario == "primary"]
    for model in ("500m_summed", "1000m_direct"):
        selected = primary[primary.model.eq(model)].drop(columns=["model", "prediction", "error",
                                                                  "absolute_error", "squared_error"]).reset_index(drop=True)
        if model == "500m_summed":
            aligned = selected
        else:
            pd.testing.assert_frame_equal(aligned, selected)

    coverage = {}
    for scope, scope_filter in [("all_study_events", mapped.event_id.notna()),
                                ("validation_starts", mapped.starts_in_validation)]:
        coverage[scope] = {}
        for grid, m in mapped[(mapped.radius_m == 1000) & scope_filter].groupby("grid"):
            coverage[scope][grid] = {
                "mapped_or_anchored": len(m), "inside_footprint": int(m.inside_footprint.sum()),
                "outside_footprint": int((~m.inside_footprint).sum()),
                "anchor_training_active": int(m.anchor_cell_training_active.sum()),
                "with_nearby_active_cells": int(m.nearby_active_cells.gt(0).sum()),
                "inside_and_with_nearby_active_cells": int((m.inside_footprint & m.nearby_active_cells.gt(0)).sum()),
            }
    primary_matches = cohort[cohort.status.eq("matched")]
    audit = {"starts_in_validation": int(events.starts_in_validation.sum()),
             "primary_status": {k: int(v) for k, v in Counter(cohort.status).items()},
             "primary_case_overlap_all_eligible": int(cohort.case_overlap.sum()),
             "primary_case_overlap_matched": int(primary_matches.case_overlap.sum()),
             "primary_controls": {k: int(v) for k, v in Counter(attempts.loc[attempts.scenario.eq("primary"), "status"]).items()},
             "primary_used_events_by_venue": primary_matches.venue.value_counts().to_dict(),
             "primary_used_events_by_category": primary_matches.category.value_counts().to_dict(),
             "primary_used_control_windows": int(primary_matches.accepted_controls.sum()),
             "primary_used_event_hours_with_late_known_by": int(primary_matches.known_by_late_hours.sum()),
             "primary_observations": {}}
    for (model, kind), g in primary.groupby(["model", "kind"]):
        audit["primary_observations"].setdefault(model, {})[kind] = {
            "event_linked_cell_hours": len(g),
            "distinct_target_cell_hours": len(g[["target_hour", "cell_id"]].drop_duplicates()),
        }

    events.to_csv(out / "event_quality_flags.csv", index=False)
    mapped.to_parquet(out / "event_grid_mapping.parquet", index=False)
    mapped[mapped.radius_m.eq(1000)].drop(columns=["active_cell_ids", "active_center_distances_m"]).to_csv(
        out / "event_grid_mapping_1000m_radius.csv", index=False
    )
    matches.to_csv(out / "event_windows.csv", index=False)
    attempts.to_csv(out / "control_matches.csv", index=False)
    primary.to_parquet(out / "primary_cell_hour_errors.parquet", index=False)
    paired.to_parquet(out / "paired_event_metrics.parquet", index=False)
    metrics.to_csv(out / "error_summary.csv", index=False)
    temporal_profile(primary).to_csv(out / "signed_error_profiles.csv", index=False)
    venue_detail(primary, mapped, arrays, grids, hours).to_csv(out / "venue_spatial_detail.csv", index=False)
    write_json(out / "data_quality.json", quality)
    write_json(out / "coverage.json", {"mapping": coverage, "analysis": audit})
    write_json(out / "metadata.json", {
        "event_input": str(event_path.relative_to(WORKSPACE)), "event_sha256": digest(event_path),
        "input_sha256": {str(p.relative_to(WORKSPACE)): digest(p) for p in inputs.values()},
        "checkpoint_identifiers": checkpoints, "git_commit": commit,
        "analysis_script_sha256": digest(Path(__file__).resolve()),
        "environment": {"python": sys.version, "pandas": pd.__version__, "numpy": np.__version__},
        "grid_coordinates": {scale: {k: v for k, v in g.items() if k not in ("active", "lat", "lng")}
                             for scale, g in grids.items()},
        "active_cell_ids": {scale: np.flatnonzero(g["active"]).tolist() for scale, g in grids.items()},
        "validation": {"start": str(VAL_START), "end_exclusive": str(TEST_START), "hours": len(hours), "local_zone": TZ},
        "scenarios": {name: dict(zip(("radius_m", "hours_before", "hours_after"), setting))
                      for name, setting in SCENARIOS.items()},
        "control_shifts_days": SHIFTS, "error_sign": "actual minus prediction",
        "bootstrap": {"seed": 1517, "draws": 2000, "cluster": "event-start calendar week Monday–Sunday",
                      "minimum_clusters": 5, "estimand": "paired equal-event mean MAE difference"},
    })
    focus = metrics.query("scenario == 'primary' and phase == 'all' and group_type == 'all'")
    print(focus[["model", "events", "event_MAE", "control_MAE", "event_RMSE", "control_RMSE", "MAE_difference"]].to_string(index=False))
    print(audit)


if __name__ == "__main__":
    main()
