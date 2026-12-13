"""Fit expanding-window Stage 1 checkpoints and export strictly forward residuals."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE / "tools"))
from nyc_cnn_lstm_training import ValidationData, build_model, fit
from src.demand import VAL_START, target_positions
from src.model import DemandSequences, predict

FOLDS = [
    ("2023Q4", "2023-09-01", "2023-10-01", "2024-01-01"),
    ("2024Q1", "2023-12-01", "2024-01-01", "2024-04-01"),
    ("2024Q2", "2024-03-01", "2024-04-01", "2024-07-01"),
]
GRID_ID = "nyc_1000m_legacy_spatial_resolution_001"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, record):
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def environment():
    return {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(), "numpy": np.__version__,
        "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
        "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0],
        "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"],
                                           text=True).splitlines(),
    }


def plan_folds(demand, seq_len):
    hours = demand.index
    eligible = target_positions(hours, seq_len)
    target_hours = hours[eligible]
    all_fold_targets = []
    planned = []
    for fold, tail_start, forecast_start, forecast_end in FOLDS:
        tail_start, forecast_start, forecast_end = map(pd.Timestamp, (tail_start, forecast_start, forecast_end))
        train = eligible[target_hours < tail_start]
        tail = eligible[(target_hours >= tail_start) & (target_hours < forecast_start)]
        pred = eligible[(target_hours >= forecast_start) & (target_hours < forecast_end)]
        if len(train) < 4000 or len(tail) < 24 * 21 or len(pred) < 24 * 70:
            raise ValueError(f"Too few valid targets in {fold}")
        if not train[-1] < tail[0] <= tail[-1] < pred[0] <= pred[-1]:
            raise ValueError(f"Train, selection and prediction times overlap in {fold}")
        if forecast_end > VAL_START or hours[pred[-1]] >= VAL_START:
            raise ValueError(f"Forward targets must precede July validation: {fold}")
        active = demand.iloc[train].to_numpy().sum(axis=0) > 0
        scale = float(demand.loc[hours < tail_start].to_numpy().max())
        if not active.any() or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"No valid training support in {fold}")
        record = {
            "fold_id": fold, "fit_observation_start": str(hours[0]), "parameter_end_exclusive": str(tail_start),
            "selection_start": str(tail_start), "selection_end_exclusive": str(forecast_start),
            "forecast_start": str(forecast_start), "forecast_end_exclusive": str(forecast_end),
            "last_training_target": str(hours[train[-1]]), "last_selection_target": str(hours[tail[-1]]),
            "first_forward_target": str(hours[pred[0]]), "last_forward_target": str(hours[pred[-1]]),
            "fit_targets": len(train), "selection_targets": len(tail), "forward_targets": len(pred),
            "active_cells": int(active.sum()), "active_cell_ids": np.flatnonzero(active).tolist(), "scale": scale,
        }
        planned.append((record, train, tail, pred, active))
        all_fold_targets.extend(pred)
    expected = eligible[(target_hours >= pd.Timestamp(FOLDS[0][2])) & (target_hours < VAL_START)]
    np.testing.assert_array_equal(all_fold_targets, expected)
    return planned


def export_fold(out, record, pred_positions, hours, actual, predictions, active, checkpoint):
    width = len(active)
    hash_value = digest(checkpoint)
    actual_flat = actual.ravel()
    predicted_flat = predictions.ravel()
    data = pd.DataFrame({
        "target_hour": hours.repeat(width), "forecast_origin": hours.repeat(width),
        "grid_id": pd.Categorical([GRID_ID] * actual.size),
        "cell_id": np.tile(np.arange(width, dtype=np.int16), len(hours)),
        "actual": actual_flat, "stage1_prediction": predicted_flat, "residual": actual_flat - predicted_flat,
        "active": np.tile(active, len(hours)), "fold_id": pd.Categorical([record["fold_id"]] * actual.size),
        "prediction_kind": pd.Categorical(["forward_training"] * actual.size),
        "checkpoint_sha256": pd.Categorical([hash_value] * actual.size),
        "stage1_scale": np.broadcast_to(np.float32(record["scale"]), actual.size),
        "fit_end_exclusive": pd.Timestamp(record["selection_end_exclusive"]),
    })
    if data.duplicated(["target_hour", "cell_id"]).any() or not (data.fit_end_exclusive <= data.forecast_origin).all():
        raise ValueError("Duplicate or leaked forward rows")
    data.to_parquet(out / "forward_residuals.parquet", index=False)
    np.savez_compressed(out / "forward_index.npz", positions=pred_positions, hours=hours, active_mask=active)
    return {
        "checkpoint_sha256": hash_value, "forward_residuals_sha256": digest(out / "forward_residuals.parquet"),
        "rows": len(data), "active_rows": int(data.active.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE / "outputs/nyc_stage2") or (out / "folds").exists():
        parser.error("Use a new versioned Stage 2 directory")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    out.mkdir(parents=True, exist_ok=True)
    source = WORKSPACE / "outputs/nyc_stage1/spatial_resolution_001"
    ref_path = source / "experiment.json"
    ref = json.loads(ref_path.read_text())
    demand_path = source / "hourly_demand_1000m.parquet"
    if digest(demand_path) != ref["coarse_data_sha256"]:
        raise ValueError("Original 1,000 m demand hash changed")
    commit = subprocess.check_output(["git", "--no-optional-locks", "-C", str(WORKSPACE / "repo"),
                                      "rev-parse", "HEAD"], text=True).strip()
    if commit != ref["git_commit"]:
        raise ValueError("The original model commit is required")
    config = {**ref["config"], "scale_fit": "maximum over observations strictly before selection tail"}
    shape = tuple(config["grid_shape"])
    demand = pd.read_parquet(demand_path, filters=[("hour", "<", VAL_START)])
    hours = demand.index
    if not hours.equals(pd.date_range("2023-01-01", VAL_START - pd.Timedelta(hours=1), freq="h")):
        raise ValueError("Expected exact pre-validation local time index")
    np.testing.assert_array_equal(demand.columns.astype(int), np.arange(np.prod(shape)))
    planned = plan_folds(demand, config["seq_len"])
    write_json(out / "forward_fold_plan.json", {
        "grid_id": GRID_ID, "grid": ref["grid"], "shape": config["grid_shape"],
        "fixed_model_settings": {k: v for k, v in config.items() if k != "scale"},
        "folds": [fold[0] for fold in planned],
        "provenance_note": "Reference architecture selected previously; its hyperparameters are fixed here, and all fold-specific fits, scales, masks and checkpoint selection precede their forecast blocks. The legacy geographic footprint uses full-study station metadata.",
    })
    print([(r["fold_id"], r["fit_targets"], r["selection_targets"], r["forward_targets"], r["scale"]) for r,*_ in planned],
          flush=True)
    grids = demand.to_numpy(dtype=np.float32).reshape(-1, *shape)
    folds_dir = out / "folds"
    folds_dir.mkdir()
    device = torch.device("cuda:0")
    records = []
    for record, train, tail, pred, active in planned:
        fold_dir = folds_dir / record["fold_id"]
        # The trainer has no access to the forecast block, even as unused rows.
        prefix = hours.searchsorted(pd.Timestamp(record["forecast_start"]))
        fold_data = ValidationData(grids[:prefix], hours[:prefix], train, tail, active, record["scale"])
        print(f"Fitting {record['fold_id']}, then predicting its untouched block", flush=True)
        fitted, history = fit(config, fold_data, fold_dir, device)
        model = build_model(fitted, fold_data)
        checkpoint = fold_dir / "checkpoint.pt"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        prediction_prefix = hours.searchsorted(pd.Timestamp(record["forecast_end_exclusive"]))
        loader = DataLoader(DemandSequences(grids[:prediction_prefix], pred, record["scale"], config["seq_len"]),
                            batch_size=config["val_batch_size"], shuffle=False, num_workers=config["num_workers"])
        start = perf_counter()
        predictions = predict(model.to(device), loader, device, record["scale"])
        torch.cuda.synchronize(device)
        actual = grids[pred].reshape(len(pred), -1)
        if actual.shape != predictions.shape or not np.isfinite(predictions).all():
            raise ValueError("Invalid forward predictions")
        if (predictions < 0).any() or predictions[:, ~active].any():
            raise ValueError("Forward predictions violate nonnegative or active support")
        saved = export_fold(fold_dir, record, pred, hours[pred], actual, predictions, active, checkpoint)
        result = {**record, **saved, "checkpoint_selection": history,
                  "forecast_seconds_including_export": perf_counter() - start}
        write_json(fold_dir / "fold.json", result)
        records.append(result)
        del model
        print(f"Saved {saved['rows']:,} forward cell-hour rows for {record['fold_id']}", flush=True)
    write_json(out / "forward_folds.json", {
        "grid_id": GRID_ID, "grid": ref["grid"], "shape": config["grid_shape"],
        "source_commit": commit, "created_utc": datetime.now(timezone.utc).isoformat(), "folds": records,
        "provenance": {str(p.relative_to(WORKSPACE)): digest(p) for p in
                       (demand_path, ref_path, Path(__file__).resolve(), WORKSPACE / "tools/nyc_cnn_lstm_training.py")},
        "environment": environment(),
    })


if __name__ == "__main__":
    main()
