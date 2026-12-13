"""Train the nested NYC 1,000 m CNN–LSTM and compare validation forecasts on shared support."""

import argparse
from contextlib import redirect_stdout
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

WORKSPACE = Path(__file__).resolve().parents[1]
FINE_SHAPE = (58, 32)
COARSE_SHAPE = (29, 16)


def aggregate(values):
    """Sum the four fine cells inside each coarse cell, in row-major order."""
    return values.reshape(len(values), 29, 2, 16, 2).sum(axis=(2, 4)).reshape(len(values), -1)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Unused directory name under outputs/nyc_stage1")
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("--run-id must be a single directory name")
    repo = WORKSPACE / "repo"
    stage1 = WORKSPACE / "outputs/nyc_stage1"
    if stage1.resolve().is_relative_to(repo.resolve()):
        parser.error("Run outputs must be outside repo")
    out = stage1 / args.run_id
    if out.exists() or out.is_symlink():
        parser.error(f"Run already exists: {out}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    from src.citibike import Grid
    from src.demand import DAY, WEEK, TEST_START, VAL_START, active_cells, metrics, split_positions, target_positions
    from src.model import CNNLSTM, DemandSequences, predict, train_model

    started = perf_counter()
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output([*git, "status", "--porcelain"], text=True).splitlines()
    baseline = stage1 / "baseline_replay_001"
    run = json.loads((baseline / "replay.json").read_text())
    if git_status or commit != run["git_commit"] or not run["matches_report_at_three_decimals"]:
        raise RuntimeError("Expected the clean source commit and successful original validation replay")
    for item in run["inputs"].values():
        if sha256(repo / item["path"]) != item["sha256"]:
            raise RuntimeError(f"Original replay input changed: {item['path']}")
    demand_path = repo / run["inputs"]["demand"]["path"]
    grid_path = repo / run["inputs"]["grid"]["path"]
    fine_grid = Grid(**json.loads(grid_path.read_text()))
    fine = pd.read_parquet(demand_path)
    if fine_grid.shape != FINE_SHAPE or not np.array_equal(fine.columns.astype(int), np.arange(58 * 32)):
        raise ValueError("Unexpected original grid shape or cell ordering")

    fine_values = fine.to_numpy()
    coarse_values = aggregate(fine_values)
    np.testing.assert_array_equal(fine_values.sum(axis=1, dtype=np.int64), coarse_values.sum(axis=1))
    coarse = pd.DataFrame(coarse_values.astype(np.int32), index=fine.index,
                          columns=pd.RangeIndex(29 * 16, name="cell_id"))
    np.testing.assert_array_equal(coarse.to_numpy(), coarse_values)
    hours = fine.index < TEST_START
    fine_fit, coarse_fit = fine.loc[hours], coarse.loc[hours]
    seq_len = run["config"]["seq_len"]
    splits = [
        split_positions(frame.index, target_positions(frame.index, seq_len))
        for frame in (fine_fit, coarse_fit)
    ]
    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(splits[0][name], splits[1][name])
    train, val = splits[1]["train"], splits[1]["val"]
    if len(splits[1]["test"]) or (len(train), len(val)) != (run["training_targets"], run["validation_targets"]):
        raise RuntimeError("Training or validation eligibility differs from the replay")
    replay_predictions = baseline / "validation_predictions.npz"
    fine_mask, coarse_mask = active_cells(fine_fit, train), active_cells(coarse_fit, train)
    np.testing.assert_array_equal(aggregate(fine_mask[None])[0] > 0, coarse_mask)
    with np.load(replay_predictions, allow_pickle=False) as bundle:
        np.testing.assert_array_equal(bundle["positions"], val)
        np.testing.assert_array_equal(bundle["hours"], coarse_fit.index[val].to_numpy())
        np.testing.assert_array_equal(bundle["active_mask"], fine_mask)
        fine_pred = bundle["predictions"]
    fine_actual = fine_fit.to_numpy(dtype=np.float32)[val]
    np.testing.assert_allclose(list(metrics(fine_pred, fine_actual, fine_mask).values()),
                               list(run["scores"]["CNN-LSTM GPU replay"].values()), rtol=1e-7)
    scale = float(coarse_fit.loc[coarse_fit.index < VAL_START].to_numpy().max())
    grids = coarse_fit.to_numpy(dtype=np.float32).reshape(-1, *COARSE_SHAPE)
    device = torch.device("cuda:0")
    config = {
        "grid_shape": COARSE_SHAPE, "scale": scale, "scale_fit": "maximum over all pre-validation hours",
        "seq_len": seq_len, "forecast_horizon_hours": 1, "channel_lag_hours": [0, DAY, WEEK],
        "input_channels": 3, "conv_channels": 32, "lstm_hidden": 64,
        "seed": 0, "optimizer": "Adam", "loss": "training-active masked normalized MSE",
        "lr": run["config"]["lr"], "train_batch_size": run["config"]["batch_size"],
        "val_batch_size": 64, "num_workers": 2, "epoch_cap": 25, "patience": 5,
        "checkpoint_selection": "minimum validation loss", "training_shuffle": True,
        "validation_shuffle": False, "dtype": "float32",
    }
    torch.manual_seed(config["seed"])
    model = CNNLSTM(active_mask=coarse_mask.reshape(COARSE_SHAPE))
    config["parameters"] = sum(p.numel() for p in model.parameters())
    if config["parameters"] != run["config"]["parameters"]:
        raise RuntimeError("Model size differs from the reference")
    loader_args = {"num_workers": config["num_workers"]}
    train_loader = DataLoader(DemandSequences(grids, train, scale, seq_len), config["train_batch_size"],
                              shuffle=True, **loader_args)
    val_loader = DataLoader(DemandSequences(grids, val, scale, seq_len), config["val_batch_size"],
                            shuffle=False, **loader_args)

    out.mkdir(exist_ok=False)
    coarse.to_parquet(out / "hourly_demand_1000m.parquet")
    stored = pd.read_parquet(out / "hourly_demand_1000m.parquet")
    pd.testing.assert_frame_equal(stored, coarse, check_column_type=False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    fit_started = perf_counter()
    with (out / "training.log").open("w", buffering=1) as log, redirect_stdout(log):
        model, history = train_model(model, train_loader, val_loader, device, epochs=config["epoch_cap"],
                                     lr=config["lr"], patience=config["patience"])
    torch.cuda.synchronize(device)
    fit_seconds = perf_counter() - fit_started
    peak_gpu = torch.cuda.max_memory_allocated(device)
    history = pd.DataFrame(history)
    history.to_csv(out / "history.csv", index=False)
    checkpoint = out / "cnn_lstm_1000m.pt"
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)

    inference_started = perf_counter()
    expected = predict(model, val_loader, device, scale)
    torch.cuda.synchronize(device)
    inference_seconds = perf_counter() - inference_started
    loaded = CNNLSTM(active_mask=coarse_mask.reshape(COARSE_SHAPE))
    loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    for key, value in loaded.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key].cpu(), rtol=0, atol=0)
    coarse_pred = predict(loaded.to(device), val_loader, device, scale)
    np.testing.assert_array_equal(coarse_pred, expected)
    if not np.isfinite(coarse_pred).all() or (coarse_pred < 0).any() or coarse_pred[:, ~coarse_mask].any():
        raise RuntimeError("Coarse forecast contains invalid values")

    common_actual = aggregate(fine_actual)
    np.testing.assert_array_equal(common_actual, grids[val].reshape(len(val), -1))
    fine_common = aggregate(fine_pred)
    weekly = grids[val - WEEK].reshape(len(val), -1)
    np.testing.assert_array_equal(weekly, aggregate(fine_fit.to_numpy(dtype=np.float32)[val - WEEK]))
    native = {
        "CNN–LSTM 500 m": {**metrics(fine_pred, fine_actual, fine_mask),
                          "active_cells": int(fine_mask.sum()), "grid_cells": fine_mask.size},
        "CNN–LSTM 1,000 m": {**metrics(coarse_pred, common_actual, coarse_mask),
                            "active_cells": int(coarse_mask.sum()), "grid_cells": coarse_mask.size},
    }
    common = {name: metrics(pred, common_actual, coarse_mask) for name, pred in {
        "CNN–LSTM 500 m, summed": fine_common, "CNN–LSTM 1,000 m": coarse_pred,
        "Same hour last week": weekly,
    }.items()}
    np.savez_compressed(out / "validation_common_grid.npz", positions=val, hours=coarse_fit.index[val].to_numpy(),
                        actual=common_actual, pred_500m_summed=fine_common, pred_1000m=coarse_pred,
                        weekly=weekly, active_mask=coarse_mask)
    gpu = torch.cuda.get_device_properties(device)
    report = {
        "run_id": args.run_id, "utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
        "reference_run": run["run_id"], "source_inputs": run["inputs"],
        "reference_replay_sha256": sha256(replay_predictions),
        "training_script_sha256": sha256(Path(__file__)),
        "coarse_data_sha256": sha256(out / "hourly_demand_1000m.parquet"),
        "coarse_checkpoint_sha256": sha256(checkpoint), "config": config,
        "grid": {"origin_lat": fine_grid.lat_min, "origin_lng": fine_grid.lng_min,
                 "dlat": fine_grid.dlat * 2, "dlng": fine_grid.dlng * 2,
                 "layout": "south to north rows, west to east columns, row-major; fine row//2 and col//2"},
        "citywide_conservation": {"hours_verified": len(fine), "exact": True},
        "splits": {"training_targets": len(train), "validation_targets": len(val),
                   "validation_first_hour": str(coarse_fit.index[val[0]]),
                   "validation_last_hour": str(coarse_fit.index[val[-1]]),
                   "train_before": str(VAL_START), "validation_before": str(TEST_START)},
        "best_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"]),
        "epochs_run": len(history), "strict_reload_prediction_max_abs": float(np.abs(expected - coarse_pred).max()),
        "native": native, "common_grid": common, "common_active_cells": int(coarse_mask.sum()),
        "common_support": "1,000 m cells with departures in eligible training targets, shared by all forecasts",
        "units": "departures per active cell-hour", "example_rule": "first eligible validation hour",
        "example_index": 0, "example_hour": str(coarse_fit.index[val[0]]),
        "environment": {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": gpu.name, "vram_bytes": gpu.total_memory, "capability": torch.cuda.get_device_capability(device),
            "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                               "--format=csv,noheader"], text=True).splitlines()[0],
            "torch_backend": {"cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                              "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                              "cudnn_benchmark": torch.backends.cudnn.benchmark,
                              "cudnn_deterministic": torch.backends.cudnn.deterministic},
            "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"],
                                                text=True).splitlines(),
        },
        "runtime": {"train_and_epoch_validation_seconds": fit_seconds, "validation_inference_seconds": inference_seconds,
                    "peak_training_gpu_allocated_bytes": peak_gpu, "elapsed_seconds_before_report": perf_counter() - started},
    }
    (out / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(pd.DataFrame(native).T)
    print(pd.DataFrame(common).T)
    print(f"Training: {fit_seconds:.1f} s. Completed run: {out}")


if __name__ == "__main__":
    main()
