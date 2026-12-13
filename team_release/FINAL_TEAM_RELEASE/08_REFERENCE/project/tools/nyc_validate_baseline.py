"""Replay the saved NYC 500 m CNN–LSTM on validation targets and record the run."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow
import torch
from torch.utils.data import DataLoader


WORKSPACE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=WORKSPACE / "repo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="New run directory under outputs/nyc_stage1")
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    if (WORKSPACE / "outputs/nyc_stage1").resolve() not in output.parents or output.is_relative_to(repo):
        parser.error("--output must be a run directory under outputs/nyc_stage1 and outside the repository")
    if output.exists():
        parser.error(f"run already exists: {output}")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required for checkpoint replay")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    from src.citibike import Grid
    from src.demand import TEST_START, VAL_START, active_cells, metrics, reference_forecasts, split_positions, target_positions
    from src.model import CNNLSTM, DemandSequences, predict

    started = perf_counter()
    artifacts = {
        "demand": repo / "data/processed/citibike/hourly_demand_2023_2024.parquet",
        "grid": repo / "data/processed/citibike/grid_500m.json",
        **{name: repo / "results/baseline" / filename for name, filename in {
            "config": "config.json", "checkpoint": "cnn_lstm.pt",
            "saved_predictions": "val_predictions.npz", "history": "history.csv",
        }.items()},
    }
    git = ["git", "--no-optional-locks", "-C", str(repo)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain"], text=True).splitlines()
    inputs = {}
    for key, path in artifacts.items():
        with path.open("rb") as stream:
            inputs[key] = {"path": str(path.relative_to(repo)), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}

    config = json.loads(artifacts["config"].read_text())
    shape = Grid(**json.loads(artifacts["grid"].read_text())).shape
    demand = pd.read_parquet(artifacts["demand"], filters=[("hour", "<", TEST_START)])
    values = demand.to_numpy(dtype=np.float32)
    if shape != (58, 32) or not np.array_equal(demand.columns.astype(int), np.arange(np.prod(shape))):
        raise ValueError("Expected the original 58 × 32 grid in cell ID order")
    if not (demand.index < TEST_START).all():
        raise ValueError("Demand includes held-out hours")
    scale, seq_len = config["scale"], config["seq_len"]
    if values[demand.index < VAL_START].max() != scale:
        raise ValueError("Saved scale differs from the training maximum")
    split = split_positions(demand.index, target_positions(demand.index, seq_len=seq_len))
    train, val = split["train"], split["val"]
    active, actual = active_cells(demand, train), values[val]
    with np.load(artifacts["saved_predictions"], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["positions"], val)
        stored = saved["predictions"]
    if stored.shape != actual.shape or active.sum() != 796 or len(val) != 2208:
        raise ValueError("Unexpected validation shape or evaluation support")

    model = CNNLSTM(active_mask=active.reshape(shape))
    if sum(parameter.numel() for parameter in model.parameters()) != config["parameters"]:
        raise ValueError("Model parameter count differs from saved configuration")
    state = torch.load(artifacts["checkpoint"], map_location="cpu", weights_only=True)
    if not torch.equal(state["mask"], model.mask):
        raise ValueError("Checkpoint mask differs from the training-derived mask")
    model.load_state_dict(state, strict=True)

    batch_size, workers = 64, 2
    loader = DataLoader(DemandSequences(values.reshape(-1, *shape), val, scale, seq_len),
                        batch_size=batch_size, shuffle=False, num_workers=workers)
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    inference_started = perf_counter()
    replayed = predict(model, loader, device, scale)
    torch.cuda.synchronize(device)
    inference_seconds = perf_counter() - inference_started
    if replayed.shape != stored.shape or not np.isfinite(replayed).all() or (replayed < 0).any():
        raise ValueError("Unexpected replay shape or invalid forecasts")
    if replayed[:, ~active].any():
        raise ValueError("Found nonzero forecasts outside the active mask")

    forecasts = reference_forecasts(demand, val, train)
    forecasts.update({"CNN-LSTM saved": stored, "CNN-LSTM GPU replay": replayed})
    scores = {name: metrics(predictions, actual, active) for name, predictions in forecasts.items()}
    error = replayed[:, active] - stored[:, active]
    delta = np.abs(error)
    saved_score, replay_score = scores["CNN-LSTM saved"], scores["CNN-LSTM GPU replay"]
    rounded = {name: tuple(round(score[m], 3) for m in ("MAE", "RMSE")) for name, score in scores.items()}
    matched = rounded["CNN-LSTM saved"] == rounded["CNN-LSTM GPU replay"] == (2.581, 4.955)
    gpu = torch.cuda.get_device_properties(device)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    report = {
        "run_id": output.name,
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_status": status,
        "inputs": inputs,
        "config": config,
        "grid_shape": shape,
        "training_targets": len(train),
        "validation_targets": len(val),
        "validation_first_hour": str(demand.index[val[0]]),
        "validation_last_hour": str(demand.index[val[-1]]),
        "active_cells": int(active.sum()),
        "units": "departures per active cell-hour",
        "scores": scores,
        "matches_report_at_three_decimals": matched,
        "metric_delta_gpu_minus_saved": {key: replay_score[key] - value for key, value in saved_score.items()},
        "prediction_drift_active_cells": {
            "mean_signed": float(error.mean()),
            "mean_abs": float(delta.mean()),
            "p99_abs": float(np.quantile(delta, .99)),
            "max_abs": float(delta.max()),
            "exact_fraction": float(np.mean(delta == 0)),
        },
        "environment": {
            "python_executable": sys.executable, "python": platform.python_version(),
            "platform": platform.platform(), "torch": str(torch.__version__),
            "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "driver": driver, "device": str(device), "gpu": gpu.name, "total_vram_bytes": gpu.total_memory,
        },
        "inference": {
            "batch_size": batch_size, "workers": workers, "seconds_including_loader_and_transfer": inference_seconds,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(device),
            "elapsed_seconds_before_export": perf_counter() - started,
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "validation_predictions.npz", predictions=replayed, positions=val,
                        hours=demand.index.to_numpy()[val], active_mask=active)
    shutil.copyfile(artifacts["history"], output / "history.csv")
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(pd.DataFrame(scores).T.to_string(float_format=lambda value: f"{value:.6f}"))
    print(f"Run: {output}\nInference: {inference_seconds:.3f} s\nDrift: {report['prediction_drift_active_cells']}")
    if not matched:
        raise SystemExit("Saved and replayed scores did not both match the published result at three decimals")


if __name__ == "__main__":
    main()
