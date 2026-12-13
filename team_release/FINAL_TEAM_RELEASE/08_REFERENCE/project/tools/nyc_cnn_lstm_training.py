"""Resolution-independent training and validation for the team's NYC CNN–LSTM."""

from contextlib import redirect_stdout
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

WORKSPACE = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE / "repo"))
from src.demand import TEST_START, VAL_START, active_cells, metrics, split_positions, target_positions
from src.model import CNNLSTM, DemandSequences, predict, train_model


@dataclass
class ValidationData:
    grids: np.ndarray
    times: pd.DatetimeIndex
    train: np.ndarray
    val: np.ndarray
    active: np.ndarray
    scale: float

    @property
    def shape(self):
        return self.grids.shape[1:]

    @property
    def actual(self):
        return self.grids[self.val].reshape(len(self.val), -1)

    @property
    def validation_hours(self):
        return self.times[self.val].to_numpy()


def load_data(path, grid_metadata, seq_len):
    """Read row-major hourly demand using the grid_shape supplied in dataset metadata."""
    shape = tuple(grid_metadata["grid_shape"])
    if len(shape) != 2 or any(not isinstance(size, int) or size <= 0 for size in shape):
        raise ValueError("Grid metadata must supply two positive integer dimensions")
    demand = pd.read_parquet(path, filters=[("hour", "<", TEST_START)])
    if not np.array_equal(demand.columns.astype(int), np.arange(prod(shape))):
        raise ValueError("Demand columns must be ordered integer IDs matching the grid shape")
    times = demand.index
    if not isinstance(times, pd.DatetimeIndex) or times.tz is not None or not len(times):
        raise ValueError("Expected a timezone-naive New York hourly index")
    if not times.equals(pd.date_range(times[0], times[-1], freq="h")) or times[-1] >= TEST_START:
        raise ValueError("The input must be a contiguous hourly prefix ending before the test split")
    split = split_positions(times, target_positions(times, seq_len))
    train, val = split["train"], split["val"]
    if not len(train) or not len(val):
        raise ValueError("Both train and validation splits must have eligible targets")
    active = active_cells(demand, train)
    grids = demand.to_numpy(dtype=np.float32).reshape(-1, *shape)
    scale = float(grids[times < VAL_START].max())
    if not active.any() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training data must have a positive maximum and active support")
    return ValidationData(grids, times, train, val, active, scale)


def build_model(config, data):
    return CNNLSTM(in_channels=config["input_channels"], conv_channels=config["conv_channels"],
                   lstm_hidden=config["lstm_hidden"], active_mask=data.active.reshape(data.shape))


def save_validation(output, predictions, data):
    np.savez_compressed(output / "validation_predictions.npz", predictions=predictions,
                        positions=data.val, hours=data.validation_hours, active_mask=data.active)


def summarize(history, config, scores, seconds, peak_bytes):
    epochs_run = len(history)
    best_epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    epochs_since_best = epochs_run - best_epoch
    patience_met = epochs_since_best >= config["patience"]
    return {
        **scores, "best_epoch": best_epoch,
        "best_val_loss": float(history["val_loss"].min()), "epochs_run": epochs_run,
        "epochs_since_best": epochs_since_best, "patience_met": patience_met,
        "reached_epoch_cap": epochs_run == config["epoch_cap"],
        "stopping_reason": "validation_patience" if patience_met else "epoch_cap",
        "train_and_epoch_validation_seconds": seconds,
        "peak_training_gpu_allocated_bytes": peak_bytes,
    }


def fit(config, data, output, device, loader_rng_state=None):
    """Fit once via Ali's trainer, persist the best model and score its strict reload."""
    output.mkdir(exist_ok=False)
    torch.manual_seed(config["seed"])
    model = build_model(config, data)
    if loader_rng_state is not None:
        torch.set_rng_state(loader_rng_state)
    config = {**config, "grid_shape": data.shape, "scale": data.scale,
              "parameters": sum(parameter.numel() for parameter in model.parameters())}
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seq_len = config["seq_len"]
    train_loader = DataLoader(DemandSequences(data.grids, data.train, data.scale, seq_len),
                              batch_size=config["train_batch_size"], shuffle=config["training_shuffle"],
                              num_workers=config["num_workers"])
    val_loader = DataLoader(DemandSequences(data.grids, data.val, data.scale, seq_len),
                            batch_size=config["val_batch_size"], shuffle=config["validation_shuffle"],
                            num_workers=config["num_workers"])
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with (output / "training.log").open("w", buffering=1) as log, redirect_stdout(log):
        model, history = train_model(model, train_loader, val_loader, device,
                                     epochs=config["epoch_cap"], lr=config["lr"], patience=config["patience"])
    torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device)
    history = pd.DataFrame(history)
    history.to_csv(output / "history.csv", index=False)
    checkpoint = output / "checkpoint.pt"
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, checkpoint)
    reloaded = build_model(config, data)
    reloaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    for key, tensor in reloaded.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[key].cpu(), rtol=0, atol=0)
    predictions = predict(reloaded.to(device), val_loader, device, data.scale)
    if predictions.shape != data.actual.shape or not np.isfinite(predictions).all():
        raise ValueError("Validation predictions have an invalid shape or value")
    if (predictions < 0).any() or predictions[:, ~data.active].any():
        raise ValueError("Predictions violate the nonnegative output or the active mask")
    scores = metrics(predictions, data.actual, data.active)
    save_validation(output, predictions, data)
    result = summarize(history, config, scores, seconds, peak_bytes)
    result["strict_checkpoint_reload"] = True
    return config, result
