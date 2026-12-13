"""CNN + LSTM baseline for next-hour grid demand. Training is meant to run on a GPU (e.g. Colab)."""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from .demand import DAY, SEQ_LEN, WEEK


class DemandSequences(Dataset):
    """Input: the last SEQ_LEN hourly grids, each with 3 channels (that hour, one day earlier, one week earlier).
    Target: the next hour's grid. Values are divided by `scale` (the training maximum)."""

    def __init__(self, grids, positions, scale, seq_len=SEQ_LEN):
        self.grids, self.positions, self.scale, self.seq_len = grids, positions, scale, seq_len

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        t = self.positions[i]
        steps = np.arange(t - self.seq_len, t)
        x = np.stack([self.grids[steps], self.grids[steps - DAY], self.grids[steps - WEEK]], axis=1)  # (T, 3, H, W)
        y = self.grids[t][None]                                                                         # (1, H, W)
        return torch.from_numpy(x / self.scale).float(), torch.from_numpy(y / self.scale).float()


class CNNLSTM(nn.Module):
    """A CNN encodes each hourly grid; an LSTM then runs over the hours for every cell; a 1x1 conv gives the forecast."""

    def __init__(self, in_channels=3, conv_channels=32, lstm_hidden=64, active_mask=None):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(conv_channels, conv_channels, 3, padding=2, dilation=2), nn.ReLU(),
        )
        self.lstm = nn.LSTM(conv_channels, lstm_hidden, batch_first=True)
        self.head = nn.Conv2d(lstm_hidden, 1, 1)
        mask = torch.ones(1) if active_mask is None else torch.as_tensor(active_mask, dtype=torch.float32)[None, None]
        self.register_buffer("mask", mask)  # cells without stations are always predicted as zero

    def forward(self, x):                                   # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        f = self.encoder(x.reshape(B * T, C, H, W))         # (B*T, F, H, W)
        F = f.shape[1]
        f = f.reshape(B, T, F, H, W).permute(0, 3, 4, 1, 2).reshape(B * H * W, T, F)
        out, _ = self.lstm(f)                               # (B*H*W, T, L)
        last = out[:, -1].reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return torch.relu(self.head(last)) * self.mask      # (B, 1, H, W)


def masked_mse(pred, target, mask):
    return (((pred - target) ** 2) * mask).sum() / (mask.sum() * pred.shape[0])


def train_model(model, train_loader, val_loader, device, epochs=20, lr=1e-3, patience=4):
    """Adam + MSE on cells with stations, early stopping on validation loss. Returns the best model and history."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = masked_mse(model(x), y, model.mask)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(x)
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss / len(train_loader.dataset), "val_loss": val_loss})
        improved = val_loss < best
        if improved:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        print(f"epoch {epoch:2d}  train {history[-1]['train_loss']:.6f}  val {val_loss:.6f}  "
              f"{time.time() - t0:.0f}s{'  *' if improved else ''}")
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += masked_mse(model(x), y, model.mask).item() * len(x)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device, scale):
    """Forecasts in departures, shape (samples, cells)."""
    model.eval()
    out = [model(x.to(device)).cpu().numpy() for x, _ in loader]
    pred = np.concatenate(out)[:, 0] * scale
    return pred.reshape(len(pred), -1)
