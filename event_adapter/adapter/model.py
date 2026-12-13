"""Frozen baselines and the post-event adapter that learns a residual from the baseline's LSTM hidden state.

Every baseline follows the M1-CW recipe. They differ in two ways:
- output: ReLU (NYC) or Softplus (Chicago and Toronto, whose sparse demand made the ReLU output collapse to zero);
- the event-flag baseline has one more LSTM input per cell, the 0/1 event mask for the target hour.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model1 import EnhancedCNNLSTM


def load_baseline(path, device="cpu"):
    """A baseline checkpoint as a frozen EnhancedCNNLSTM (the M1-CW class; the multi-city checkpoints share its
    weights layout). Returns the model, the checkpoint metadata, its output activation and whether it takes the
    event flag."""
    meta = torch.load(path, map_location="cpu", weights_only=True)
    activation = meta.get("output_activation", meta["config"].get("output_activation", "relu"))
    assert activation in ("relu", "softplus"), activation
    flagged = meta["features"][-1] == "event_flag"
    shape = tuple(meta["grid"]["shape"])
    active = np.zeros(math.prod(shape), bool)
    active[meta["active_cell_ids"]] = True
    model = EnhancedCNNLSTM(meta["config"], active.reshape(shape), len(meta["features"]))
    model.load_state_dict(meta["state_dict"], strict=True)
    assert np.array_equal(model.mask.cpu().numpy().ravel().astype(bool), active)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval(), meta, activation, flagged


def activate(z, activation):
    return torch.relu(z) if activation == "relu" else F.softplus(z)


@torch.no_grad()
def frozen_parts(model, demand, external, flag=None):
    """Run a frozen baseline on every cell and return its last LSTM hidden state (B, 64, H, W) and its head output
    before the output activation (B, 1, H, W). activate(z) * mask is the baseline's forecast. `flag` (B, H*W) is the
    target-hour event mask, for the event-flag baseline only; it is fed at every recent step, as in its training."""
    b, t, c, h, w = demand.shape
    spatial = model.encoder(demand.reshape(b * t, c, h, w))
    spatial = spatial.reshape(b, t, -1, h, w).permute(0, 3, 4, 1, 2)
    parts = [spatial, external[:, None, None, :, :].expand(-1, h, w, -1, -1)]
    if flag is not None:
        parts.append(flag.reshape(b, h, w, 1, 1).expand(-1, -1, -1, t, -1).to(spatial.dtype))
    fused = torch.cat(parts, dim=-1).reshape(b * h * w, t, -1)
    sequence, _ = model.lstm(fused)
    hidden = sequence[:, -1].reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()
    return hidden, model.head(hidden)


class EventAdapter(nn.Module):
    """Residual from [hidden state, event inputs]: a 3x3 layer (so a cell sees its neighbours and their events),
    then two 1x1 layers. The last layer starts at zero, so an untrained adapter returns the baseline exactly."""

    def __init__(self, hidden_channels, event_channels, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(hidden_channels + event_channels, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 1), nn.ReLU(),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden, events):
        return self.net(torch.cat((hidden, events), dim=1))


def combine(z_base, delta, window, active, activation="relu"):
    """Final forecast (normalised units): activation(z_base + window * delta) * active, with the baseline's own
    output activation. Outside the window it is the baseline's forecast exactly; inside, the residual is added
    before the activation."""
    return activate(z_base + window * delta, activation) * active
