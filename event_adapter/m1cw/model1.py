"""Direct Stage 1 demand CNN–LSTM with covariates fused at the per-cell LSTM input."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

here = Path(__file__).resolve().parent
if not (here / "src").is_dir():
    repo = next(p / "repo" for p in here.parents if (p / "repo/src/model.py").is_file())
    sys.path.insert(0, str(repo))
from src.model import CNNLSTM, DemandSequences


class EnhancedCNNLSTM(CNNLSTM):
    def __init__(self, config, active, external):
        super().__init__(in_channels=config["input_channels"], conv_channels=config["conv_channels"],
                         lstm_hidden=config["lstm_hidden"], active_mask=active)
        spatial, hidden = config["conv_channels"], config["lstm_hidden"]
        original = self.lstm
        # Keep the original RNG sequence for shared layers and the data loader.
        with torch.random.fork_rng(devices=[]):
            self.lstm = nn.LSTM(spatial + external, hidden, batch_first=True)
        init_rng = torch.Generator().manual_seed(config["seed"] + 1)
        # Feature-major draws preserve the same calendar initialization in both variants.
        extended = torch.empty(external, 4 * hidden).uniform_(
            -1 / math.sqrt(hidden), 1 / math.sqrt(hidden), generator=init_rng)
        with torch.no_grad():
            self.lstm.weight_ih_l0[:, :spatial].copy_(original.weight_ih_l0)
            self.lstm.weight_ih_l0[:, spatial:].copy_(extended.T)
            self.lstm.weight_hh_l0.copy_(original.weight_hh_l0)
            self.lstm.bias_ih_l0.copy_(original.bias_ih_l0)
            self.lstm.bias_hh_l0.copy_(original.bias_hh_l0)

    def forward(self, demand, external):
        b, t, c, h, w = demand.shape
        spatial = self.encoder(demand.reshape(b * t, c, h, w))
        spatial = spatial.reshape(b, t, -1, h, w).permute(0, 3, 4, 1, 2)
        covariates = external[:, None, None, :, :].expand(-1, h, w, -1, -1)
        fused = torch.cat((spatial, covariates), dim=-1).reshape(b * h * w, t, -1)
        sequence, _ = self.lstm(fused)
        last = sequence[:, -1].reshape(b, h, w, -1).permute(0, 3, 1, 2)
        return torch.relu(self.head(last)) * self.mask


def steps_for_targets(targets, length):
    return np.asarray(targets)[..., None] + np.arange(-length, 0)


class EnhancedSequences(DemandSequences):
    def __init__(self, grids, positions, scale, seq_len, external, exposure=None):
        super().__init__(grids, positions, scale, seq_len)
        self.external, self.exposure = external, exposure

    def __getitem__(self, index):
        demand, target = super().__getitem__(index)
        hour = self.positions[index]
        external = torch.from_numpy(self.external[steps_for_targets(hour, self.seq_len)])
        if self.exposure is None:
            return demand, external, target
        keep = torch.from_numpy((~self.exposure[hour]).reshape(target.shape))
        return demand, external, target, keep


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    grid = checkpoint["grid"]
    active = np.zeros(math.prod(grid["shape"]), dtype=bool)
    active[checkpoint["active_cell_ids"]] = True
    model = EnhancedCNNLSTM(checkpoint["config"], active.reshape(grid["shape"]), len(checkpoint["features"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint
