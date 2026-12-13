"""Target-only loss extension for the unmodified CNN–LSTM."""

import torch
from torch.utils.data import Dataset


def target_masked_mse(prediction, target, support):
    """Normalize by participating cell-hours; an empty support gives zero gradient."""
    return ((prediction - target).square() * support).sum() / support.sum().clamp_min(1)


class TargetLossDataset(Dataset):
    """Keep the original sequence and target intact; attach the target's keep mask."""

    def __init__(self, original, exposure):
        self.original = original
        self.exposure = exposure

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index):
        x, y = self.original[index]
        keep = ~self.exposure[self.original.positions[index]]
        return x, y, torch.from_numpy(keep.reshape(y.shape))
