"""Standalone CPU assertions for the cell-hour mask and original sequence behavior."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "repo"))
from src.model import DemandSequences, masked_mse
from mask_loss import TargetLossDataset, target_masked_mse


def main():
    p = torch.tensor([[[[1., 2., 3.]]], [[[4., 5., 6.]]]], requires_grad=True)
    target = torch.zeros_like(p)
    active = torch.tensor([[[[1., 1., 0.]]]])
    keep = torch.tensor([[[[True, False, True]]], [[[True, True, True]]]])
    support = active * keep
    loss = target_masked_mse(p, target, support)
    torch.testing.assert_close(loss, torch.tensor((1 + 16 + 25) / 3))
    loss.backward()
    torch.testing.assert_close(p.grad, (2 * p.detach() * support / 3))
    assert p.grad[0, 0, 0, 1] == 0
    p.grad = None
    empty = target_masked_mse(p, target, torch.zeros_like(p))
    empty.backward()
    assert empty == 0 and torch.count_nonzero(p.grad) == 0
    torch.testing.assert_close(target_masked_mse(p, target, active.expand_as(p)),
                               masked_mse(p, target, active))
    grids = np.arange(201 * 3, dtype=np.float32).reshape(201, 1, 3)
    raw = DemandSequences(grids, np.array([175, 176]), 100)
    exposure = np.zeros((201, 3), dtype=bool)
    exposure[175, 1] = True
    wrapped = TargetLossDataset(raw, exposure)
    for i in (0, 1):
        x, y, keep_row = wrapped[i]
        torch.testing.assert_close(x, raw[i][0])
        torch.testing.assert_close(y, raw[i][1])
        assert bool(keep_row[0, 0, 1]) == bool(i)
    assert wrapped[1][0][-1, 0, 0, 1] > 0   # Event demand from hour 175 is still in history.
    print("PASS: actual-support divisor, zero masked gradients, normal retained gradients, empty support, all-keep equivalence, identical history and targets")


if __name__ == "__main__":
    main()
