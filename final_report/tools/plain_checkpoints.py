"""Rewrite the trained adapter checkpoints with plain Python numbers, so they load with torch.load(weights_only=True)
on any PyTorch/NumPy version. The Colab files store a few metadata values (losses) as NumPy 2 scalars, which older
NumPy versions cannot unpickle. The weights (state_dict) are copied unchanged.

    python tools/plain_checkpoints.py results/final_test     # needs NumPy >= 2 and PyTorch >= 2.4
"""
import sys
from pathlib import Path

import numpy as np
import torch

SAFE = [np._core.multiarray.scalar, np.dtype] + [getattr(np.dtypes, n) for n in ("Float64DType", "Float32DType", "Int64DType", "Int32DType", "BoolDType")]


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return type(v)(plain(x) for x in v)
    return v


def main(root):
    files = sorted(Path(root).glob("*/adapters/*.pt"))
    for f in files:
        with torch.serialization.safe_globals(SAFE):
            ck = torch.load(f, map_location="cpu", weights_only=True)
        out = {k: (v if k == "state_dict" else plain(v)) for k, v in ck.items()}
        torch.save(out, f)
        back = torch.load(f, map_location="cpu", weights_only=True)  # must now load without any allow-list
        assert all(torch.equal(back["state_dict"][k], ck["state_dict"][k]) for k in ck["state_dict"])
    print(f"{len(files)} checkpoints rewritten")


if __name__ == "__main__":
    main(sys.argv[1])
