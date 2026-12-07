"""tinyNeDO CUDA Tensor-Core + PyTorch custom op package."""
from pathlib import Path
import numpy as np
import torch

try:
    from . import _C
    TinyNedoCudaSolver = _C.TinyNedoCudaSolver
except ImportError:
    TinyNedoCudaSolver = None


def load_weights_f16(path: str | Path, device: str = "cuda") -> torch.Tensor:
    raw = np.fromfile(path, dtype=np.float16)
    assert raw.size == 11272, f"Expected 11272 f16 weights, got {raw.size}"
    return torch.from_numpy(raw.copy()).to(device=device, dtype=torch.float16)
