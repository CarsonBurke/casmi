from __future__ import annotations

import numpy as np
import torch

Fields = dict[str, tuple[type | np.dtype, tuple[int, ...]]]
Layout = dict[str, tuple[np.dtype, tuple[int, ...], int]]

TORCH_DTYPES = {np.dtype(k): v for k, v in (
    (np.bool_, torch.bool), (np.uint8, torch.uint8), (np.int8, torch.int8), (np.int16, torch.int16),
    (np.int32, torch.int32), (np.int64, torch.int64), (np.float16, torch.float16), (np.float32, torch.float32),
    (np.float64, torch.float64))}


def layout(fields: Fields) -> tuple[Layout, int]:
    out, off = {}, 0
    for name, (dtype, shape) in fields.items():
        out[name] = (np.dtype(dtype), shape, off)
        off += -(-int(np.prod(shape)) * np.dtype(dtype).itemsize // 64) * 64
    return out, off


def views(buf: np.ndarray | torch.Tensor, lay: Layout) -> dict:
    if isinstance(buf, np.ndarray):
        return {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(d).reshape(s) for k, (d, s, o) in lay.items()}
    return {k: buf[o : o + int(np.prod(s)) * d.itemsize].view(TORCH_DTYPES[d]).view(s) for k, (d, s, o) in lay.items()}
