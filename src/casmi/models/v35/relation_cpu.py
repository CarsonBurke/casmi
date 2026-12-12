"""Optional CPU inference on complete acquisition groups with smaller live activations."""

from __future__ import annotations

import torch
from torch import Tensor

from casmi.v35.relational import Relation


@torch.inference_mode()
def score(model: Relation, x: Tensor, g: Tensor, w: Tensor, valid: Tensor) -> Tensor:
    """Call an eval-mode Relation on the original FP64 shapes except for the batch axis.

    Do all normalization and padding once beforehand. Each slice keeps all
    rivals, ions and masks of its acquisitions. Reuse the original forward
    verbatim, including the readout and any recycling.
    """
    if (
        model.training
        or any(t.device.type != "cpu" for t in (x, g, w, valid))
        or not x.dtype == g.dtype == w.dtype == torch.float64
        or valid.dtype != torch.bool
        or x.ndim != 4
        or x.shape[:2] != g.shape[:2]
        or x.shape[:2] != valid.shape
        or w.shape != (x.shape[0], x.shape[2])
    ):
        raise ValueError("Expected CPU FP64 relation inference with a boolean candidate mask")
    scans, rivals, peaks, _ = x.shape
    if not rivals or not peaks:
        return model(x, g, w, valid)
    # A 32-wide activation takes 1 MiB at 4096 edges. Keep whole groups
    # of four scans so a short linear readout tail arises only at the end.
    step = 4 * max(1, 4096 // (4 * rivals * peaks))
    if scans <= step:
        return model(x, g, w, valid)
    last = ((scans - 1) // step) * step
    if (scans - last) * rivals < 4:
        last -= step
    parts = []
    for lo in range(0, last + 1, step):
        sl = slice(lo, scans if lo == last else lo + step)
        parts.append(model(x[sl], g[sl], w[sl], valid[sl]))
    return torch.cat(parts)
