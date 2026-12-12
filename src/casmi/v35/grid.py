"""Reorder one complete V34 Forward block for V35 and restore every slot vote."""

from __future__ import annotations

import numpy as np
import torch

from casmi.v34.physical_grid import MAX_PEAKS
from casmi.v34.serving import Block, restore
from casmi.v35.choice import ARMS


def _array(value, shape):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != np.float32
        or not np.isfinite(value).all()
    ):
        raise ValueError("Invalid physical evidence")
    return value


def _ions(obs, source, target):
    """Gather consecutive runs directly, with one index per peak and no padded axis."""
    if not len(obs):
        return obs
    lengths = np.diff(target)
    live = lengths > 0
    starts = source[live]
    # Increment by one inside each run. Jump from a run's last peak to
    # the first peak of the next, skipping slots without measurements.
    index = np.ones(len(obs), dtype=np.int64)
    index[0] = starts[0]
    index[target[:-1][live][1:]] += np.diff(starts) - lengths[live][:-1]
    np.cumsum(index, out=index)
    return obs[index]


def project(block: Block, grid, stride: int):
    """Give the model unique scan-major rows and a map from every requested vote.

    Acquisitions can have sparse IDs. The start vector implicitly numbers them
    densely, retaining ascending graph order within each acquisition.
    """
    position = restore(grid, block.ids, block.rows, stride)
    n = len(grid.scan_ids)
    off = grid.off
    if off.dtype != np.int64 or off.shape != (n + 1,) or off[0] != 0 or off[-1] != len(grid.obs):
        raise ValueError("Invalid ion offsets")
    length = np.diff(off)
    if np.any((length < 0) | (length > MAX_PEAKS)):
        raise ValueError("Invalid measured ion count")

    # restore verified strict (graph, scan) order. Stable sort on scan alone
    # gives the archive's (scan, graph) order without recomputing keys.
    ids = grid.scan_ids
    same_order = np.all(ids[:-1] <= ids[1:])
    if not same_order:
        p = np.argsort(ids, kind="stable")
        ids, length = ids[p], length[p]
    same = ids[:-1] == ids[1:]
    if np.any(same & (length[:-1] != length[1:])):
        raise ValueError("Candidates of a scan have inconsistent ion counts")
    start = np.r_[0, np.flatnonzero(~same) + 1, n]
    obs = _array(grid.obs, (len(grid.obs), 16))
    scores = _array(grid.global_scores, (n, 4))
    if not same_order:
        inverse = np.empty_like(p)
        inverse[p] = np.arange(n)
        position = inverse[position]
        ion_off = np.r_[0, length.cumsum()]
        obs, scores = _ions(obs, off[p], ion_off), scores[p]
    else:
        ion_off = off
    return {
        "start": start,
        "ion_off": ion_off,
        "obs": np.ascontiguousarray(obs),
        "global": np.ascontiguousarray(scores),
    }, position


def means(scores, off, order):
    """Mean in caller acquisition order, with NaN only for slots with no scans."""
    if (
        scores.keys() != set(ARMS)
        or off.dtype != np.int64
        or off.ndim != 1
        or not len(off)
        or off[0] != 0
        or order.dtype != np.int64
        or order.ndim != 1
        or off[-1] != len(order)
        or np.any(off[1:] < off[:-1])
        or np.any((order < 0) | (order >= len(order)))
    ):
        raise ValueError("Invalid model roster or slot assignment")
    # Repeated drawings share the model row, but every unique row must vote.
    coverage = np.bincount(order)
    if np.any(coverage == 0):
        raise ValueError("Missing model row in slot assignment")
    count = np.diff(off)
    live = count > 0
    starts = off[:-1][live]
    result = {}
    for name in ARMS:
        x = scores[name]
        if (
            not isinstance(x, np.ndarray)
            or x.dtype != np.float64
            or x.shape != coverage.shape
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"Invalid scores for {name}")
        y = np.full(len(count), np.nan)
        if len(starts):
            y[live] = np.add.reduceat(x[order], starts) / count[live]
            if not np.isfinite(y[live]).all():
                raise ValueError(f"Nonfinite aggregate for {name}")
        result[name] = y
    return result
