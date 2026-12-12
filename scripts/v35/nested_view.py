"""Compact the visible prefix of each independently shuffled V35 slate."""

from __future__ import annotations

import numpy as np


def half(data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return a private half-width physical grid and a mask in full slot order.

    Group boundaries alone determine visibility. A supplied target stays local
    and becomes -1 if hidden. Held grids remain target-free. Apply this before
    normalization so even the shared ion weights depend only on visible slots.
    """
    fields = {"start", "ion_off", "global", "obs"}
    if data.keys() not in (fields, fields | {"target"}):
        raise ValueError("expected anonymous V35 fields and optional target")
    start, off, g, obs = (data[k] for k in ("start", "ion_off", "global", "obs"))
    if not (
        isinstance(start, np.ndarray)
        and isinstance(off, np.ndarray)
        and start.dtype == off.dtype == np.int64
        and start.ndim == off.ndim == 1
        and len(start) >= 2
        and len(off) >= 2
        and start[0] == off[0] == 0
        and start[-1] == len(off) - 1
        and (start[1:] > start[:-1]).all()
        and (off[1:] >= off[:-1]).all()
    ):
        raise ValueError("invalid candidate or ion offsets")
    widths = np.diff(start)
    if (widths % 2).any():
        raise ValueError("every full slate must have even width of at least two")
    lengths = np.diff(off)
    if (lengths > 48).any() or not np.array_equal(lengths, np.repeat(lengths[start[:-1]], widths)):
        raise ValueError("expected equal counts of 0 to 48 ions within each slate")
    if not (
        isinstance(g, np.ndarray)
        and isinstance(obs, np.ndarray)
        and g.dtype == obs.dtype == np.float32
        and g.shape == (start[-1], 4)
        and obs.shape == (off[-1], 16)
    ):
        raise ValueError("misaligned physical channels")

    # Every prefix starts at slot zero locally, so dividing the cumulative
    # full widths by two also gives the exact compacted boundaries.
    smaller = {"start": start // 2}
    if "target" in data:
        target = data["target"]
        if not (
            isinstance(target, np.ndarray)
            and target.dtype == np.int64
            and target.shape == widths.shape
            and ((target >= -1) & (target < widths)).all()
        ):
            raise ValueError("invalid full-slate target")
        smaller["target"] = np.where(target < widths // 2, target, -1)

    stop = start[:-1] + widths // 2
    visible = np.arange(len(lengths)) < np.repeat(stop, widths)
    smaller["ion_off"] = np.r_[0, lengths[visible].cumsum()]
    smaller["global"] = g[visible]
    smaller["obs"] = obs[np.repeat(visible, lengths)]
    return smaller, visible
