"""Join physical graph tiles to a sparse search in compact output order, once per drawing."""

from dataclasses import dataclass

import numpy as np

from scripts.discovery import observed_early as early
from scripts.discovery import observed_early_stream as stream


@dataclass(frozen=True, slots=True)
class Axis:
    sid: np.ndarray
    layout: object
    table: np.ndarray


class Tiles:
    """Index only the owner ranges intersecting a physical tile, including sparse gaps."""

    def __init__(self, axis, *, n=stream.N, tile=stream.TILE):
        sid, layout, table = axis.sid, axis.layout, axis.table
        if not (
            sid.ndim == 1
            and sid.dtype.kind == "i"
            and len(sid) == layout.rows
            and (not len(sid) or (sid[0] >= 0 and sid[-1] < n and (sid[1:] > sid[:-1]).all()))
            and table.dtype == np.float32
            and table.shape == (len(layout.offsets) - 1, early.VOCAB)
        ):
            raise ValueError("unaligned physical axis")
        self.axis = axis
        self.tile = tile
        self.edge = np.searchsorted(sid, np.arange(0, n + tile, tile, dtype=sid.dtype))
        # Compute the actual intersecting nonempty ranges below. This index is a
        # superset when a single compact range straddles an empty physical tile.
        first = sid[layout._left] // tile
        last = sid[layout._right - 1] // tile
        widths = (last - first + 1).astype(np.int64)
        jobs = np.repeat(np.arange(len(first)), widths)
        ids = np.arange(len(jobs)) + (first - widths.cumsum() + widths)[jobs]
        self.jobs = jobs[np.argsort(ids, kind="stable")]
        self.slot = np.r_[0, np.bincount(ids, minlength=len(self.edge) - 1).cumsum()]

    def spans(self, left):
        i = left // self.tile
        lo, hi = self.edge[i : i + 2]
        if hi == lo:
            return None
        layout = self.axis.layout
        j = self.jobs[slice(*self.slot[i : i + 2])]
        start = np.maximum(lo, layout._left[j])
        stop = np.minimum(hi, layout._right[j])
        if (start >= stop).any():
            raise ValueError("empty route slice in nonempty tile")
        return (lo, hi, start - lo, stop - lo, layout._out[j] + start - layout._left[j], layout._owner[j])


def project(axes, coeff, root, pins, *, workers, read=stream.stream, n=stream.N, tile=stream.TILE):
    """Return raw graph terms by score position and public terms by absolute physical id."""
    live = np.zeros(n, bool)
    public = np.zeros(n, np.float32)
    contexts = {}
    plan = {}
    for role, axis in axes.items():
        plan[role] = Tiles(axis, n=n, tile=tile)
        live[axis.sid] = True
        contexts[role] = np.full(axis.layout.offsets[-1], np.nan, np.float32)

    def prepare(left, stop):
        rows = np.flatnonzero(live[left:stop])
        return rows, {role: index.spans(left) for role, index in plan.items()}

    def consume(left, rows, codes, lengths, prices, spans):
        public[left + rows] = prices
        ordinal = np.empty(tile, np.int32)
        ordinal[rows] = np.arange(len(rows), dtype=np.int32)
        count = 0
        for role, span in spans.items():
            if span is None:
                continue
            lo, hi, begin, end, target, owner = span
            axis = axes[role]
            numeric = ordinal[axis.sid[lo:hi] - left]
            early.accumulate(contexts[role], codes, lengths, axis.table, numeric, begin, end, target, owner)
            count += int((end - begin).sum())
        return count

    report = read(root, pins, early.public_table(coeff), prepare, consume, workers=workers)
    if (
        report["physical"] != live.sum()
        or report["exposures"] != sum(map(len, contexts.values()))
        or not all(
            np.isfinite(x[i : i + 2**23]).all()
            for x in (*contexts.values(), public)
            for i in range(0, len(x), 2**23)
        )
    ):
        raise ValueError("incomplete physical projection")
    return contexts, public, report
