"""Complete-slate scoring for a supplied roster of packed V34 acquisitions.

Scans never span Forward blocks. Repeated drawings share Forward evidence
and are restored to the caller's original slots after projection.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from casmi.compile_cache import grant

SCORES = ("raw", "conditional", "shared")
BLOCK_LIMIT = 16_384
# A worker copies its assigned observations once. Skip setup on tiny graphs.
_MIN_EDGES = 16_384
_MAX_WORKERS = 4


def indices(values, upper):
    # NumPy promotes mixed bool/int sequences before a dtype check can see the padding.
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray, memoryview)):
        if not len(values):
            return np.empty(0, dtype=np.int64)
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in values):
            raise ValueError("Invalid index vector")
    v = np.asarray(values)
    if v.ndim != 1 or v.dtype.kind not in "iu" or not np.all((v >= 0) & (v < upper)):
        raise ValueError("Invalid index vector")
    return v.astype(np.int64, copy=False)


def restore(grid, ids, rows, stride):
    """Invert graph-major deduplication. Verify both axes before encoding integer keys."""
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("Oversized graph index")
    stride = int(stride)
    rows = indices(rows, np.iinfo(np.int64).max // stride)
    ids = indices(ids, stride)
    if not len(rows) or ids.shape != rows.shape:
        raise ValueError("Invalid request grid")
    # A returned (row, stride) would alias (row + 1, 0). Check each axis
    # independently even though the request itself was already validated.
    if (
        grid.rows.shape != grid.scan_ids.shape
        or grid.rows.ndim != 1
        or grid.rows.dtype.kind not in "iu"
        or grid.scan_ids.dtype.kind not in "iu"
        or np.any((grid.scan_ids < 0) | (grid.scan_ids >= stride))
        or np.any((grid.rows < 0) | (grid.rows > rows.max()))
    ):
        raise ValueError("Forward grid does not match the supplied roster")
    actual = grid.rows.astype(np.int64, copy=False) * stride + grid.scan_ids.astype(np.int64, copy=False)
    want = rows * stride + ids
    pos = actual.searchsorted(want)
    if (
        not np.all(np.diff(actual) > 0)
        or np.any(pos >= len(actual))
        or not np.array_equal(actual[pos], want)
        or np.any(np.bincount(pos, minlength=len(actual)) == 0)
    ):
        raise ValueError("Forward grid does not match the supplied roster")
    return pos


class Block(NamedTuple):
    """Each input slot owns a contiguous run of acquisition votes."""

    slots: np.ndarray
    off: np.ndarray
    ids: np.ndarray
    rows: np.ndarray

    def write(self, out, grid, stride, issuer, projector):
        position = restore(grid, self.ids, self.rows, stride)
        values = potentials(
            projector,
            issuer,
            grid.scan_ids,
            grid.rows,
            grid.off,
            grid.obs.cpu().numpy(),
            grid.global_scores.cpu().numpy(),
        )
        out["n_scans"][self.slots] = np.diff(self.off)
        for name in SCORES:
            out[name][self.slots] = projector.aggregate(values[name], self.off, position)


def blocks(groups, owners, rows, limit=BLOCK_LIMIT):
    """Partition by acquisition × slot cost. An indivisible owner may exceed the limit."""
    sizes = np.fromiter(map(len, groups), dtype=np.int64)
    offsets = np.r_[0, sizes.cumsum()]
    scans = np.concatenate(groups)
    if len(scans) != len(np.unique(scans)):
        raise ValueError("Each scan must have exactly one owner and vote")
    counts = np.bincount(owners, minlength=len(groups))
    if not np.all(counts > 0):
        raise ValueError("Missing candidate roster for a query")
    order = np.argsort(owners, kind="stable")
    stops = np.r_[0, counts.cumsum()]
    work = np.r_[0, (counts * sizes).cumsum()]
    first = 0
    while first < len(groups):
        end = max(first + 1, int(work.searchsorted(work[first] + limit, side="right")) - 1)
        slots = order[stops[first] : stops[end]]
        owner = owners[slots]
        off = np.r_[0, sizes[owner].cumsum()]
        source = np.repeat(np.arange(len(slots)), sizes[owner])
        ids = scans[offsets[owner[source]] + np.arange(off[-1]) - off[source]]
        yield Block(slots, off, ids, rows[slots[source]])
        first = end


def plan(store, spectra, scan_groups, slot_owner, slot_rows):
    """Check the complete roster before scoring, leaving absent acquisitions unsupported."""
    n = len(spectra.kept)
    groups = [indices(group, n) for group in scan_groups]
    owners = indices(slot_owner, len(groups))
    rows = indices(slot_rows, len(store))
    if not len(rows) or len(owners) != len(rows):
        raise ValueError("Invalid or empty slot axis")
    if not np.isin(store.status[rows], [0, 1]).all():
        raise ValueError("Unsupported molecule in eligible roster")
    out = {name: np.full(len(rows), np.nan) for name in SCORES}
    out["n_scans"] = np.zeros(len(rows), dtype=np.int64)
    return out, blocks(groups, owners, rows)


def _parts(order, boundaries, workers):
    """Distribute whole scans by exact pair count, largest jobs first."""
    sizes = np.diff(boundaries)
    pairs = sizes * (sizes - 1) // 2
    if len(sizes) < 2 or pairs.sum() < _MIN_EDGES:
        return []
    # Several jobs per worker let short scans backfill the longest projection.
    end = np.r_[0, pairs.cumsum()]
    targets = np.arange(1, workers * 3) * end[-1] // (workers * 3)
    cuts = np.unique(np.r_[0, np.searchsorted(end, targets), len(sizes)])
    jobs = sorted(zip(cuts[:-1], cuts[1:], strict=True), key=lambda p: end[p[0]] - end[p[1]])
    return [order[boundaries[a] : boundaries[b]] for a, b in jobs]


def potentials(projector, issuer, ids, rows, off, obs, scores, *, workers=None):
    """Run the pinned basis on disjoint acquisitions and one full ordered readout.

    Arithmetic within a scan never crosses a partition. Scatter before the
    final matrix-vector products so their reduction order stays unchanged.
    """
    workers = min(grant(), _MAX_WORKERS if workers is None else workers)
    parts = []
    if workers > 1 and len(ids) * (len(ids) - 1) // 2 >= _MIN_EDGES:
        # Keep all validation on the original arrays, before making local offsets.
        order, boundaries = projector._check_grid(ids, rows, off, obs, scores)
        parts = _parts(order, boundaries, workers)
    if len(parts) < 2:
        return projector.potentials(issuer, ids, rows, off, obs, scores)
    raw = np.empty(len(ids))
    basis = np.empty((len(ids), len(issuer.names)))

    def project(ix):
        counts = off[ix + 1] - off[ix]
        local = np.r_[0, counts.cumsum()]
        gather = np.arange(local[-1]) + np.repeat(off[ix] - local[:-1], counts)
        raw[ix], basis[ix] = projector.basis(issuer, ids[ix], rows[ix], local, obs[gather], scores[ix])

    with ThreadPoolExecutor(max_workers=min(len(parts), workers), thread_name_prefix="v34-slate") as pool:
        list(pool.map(project, parts))
    return projector.readout(issuer, raw, basis)
