"""Reference complete-graph projection of signed physical calibration margins.

One observation per unique (acquisition, graph), one margin per unordered edge.
No target, policy or paired measurement is passed to the scorer.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

ARMS = ("raw", "conditional", "shared")


def _fingerprint(issuer, arrays):
    digest = hashlib.sha256(issuer.package)
    for a in arrays:
        digest.update(repr((a.dtype.str, a.shape)).encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(a).reshape(-1)).cast("B"))
    return digest.digest()


def _layout(ids, rows, off, obs, g):
    n = len(ids)
    if (
        ids.shape != (n,)
        or rows.shape != (n,)
        or off.shape != (n + 1,)
        or ids.dtype != np.int64
        or rows.dtype != ids.dtype
        or off.dtype != ids.dtype
        or obs.shape != (len(obs), 16)
        or g.shape != (n, 4)
        or obs.dtype != np.float32
        or g.dtype != np.float32
        or off[0] != 0
        or off[-1] != len(obs)
        or (ids < 0).any()
        or (rows < 0).any()
    ):
        raise ValueError("bad physical grid")
    lengths = np.diff(off)
    if (lengths < 0).any() or (lengths > 48).any() or not np.isfinite(obs).all() or not np.isfinite(g).all():
        raise ValueError("bad physical evidence")
    same = ids[1:] == ids[:-1]
    if (ids[1:] < ids[:-1]).any() or (same & (rows[1:] <= rows[:-1])).any():
        raise ValueError("expected unique scan and graph keys in sorted order")
    if (same & (lengths[1:] != lengths[:-1])).any():
        raise ValueError("different observation lengths on one scan")
    if (
        not np.array_equal(obs[:, 14:], np.repeat(g[:, 1::-1], lengths, axis=0))
        or not np.array_equal(obs[:, 6], obs[:, 4] == 0)
        or ((obs[:, 0] != 0) & (obs[:, 0] != 1)).any()
        or (obs[:, 4] < 0).any()
        or (obs[:, 7] < 0).any()
    ):
        raise ValueError("inconsistent observed and global rows")
    return np.r_[0, np.flatnonzero(~same) + 1, n] if n else np.zeros(1, np.int64)


def _edges(boundaries, positions=None):
    """Upper triangles in group order, then row-major order within each group."""
    stop = np.repeat(boundaries[1:], np.diff(boundaries))
    rows = np.arange(len(stop))
    gap = stop - rows - 1
    # Column indexes end at stop[i] exactly when the pair cursor reaches cumsum(gap)[i].
    cursor = gap.cumsum()
    if positions is not None:
        left = np.searchsorted(cursor, positions, side="right")
        return left, stop[left] + positions - cursor[left]
    left = np.repeat(rows, gap)
    right = np.repeat(stop - cursor, gap)
    right += np.arange(len(left))
    return left, right


def recover(left, right, margins, boundaries):
    """Centered least-squares potential. Each unordered edge contributes at both ends."""
    n = boundaries[-1]
    size = np.diff(boundaries)
    count = np.repeat(size, size)
    signed = np.bincount(left, weights=margins, minlength=n) - np.bincount(
        right, weights=margins, minlength=n
    )
    return signed / count


@dataclass(frozen=True)
class EdgeCache:
    fingerprint: bytes
    boundaries: np.ndarray
    left: np.ndarray
    right: np.ndarray
    margins: dict[str, np.ndarray]

    @classmethod
    def compute(cls, issuer, ids, rows, off, obs, global_scores):
        arrays = (ids, rows, off, obs, global_scores)
        boundaries = _layout(*arrays)
        left, right = _edges(boundaries)
        out = {k: np.empty(len(left), np.float64) for k in ARMS}
        for start in range(0, len(left), 512):
            sl = slice(start, start + 512)
            pair = np.column_stack((left[sl], right[sl]))
            sizes = off[pair[:, 0] + 1] - off[pair[:, 0]]
            local = np.r_[0, sizes.cumsum()]
            index = np.repeat(off[pair] - local[:-1, None], sizes, axis=0) + np.arange(local[-1])[:, None]
            value = issuer.score(obs[index], global_scores[pair], local)
            for name in ARMS:
                out[name][sl] = value[name]
        for a in (boundaries, left, right, *out.values()):
            a.setflags(write=False)
        return cls(_fingerprint(issuer, arrays), boundaries, left, right, out)

    def check(self, issuer, ids, rows, off, obs, global_scores):
        if self.fingerprint != _fingerprint(issuer, (ids, rows, off, obs, global_scores)):
            raise ValueError("stale calibration or grid")

    def project(self, keep=None):
        """Recompute a new slate score from cached pair margins. Output follows selected row order."""
        left, right, b = self.left, self.right, self.boundaries
        if keep is None:
            return {k: recover(left, right, v, b) for k, v in self.margins.items()}
        if keep.dtype != bool or keep.shape != (b[-1],):
            raise ValueError("invalid selection")
        valid = keep[left] & keep[right]
        prefix = np.r_[0, np.cumsum(keep)]
        new = prefix[b]
        a, c = prefix[left[valid]], prefix[right[valid]]
        return {k: recover(a, c, v[valid], new) for k, v in self.margins.items()}


def reference(issuer, ids, rows, off, obs, global_scores):
    return EdgeCache.compute(issuer, ids, rows, off, obs, global_scores).project()


def diagnostics(cache, arm):
    """Volume, cycle error, predicted order reversals and a concrete three-key witness."""
    left, right, b = cache.left, cache.right, cache.boundaries
    m = cache.margins[arm]
    n = np.diff(b)
    counts = n * (n - 1) // 2
    triangles = n * (n - 1) * (n - 2) // 6
    u = recover(left, right, m, b)
    delta = u[left] - u[right]
    residual = m - delta
    mistaken = m * delta < 0
    scan = np.repeat(np.arange(len(n)), counts)
    nonadd = np.zeros(len(n), bool)
    nonadd[scan[abs(residual) > 1e-10]] = True
    ms = np.bincount(scan, weights=residual**2, minlength=len(n))
    # For divergence-free residual R, sum of squared oriented triangle sums = n * ||R||².
    cycle_rms = np.sqrt(n @ ms / max(1, triangles.sum()))
    score = np.maximum.reduceat(u, b[:-1]) if len(n) else np.empty(0)
    top = (u[left] == score[scan]) | (u[right] == score[scan])
    first = np.unique(scan[top & mistaken])
    witness = {}
    if nonadd.any():
        worst = int(abs(residual).argmax())
        group = int(scan[worst])
        start = b[group]
        take = scan == group
        d = np.zeros((n[group], n[group]))
        d[left[take] - start, right[take] - start] = m[take]
        d -= d.T.copy()
        a, c = left[worst] - start, right[worst] - start
        z = d[a, c] + d[c, :] + d[:, a]
        third = abs(z).argmax()
        witness = dict(margins=[float(d[a, c]), float(d[c, third]), float(d[third, a])], sum=float(z[third]))
    return dict(
        nonadditive=int(nonadd.sum()),
        residual_max=float(abs(residual).max(initial=0)),
        residual_rms=float(np.sqrt(ms.sum() / max(1, len(m)))),
        energy_fraction=float(ms.sum() / max(1e-30, m @ m)),
        triangle_rms=float(cycle_rms),
        reversed_edges=int(mistaken.sum()),
        reversed_scans=int(len(np.unique(scan[mistaken]))),
        leaders_contradicted=len(first),
        direct_ties=int((m == 0).sum()),
        ties_broken=int(((m == 0) & (abs(delta) > 1e-10)).sum()),
        witness=witness,
    )
