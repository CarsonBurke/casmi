"""Structure-local additive physical scores over the same measured FoldA peaks.

Each graph is reduced independently. Candidate identity and other graphs are
absent from the scoring API. Differences enter training only after reduction.
"""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require

WIDTH = 52
BLOCK = 2048


def features(a, g, off):
    """One 52-dimensional observed-evidence vector per acquisition and drawing."""
    n = len(g)
    require(
        g.shape == (n, 4)
        and a.shape == (len(a), 16)
        and g.dtype == a.dtype == np.float32
        and off.dtype == np.int64
        and off.shape == (n + 1,)
        and off[0] == 0
        and off[-1] == len(a)
        and np.isfinite(a).all()
        and np.isfinite(g).all(),
        "invalid unary evidence",
    )
    lengths = np.diff(off)
    require(((lengths >= 0) & (lengths <= 48)).all(), "invalid peak count")
    scan = np.repeat(np.arange(n), lengths)
    require(
        np.array_equal(a[:, 14:], g[scan, 1::-1])
        and ((a[:, 0] == 0) | (a[:, 0] == 1)).all()
        and np.array_equal(a[:, 6], a[:, 4] == 0)
        and (a[:, 4] >= 0).all()
        and (a[:, 7] >= 0).all(),
        "mixed scans or corrupt peak flags",
    )

    def total(v):
        return np.bincount(scan, weights=v, minlength=n).astype(float, copy=False)

    m, post, llr, ll, p, _, missing, w, gain, res, water, nl, cuts, entropy = a[:, :14].T.astype(float)
    usable = w > 0
    valid = (m == 1) & (missing == 0) & usable
    norm = total(w * w)
    uniform = valid / np.sqrt(total(usable)[scan].clip(min=1))
    weighted = valid * w / np.sqrt(norm[scan].clip(min=1e-16))
    # This shift is intrinsic to one graph. Neither its evidence mask nor its
    # posterior depends on what a different candidate predicts for this peak.
    shrink = valid * post * np.sqrt(w)
    shift = total(shrink * res.clip(-5, 5)) / (0.25 + total(shrink))
    centered = res - shift[scan]
    root = np.sqrt(p)
    terms = (
        m,
        post,
        llr.clip(-5, 12),
        gain,
        ll,
        entropy,
        cuts,
        water,
        nl,
        np.maximum(llr - 6, 0),
        np.minimum(llr, 1),
        post * entropy,
        post * water,
        res,
        abs(res),
        np.maximum(res - np.log(8), 0),
        np.maximum(-res - np.log(8), 0),
        np.tanh(res / 2),
        post * abs(res),
        abs(centered),
        np.tanh(centered / 2),
        root,
        (w - p) / (w + p + 1e-8),
    )
    values = [g.astype(float)]
    for v in terms:
        values.extend((total(v * uniform), total(v * weighted)))
    for v in (p * valid, root * valid):
        values.append(total(v * w) / np.sqrt((total(v * v) * norm).clip(min=1e-18)))
    x = np.column_stack(values)
    require(x.shape == (n, WIDTH) and np.isfinite(x).all(), "nonfinite unary coordinates")
    return x


def gather(off, ids):
    sizes = off[ids + 1] - off[ids]
    local = np.r_[0, np.cumsum(sizes)]
    take = np.repeat(off[ids] - local[:-1], sizes) + np.arange(local[-1])
    return local, take


def differences(obs, g, off, pair_scans):
    """The two columns share no features. X-minus-Y convention for both acquisitions."""
    result = np.empty((len(pair_scans), WIDTH))
    for start in range(0, len(result), BLOCK):
        ids = pair_scans[start : start + BLOCK]
        local, slots = gather(off, ids)
        result[start : start + len(ids)] = features(obs[slots, 0], g[ids, 0], local) - features(
            obs[slots, 1], g[ids, 1], local
        )
    return result


def score(obs, g, off, rows, weights):
    """Absolute candidate potentials. Row selection may cover any ordered subset."""
    require(
        weights.shape == (WIDTH,)
        and np.isfinite(weights).all()
        and rows.ndim == 1
        and rows.dtype == np.int64
        and (rows >= 0).all()
        and (rows < len(g)).all()
        and off.shape == (len(g) + 1,)
        and off[0] == 0
        and off[-1] == len(obs),
        "invalid unary model or indices",
    )
    values = np.empty(len(rows))
    for start in range(0, len(rows), BLOCK):
        ids = rows[start : start + BLOCK]
        local, slots = gather(off, ids)
        values[start : start + len(ids)] = features(obs[slots], g[ids], local) @ weights
    require(np.isfinite(values).all(), "nonfinite unary readout")
    return values


def centered(v, ids):
    """A query-dependent constant cancels exactly in all within-scan differences."""
    require(
        v.ndim == 1 and ids.dtype == np.int64 and ids.shape == v.shape and (ids >= 0).all(),
        "invalid measurement rows",
    )
    count = np.bincount(ids)
    means = np.bincount(ids, weights=v) / count.clip(min=1)
    return v - means[ids]
