"""One scan, two drawings, no counterpart measurements or supervised fields.

The input layout follows ion_direction_paths.PATH and ion_teacher_features.CONTEXT.
A shared opportunity here is an observed ion supported by *both candidate drawings*
in this scan. It says nothing about detection in a second measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PATH = (
    "count",
    "fit",
    "no_loss",
    "hydrogen",
    "parity",
    "water",
    "other",
    "carrier",
    "in_n",
    "in_o",
    "out_n",
    "out_o",
    "in_aromatic",
    "out_aromatic",
    "in_adjacent_hetero",
    "out_adjacent_hetero",
    "ring",
    "conjugated",
    "in_branch",
    "out_branch",
)
DEPTHS = ("d01", "d2", "d3")
CHANNELS = (0, 2, 3, 4, 5, 6, 7)


@dataclass(frozen=True)
class Design:
    values: np.ndarray
    names: tuple[str, ...]
    parity: np.ndarray

    def swapped(self):
        return self.values * self.parity


def design(x, q, off, scans, chunk=384):
    """Gather only selected nonempty scans. Scan ids never reach the reducers."""
    scans = np.asarray(scans)
    if (
        x.shape != (len(q), 2, 78)
        or q.shape != (len(x), 8)
        or off.ndim != 1
        or off.dtype.kind != "i"
        or off[0] != 0
        or off[-1] != len(q)
        or (np.diff(off) < 0).any()
        or scans.ndim != 1
        or not len(scans)
        or scans.dtype.kind not in "iu"
        or scans.min() < 0
        or scans.max() >= len(off) - 1
        or chunk < 1
    ):
        raise ValueError("invalid scan selection or response layout")
    for i in range(0, len(scans), chunk):
        chosen = scans[i : i + chunk]
        lo = off[chosen]
        n = off[chosen + 1] - lo
        if (n <= 0).any():
            raise ValueError("empty selected scan")
        start = n.cumsum() - n
        rows = np.arange(n.sum()) + np.repeat(lo - start, n)
        block = _aggregate(x[rows], q[rows], start, n)
        if not i:
            out = Design(np.empty((len(scans), len(block.names)), np.float32), block.names, block.parity)
        out.values[i : i + len(n)] = block.values
    if not np.isfinite(out.values).all():
        raise ValueError("nonfinite design")
    return out


def _aggregate(x, q, start, n):
    """Vectorized segmented reductions, with no reduction across scan boundaries."""
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("nonfinite peak data")

    def total(a):
        return np.add.reduceat(a, start, axis=0, dtype=np.float64)

    def unit(a):
        return a / np.repeat(total(a), n)

    def maximum(a):
        return np.maximum.reduceat(a, start, axis=0)

    # Packed weight is proportional to intensity**.5. Renormalize after top-48 selection.
    w = unit(np.exp(4.0 * q[:, 4].astype(float)))
    intensity = unit(w * w)
    cols, sign, val = [], [], []

    def add(prefix, names, a, directional=True):
        cols.extend(prefix + k for k in names)
        sign.extend([-1 if directional else 1] * len(names))
        val.append(a)

    def summaries(prefix, names, a):
        mean = total(a) / n[:, None]
        add(prefix + "_mean_", names, mean)
        add(prefix + "_weight_", names, total(a * w[:, None]))
        add(prefix + "_tilt_", names, total(a * intensity[:, None]) - mean)

    # Each depth is an independent opportunity. Correct abundance for the number
    # of legal paths, leaving log multiplicity and best fit as separate predictors.
    raw = x[:, :, :60].reshape(len(q), 2, 3, 20)
    counts = np.expm1(raw[..., 0])
    profile = raw.copy()
    profile[..., 2:] = np.expm1(raw[..., 2:]) / np.maximum(1, counts[..., None])
    delta = profile[:, 0] - profile[:, 1]
    names = [d + "_" + k for d in DEPTHS for k in PATH]
    a, b = counts[:, 0] > 0, counts[:, 1] > 0
    for tag, mask in (("unique", a ^ b), ("shared", a & b)):
        summaries(tag, names, (mask[..., None] * delta).reshape(len(q), -1))

    links = [d + "_" + s + "_" + side for d in DEPTHS for s in DEPTHS for side in ("same", "opposite")]
    summaries("links", links, x[:, 0, 60:] - x[:, 1, 60:])

    # Threshold only at genuine absence. An unmatched channel can occur on a
    # peak supported by both structures. Count each channel once per observed ion.
    flags = raw[..., CHANNELS] > 0
    any_depth = np.any(flags, axis=2)
    supported = flags[..., 0]
    first = supported & (np.cumsum(supported, axis=2) == 1)
    shallow = np.any(supported[:, :, :2], axis=2, keepdims=True)
    opportunities = np.concatenate([flags.reshape(len(q), 2, -1), any_depth, first, shallow], axis=-1)
    names = (
        [d + "_" + PATH[k] for d in DEPTHS for k in CHANNELS]
        + ["any_" + PATH[k] for k in CHANNELS]
        + ["first_" + d for d in DEPTHS]
        + ["through_d2"]
    )
    a, b = opportunities[:, 0], opportunities[:, 1]
    only_x, only_y = a & ~b, b & ~a
    wins = a.astype(np.float32) - b
    summaries("wins", names, wins)
    add("net_", names, total(wins))
    add("ratio_", names, total(wins * q[:, :1]) / n[:, None])
    add("strongest_", names, maximum(only_x * w[:, None]) - maximum(only_y * w[:, None]))

    def enrichment(mask):
        # Ratio to uniform peak mass, shrunk by one observation in each channel.
        return np.log1p(n[:, None] * total(mask * intensity[:, None])) - np.log1p(total(mask))

    add("enrichment_", names, enrichment(only_x) - enrichment(only_y))
    add("ambiguity_", names, total(a & b) / n[:, None], directional=False)
    add("discordance_", names, total(a ^ b) / n[:, None], directional=False)
    add(
        "",
        ("num_ions", "polarity", "energy", "ratio", "entropy", "dominant"),
        np.column_stack(
            (n, total(q[:, 6:8]) / n[:, None], total(q[:, 0]) / n, -total(w * np.log(w)), maximum(w))
        ),
        directional=False,
    )
    return Design(np.column_stack(val).astype(np.float32), tuple(cols), np.asarray(sign, np.float32))
