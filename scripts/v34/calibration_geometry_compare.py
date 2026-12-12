"""Cross-check optimized basis projection against independent signed pair scoring."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from casmi.usage import process
from scripts.v34 import calibration_geometry_transfer as check
from scripts.v34 import slate_model as fast


def select(arrays, index):
    ids, rows, off, obs, g = arrays
    sizes = np.diff(off)[index]
    new = np.r_[0, sizes.cumsum()]
    peak_rows = np.repeat(off[index] - new[:-1], sizes) + np.arange(new[-1])
    return ids[index], rows[index], new, obs[peak_rows], g[index]


def parity(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError("wrong output names")
    error = {}
    for k, y in reference.items():
        z = actual[k]
        if not np.isfinite(z).all() or y.shape != z.shape or z.dtype != np.float64:
            raise ValueError("inconsistent node scores")
        diff = float(abs(y - z).max(initial=0))
        if diff >= 1e-10:
            raise ValueError(f"wrong {k} projection, maximum error {diff}")
        error[k] = diff
    return error


def compare(reader, arrays, edges):
    expected = edges.project()
    start = time.perf_counter()
    values = fast.potentials(reader, *arrays)
    cold = time.perf_counter() - start
    delta = parity(expected, values)
    warm = []
    for _ in range(2):
        start = time.perf_counter()
        again = fast.potentials(reader, *arrays)
        warm.append(time.perf_counter() - start)
        if any(not np.array_equal(again[k], v) for k, v in values.items()):
            raise ValueError("unstable projected value")
    order = np.random.default_rng(36873).permutation(len(arrays[0]))
    shuffled = parity(
        {k: v[order] for k, v in expected.items()}, fast.potentials(reader, *select(arrays, order))
    )
    keep = np.ones(len(order), bool)
    keep[edges.boundaries[1:][np.diff(edges.boundaries) > 2] - 1] = False
    subset = parity(edges.project(keep), fast.potentials(reader, *select(arrays, np.flatnonzero(keep))))
    crossing = {}
    for k, z in values.items():
        r = expected[k]
        u = r[edges.left] - r[edges.right]
        v = z[edges.left] - z[edges.right]
        changed = np.sign(u) != np.sign(v)
        crossing[k] = dict(
            sign=int(changed.sum()),
            max_magnitude=float(np.maximum(abs(u), abs(v))[changed].max(initial=0)),
        )
    return dict(
        full=delta,
        permutation=shuffled,
        subset=subset,
        discrepancy=crossing,
        cold_seconds=cold,
        warm_seconds=warm,
        compiled=check.source.digest(Path(fast.__file__)),
    )


def main():
    reader = check.issuer()
    arrays, _ = check.archived()
    edges = check.geometry.EdgeCache.compute(reader, *arrays)
    data = compare(reader, arrays, edges)
    data.update(usage=process(), reference=check.source.digest(Path(check.geometry.__file__)))
    with (check.ROOT / "compare.json").open("x") as out:
        json.dump(data, out, allow_nan=False, indent=2)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
