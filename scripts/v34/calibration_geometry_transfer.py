"""Check pair integrability on the fixed, unlabeled transfer acquisition grid."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from casmi.usage import process
from scripts.v33 import issue_physical as issue
from scripts.v34 import calibration_geometry as geometry
from scripts.v34 import slate_physics as source

ROOT = Path("data/tmp/v34_calibration_geometry_20261211")
SIGNED = Path("data/tmp/v34_issue_physical_20261211")
RECEIPT = "b35f36adcdb1962c768e3950420b917f24d5271dadffca4391751ed4beaee8b7"


def issuer():
    report = source.receipt(SIGNED, RECEIPT)
    source.require(
        report["code"] == source.digest(Path(issue.__file__))
        and report["package"] == issue.PACKAGE
        and report["physics"] == source.ARCHIVE
        and report["transfer"] == source.TRANSFER,
        "changed issuance",
    )
    return issue.PhysicalIssuer.load(SIGNED / "conditional.json")


def archived():
    old = source.archive()
    keys = np.column_stack((np.repeat(old["scan_ids"], 2), old["rows"].ravel()))
    distinct, first, back = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    s, c = np.divmod(first, 2)
    lengths = np.diff(old["off"])[s]
    off = np.r_[0, lengths.cumsum()]
    data = dict(scan_ids=distinct[:, 0].copy(), rows=distinct[:, 1].copy(), off=off, reuse=first)
    obs = old["obs"][source._ions(old["off"], s, lengths), np.repeat(c, lengths)]
    g = old["global"][s, c]
    source.verify(data, old, {"obs": obs, "global": g})
    return (data["scan_ids"], data["rows"], off, obs, g), back.reshape(-1, 2)


def compare_direct(edges, pairs):
    n = edges.boundaries[-1]
    signs = np.sign(pairs[:, 1] - pairs[:, 0])
    desired = n * pairs.min(axis=1) + pairs.max(axis=1)
    full = n * edges.left + edges.right
    pos = np.searchsorted(full, desired)
    source.require(np.array_equal(full[pos], desired), "missing edge")
    tape = SIGNED / "signed.npz"
    source.require(
        source.digest(tape) == source.receipt(SIGNED, RECEIPT)["predictions"], "unsigned predictions"
    )
    result = {}
    with np.load(tape, allow_pickle=False) as baseline:
        for arm, m in edges.margins.items():
            candidate = signs * m[pos]
            diff = float(np.abs(candidate - baseline[arm]).max())
            source.require(
                diff <= 1e-12 and np.array_equal(np.sign(candidate), np.sign(baseline[arm])),
                "changed direct edge",
            )
            result[arm] = diff
    return result


def measure(reader, arrays):
    t = time.perf_counter()
    edges = geometry.EdgeCache.compute(reader, *arrays)
    projected = edges.project()
    elapsed = time.perf_counter() - t
    edges.check(reader, *arrays)
    b = edges.boundaries
    sizes = np.diff(b)
    use = np.ones(b[-1], bool)
    # Removing one row only where two alternatives remain keeps the comparison meaningful.
    use[b[1:][sizes >= 3] - 1] = False
    fewer = edges.project(use)
    new_sizes = sizes - (sizes >= 3)
    report = dict(
        scans=len(sizes),
        instances=int(b[-1]),
        peaks=len(arrays[3]),
        pairs=len(edges.left),
        triangles=int(np.sum(sizes * (sizes - 1) * (sizes - 2) // 6)),
        third=int((sizes >= 3).sum()),
        seconds=elapsed,
        arms={},
    )
    for k, u in projected.items():
        report["arms"][k] = arm = geometry.diagnostics(edges, k)
        old = u[use]
        starts = np.cumsum(new_sizes) - new_sizes
        zero = np.add.reduceat(old, starts) / new_sizes
        drift = np.abs(old - np.repeat(zero, new_sizes) - fewer[k])
        arm["changed_subset_scans"] = int((np.maximum.reduceat(drift, starts) > 1e-10).sum())
        arm["max_subset_drift"] = float(drift.max())
        if k == "raw":
            g = arrays[-1][:, 0].astype(float)
            center = np.add.reduceat(g, b[:-1]) / sizes
            np.testing.assert_allclose(u, g - np.repeat(center, sizes), atol=1e-12, rtol=0)
    return edges, report


def main():
    reader = issuer()
    arrays, source_rows = archived()
    edges, report = measure(reader, arrays)
    report.update(
        direct_max=compare_direct(edges, source_rows),
        signed=RECEIPT,
        deployment_code=source.digest(Path(geometry.__file__)),
        check=source.digest(Path(__file__)),
        usage=process(),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "transfer.json").open("x") as out:
        json.dump(report, out, allow_nan=False, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
