"""Independent explicit score decomposition on deterministic acquisition subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.usage import process
from scripts.v33 import issue_physical as issue
from scripts.v34 import calibration_geometry as geo
from scripts.v34 import calibration_geometry_compare as compare
from scripts.v34 import calibration_geometry_transfer as check
from scripts.v34 import slate_physics as src

ROOT = Path("data/tmp/v34_slate_20261211")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"


def axes(*names):
    report = src.receipt(ROOT, PROJECTION)
    result = []
    for key in names:
        file = key + ".npy"
        path = ROOT / file
        src.require(src.digest(path) == report["files"][file], f"wrong {file}")
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        src.require(a.ndim == 1 and a.dtype == np.int64, f"wrong grid dimension for {file}")
        result.append(a)
    return tuple(result)


def family(name):
    if name.startswith(("conditional.cos", "conditional.cos_sqrt")):
        return "cosine"
    if "." not in name:
        return "global"
    return ".".join(name.split(".")[:2])


class Observe:
    """Track term groups while reducing the same signed edge once."""

    def __init__(self, reader):
        self.reader = reader
        self.package = reader.package
        tags = np.array([family(key) for key in reader.names])
        self.mask = {tag: tags == tag for tag in np.unique(tags)}
        self.batches = []

    def score(self, a, g, off):
        sizes = issue._check_observations(a, g, off)
        values = issue._reduce(a, g, sizes)
        x = np.asfortranarray(np.column_stack([values[k] for k in self.reader.names]))
        raw = x[:, 0]
        normalized = x / self.reader.scale
        z = normalized.clip(-8, 8)
        b = self.reader.beta
        shared = self.reader.shared
        terms = {k: z[:, keep] @ b[keep] for k, keep in self.mask.items()}
        terms["clip_change"] = (z - normalized) @ b
        self.batches.append(terms)
        return {"raw": raw, "conditional": raw + z @ b, "shared": raw + z[:, shared] @ b[shared]}

    def decomposition(self, edges):
        lft, rgt, b = edges.left, edges.right, edges.boundaries

        def residual(d):
            u = geo.recover(lft, rgt, d, b)
            return d - (u[lft] - u[rgt])

        net = residual(edges.margins["conditional"])
        pieces = {
            k: residual(np.concatenate([part[k] for part in self.batches]))
            for k in (*self.mask, "clip_change")
        }
        clipping = pieces.pop("clip_change")
        np.testing.assert_allclose(sum(pieces.values()), net, atol=1e-10, rtol=0)
        norm = net @ net
        contribution = {k: float(net @ v / norm) for k, v in pieces.items()} if norm > 1e-20 else {}
        if contribution:
            src.require(abs(sum(contribution.values()) - 1) < 1e-9, "residual allocation failed")
        return dict(
            fraction=contribution,
            rms={k: float(np.sqrt(np.mean(v * v))) for k, v in pieces.items()},
            unclipped_rms=float(np.sqrt(np.mean((net - clipping) ** 2))),
            clipped_rms=float(np.sqrt(np.mean(net**2))),
        )


def sample(arrays, selection, reader):
    picked = compare.select(arrays, np.flatnonzero(selection))
    tracker = Observe(reader)
    edges, report = check.measure(tracker, picked)
    report["decomposition"] = tracker.decomposition(edges)
    report["comparison"] = compare.compare(reader, picked, edges)
    return report


def main(physics):
    reader = check.issuer()
    ids, rows, off = axes("scan_ids", "rows", "off")
    data = src.load(physics, PROJECTION)
    arrays = ids, rows, off, data["obs"], data["global"]
    selected = sorted(np.unique(ids), key=lambda i: hashlib.sha256(str(i).encode("ascii")).digest())[:64]
    empty = np.diff(off) == 0
    src.require(len(np.unique(ids[empty])) == 18, "changed empty scans")
    chosen = np.isin(ids, selected)
    report = dict(
        projection=PROJECTION,
        physics=physics,
        calibration=issue.PACKAGE,
        sample=sample(arrays, chosen, reader),
        empty=sample(arrays, empty, reader),
        overlap=int(len(np.unique(ids[empty & chosen]))),
        code=src.digest(Path(__file__)),
        usage=process(),
    )
    with (check.ROOT / "sample.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-sha", required=True)
    main(parser.parse_args().physics_sha)
