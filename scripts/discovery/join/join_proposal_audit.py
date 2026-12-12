"""Independently verify single-model overlap, with no answer data."""

import argparse
import mmap

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_prices
from scripts.discovery import join_proposals as issue
from scripts.discovery import unified_graphs as graphs
from scripts.discovery import unified_writer as writer
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt


def bits(root, pin, n):
    return np.memmap(checked(root / "bits.u8", pin), dtype="u1", mode="r", shape=(n, 1152))


def validate_features(x, y, addresses):
    require(
        addresses.shape == (len(x),) and np.all((addresses >= -1) & (addresses < len(y))),
        "invalid physical key",
    )
    ix = np.flatnonzero(addresses >= 0)
    require(len(np.unique(addresses[ix])) == len(ix), "noninjective mapping")
    for start in range(0, len(ix), 8192):
        rows = ix[start : start + 8192]
        require(np.array_equal(x[rows], y[addresses[rows]]), "different packed feature")
        if start % 65536 == 0:
            for matrix in (x, y):
                if isinstance(matrix, np.memmap):
                    matrix._mmap.madvise(mmap.MADV_DONTNEED)
    return len(ix)


def overlap(a, b, axis, costs=None):
    """Compare only exact shared positions where both menus select them for this owner."""
    require(np.array_equal(a["owners"], b["owners"]), "different owner axes")
    counts, delta = [], []
    shared = 0
    for i in range(len(a["owners"])):
        x, y = slice(*a["ptr"][i : i + 2]), slice(*b["ptr"][i : i + 2])
        mapped = a[axis][a["slots"][x]]
        proposals = b["slots"][y]
        valid = np.flatnonzero(mapped >= 0)
        _, j, k = np.intersect1d(mapped[valid], proposals, assume_unique=True, return_indices=True)
        shared += len(j)
        total = len(mapped) + len(proposals) - len(j)
        if total:
            counts.append(len(j) / total)
        if costs is None:
            continue
        u, v = costs[0][x], costs[1][y]
        require(np.array_equal(u[valid[j]].view("<u4"), v[k].view("<u4")), "different shared price")
        if len(u) and len(v):
            delta.append(float(u.max()) - float(v.max()))
    return dict(
        shared=shared,
        nonempty_union=len(counts),
        jaccard=np.quantile(counts, [0.1, 0.5, 0.9]).tolist() if counts else [],
        top_gap=np.quantile(delta, [0.1, 0.5, 0.9]).tolist() if delta else [],
        strictly_higher=int((np.asarray(delta) > 0).sum()),
        equal=int((np.asarray(delta) == 0).sum()),
        both=len(delta),
    )


def audit(name, pin):
    root = issue.ROOT / name
    menu, scores = issue.issued(name, pin)
    doc = read_receipt(root / "prices.json", pin)
    receipt = read_receipt(root / "menus.json", doc["menu_pin"])
    fresh = bits(root, receipt["bits"], len(menu["old"]))
    original = read_receipt(graphs.reuse.ROOT / "release.json", graphs.reuse.SUPPORT)["projection"]
    old = bits(graphs.reuse.ROOT, original["sha"], original["count"])
    checks = dict(old=validate_features(fresh, old, menu["old"]))
    del old
    prior, meta = writer.support()
    checks["prior"] = validate_features(fresh, bits(writer.ROOT, meta["bits"], meta["unique"]), menu["prior"])
    reads = dict(prior=overlap(menu, prior, "prior", (scores, join_prices.fixed(name, pin))))
    if name == "both":
        structure, meta, _ = issue.support("structure", receipt["reference"])
        checks["reference"] = validate_features(
            fresh, bits(issue.ROOT / "structure", meta["bits"], meta["unique"]), menu["reference"]
        )
        reads["reference"] = overlap(menu, structure, "reference")
    require(all(receipt["reused"][k] == v for k, v in checks.items()), "different reuse counts")
    require(doc["total_slots"] - doc["scored"] == reads["prior"]["shared"], "different request reduction")
    return dict(
        code=grammar.digest(__file__), pin=pin, checks=checks, intersections=reads, allow_promotion=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=issue.NAMES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = audit(args.name, args.pin)
    result.update(usage=usage.process(), scope=scope.report())
    print(result)
    grammar.stamp(issue.ROOT / args.name / "audit.json", result)
