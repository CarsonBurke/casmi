"""Freeze sparse product opportunities on exposed menus before a new score is read."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import ion_two_cut
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_yield_grade_20261212")
SOURCE = {
    "receiver": "4ac9921764bff81972dc95bf62db1980b11d9883eeea32bfa9c08e9093997609",
    "historical": "57ac13a3ab04a808ab338f9b72cea1726aafc4933365fc48c9b6fe66b267e5a7",
}
ANSWER, STRONG, PUBLIC, SAME = 1, 2, 4, 8
FIELDS = (
    "heavy_atoms",
    "cuts",
    "chain",
    "ring",
    "products",
    "distinct",
    "shared",
    "measured_paths",
    "measured",
    "peaks",
    "new_peaks",
)


def roster(target, valid, same, tape, *, all_slots=False):
    """Freeze rival identities without consulting an experimental reader."""
    n, width = valid.shape
    row = np.arange(n)
    offered = valid & (target[:, None] < width)
    answer = offered & (np.arange(width) == target[:, None])
    rival = offered & ~answer
    require(
        np.all((target >= 0) & (target <= width))
        and np.array_equal(answer.any(1), target < width)
        and same.shape == valid.shape
        and same.dtype == np.bool_
        and not np.any(same & ~rival),
        "wrong answer or peer",
    )
    kinds = np.zeros(valid.shape, np.uint8)
    kinds[answer] = ANSWER
    kinds[same] = SAME
    for arm, bit in (("independent", STRONG), ("independent_joint", PUBLIC)):
        z = tape.logits[tape.arms.index(arm)]
        require(np.array_equal(np.isfinite(z), valid), "incorrect benchmark")
        available = rival.any(1)
        best = np.argmax(np.where(rival, z, -np.inf), axis=1)
        kinds[row[available], best[available]] |= bit
    slots = np.flatnonzero(valid if all_slots else kinds)
    return slots.astype(np.int32), kinds.ravel()[slots]


@njit(cache=True, inline="always")
def difference(a, b):
    # A valid fragment is a subset of its parent in every element. Therefore
    # packed subtraction cannot borrow across the byte boundaries.
    return (a[0] - b[0], a[1] - b[1])


@njit(cache=True, inline="always")
def formula(table, index):
    return table[index, 1], table[index, 2]


@njit(cache=True)
def inventories(draw, parent, start, stop, cuts, mask, begin, end, ring, group, exposure):
    primary, products = set(), set()
    count = 0
    for i in range(start, stop):
        a = formula(cuts, i)
        primary.add(a)
        primary.add(difference(parent, a))
        for j in range(start, i):
            b = formula(cuts, j)
            # The signed K1 masks never contain atom zero. Two such sets
            # are nested exactly when they intersect.
            overlap = (mask[i, 0] & mask[j, 0]) | (mask[i, 1] & mask[j, 1])
            if overlap:
                products.add(difference(a, b) if a > b else difference(b, a))
            else:
                products.add(difference(difference(parent, a), b))
            count += 1
    if count != exposure[draw, 0]:
        raise ValueError("wrong chain exposure")
    first, count = begin, 0
    for i in range(begin, end):
        if group[i] != group[first]:
            first = i
        a = formula(ring, i)
        for j in range(first, i):
            arc = difference(a, formula(ring, j))
            products.add(arc)
            products.add(difference(parent, arc))
            count += 2
    if count != exposure[draw, 1]:
        raise ValueError("wrong ring exposure")
    shared = 0
    for composition in primary:
        shared += composition in products
    return products, shared


@njit(cache=True)
def _counts(slots, draws, heavy, whole, co, cuts, mask, ho, one, ro, ring, group, exposure, off, two):
    result = np.empty((len(slots), 11), np.int32)
    primary = np.zeros(96, np.int64)
    marked = np.zeros(96, np.int64)
    previous = -1
    # Allocate one set of distinct formulae per drawing, even if reused by
    # several acquisitions. Physical indices here are in increasing order.
    for pos in range(len(draws)):
        s, d = slots[pos], draws[pos]
        if d <= 0 or d < previous:
            raise ValueError("wrong physical order")
        parent = formula(whole, d)
        c, r = co[d], ro[d]
        if d != previous:
            products, shared = inventories(
                d, parent, c, co[d + 1], cuts, mask, r, ro[d + 1], ring, group, exposure
            )
            previous = d
        row = result[pos]
        row[0], row[1] = heavy[d], co[d + 1] - c
        row[2], row[3] = exposure[d, 0], exposure[d, 1]
        row[4], row[5], row[6] = row[2] + row[3], len(products), shared
        stamp = pos + 1
        for j in range(ho[s], ho[s + 1]):
            peak = one[j, 0]
            if peak >= 96:
                raise ValueError("invalid K1 peak")
            primary[peak] = stamp
        observed, paths = set(), set()
        npeaks, extra = 0, 0
        for j in range(off[s], off[s + 1]):
            peak, mode, a, b = two[j, 0], two[j, 1] >> 5, two[j, 2], two[j, 3]
            if peak >= 96 or mode > 3:
                raise ValueError("invalid K2 mark")
            if marked[peak] != stamp:
                marked[peak] = stamp
                npeaks += 1
                extra += primary[peak] != stamp
            path = (mode << 16) + (a << 8) + b
            if path in paths:
                continue
            paths.add(path)
            if mode <= 1:
                if max(a, b) >= co[d + 1] - c or a == b:
                    raise ValueError("invalid bridge pair")
                x, y = formula(cuts, c + a), formula(cuts, c + b)
                product = difference(x, y) if mode == 0 else difference(difference(parent, x), y)
            else:
                if max(a, b) >= ro[d + 1] - r or a == b:
                    raise ValueError("invalid ring pair")
                arc = difference(formula(ring, r + a), formula(ring, r + b))
                product = arc if mode == 2 else difference(parent, arc)
            if product not in products:
                raise ValueError("unsupported measured formula")
            observed.add(product)
        row[7], row[8], row[9], row[10] = len(paths), len(observed), npeaks, extra
    return result


def count(slots, bridge, two):
    draws = bridge.index.ravel()[slots]
    order = np.argsort(draws, kind="stable")
    ids = draws[order]
    heavy = bridge.whole[:, 8:].sum(1, dtype=np.int32) - bridge.whole[:, 9]
    arrays = (
        heavy,
        bridge.whole.view(np.uint64),
        bridge.cut_off,
        bridge.cuts.view(np.uint64),
        bridge.mask,
        bridge.hit_off,
        bridge.hits,
        two.ring_off,
        two.ring.view(np.uint64),
        two.group,
        two.exposure,
        two.off,
        two.hits,
    )
    unique = np.unique(ids)
    split = len(ids) if len(unique) <= 2048 else int(np.searchsorted(ids, unique[2047], side="right"))
    out = np.empty((len(ids), len(FIELDS)), np.int32)
    start = perf_counter()
    for segment in (slice(0, split), slice(split, None)):
        take = order[segment]
        out[take] = _counts(slots[take], ids[segment], *arrays)
        if segment.start == 0:
            profile = perf_counter() - start
    return out, dict(first_slots=split, profile=profile, count=perf_counter() - start)


def prepare(role):
    ref = grade.context.reference(role)
    _, tape = audit.reopen(audit.path_reader_issue, role, SOURCE[role], ref)
    bridge = grade.old.ion_bridge.load(role) if role == "receiver" else grade.old.ion_bridge_live.load()
    require(bridge.sha256 == ref["physical"]["bridge"], "different bridge")
    valid = bridge.index != 0
    target = grade.context.labels(role, ref)
    words, markers = grade.old.signatures(bridge, valid)
    require(
        data.sha(target) == ref["target"] and data.sha(words) == ref["physical"]["counts"]["peak_sha"],
        "wrong labels or witness axes",
    )
    same, _ = grade.old.support(words, markers, valid, target)
    slots, kinds = roster(target, valid, same, tape, all_slots=role == "historical")
    del tape, words, markers
    two = ion_two_cut.load(role, bridge)
    require(two.bridge == bridge.sha256 and two.menu == bridge.menu, "changed products")
    values, elapsed = count(slots, bridge, two)
    doc = dict(
        role=role,
        previous=SOURCE[role],
        bridge=bridge.sha256,
        products=two.sha256,
        target=ref["target"],
        menu=bridge.menu,
        script=data.digest(__file__),
        fields=FIELDS,
        positions=len(slots),
        drawings=len(np.unique(bridge.index.ravel()[slots])),
        totals=dict(zip(FIELDS, values.sum(0).tolist(), strict=True)),
        same=int(same.sum()),
        allow_training=False,
        elapsed=elapsed,
    )
    return doc, dict(slots=slots, kinds=kinds, values=values)


def load(role, pin, ref):
    root = ROOT / role
    read = grade.old.rel_issue._read
    doc = json.loads(read(root / "counts.json", pin, 8192))
    require(
        doc["role"] == role
        and doc["previous"] == SOURCE[role]
        and doc["menu"] == ref["menu"]
        and doc["target"] == ref["target"]
        and doc["script"] == data.digest(__file__)
        and doc["fields"] == list(FIELDS)
        and doc["allow_training"] is False,
        "changed opportunities",
    )
    with np.load(io.BytesIO(read(root / "counts.npz", doc["sha256"], 16 << 20)), allow_pickle=False) as z:
        return SimpleNamespace(**dict(z), doc=doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    dest = ROOT / args.role
    require(not dest.exists() and not dest.is_symlink(), "existing release")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc, arrays = prepare(args.role)
    doc.update(usage=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(stage / "counts.npz", **arrays)
        doc["sha256"] = data.digest(stage / "counts.npz")
        (stage / "counts.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(dest)
    print(data.digest(dest / "counts.json"), doc)


if __name__ == "__main__":
    main()
