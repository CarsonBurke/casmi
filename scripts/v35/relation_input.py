"""Anonymous physical distinguishability before V35 relation updates.

For one scan a bit in row i means rival j has identical ordered measurements.
An AND across a slot's occurrences asks if every acquisition preserves the tie.
No candidate identifiers, formulas, predictions or answers enter the comparison.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import choice_plan, features, lineage, slates

OUT = Path("data/tmp/v35_relation_input_20261211")
CODE = {
    features: "024b211ae95b7f04301305f2bdb29319d8ea43969f0670e83f06fdb8cb1a92e9",
    lineage: "2b878ef1cdf30e001dc2eafd9acdf92eff8bcb4e5268b54939f499c6296a81be",
    choice_plan: "d1c952f025a02476506d0d6ab7b1af0fba0b592a3e0f1a6d0e4445b25a5fe9a3",
    slates: "5c8c192a5ccd815bda77f09b68b8bb43eb6584667bbea2006ba6619172fd681b",
}


@dataclass(frozen=True)
class Assignment:
    """Only CSR boundaries and a permutation. Row identifiers stop at validation."""

    start: np.ndarray  # slots per owner
    take: np.ndarray  # grid position for each acquisition and slot in owner order
    slot: np.ndarray  # slot index corresponding to each entry in take


def validate(scan_start, *, start, owner, mol_rows, scan_owner, scan_ids, rows, slot_off, slot_instance):
    n, m = len(owner), len(rows)
    for x in (start, owner, mol_rows, scan_owner, scan_ids, rows, slot_off, slot_instance, scan_start):
        require(x.ndim == 1 and x.dtype == np.int64, "bad projection axis")
    require(
        len(start) > 0 and len(scan_owner) > 0 and len(mol_rows) == n and len(scan_ids) == m, "wrong support"
    )
    start = np.r_[start, n]
    k = np.diff(start)
    require(
        start[0] == 0
        and np.all((k >= 1) & (k <= 42))
        and np.array_equal(owner, np.repeat(np.arange(len(k)), k))
        and np.all((scan_owner >= 0) & (scan_owner < len(k)))
        and (mol_rows >= 0).all(),
        "incorrect owner layout",
    )
    width = k[scan_owner]
    require(
        np.array_equal(scan_start, np.r_[0, width.cumsum()])
        and np.array_equal(scan_ids, np.repeat(np.arange(len(width)), width))
        and np.all((np.diff(scan_ids) != 0) | (np.diff(rows) > 0)),
        "incomplete or repeated scan axis",
    )
    expected_count = np.bincount(scan_owner, minlength=len(k))[owner]
    require(
        (expected_count > 0).all()
        and np.array_equal(slot_off, np.r_[0, expected_count.cumsum()])
        and np.array_equal(np.sort(slot_instance), np.arange(m)),
        "incomplete slot-to-acquisition assignment",
    )
    by_position = np.empty(m, np.int64)
    by_position[slot_instance] = np.repeat(np.arange(n), expected_count)
    sid = scan_ids[slot_instance]
    require(
        np.array_equal(mol_rows[by_position], rows)
        and np.array_equal(owner[by_position], scan_owner[scan_ids])
        and np.all((np.diff(np.repeat(np.arange(n), expected_count)) != 0) | (np.diff(sid) > 0)),
        "changed slot identity or acquisition order",
    )
    take = np.lexsort((by_position, scan_ids))
    slot = start[scan_owner[scan_ids]] + np.arange(m) - scan_start[scan_ids]
    require(np.array_equal(by_position[take], slot), "incomplete roster")
    return Assignment(start, take, slot)


def load():
    for module, pin in CODE.items():
        slates.grid.checked(Path(module.__file__), pin)
    data = slates.transfer()
    meta = receipt(slates.grid.ROOT, slates.PROJECTION)
    fields = ("start", "owner", "mol_rows", "scan_owner", "scan_ids", "rows", "slot_off", "slot_instance")
    axes = {}
    for field in fields:
        name = field + ".npy"
        path = slates.grid.checked(slates.grid.ROOT / name, meta["files"][name])
        axes[field] = np.load(path, mmap_mode="r", allow_pickle=False)
    assigned = validate(data["start"], **axes)
    k = np.diff(assigned.start)
    require(len(k) == 845 and k.sum() == 34615 and (k * (k - 1) // 2).sum() == 691871, "wrong owner support")
    return data, assigned


def equal(array):
    """Exact finite float32 row classes. Signed zero has a single numeric value."""
    k = len(array)
    if not 1 <= k <= 42 or array.dtype != np.float32:
        raise ValueError("expected one float32 slate")
    if array.size == 0:
        return np.full(k, (1 << k) - 1, np.int64)
    # Materialize only one candidate-by-observation array, never a pair array.
    a = np.ascontiguousarray(array).reshape(k, -1) + np.float32(0)
    keys = a.view(np.dtype((np.void, a.shape[1] * a.itemsize))).ravel()
    groups, codes = np.unique(keys, return_inverse=True)
    packed = np.zeros(len(groups), np.int64)
    np.bitwise_or.at(packed, codes, np.int64(1) << np.arange(k))
    return packed[codes]


@njit(cache=True)
def windows(coords, identical, tolerance):
    """Intersect inclusive L-infinity ranges using two moving ends per sorted axis.

    coords has one column per candidate. Sorting and scanning never visits
    individual pairs. All subtractions are in binary64 on exact binary32 values.
    """
    d, n = coords.shape
    result = np.full(n, (1 << n) - 1, np.int64)
    for dim in range(d):
        x = coords[dim]
        if np.float64(x.max()) - np.float64(x.min()) <= tolerance:
            continue
        order = np.argsort(x)
        active = 0
        lo = hi = 0
        finished = True
        for key in order:
            value = np.float64(x[key])
            while hi < n and np.float64(x[order[hi]]) - value <= tolerance:
                active |= 1 << order[hi]
                hi += 1
            while lo < hi and value - np.float64(x[order[lo]]) > tolerance:
                active &= ~(1 << order[lo])
                lo += 1
            result[key] &= active
            finished &= result[key] == identical[key]
        if finished:
            break
    return result


def comparison(raw, g, x, y, w, ordinary_x, ordinary_g):
    """Compare ordered channels inside one complete acquisition, including length zero."""
    k = len(g)
    live = w > 0
    relation = dict(
        match=equal(raw[..., 0]),
        support=equal(x[..., 6]),
        prediction=equal(raw[..., 4]),
        scalar=equal(g[:, 0]),
        global_raw=equal(g),
        observed=equal(raw[..., :14]),
        observed_shared=equal(np.concatenate((raw[..., :7], raw[..., 8:14]), axis=-1)),
        global_normal=equal(y),
        observed_normal=equal(x),
        cpu_normal=equal(ordinary_x) & equal(ordinary_g),
    )
    # Raw channels 14:16 repeat the two globals exactly, checked before use.
    relation["raw"] = relation["global_raw"] & relation["observed"]
    relation["shared"] = relation["global_raw"] & relation["observed_shared"]
    relation["normal"] = relation["global_normal"] & relation["observed_normal"]
    active = x if live.all() else x[:, live]
    relation["active"] = relation["normal"] if live.all() else equal(active) & relation["global_normal"]
    coords = np.ascontiguousarray(np.concatenate((y, active.reshape(k, -1)), axis=1).T)
    relation["within_micro"] = windows(coords, relation["active"], 1e-6)
    relation["within_milli"] = windows(coords, relation["active"], 1e-3)
    return relation


@torch.no_grad()
def relations(data, assigned):
    """Only preprocessing on CPU. Never construct the neural model."""
    physical = lineage.physical(data)
    start, off = data["start"], data["ion_off"]
    obs = torch.from_numpy(data["obs"])
    g = torch.from_numpy(data["global"])
    if not len(obs):
        obs = obs.new_zeros(1, 16)
    axis = np.zeros((len(start) - 1, 4), np.int64)
    support = np.zeros(start[-1], bool)
    touched = np.zeros(len(start) - 1, bool)
    masks = {}
    for ids in choice_plan.plan(start, off, budget=2048):
        slots, peaks = choice_plan.boundaries(start, off, ids)
        a = torch.from_numpy(slots)
        b = torch.from_numpy(peaks)
        args = (obs[b.clamp_min(0)], g[a.clamp_min(0)], a >= 0, b >= 0)
        x, y, w = (t.numpy() for t in lineage.rounded_inputs(*args))
        cpu_x, cpu_g, cpu_w = (t.numpy() for t in features.normalize(*args))
        require(np.array_equal(w, cpu_w), "different observed weights")
        for i, j in enumerate(ids):
            lo, hi = start[j : j + 2]
            k = hi - lo
            p = off[lo + 1] - off[lo]
            take = assigned.take[lo:hi]
            q = take - lo
            weight = w[i, :p]
            require(not touched[j] and np.array_equal(slots[i, :k], np.arange(lo, hi)), "wrong slot axis")
            touched[j] = True
            raw = data["obs"][off[lo] : off[hi]].reshape(k, p, 16)[q]
            candidate = x[i, q, :p]
            support[lo:hi] = (candidate[..., 6] > 0).any(axis=1)
            lost = weight == 0
            distinct = np.any(np.ptp(candidate[:, lost], axis=0) != 0, axis=-1).sum() if lost.any() else 0
            axis[j] = p, lost.sum(), distinct, int(support[lo:hi].any())
            result = comparison(
                raw, data["global"][take], candidate, y[i, q], weight, cpu_x[i, q, :p], cpu_g[i, q]
            )
            if not masks:
                masks = {name: np.empty(start[-1], np.int64) for name in result}
            for name, value in result.items():
                masks[name][lo:hi] = value
    require(touched.all(), "omitted scan")
    p, lost, distinct, matched = axis.T
    require(int(p @ np.diff(start)) == len(data["obs"]), "observed volume changed")
    physical.update(
        measured_ions=int(p.sum()),
        measured_zero=int(lost.sum()),
        expanded_zero=int(lost @ np.diff(start)),
        scans_with_zero=int((lost > 0).sum()),
        distinct_zero=int(distinct.sum()),
        only_zero=int(((p > 0) & (lost == p)).sum()),
        no_positive=int((lost == p).sum()),
        no_active_match=int((matched == 0).sum()),
    )
    for small, big in (
        ("raw", "shared"),
        ("shared", "normal"),
        ("normal", "active"),
        ("active", "within_micro"),
        ("within_micro", "within_milli"),
    ):
        require(not np.any(masks[small] & ~masks[big]), f"{small} was split by {big}")
    return physical, masks, support, np.repeat(lost == p, np.diff(start))


def reduce_masks(masks, assigned):
    """A rival must still be identical at its own position on every scan."""
    out = {}
    for name, x in masks.items():
        a = np.full(assigned.start[-1], -1, np.int64)
        np.bitwise_and.at(a, assigned.slot, x)
        require((a > 0).all(), "incomplete owner")
        out[name] = a
    return out


def count(values, start, *, equivalence=False):
    size = np.diff(start)
    bit = np.int64(1) << (np.arange(len(values)) - np.repeat(start[:-1], size))
    peer = np.bitwise_count(values & ~bit).astype(np.int64)
    degree = np.add.reduceat(peer, start[:-1])
    require(not np.any(degree % 2), "asymmetric count")
    total = int((size * (size - 1) // 2).sum())
    out = dict(
        groups=int((degree > 0).sum()),
        slots=int((peer > 0).sum()),
        pairs=int(degree.sum() // 2),
        max_rivals=int(peer.max()),
        separable_pairs=total - int(degree.sum() // 2),
    )
    if equivalence:
        require(np.all(values & bit), "missing reflexive entry")
        is_first = (values & (bit - 1)) == 0
        classes = np.add.reduceat(is_first.astype(np.int64), start[:-1])
        out.update(
            classes=int(classes.sum()),
            collapsed_groups=int((classes == 1).sum()),
            slot_resolution=float(classes.sum() / len(values)),
            equal_group_resolution=float(np.mean(classes / size)),
        )
    return out


def report(masks, start, support, no_ion):
    groups = len(start) - 1
    c = {k: count(v, start, equivalence=k not in ("within_micro", "within_milli")) for k, v in masks.items()}

    def difference(x, y):
        return count(masks[x] & ~masks[y], start)

    def either(flag):
        return np.where(flag, -1, 0).astype(np.int64)

    ordinal = np.arange(start[-1]) - np.repeat(start[:-1], np.diff(start))
    has = np.bitwise_or.reduceat((np.int64(1) << ordinal) * support, start[:-1])
    rival_has = np.repeat(has, np.diff(start))
    active = masks["active"]
    both = active & either(support) & rival_has
    neither = active & ~either(support) & ~rival_has
    mixed = active & (either(support) ^ rival_has)
    out = dict(
        groups=groups,
        slots=int(start[-1]),
        comparisons=int((np.diff(start) * (np.diff(start) - 1) // 2).sum()),
        stages=c,
        weight_rounding_only=difference("shared", "raw"),
        normalized_only=difference("normal", "shared"),
        masked_only=difference("active", "normal"),
        cpu_only=difference("cpu_normal", "normal"),
        rounded_only=difference("normal", "cpu_normal"),
        near_micro_not_exact=difference("within_micro", "active"),
        near_milli_not_exact=difference("within_milli", "active"),
        active_both_matched=count(both, start),
        active_neither_matched=count(neither, start),
        active_one_matched=count(mixed, start),
        active_no_positive_ions=count(active & either(no_ion), start),
        groups_without_positive_ions=int(no_ion[start[:-1]].sum()),
    )
    require(
        sum(out[x]["pairs"] for x in ("active_both_matched", "active_neither_matched", "active_one_matched"))
        == c["active"]["pairs"],
        "bad partition",
    )
    return out


def audit(data, assigned):
    physical, masks, support, no_ion = relations(data, assigned)
    scans = report(masks, data["start"], support, no_ion)
    owner = reduce_masks(masks, assigned)
    has = np.zeros(assigned.start[-1], bool)
    empty = np.ones_like(has)
    np.logical_or.at(has, assigned.slot, support)
    np.logical_and.at(empty, assigned.slot, no_ion)
    all_scans = report(owner, assigned.start, has, empty)
    any_scan = np.zeros_like(owner["active"])
    np.bitwise_or.at(any_scan, assigned.slot, masks["active"])
    all_scans.update(
        active_on_any_scan=count(any_scan, assigned.start),
        active_ties_broken_by_another=count(any_scan & ~owner["active"], assigned.start),
    )
    return dict(observations=physical, per_acquisition=scans, all_acquisitions=all_scans)


def run():
    from casmi.usage import process

    data, assigned = load()
    out = audit(data, assigned)
    out.update(
        projection=slates.PROJECTION,
        physical=slates.PHYSICS,
        sources={m.__name__: sha for m, sha in CODE.items()},
        script=digest(Path(__file__)),
        allow_promotion=False,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.json"
    with path.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
    print(digest(path), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
