"""Count retained path evidence on recurrent endpoints with no target or score access."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    observed_physical_resolve,
    observed_tail_contrast,
    observed_two_channel,
    recurrence_batch,
    recurrence_routes,
    recurrence_routes_match,
    recurrence_routes_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_recurrence_link_20261212")
FIELDS = (
    "same_k1",
    "opposite_k1",
    "same_k2",
    "opposite_k2",
    "same_path",
    "same_charge_path",
    "second",
    "ring",
    "any_k1",
    "any_k2",
    "k2_only",
    "linked",
    "new_path_k2_only",
    "linked_new_charge_path",
    "opposite_only",
)


class Retained(NamedTuple):
    values: np.ndarray
    declared: np.ndarray
    channel: np.ndarray
    one: tuple
    two: tuple


class Extra(NamedTuple):
    owner: np.ndarray
    axis: np.ndarray
    off: np.ndarray
    records: np.ndarray
    starts: np.ndarray
    scans: np.ndarray
    scan_info: np.ndarray
    span: np.ndarray
    local: np.ndarray


@njit(cache=True, inline="always")
def endpoints(a, b, c, second):
    # Same addresses as cleavage_two_pack. The offset separates the local
    # ring axis from bridges even when the two have the same ordinal.
    if not second:
        left = 2 * a + b
        return left, left, left
    mode = a >> 5
    start = 256 if mode >= 2 else 0
    left = 2 * (start + b) + (mode & 1)
    right = 2 * (start + c) + int(mode != 3)
    return left, right, 256 + mode * 65536 + b * 256 + c


@njit(cache=True, inline="always")
def code(chemistry, declared, channel, a, b, c, second, isotope):
    number = chemistry.initial[declared] + max(0, (channel & 15) - 1)
    adduct = chemistry.ids[number]
    polarity = chemistry.carriers[adduct, 16]
    element = int(chemistry.hypotheses[number, 4])
    return recurrence_routes.route(a, b, c, second, isotope, adduct, polarity, element)


@njit(cache=True, inline="always")
def tight(hit, peak):
    direct = observed_tail_contrast._ticks(hit, 4)
    loss = observed_tail_contrast._ticks(hit, 6)
    m, pmz = np.float64(peak[0]), np.float64(peak[2])
    return abs(direct) <= 5e-6 * m and abs(loss) <= 5e-6 * np.sqrt(pmz * pmz + m * m)


@njit(cache=True)
def retained(incidence, head, chemistry, slot, second, seen, paths, keys, n, mask):
    v = slot // 128
    q = head.declared[v]
    off, hits, isotope = incidence
    for j in range(off[slot], off[slot + 1]):
        h = hits[j]
        peak = h[0]
        if not tight(h, head.values[v, peak]):
            continue
        a, b, c = int(h[1]), int(h[2]), int(h[3])
        left, right, path = endpoints(a, b, c, second)
        seen[second, left] = seen[second, right] = slot
        paths[path] = slot
        mask[slot, 2 * second + peak // 64] |= np.uint64(1) << np.uint64(peak % 64)
        keys[n] = code(chemistry, int(q[peak]), head.channel[v, peak], a, b, c, second, isotope[j])
        n += 1
    return n


@njit(cache=True)
def contacts(head, x, chemistry):
    n = x.span[-1, 1]
    label = np.full(n, -1, np.int32)
    flags = np.zeros(n, np.int32)
    mask = np.zeros((len(x.off) - 1, 4), np.uint64)
    seen = np.full((2, 768), -1, np.int32)
    paths = np.full(256 + 4 * 65536, -1, np.int32)
    extent = np.diff(head.one[0]).max() + np.diff(head.two[0]).max()
    keys = np.empty(extent, np.int64)
    for slot in range(len(x.off) - 1):
        if x.off[slot + 1] == x.off[slot]:
            continue
        v = slot // 128
        start = x.axis[x.owner[v]]
        k = retained(head.one, head, chemistry, slot, 0, seen, paths, keys, 0, mask)
        k = retained(head.two, head, chemistry, slot, 1, seen, paths, keys, k, mask)
        for j in range(x.off[slot], x.off[slot + 1]):
            ev = x.records[j]
            component = start + ev[0] + 256 * np.int32(ev[1])
            key = component * 3 + (ev[5] & 3)
            bucket = x.span[slot, 1] + ((x.local[j] >> 16) & 65535)
            if label[bucket] != -1 and label[bucket] != key:
                raise ValueError("mixing measured components")
            label[bucket] = key
            a, b, c = int(ev[2] & 127), int(ev[3]), int(ev[4])
            second = int(ev[2] >> 7)
            left, right, path = endpoints(a, b, c, second)
            bits = 0
            for i in range(2):
                if seen[i, left] == slot or seen[i, right] == slot:
                    bits |= 1 << (i * 2)
                if seen[i, left ^ 1] == slot or seen[i, right ^ 1] == slot:
                    bits |= 2 << (i * 2)
            if paths[path] == slot:
                bits |= 16
                mark = x.starts[component] + ev[6] + 256 * ((ev[5] >> 4) & 3)
                declared = int(x.scan_info[x.scans[mark], 2])
                route = code(chemistry, declared, ev[11], a, b, c, second, (ev[5] >> 2) & 3)
                for z in range(k):
                    if keys[z] == route:
                        bits |= 32
                        break
            if second:
                bits |= 64
                if a >= 64:
                    bits |= 128
            flags[bucket] |= bits
    for b in range(n):
        a = flags[b]
        k1, k2 = (a & 3) != 0, (a & 12) != 0
        if k1:
            a |= 1 << 8
        if k2:
            a |= 1 << 9
        if k2 and not k1:
            a |= 1 << 10
            if not (a & 16):
                a |= 1 << 12
        if k1 or k2:
            a |= 1 << 11
            if not (a & 32):
                a |= 1 << 13
            if not (a & 5):
                a |= 1 << 14
        flags[b] = a
    return label, flags, mask


@njit(cache=True)
def pairs(order, label, groups, signatures, flags, tied):
    """Same component, mass window and formula. Count binary split pairs once."""
    n = len(FIELDS)
    opportunities = np.zeros(3, np.int64)
    split = np.zeros((3, n), np.int64)
    count = np.empty(n, np.int64)
    i = 0
    while i < len(order):
        first = order[i]
        p = label[first]
        j = i + 1
        while j < len(order):
            b = order[j]
            if label[b] != p or groups[b] != groups[first] or (tied and signatures[b] != signatures[first]):
                break
            j += 1
        size = j - i
        if size > 1:
            count.fill(0)
            for m in range(i, j):
                f = flags[order[m]]
                for bit in range(n):
                    count[bit] += (f >> bit) & 1
            phase = p % 3
            opportunities[phase] += size * (size - 1) // 2
            for bit in range(n):
                split[phase, bit] += count[bit] * (size - count[bit])
        i = j
    return opportunities, split


def summary(totals, active):
    def incidence(v):
        return [*map(int, v), float(v[0] - 0.5 * (v[1] + v[2]))]

    return dict(
        total=incidence(totals), **{name: incidence(row) for name, row in zip(FIELDS, active.T, strict=True)}
    )


def run(role):
    first = observed_physical_resolve.load(role)["products"]
    second = observed_two_channel.load(role, "products", bridge=first)
    x = recurrence_routes_release.load(role, recurrence_batch.segments.PINS[role])
    x.bind(first, second)
    seg = recurrence_batch._read_segments(role, None)
    span, local = seg["span"][0], seg["local"][0]
    head = Retained(
        first.values,
        first.source.values[first.owner, :, 6].astype(np.int32),
        first.channel,
        (first.hit_off, first.hits, first.isotope),
        (second.off, second.hits, second.isotope),
    )
    tail = Extra(x.owner, x.axis, x.off, x.events, x.starts, x.member_scan, x.scan, span, local)
    labels, flags, mask = contacts(head, tail, recurrence_routes_match.chemistry())
    require(
        labels.min() >= 0
        and np.array_equal(np.bincount(labels, minlength=x.support.size), x.support.ravel()),
        "distinct candidate support disagrees",
    )
    phase = labels % 3
    active = np.stack(
        [np.bincount(phase[(flags & (1 << b)) != 0], minlength=3) for b in range(len(FIELDS))], axis=1
    )
    result = dict(
        geometry=second.sha256,
        routes=x.sha256,
        segments=recurrence_batch.PINS[role],
        supports=summary(x.support.sum(0, dtype=np.int64), active),
    )
    positions = np.repeat(np.arange(len(span) - 1, dtype=np.int32), np.diff(span[:, 1]))
    physical = first.position.ravel()[positions]
    require((physical >= 0).all(), "padding support")
    groups = first.source.groups.ravel()[physical]
    signatures = np.unique(mask, axis=0, return_inverse=True)[1].astype(np.int32)[positions]
    order = np.lexsort((signatures, groups, labels)).astype(np.int32)
    result["pairs"] = summary(*pairs(order, labels, groups, signatures, flags, False))
    result["ties"] = summary(*pairs(order, labels, groups, signatures, flags, True))
    print(role, result, usage.process(), flush=True)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = {"verifier": data.digest(__file__)}
        for role in ("history", "prospective"):
            doc[role] = run(role)
        output = ROOT / "links.json"
        with output.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print(data.digest(output), flush=True)
    print(scope.report(), flush=True)
