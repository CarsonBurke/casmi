"""Independent inventory equality and normalized charge probes on fixed rivals."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from casmi import usage
from casmi.inverse import product_power
from scripts.discovery import charge_tree_archive as archive
from scripts.discovery import product_power_pairs as comparison
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "1a8dc9722fe058a6bb8b85147186251a1411514e6413f05a524a3b44348d7907"
EQUAL = {
    "receiver": "a2869c87d682edf679c10256588bea0bae33726ab91da2f425f91aff2446f7de",
    "history": "9220f6ca5d03bee348a2cb9aa30d1fd3513f973a7783b60f22bea54bf7c64c4b",
    "prospective": "247ce22a3840b471df7571aa90ca045f299aabea9ab4c1c746ab1dd95ea02446",
}
NAMES = ("uniform", "element", "proton", "loss", "coordination", "neighbors", "carrier")


def segments(starts, count):
    rows = np.repeat(np.arange(len(count)), count)
    left = np.cumsum(count) - count
    return rows, np.arange(len(rows)) + (starts - left)[rows]


def assignments(who, labels, n, *, distinct=False):
    """Exact equality of two multisets per owner, independent of serialization order."""
    key = np.ascontiguousarray(labels)
    item = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel()
    code = np.unique(item, return_inverse=True)[1]
    # Set x and y presence must cancel separately per owner and event.
    z = code.astype(np.int64) * n + (who >> 1)
    if distinct:
        z = np.unique(2 * z + (who & 1))
        side = z & 1
        z >>= 1
    else:
        side = who & 1
    key, row = np.unique(z, return_inverse=True)
    balance = np.bincount(row, weights=1 - 2 * side, minlength=len(key))
    same = np.ones(n, bool)
    same[key[balance != 0] % n] = False
    return same


def atoms(code, src):
    """Return exact elemental rows and several fixed structural site preferences."""
    _, first = np.unique(src, return_index=True)
    n = len(first)
    require(src.max() + 1 == n and src.min() == 0, "incomplete molecular sites")
    loc = code[first].astype(np.int64)
    e = loc & 15
    h = loc >> 7 & 7
    q = (loc >> 10 & 31) - 8
    ring = loc >> 15 & 1
    other = src[np.arange(len(src)) ^ 1]
    order = ((code >> 28) & 3) + 1
    carbon = e == 0
    nitrogen = e == 2
    oxygen = e == 3
    polar = nitrogen | oxygen | (e == 5)

    def count(condition):
        return np.bincount(src[condition], minlength=n)

    def adjacent(m):
        return count(m[other])

    double = count(order == 2) > 0
    carbonyl = carbon & (count((order == 2) & oxygen[other]) > 0)
    amide = nitrogen & (adjacent(carbonyl) > 0)
    basic = nitrogen & ~amide & ((ring == 0) | (h == 0))
    donor = (oxygen | (e == 5)) & (h > 0)
    around = adjacent(polar)
    # All integer, additive and positive. No energies, carrier or measured abundances.
    preferences = np.column_stack(
        (
            np.ones(n, np.int32),
            1 + 32 * nitrogen + 16 * oxygen,
            1 + 64 * basic + 8 * nitrogen + 4 * (oxygen & double) + 256 * (q > 0),
            1 + 64 * donor + 128 * (donor & (adjacent(carbonyl) > 0)) + 256 * (q < 0),
            1 + 16 * polar + 48 * (oxygen & double) + 16 * polar * (adjacent(around > 1) > 0),
            1 + 8 * around + 4 * adjacent(around > 1) + 32 * (polar & (adjacent(adjacent(donor) > 0) > 1)),
        )
    )
    inv = np.zeros((n, 19), np.int32)
    inv[:, 0] = 1
    inv[:, 1] = q
    inv[:, 2] = ring
    inv[np.arange(n), 3 + e] = 1
    inv[:, 4] += h
    return np.column_stack((inv, preferences)).astype(np.int32)


def inventory(rows):
    values = rows[:, 5:].astype(np.int32)
    values[:, 1] -= 128
    return values


def geometry(index, whole, words, records):
    """Check native atom count, orientation, tree depth, root and every parent link."""
    first, m = index[:, :2].T
    n = whole[:, 5].astype(np.int32)
    require((n >= 2).all() and (n <= m + 1).all() and not whole[:, 0].any(), "invalid parent")
    counts = np.cumsum(n) - n
    starts = np.cumsum(2 * m) - 2 * m
    ids, selected = segments(2 * first, 2 * m)
    code, topology = words[selected].T
    entry = starts[ids] + (topology & 1023)
    _, src = np.unique(entry, return_inverse=True)
    sites = atoms(code, src)
    rows, i = segments(np.zeros_like(n), n)
    root = i == 0
    raw = records[first[rows] + np.maximum(i - 1, 0)].astype(np.int64)
    edge = ((raw & 1023) ^ root) + starts[rows]
    length = np.where(root, n[rows], raw >> 10 & 127)
    depth = np.where(root, 0, raw >> 17 & 127)
    order = src[edge]
    require(
        len(sites) == len(i)
        and np.array_equal(np.sort(order), np.arange(len(order)))
        and np.array_equal(rows, ids[edge])
        and (length > 0).all()
        and (length + i <= n[rows]).all()
        and (i >= depth).all(),
        "invalid integrated vertices",
    )
    before = np.arange(len(i))
    # For every nonroot vertex its DFS parent must be exactly the destination
    # of the child arc, earlier in preorder by one level and still open.
    inverse = np.empty(len(order), np.int32)
    inverse[order] = before
    parent = inverse[src[edge[~root] ^ 1]]
    j = before[~root]
    require(
        (depth[parent] + 1 == depth[j]).all()
        and (parent < j).all()
        and (parent + length[parent] >= j + length[j]).all(),
        "wrong parent bond",
    )
    pre = np.vstack((np.zeros(sites.shape[1], np.int64), sites[order].cumsum(0, dtype=np.int64)))
    rawsum = pre[before + length] - pre[before]
    total = rawsum[root]
    require(
        np.array_equal(total[:, :19], inventory(whole)) and np.array_equal(counts, before[root]),
        "changed original drawing inventory",
    )
    # Use uncentered integer subtree sums for bit-exact verification.
    flux = np.zeros((len(src), sites.shape[1]), np.int32)
    flux[edge[~root]] = rawsum[~root]
    flux[edge[~root] ^ 1] = -rawsum[~root]
    endpoints = code.astype(np.uint64) | (code[np.arange(len(src)) ^ 1].astype(np.uint64) << 32)
    return total, starts, flux, endpoints


def events(one, two, slots, product, starts, draws, *, secondary):
    if secondary:
        off, hits = two.off, two.hits
    else:
        off, hits = one.hit_off, one.hits
    row, ix = segments(off[slots], off[slots + 1] - off[slots])
    ok = product[row >> 1, hits[ix, 0]]
    row, hit = row[ok], hits[ix[ok]].astype(np.int32)
    draw = draws[row]
    cn = one.cut_off[draw + 1] - one.cut_off[draw]
    full = inventory(one.whole[draw])
    if not secondary:
        pos = hit[:, 1]
        require((pos < cn).all() and (hit[:, 2] < 2).all(), "invalid first cut")
        first = starts[row] + 2 * pos + hit[:, 2]
        rest = np.full_like(first, -1)
        part = inventory(one.cuts[one.cut_off[draw] + pos])
        core = np.where(hit[:, 2:3] == 0, part, full - part)
        kind = np.zeros(len(row), np.int32)
        shift = (hit[:, 3] & 7) - 4
        carrier = hit[:, 3] >> 3
    else:
        mode = hit[:, 1] >> 5
        ring = mode >= 2
        count = np.where(ring, two.ring_off[draw + 1] - two.ring_off[draw], cn)
        require((mode <= 3).all() and (hit[:, 2:4] < count[:, None]).all(), "invalid second cut")
        local = starts[row] + 2 * np.where(ring, cn, 0)
        first = local + 2 * hit[:, 2] + (mode & 1)
        rest = local + 2 * hit[:, 3] + (mode != 3)

        def side(offset):
            raw = np.empty((len(row), 24), np.uint8)
            for mask, table, left in ((ring, two.ring, two.ring_off), (~ring, one.cuts, one.cut_off)):
                raw[mask] = table[left[draw[mask]] + offset[mask]]
            return inventory(raw)

        left, right = side(hit[:, 2]), side(hit[:, 3])
        core = left - right
        mask = mode == 1
        core[mask] = full[mask] - left[mask] - right[mask]
        mask = mode == 3
        core[mask] = full[mask] - core[mask]
        kind = 1 + ring
        shift = (hit[:, 1] & 15) - 6
        carrier = (hit[:, 1] >> 4) & 1
    return row, np.column_stack((hit[:, 0], kind, shift, carrier, core)), first, rest


def signatures(v, role, slots, spectra, geometry_pin):
    slots = slots.ravel()
    one, two = v.physical, v.secondary
    draws = one.index.ravel()[slots]
    doc, axis, words = archive.native(role)
    require(data.sha(one.sid) == doc["sid"] and (draws > 0).all(), "unknown assignment origin")
    index = axis.read()[0][draws]
    tree = archive.release(geometry_pin, role).read()[0]
    total, starts, flux, endpoints = geometry(index, one.whole[draws], words.read()[0], tree)
    parts = (events(one, two, slots, spectra.product, starts, draws, secondary=k) for k in (False, True))
    row, codes, left, right = [np.concatenate(a) for a in zip(*parts, strict=True)]
    summed = flux[left].copy()
    pair = right >= 0
    summed[pair] += flux[right[pair]]
    residual = codes[:, 4] - summed[:, 0]
    require(((residual == 0) | (residual == total[row, 0])).all(), "invalid crossing set")
    root = residual > 0
    summed[root] += total[row[root]].astype(np.int32)
    require(np.array_equal(summed[:, :19], codes[:, 4:]), "exact product inventory mismatch")
    mass = summed[:, 19:] / total[row, 19:]
    require((mass > 0).all() and (mass < 1).all(), "invalid product retention")
    a = endpoints[left]
    b = np.where(pair, endpoints[right], np.uint64(0))
    local = np.column_stack((np.minimum(a, b), np.maximum(a, b))).copy().view(np.int32)
    return row, codes, mass, local


def select(v, expected):
    k = v.groups.shape[1]
    offered = v.target < k
    target = np.where(offered, v.target, 0)
    own = v.groups[np.arange(len(offered)), target]
    alt = (v.groups == own[:, None]) & (np.arange(k) != target[:, None]) & offered[:, None]
    q = np.flatnonzero(alt.any(1))
    a = target[q]
    b = np.where(alt[q], v.prices["seed"][q], -np.inf).argmax(1)
    slots = np.column_stack((v.original[q, a], v.original[q, b]))
    rows = slots // v.physical.index.shape[1]
    require((slots >= 0).all() and np.array_equal(rows[:, 0], rows[:, 1]), "crossed exposures")
    values = v.physical.values[rows[:, 0]]
    acquisition = comparison.census.Acquisition(values)
    p = values.shape[1]
    one = comparison.edges(v.physical.hit_off, v.physical.hits, slots, p)
    two = comparison.edges(v.secondary.off, v.secondary.hits, slots, p, two=True)
    typed = np.concatenate((one, two), 2) & acquisition.product[:, None, None, :]
    valid = acquisition.summary((typed[:, 0] & typed[:, 1]).any(1))["owners2"]
    clean = v.strata["clean"][q] if "clean" in v.strata else np.ones(len(q), bool)
    same = valid & clean & (typed[:, 0] == typed[:, 1]).all((1, 2))
    require(
        same.sum() == expected["equal_typed"]["n"]
        and (valid & clean & ~same).sum() == expected["changed_typed"]["n"],
        "different cohort",
    )
    return slots[same], values[same], typed[same, 0], q[same], a[same], b[same]


def score(values, relative):
    offset = np.exp(2 * relative) - 1
    result = []
    for first in range(0, len(values), 256):
        ix = slice(first, first + 256)
        peaks = torch.from_numpy(values[ix])
        state = product_power.Allocation(peaks, peaks[:, 0, 9], controls=True)
        data = torch.from_numpy(offset[ix]).flatten(1, 2)
        actual, _, rotated = state.score(data, controls=True)
        result.append((actual - rotated).reshape(-1, 2, relative.shape[2]).numpy())
    return np.concatenate(result)


def analyze(row, codes, mass, local, values, typed, earlier):
    n, p = values.shape[:2]
    formula = np.delete(codes, [2, 3, 6], axis=1)
    tests = dict(
        typed=np.ones(n, bool),
        multiplicity=assignments(row, codes[:, :2], n),
        formula_set=assignments(row, formula, n, distinct=True),
        transfer_set=assignments(row, np.delete(codes, 6, axis=1), n, distinct=True),
        transfer_count=assignments(row, np.delete(codes, 6, axis=1), n),
        inventory=assignments(row, codes, n),
        local=assignments(row, np.column_stack((codes, local)), n),
    )
    decoded = np.zeros((2 * n, 3, p), bool)
    decoded[row, codes[:, 1], codes[:, 0]] = True
    require(
        np.array_equal(decoded, np.repeat(typed, 2, axis=0))
        and (tests["inventory"] <= tests["transfer_count"]).all()
        and (tests["local"] <= tests["inventory"]).all(),
        "altered typed assignments",
    )
    support = typed.any(1)
    denom = np.zeros((2 * n, p), np.int32)
    np.add.at(denom, (row, codes[:, 0]), 1)
    amounts = np.zeros((2 * n, p, mass.shape[1]))
    np.add.at(amounts, (row, codes[:, 0]), mass)
    amounts /= denom.clip(min=1)[:, :, None]
    prob = amounts.reshape(n, 2, p, -1).swapaxes(2, 3)
    metal = np.isin(values[:, :, 6], (0, 7, 9))
    choice = np.where(metal, 4, np.where(values[:, :, 7] > 0, 2, 3))
    carrier = np.take_along_axis(prob, choice[:, None, None, :], 2)
    prob = np.concatenate((prob, carrier), axis=2)
    changes = prob - prob[:, :, :1]
    outcome = score(values, changes)
    gap = prob[:, 0] - prob[:, 1]
    maximum = np.max(np.abs(gap), axis=2)
    scan = np.arange(n)[:, None] * p + values[:, :, 5].astype(np.int64)
    high = np.full((n * p, len(NAMES)), -np.inf)
    low = np.full_like(high, np.inf)
    vals = gap.swapaxes(1, 2)[support]
    np.maximum.at(high, scan[support], vals)
    np.minimum.at(low, scan[support], vals)
    variation = (high - low).reshape(n, p, -1).max(1)
    require(
        (maximum[tests["transfer_count"], :2] < 1e-10).all(),
        "uniform or elemental probe changed under matched elemental assignments",
    )
    result = dict(
        routes=[int((codes[:, 1] == j).sum()) for j in range(3)],
        supported=int(support.sum()),
        events=int(len(codes)),
    )
    for test, mask in tests.items():
        if not mask.any():
            continue
        delta = maximum[mask]
        span = variation[mask]
        eligible = (delta[:, 2:] > 0.05).any(1)
        report = dict(
            n=int(mask.sum()),
            available=int((delta[:, 2:] > 1e-8).any(1).sum()),
            different=int(eligible.sum()),
            varied=int((span[:, 2:] > 0.05).any(1).sum()),
            high=int((delta[:, 2:] > 0.2).any(1).sum()),
            power=comparison.describe(earlier[mask]),
        )
        if eligible.any():
            report["opened"] = comparison.describe(earlier[mask][eligible])
        if (~eligible).any():
            report["closed"] = comparison.describe(earlier[mask][~eligible])
        for i, name in enumerate(NAMES):
            chosen = span[:, i] > 0.05
            report[name] = dict(
                gap=int((delta[:, i] > 0.05).sum()),
                available=int((delta[:, i] > 1e-8).sum()),
                varied=int(chosen.sum()),
                median=float(np.median(delta[:, i])),
                peak90=float(np.quantile(delta[:, i], 0.9)),
                **({"power": comparison.describe(outcome[mask, :, i][chosen])} if chosen.any() else {}),
            )
        result[test] = report
    return result


def run(role):
    require(role in EQUAL, "unsupported grading role")
    reference = comparison.ROOT / f"{role}.json"
    require(data.digest(reference) == EQUAL[role], "changed pairing roster")
    previous = json.loads(reference.read_bytes())["result"]
    proof = previous.get("clean", previous["all"])
    query, prices, _ = comparison.released(role)
    slots, values, typed, q, a, b = select(query, proof)
    z = (np.column_stack((prices[k][q, a], prices[k][q, b])).astype(float) for k in ("assisted", "rotated"))
    good, negative = z
    previous_delta = good - negative
    acquisition = comparison.census.Acquisition(values)
    signs = signatures(query, role, slots, acquisition, PIN)
    findings = analyze(*signs, values, typed, previous_delta)
    require(
        np.isclose(findings["typed"]["power"]["margin"], proof["equal_typed"]["difference"]["margin"]),
        "changed comparison",
    )
    return dict(
        role=role,
        code=data.digest(__file__),
        cohort=EQUAL[role],
        geometry=PIN,
        allow_promotion=False,
        results=findings,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(EQUAL))
    role = parser.parse_args().role
    with usage.Scope() as scope:
        output = run(role)
    target = archive.ROOT / f"{role}.json"
    with target.open("x") as stream:
        json.dump(output, stream, allow_nan=False)
    print(target, data.digest(target), target.stat().st_size, usage.process(), scope.report())
