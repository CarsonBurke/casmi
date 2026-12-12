"""A formula-local permutation shared by 24 passes of the catalogue trainer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from scripts.discovery import isomer_support as fixed

ROOT = Path("data/tmp/discovery_rotation_support_20261211")
EPOCHS = 24
DOMAIN = b"casmi.catalogue.disjoint.v1/"
EXTRA = 9_220_484
ROWS = 9_808_756


def require(ok, message):
    if not ok:
        raise ValueError(message)


def geometry(bank):
    """Local tape offsets use formula order, emitted rows use physical order."""
    sizes = np.minimum(bank.population, EPOCHS * fixed.K)
    tail = sizes - np.diff(bank.off)
    groups = np.argsort(bank.rep_start)
    starts = bank.rep_start[groups]
    active = bank.native[groups] > 0
    require(
        np.all(tail >= 0)
        and np.array_equal(np.diff(bank.off), np.minimum(bank.population, fixed.K))
        and np.all(starts[active][1:] >= (starts + bank.native[groups])[active][:-1])
        and int(sizes.sum()) < 2**31,
        "inconsistent or overlapping support",
    )
    base = np.empty_like(tail)
    base[groups] = int(bank.off[-1]) + tail[groups].cumsum() - tail[groups]
    return np.r_[np.int64(0), sizes.cumsum()], groups, base


def _sample(vector, size, first, excluded, length):
    """Condition on the old subset. Reorder its rows before a partial wrap."""
    holes = np.sort(np.r_[first, excluded])
    require(
        not len(holes) or (holes[0] >= 0 and holes[-1] < size and np.all(np.diff(holes) > 0)),
        "invalid fitting exclusions or colliding original negatives",
    )
    k = len(first)
    if length == k:
        return np.arange(k, dtype="<u2"), np.empty(0, dtype=np.int64)
    seed = hashlib.sha256(DOMAIN + np.asarray(vector, dtype="<i2").tobytes()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "little")))
    ranks = rng.choice(size - len(holes), size=length - k, replace=False)
    sort = ranks.argsort()
    address = ranks[sort]
    address += np.searchsorted(holes - np.arange(len(holes)), address, side="right")
    order = np.empty(length, dtype="<u2")
    order[:k] = rng.permutation(k)
    order[k + sort] = np.arange(k, length)
    return order, address


def sample(bank, excluded):
    """The old witness list uses the concatenated native group intervals."""
    native = np.r_[np.int64(0), bank.native.cumsum()]
    cuts = np.searchsorted(excluded, native)
    require(
        cuts[0] == 0
        and cuts[-1] == len(excluded)
        and np.all(np.diff(excluded) > 0)
        and np.array_equal(np.diff(cuts), bank.native - bank.population),
        "changed forbidden rows",
    )
    offsets, groups, base = geometry(bank)
    legacy = int(bank.off[-1])
    order = np.empty(offsets[-1], dtype="<u2")
    rows = np.empty(offsets[-1] - legacy, dtype=np.int64)
    for g in groups:
        lo, hi = offsets[g : g + 2]
        start = bank.rep_start[g]
        first = bank.address[bank.off[g] : bank.off[g + 1]] - start
        forbidden = excluded[cuts[g] : cuts[g + 1]] - native[g]
        order[lo:hi], extra = _sample(bank.formula[g], bank.native[g], first, forbidden, hi - lo)
        begin = base[g] - legacy
        rows[begin : begin + len(extra)] = start + extra
    require(np.all(np.diff(rows) > 0), "duplicate or unsorted physical addresses")
    # Independent cross-check using physical ordinals rather than rank compression.
    owners = np.searchsorted(native, excluded, side="right") - 1
    targets = bank.rep_start[owners] + excluded - native[owners]
    for reject in (targets, bank.address):
        hits = np.searchsorted(rows, reject)
        valid = hits < len(rows)
        require(not (rows[hits[valid]] == reject[valid]).any(), "foreign or repeated negative")
    return order, rows


def check_order(bank, order):
    offsets, groups, base = geometry(bank)
    require(order.dtype == np.dtype("<u2") and order.shape == (offsets[-1],), "invalid permutation layout")
    reference = np.arange(EPOCHS * fixed.K, dtype="<u2")
    for j, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        m = hi - lo
        k = bank.off[j + 1] - bank.off[j]
        require(
            np.array_equal(np.sort(order[lo:hi]), reference[:m]) and (order[lo : lo + k] < k).all(),
            "not a permutation with original prefix",
        )
    return offsets, groups, base
