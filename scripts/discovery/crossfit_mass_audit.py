"""Independent FIT-only reconstruction of the full competitor proposal."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    crossfit_mass_bank,
    fit_projection,
    fit_structure_issue,
    isomer_support_issue,
    rel_bank,
    rotation_plan,
)
from scripts.discovery.refit_model_data import require

TAIL = b"casmi.crossfit-mass.uniform.tail.v1/"
TURN = b"casmi.crossfit-mass.strata.v1/"
CUTS = (0, 1, 2, 4, 7, 11, 16, 23, 31)
K, EPOCHS = 32, 24


def lottery(key):
    state = int.from_bytes(hashlib.sha256(key).digest(), "little")
    return np.random.Generator(np.random.PCG64(state))


def literal(formula, slots):
    """Select directly from the eligible slots, then index cyclically without resizing."""
    n = len(slots)
    if n <= K:
        return np.broadcast_to(slots, (EPOCHS, n))
    rng = lottery(TAIL + np.asarray(formula, dtype="<i2").tobytes())
    positions = rng.choice(slots, size=min(n, EPOCHS * K), replace=False)
    return positions[np.arange(EPOCHS * K).reshape(EPOCHS, K) % n]


@njit(cache=True)
def boundary(tape, offsets, starts, eligible, selected):
    """First offending row. Ordered prefix and exact inclusive cutoff suffice for equality."""
    for i in range(len(selected)):
        first = starts[i]
        lo, hi = offsets[i], offsets[i + 1]
        n = 0
        last = -1
        score = np.inf
        for j in range(selected.shape[1]):
            slot = selected[i, j]
            if slot == -1:
                continue
            if n != j or slot < first or slot >= first + (hi - lo) or not eligible[slot]:
                return i
            value = tape[lo + slot - first]
            if not np.isfinite(value) or value > score or (value == score and slot <= last):
                return i
            last = slot
            score = value
            n += 1
        above = 0
        available = 0
        for j in range(hi - lo):
            value = tape[lo + j]
            if not np.isfinite(value):
                return i
            if eligible[first + j]:
                available += 1
                if value > score or (value == score and first + j <= last):
                    above += 1
        if above != n or n != min(selected.shape[1], available):
            return i
    return -1


def overlaps(table):
    """Hypergeometric counts realized by the actual schedule, one bit per candidate."""
    population = table.population[table.groups]
    live = population > K
    active = np.zeros(len(table.slots) + 1, dtype=bool)
    hist = {h: np.zeros(K + 1, np.int64) for h in (8, 31)}
    for draw in table.maps[:, :-1]:
        active[draw] = True
        repeated = active[table.prefix]
        for h in hist:
            k = K - repeated[:, :h].sum(1)[live]
            require(np.all((k >= K - h) & (k <= population[live] - h)), "invalid residual sample")
            hist[h] += np.bincount(k, minlength=K + 1)
        active[draw] = False
    return {h: {int(k): int(v[k]) for k in np.flatnonzero(v)} for h, v in hist.items()}


def verify(bank, targets, table):
    positions = targets[targets >= 0]
    allowed = np.ones(bank.off[-1], dtype=bool)
    allowed[positions] = False
    lex = np.unique(bank.formula, axis=0, return_index=True)[1]
    groups = np.argsort(lex)[bank.group]
    n = np.diff(bank.off)[lex] - np.bincount(groups[targets >= 0], minlength=len(lex))
    off = np.r_[0, np.minimum(n, K).cumsum()]
    ids = table.slots
    require(
        np.array_equal(table.owners, bank.owners)
        and np.array_equal(table.population, n)
        and np.array_equal(table.groups, groups)
        and np.array_equal(table.off, off)
        and ((ids >= 0) & (ids < len(allowed))).all()
        and np.all(np.diff(ids) > 0)
        and allowed.sum() + len(positions) == len(allowed)
        and allowed[ids].all()
        and table.maps.shape == (EPOCHS, off[-1] + 1)
        and (table.maps[:, -1] == len(ids)).all()
        and ((table.maps[:, :-1] >= 0) & (table.maps[:, :-1] < len(ids))).all()
        and table.prefix.shape == (len(groups), CUTS[-1])
        and np.all((table.prefix >= 0) & (table.prefix <= len(ids))),
        "wrong inventory, exposure or padding",
    )
    for j, g in enumerate(lex):
        lo, hi = bank.off[g : g + 2]
        actual = ids[table.maps[:, off[j] : off[j + 1]]]
        expected = literal(bank.formula[g], np.flatnonzero(allowed[lo:hi]) + lo)
        require(np.array_equal(actual, expected), f"different physical positions at formula {g}")
    seen = np.zeros(len(ids) + 1, dtype=bool)
    seen[table.maps[:, :-1]] = True
    raw = int(seen.sum())
    seen[table.prefix] = True
    require(seen[:-1].all() and raw == np.minimum(n, EPOCHS * K).sum(), "wrong cache membership")
    # Reconstruct each active stratum length using observed rank availability.
    present = table.prefix < len(ids)
    lengths = np.column_stack([present[:, a:b].sum(1) for a, b in zip(CUTS[:-1], CUTS[1:], strict=True)])
    require(
        np.array_equal(present, np.arange(CUTS[-1]) < np.minimum(CUTS[-1], n[groups, None]))
        and np.array_equal(table.turn, lottery(TURN).integers(np.maximum(lengths, 1)))
        and np.diff(CUTS).max() <= EPOCHS,
        "invalid prefix length, starting phase or coverage",
    )
    stats = dict(
        eligible=int(n.sum()),
        uniform=raw,
        union=len(ids),
        comparisons=EPOCHS * int(np.diff(off)[groups].sum()),
        prefix=int(present.sum()),
        exact=int(present[:, :8].sum()),
        exhaustive=int((n[groups] <= K).sum()),
    )
    return allowed, stats


def run(pin):
    header = crossfit_mass_bank.receipt(pin)
    spec = header["contract"]
    require(
        spec["role"] == fit_projection.RECEIPT_SHA
        and spec["epochs"] == EPOCHS
        and tuple(spec["ranks"]) == CUTS
        and spec["domains"] == [TAIL.decode(), TURN.decode()]
        and len({TAIL, TURN, isomer_support_issue.PROTOCOL, rotation_plan.DOMAIN}) == 4,
        "different proposal policy",
    )
    table = crossfit_mass_bank.read(pin)
    bank, layout = rel_bank.open_bank()
    targets = rel_bank.answers(bank)
    allowed, stats = verify(bank, targets, table)
    require(header["stats"] == dict(stats, fallback=0), "changed draw counts or censored rows")
    tape, proof = fit_structure_issue.tape()
    require(proof["fit"] == spec["search"] and len(tape) == layout.scores[-1], "wrong ancestor prices")
    selected = np.r_[table.slots, np.int32(-1)][table.prefix]
    bad = boundary(tape, layout.scores, bank.off[bank.group], allowed, selected)
    require(bad < 0, f"wrong first eligible physical positions at row {bad}")
    del tape
    return dict(stats, overlap_k=overlaps(table), prices=int(layout.scores[-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.pin)
    print(
        json.dumps(
            dict(pin=args.pin, report=report, usage=usage.process(), scope=scope.report()), allow_nan=False
        )
    )
