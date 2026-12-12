"""Audit direct-only Structure draws against a literal uniform catalogue reconstruction."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

from casmi import usage
from scripts.discovery import fit_prior_exposure, rel_bank
from scripts.discovery.rotation_plan import require

EPOCHS, K = 24, 32
FIRST = b"casmi.isomer-support.uniform.v1/"
ROTATION = b"casmi.catalogue.disjoint.v1/"


def lottery(domain, formula):
    digest = hashlib.sha256(domain + formula.astype("<i2", copy=False).tobytes()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))


def literal(formula, start, stop, positives):
    """Expand actual representatives. No rank compression or shared training sampler."""
    require(
        start < stop and ((positives >= start) & (positives < stop)).all(),
        "foreign direct answer",
    )
    mask = np.ones(stop - start, bool)
    mask[positives - start] = False
    inventory = np.flatnonzero(mask)
    require(len(inventory) == stop - start - len(positives), "duplicate direct positive")
    if len(inventory) <= K:
        return np.broadcast_to(inventory + start, (EPOCHS, len(inventory)))
    first = np.sort(lottery(FIRST, formula).choice(inventory, size=K, replace=False))
    mask[first] = False
    sampler = lottery(ROTATION, formula)
    rest = sampler.choice(np.flatnonzero(mask), size=min(len(inventory) - K, (EPOCHS - 1) * K), replace=False)
    wheel = np.concatenate((first[sampler.permutation(K)], rest))
    result = np.resize(wheel, (EPOCHS, K))
    result[0] = first
    return result + start


def verify(bank, lex, donor, positives, draws):
    """This reconstruction takes no scoring-role answers or previous exclusion list."""
    names = np.argsort(lex)[bank.group[donor]]
    n = len(lex)
    count = np.bincount(names, minlength=n)
    seen = positives >= 0
    hits = np.bincount(names[seen], minlength=n)
    native = np.diff(bank.off)[lex]
    pop = np.where(count > 0, native - hits, 0)
    k = np.minimum(pop, K)
    off = np.r_[0, k.cumsum()]
    size = np.minimum(pop, EPOCHS * K)
    require(
        np.array_equal(draws.owners, bank.owners[donor])
        and np.array_equal(draws.groups, names)
        and np.array_equal(draws.off, off)
        and np.array_equal(draws.log_weight, np.log(np.maximum(pop, 1) / np.maximum(k, 1)).astype("<f4")),
        "wrong direct roster, composition budget or importance",
    )
    slots, maps = draws.slots, draws.maps
    require(
        slots.dtype == np.int32
        and slots.shape == (size.sum(),)
        and np.all((slots >= 0) & (slots < bank.off[-1]))
        and np.all(slots[1:] > slots[:-1])
        and np.array_equal(draws.family, np.argsort(lex)[np.searchsorted(bank.off, slots, side="right") - 1])
        and maps.dtype == np.int32
        and maps.shape == (EPOCHS, off[-1] + 1)
        and (maps[:, -1] == len(slots)).all()
        and ((maps[:, :-1] >= 0) & (maps[:, :-1] < len(slots))).all(),
        "invalid physical draw map or group",
    )
    by_group = np.argsort(names[seen])
    ids = positives[seen][by_group]
    cut = np.r_[0, hits.cumsum()]
    for g in np.flatnonzero(count):
        rep = lex[g]
        start, stop = bank.off[rep : rep + 2]
        expect = literal(bank.formula[rep], start, stop, ids[cut[g] : cut[g + 1]])
        actual = slots[maps[:, off[g] : off[g + 1]]]
        require(np.array_equal(actual, expect), f"different rotation for formula {g}")
    require(np.bincount(maps[:, :-1].ravel(), minlength=len(slots)).min(initial=1) > 0, "unused slot")
    return dict(
        owners=len(draws.owners),
        groups=int((count > 0).sum()),
        positives=int(hits.sum()),
        unique=int(size.sum()),
        comparisons=int(EPOCHS * (count @ k)),
        importance_groups=int((pop > K).sum()),
    )


def contact(draws, slots):
    """Only after checking the proposal, count direct impressions per FIT physical answer."""
    pos = np.searchsorted(draws.slots, slots).clip(max=len(draws.slots) - 1)
    seen = np.bincount(draws.maps[:, :-1].ravel(), minlength=len(draws.slots))
    require((seen <= EPOCHS).all(), "more than one candidate occurrence per pass")
    return np.where((slots >= 0) & (draws.slots[pos] == slots), seen[pos], 0)


def audit(pin):
    from scripts.discovery import fit_structure_bank

    bank, _ = rel_bank.open_bank()
    lex = np.unique(bank.formula, axis=0, return_index=True)[1]
    _, route, _ = fit_prior_exposure.assignments(bank, lex)
    slots = rel_bank.answers(bank)
    proof = fit_structure_bank.receipt(pin)
    report = []
    for i in (0, 1):
        donor = np.flatnonzero(route != i)
        draws = fit_structure_bank.read(i, pin)
        info = verify(bank, lex, donor, slots[donor], draws)
        signed = proof["draws"][i]
        require(
            signed["donor_slots"] == hashlib.sha256(slots[donor]).hexdigest()
            and signed["drawn"] == info["comparisons"],
            "wrong signed direct witness or comparison count",
        )
        times = contact(draws, slots)
        require(not times[donor].any(), "sampled a direct positive")
        n = np.bincount(bank.group[donor], minlength=len(lex))[bank.group]
        info.update(
            targets=int((times > 0).sum()),
            contacts=int(n @ times),
            comparisons_sha=hashlib.sha256(draws.maps).hexdigest(),
        )
        report.append(info)
        del draws
    require(
        [r["targets"] for r in report] == [7958, 7927]
        and sum(r["contacts"] for r in report) == 104348
        and sum(r["comparisons"] for r in report) == 54003408,
        "disagrees with pre-registered independent replay",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = audit(args.pin)
    print(json.dumps(dict(support=args.pin, report=report, usage=usage.process(), scope=scope.report())))
