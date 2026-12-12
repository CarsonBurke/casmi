"""Training labels only. Locate authenticated donor contacts after pre-menu key removal."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.inverse.observed_search import ALIASES
from scripts.discovery import (
    fit_routes_menu,
    fit_routes_tail,
    fit_routes_target,
    fit_structure_issue,
    rel_bank,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit as source
from scripts.discovery.refit_model_data import require

TAIL = "4516970e2cf2a1675908acfde070468f3dfdc92cd0dff926558c61e30bf71b9c"
TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
ROOT = source.ROOT / "orders"
K = 128


@njit(cache=True, nogil=True)
def rank_supplied(positions, start, offset, values, pairs, truth, duplicates):
    """Use physical id to break exact price ties. Scan covered owners alone."""
    out = np.empty(len(pairs), np.int32)
    for p in range(len(pairs)):
        i, sid = pairs[p, 0], pairs[p, 1]
        base = start[positions[i]]
        a, b = offset[i], offset[i + 1]
        j = sid - base
        if j < 0 or a + j >= b or sid == truth[i]:
            raise ValueError("hidden or unaddressable donor")
        price = values[a + j]
        rank = 1
        for t in range(b - a):
            v = values[a + t]
            if v > price or (v == price and t < j):
                rank += 1
        if base <= truth[i] < base + b - a:
            t = truth[i] - base
            v = values[a + t]
            rank -= int(v > price or (v == price and t < j))
        for duplicate in duplicates:
            if base <= duplicate < base + b - a and duplicate != truth[i]:
                t = duplicate - base
                v = values[a + t]
                rank -= int(v > price or (v == price and t < j))
        out[p] = rank
    return out


@njit(cache=True, nogil=True)
def rank_measured(prefix, tail, pairs, hidden):
    """Raw frozen-price ordering with exact refill from the next issued slot."""
    out = np.zeros(len(pairs), np.int32)
    for t in range(len(pairs)):
        i, sid = pairs[t, 0], pairs[t, 1]
        if sid == hidden[i] or sid < 0:
            raise ValueError("ineligible parent")
        rank = 0
        for k in range(prefix.shape[1] + 1):
            candidate = prefix[i, k] if k < prefix.shape[1] else tail[i, 0]
            if candidate == hidden[i] or candidate < 0:
                continue
            rank += 1
            if candidate == sid:
                if rank <= prefix.shape[1]:
                    out[t] = rank
                break
    return out


def estimate(pin):
    m = source.load(pin)
    require(np.array_equal(m["source"], np.arange(source.N)), "incomplete FIT labels")
    pairs = m["pairs"]
    bank, layout = rel_bank.open_bank()
    truth = rel_bank.sids(bank, rel_bank.answers(bank))
    for original, second in ALIASES:
        truth[truth == second] = original
    prices = fit_structure_issue.tape()[0]
    conditional = rank_supplied(
        bank.group, bank.rep_start, layout.scores, prices, pairs, truth, ALIASES[:, 1]
    )
    del prices
    raw, extra = fit_routes_menu.load(source.RAW), fit_routes_tail.load(TAIL)
    target = fit_routes_target.load(TARGET)
    require(
        raw.sha256 == target.menu == extra.menu
        and np.array_equal(bank.owners, raw.owners)
        and np.array_equal(bank.owners, extra.owners)
        and np.array_equal(target.indexed, truth >= 0),
        "misaligned measurements",
    )
    inside = target.target < K
    require(np.array_equal(truth[inside], raw.sid[inside, target.target[inside]]), "foreign target alias")
    measured = rank_measured(raw.sid, extra.sid, pairs, truth)
    i = pairs[:, 0]
    require((conditional >= 1).all(), "invalid donor order")
    refill = inside & extra.valid[:, 0]
    replacement = refill[i] & (pairs[:, 1] == extra.sid[i, 0])
    require((measured[replacement] == K).all(), "missing refill")
    stats = {}
    for subset, keep in (("natural", ~target.indexed), ("synthetic", target.indexed)):
        scopes = {}
        for name, use in (
            ("full", conditional > 0),
            ("supplied", conditional <= K),
            ("raw", measured > 0),
            ("first16", (measured > 0) & (measured <= 16)),
        ):
            counts = np.bincount(i[use], minlength=source.N)
            available = keep & (counts > 0)
            scopes[name] = dict(
                owners=int(keep.sum()),
                contacts=int(counts[keep].sum()),
                any=int(available.sum()),
                multiple=int((keep & (counts > 1)).sum()),
                five=int((keep & (counts >= 5)).sum()),
                families=len(np.unique(target.family[available])),
                by_fold=np.bincount(target.folds[available], minlength=5)[1:].tolist(),
            )
        replaced = keep & (np.bincount(i[replacement], minlength=source.N) > 0)
        counts = np.bincount(i[measured > 0], minlength=source.N)
        scopes["refill"] = dict(
            eligible=int((keep & refill).sum()),
            contacts=int(replaced.sum()),
            only=int((replaced & (counts == 1)).sum()),
        )
        scopes["composition_control"] = dict(
            gained=int(
                (keep & (counts > 0) & (np.bincount(i[conditional <= K], minlength=source.N) == 0)).sum()
            ),
            lost=int(
                (keep & (counts == 0) & (np.bincount(i[conditional <= K], minlength=source.N) > 0)).sum()
            ),
        )
        print(subset, scopes, flush=True)
        stats[subset] = scopes
    return dict(supplied=conditional, measured=measured), stats


def issue(pin):
    require(not ROOT.exists(), "existing contact ranks")
    with usage.Scope() as scope:
        out, stats = estimate(pin)
    doc = dict(
        binding=source.binding(),
        contacts=pin,
        tail=TAIL,
        labels=TARGET,
        tape=source.fit_structure_issue_release.TAPE,
        code=grammar.digest(__file__),
        frozen_prices=True,
        stats=stats,
        scope=scope.report(),
        usage=usage.process(),
    )
    with TemporaryDirectory(dir=source.ROOT) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        data = root / "ranks.npz"
        np.savez(data, **out)
        grammar.stamp(root / "receipt.json", dict(doc, sha=grammar.digest(data)))
        root.rename(ROOT)
    print(doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("pin")
    issue(p.parse_args().pin)
