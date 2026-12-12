"""Single registered transfer contrast for blind pairs. No fit, interpolation or threshold search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.molstore import MolStore, mol_cache
from scripts.discovery import frontier_ions as frontier
from scripts.discovery import ion_transfer as audit
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery import sibling
from scripts.discovery.ion_transfer_sources import checked_source
from scripts.v33 import ion_direction_score as adapter
from scripts.v33.blind_split import _sha

AUDIT_SHA = "9ef314da24b1d61209bfa9c6de631d36769c36d2bdb13ada711d6625ffc8ffc1"
ADAPTER_SHA = "b4e146ab2240f52165cb01d67bf3e945b728886e608fc980d1ab6a954e236dd0"


def votes(scorer, store, rows, spectra, query, index, valid):
    """Average only the eligible observations. No score, exclusion cause or labels."""
    n = len(query)
    require(len(rows) == n and n > 0, "missing graph rows")
    ids = np.flatnonzero(valid)
    ids = ids[np.argsort(index[ids], kind="stable")]
    left = np.searchsorted(index[ids], query)
    length = np.searchsorted(index[ids], query, "right") - left
    require((length > 0).all(), "no supported scan")
    start = np.cumsum(length) - length
    selected = ids[np.arange(length.sum()) + np.repeat(left - start, length)]
    require(np.array_equal(np.repeat(query, length), index[selected]), "wrong acquisition")
    x = scorer.score_pairs(store, np.repeat(rows, length, axis=0), spectra, selected)["local_query"]
    require(np.isfinite(x).all() and x.shape == selected.shape, "invalid ion margins")
    conflicts = (np.minimum.reduceat(x, start) < 0) & (np.maximum.reduceat(x, start) > 0)
    return np.add.reduceat(x, start) / length, length, conflicts


def geometry(store, rows):
    """Read the same experimental formula and attachment definitions as frontier_ions."""
    col = store._mapped
    equal = np.zeros(len(rows), bool)
    both = np.zeros(len(rows), bool)
    moved = np.zeros(len(rows), bool)
    clipped = np.zeros(len(rows), bool)
    for i, (a, b) in enumerate(rows):
        a, b = int(a), int(b)
        ra, ca = frontier.teacher_roots(frontier.stored_graph(col, a))
        rb, cb = frontier.teacher_roots(frontier.stored_graph(col, b))
        clipped[i] = ca or cb
        moved[i] = not clipped[i] and bool(ra & rb)
        outcome = frontier.compare(frontier.profile(col, a), frontier.profile(col, b))
        equal[i], both[i] = outcome["set1"], outcome["set2"]
    return {
        "clipped": clipped,
        "one_end": moved,
        "one_end_equal": moved & equal,
        "other_edit": ~(moved | clipped),
        "equal_one_cut": equal,
        "different_one_cut": ~equal,
        "equal_two_cut": both,
    }


def rank_auc(first, second):
    """P(ion favors the incumbent more on correct than incorrect incumbents), ties split."""
    if not len(first) or not len(second):
        return None
    sorted_second = np.sort(second)
    low = np.searchsorted(sorted_second, first)
    high = np.searchsorted(sorted_second, first, "right")
    return float((low + high).mean() / (2 * len(second)))


def readout(start, score, truth, prior, pairs, margins, weights, cells):
    """Grade score swaps on all original questions. Uninvolved keys retain every score."""
    require(np.isfinite(margins).all() and len(margins) == len(pairs), "missing vote")
    idx, a, b = pairs.T
    p, q = truth[a], truth[b]
    contested = p | q
    require(contested.sum() == len(np.unique(idx[contested])), "nonunique truth pair")
    flip = margins < 0

    def grade(swap):
        changed = policy.swapped(score, pairs, swap)
        rr = np.nan_to_num(grouped_rr(start, truth, changed), nan=0.0)
        untouched = ~np.isin(np.arange(len(prior)), idx[contested & swap])
        np.testing.assert_allclose(rr[untouched], prior[untouched], atol=1e-12, rtol=0)
        return rr

    new = grade(flip)
    reversed_rr = grade(np.ones(len(pairs), bool))
    potential = weights[idx] * (reversed_rr - prior)[idx] * contested
    require((potential[p] <= 1e-12).all() and (potential[q] >= -1e-12).all(), "wrong slot order")
    gain = potential * flip
    np.testing.assert_allclose(gain.sum(), weights @ (new - prior), atol=1e-12, rtol=0)

    def cell(keep):
        first, second = keep & p, keep & q
        cost, benefit = -float(potential[first].sum()), float(potential[second].sum())
        lost, recovered = -float(gain[first].sum()), float(gain[second].sum())
        return {
            "duels": int(keep.sum()),
            "flips": int((flip & keep).sum()),
            "defend": int(first.sum()),
            "recover": int(second.sum()),
            "wrong_flips": int((first & flip).sum()),
            "correct_flips": int((second & flip).sum()),
            "ties_with_truth": int((keep & contested & (margins == 0)).sum()),
            "at_risk": cost,
            "ceiling": benefit,
            "lost": lost,
            "recovered": recovered,
            "net": recovered - lost,
            "rank_auc": rank_auc(margins[first], margins[second]),
        }

    result = {"all": cell(np.ones(len(pairs), bool))}
    for name, selected in cells.items():
        result[name] = cell(selected)
    return new, result


def evaluate(current, state):
    old = json.loads(checked(audit.AUDIT, AUDIT_SHA).read_bytes())
    for filename, digest in old["sources"].items():
        checked_source(sibling(filename), digest)
    require(current == old["report"], "support changed")
    checked(Path(adapter.__file__), ADAPTER_SHA)
    require(current["steps"]["cache"]["second_truth"] > 0, "no identifiable comparison")
    d, selected, duels, weight, menu, score, truth, prior, generated, masked = state
    pairs = duels[selected]
    rows = d["rows"][selected]
    idx = pairs[:, 0]
    torch.set_num_threads(grant())
    store = MolStore(mol_cache())
    scorer = adapter.IonDirectionScorer.load()
    margin, size, conflicts = votes(scorer, store, rows, d["packed"], idx, d["query_index"], d["valid"])
    require(size.sum() == current["steps"]["cache"]["scans"], "wrong scan budget")
    cells = dict(
        member=~masked[idx],
        masked=masked[idx],
        catalogue=~generated[selected],
        generated=generated[selected],
        single=size == 1,
        multi=size > 1,
        multi_conflict=conflicts,
        **geometry(store, rows),
    )
    new, breakdown = readout(menu.start, score, truth, prior, pairs, margin, weight, cells)
    np.testing.assert_allclose(breakdown["all"]["ceiling"], current["steps"]["cache"]["oracle"])
    test = paired(
        d["family"],
        {"v13_C1C2": ~masked, "c3": masked, "v13_C3": masked},
        {"ion": new, "direct": prior},
        [("ion", "direct")],
        draws=4096,
    )
    # The historical v13-conditional mixture has a different masked roster and is out of scope.
    for group in [test["scores"], test["counts"], *test["contrasts"].values()]:
        group.pop("v13cond", None)
        group.pop("v13_C3")
    return {
        "study": _sha(Path(__file__)),
        "support": AUDIT_SHA,
        "adapter": ADAPTER_SHA,
        "trained": adapter.FIT_SHA,
        "checkpoint": "local_query",
        "paired": test,
        "breakdown": breakdown,
    }
