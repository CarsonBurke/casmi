"""Measure the independent contributions of class and formula normalizers under deletion."""

from __future__ import annotations

import numpy as np

from casmi.inverse import conditional_innovation_price as native
from casmi.inverse import support_innovation
from casmi.inverse import trajectory_contrast_classes as classes
from scripts.discovery.refit_model_data import require

CUTOFFS = (64, 96, 120, 127)


def verify(groups, base, delta, labels, score):
    axis = support_innovation.Support(groups, labels)
    ix = axis.cells
    true = base[ix] + delta[ix]

    def error(a, b):
        return float(np.abs(a - b).max(initial=0))

    logz = axis.support.normalizer
    mass = error(logz(score[ix]), logz(base[ix]))
    odds = error(score[ix] - logz(score[ix]), true - logz(true))
    singleton = axis.support.length == 1
    where = axis.support.start[singleton]
    require(
        mass < 1e-10
        and odds < 1e-10
        and np.array_equal(base[ix][where], score[ix][where])
        and np.isfinite(score).all()
        and not score[groups < 0].any(),
        "incorrect local transfer",
    )
    return dict(mass=mass, odds=odds, classes=len(singleton), singles=int(singleton.sum()))


def measure(before, after, keep, labels):
    valid = keep.any(1)

    def order(x):
        z = np.where(keep, -x, np.inf)
        return np.argsort(z, axis=1, kind="stable")

    original, new = order(before), order(after)
    i = np.arange(len(new))
    a, b = original[:, 0], new[:, 0]
    shift = after - before
    before25 = np.argsort(original, axis=1) < 25
    after25 = np.argsort(new, axis=1) < 25
    changed = (a != b) & valid
    moved = np.any((before25 != after25) & keep, axis=1)
    same = changed & (labels[i, a] == labels[i, b])
    require(
        np.all(abs(after[i[same], a[same]] - after[i[same], b[same]]) < 1e-10),
        "within-class winner changed materially",
    )
    displacement = abs(shift[i[valid], a[valid]])
    return dict(
        changed=int(changed.sum()),
        ordered_ties=int(same.sum()),
        changed25=int(moved.sum()),
        moved25=int((before25 & ~after25 & keep).sum()),
        affected=int((displacement > 1e-10).sum()),
        leader_abs=float(displacement.mean()),
        leader_max=float(displacement.max(initial=0)),
        max=float(abs(shift[keep]).max(initial=0)),
    )


def evaluate(m, increment, coeff, base, delta, labels, score, *, widths=CUTOFFS):
    """Deletion affects b through formula normalization and d through its narrower partition.

    The two displacements commute because every class belongs to one formula.
    Comparing all decisions among the same surviving offers separates these
    effects from simply removing a winner.
    """
    n, k = m.valid.shape
    require(
        m.valid.any() and all(0 < x < k for x in widths) and labels.shape == score.shape == (n, k),
        "invalid truncation",
    )
    rank = np.lexsort((m.positions, np.where(m.valid, -m.scores, np.inf)), axis=1).argsort(1)
    winner = np.where(m.valid, score, -np.inf).argmax(1)
    active = m.valid.any(1)
    i = np.arange(n)
    result = {}
    for stop in widths:
        keep = m.valid & (rank < stop)
        removed = m.valid & ~keep
        g = np.where(keep, m.groups, -1)
        c = np.where(keep, labels, -1)
        fixed = np.where(keep, score, 0.0)
        held = np.where(keep, base, 0.0)
        change = np.where(keep, delta, 0.0)
        # The primary shifts and marks are independent of other offered molecules.
        # Re-evaluate only the two normalizers using their actual retained inputs.
        b = native.price(g, m.weighted, m.scores, increment, coeff)
        class_only = classes.restore(held, change, c)
        full = classes.restore(b, change, c)
        formula_only = fixed + (b - held)
        expected = class_only + (b - held)
        gap = float(abs(full - expected).max(initial=0))
        require(gap < 1e-10, "crossed class and formula effects")
        axis = support_innovation.Support(g, c)
        ix = axis.cells
        x = full[ix] - fixed[ix]
        spread = float(
            abs(np.maximum.reduceat(x, axis.support.start) - np.minimum.reduceat(x, axis.support.start)).max(
                initial=0
            )
        )
        require(spread < 1e-10, "changed odds between retained classmates")
        old = np.where(keep, fixed, -np.inf).argmax(1)
        peer = removed & (labels == labels[i, old, None])
        result[str(stop)] = dict(
            owners=int(active.sum()),
            any_removed=int(removed.any(1).sum()),
            dropped_winner=int(removed[i, winner].sum()),
            leader_lost_peer=int(peer.any(1).sum()),
            affected_slots=int(removed.sum()),
            displacement_error=gap,
            odds_error=spread,
            only_class=measure(fixed, class_only, keep, labels),
            only_formula=measure(fixed, formula_only, keep, labels),
            both=measure(fixed, full, keep, labels),
        )
    return result
