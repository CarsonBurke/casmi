"""How much could censoring change TRAIN reach and MRR@25 on the same owners?

These deterministic envelopes concern restoring rows to an already scored
slate. No claim about which rows are safe, refitting, or withheld owners.
"""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from casmi.metric import MAX_RANK, expected_rr, place
from scripts.v35.retrieved_grade import PAIRS


def bounds(start, target, arms, *, full_width, full_present):
    """Consume the same certified arrays as retrieved_grade.grade.

    Literal restoration takes original metric-key matches at face value.
    Canonical restoration trusts only certified labels. A missing answer
    could occur in any removed row, including on a literal miss. Width loss
    also includes aliases and disallowed rows, so this is an outer bound.

    Frozen comparisons keep existing representatives and their ordering and
    ties against the answer. Each omitted row can add at most one rival.
    Reranking allows arbitrary order on changed slates (e.g. a new maximum
    changes every peak-relative feature). Both retain all certified keys.
    Returned intervals are all-owner averages, with no uncertainty sampling.
    """
    start, y, raw, literal = map(np.asarray, (start, target, full_width, full_present))
    require(
        start.ndim == 1
        and start.dtype == np.int64
        and len(start) >= 2
        and start[0] == 0
        and (start[1:] >= start[:-1]).all(),
        "invalid slate offsets",
    )
    width = np.diff(start)
    require(
        y.shape == raw.shape == literal.shape == width.shape
        and y.dtype == raw.dtype == np.int64
        and literal.dtype == bool
        and ((y >= -1) & (y < width)).all()
        and (raw >= width).all(),
        "invalid support axes",
    )
    present = y >= 0
    removed = raw - width
    changed = removed > 0
    lost = literal & ~present
    require((~present | literal).all() and (~lost | changed).all(), "inconsistent literal support")
    possible = changed & ~present
    n = len(y)
    counts = dict(
        retained_complete=int((present & ~changed).sum()),
        retained_filtered=int((present & changed).sum()),
        literal_lost=int(lost.sum()),
        literal_miss_filtered=int((~literal & changed).sum()),
        literal_miss_complete=int((~literal & ~changed).sum()),
    )
    # A restored truth ranks no worse than the original row count. For
    # paired readers, absence earns zero in both arms and presence forces
    # this same floor in both. Even an unknown singleton cannot move a pair.
    floor = (raw <= MAX_RANK) / np.maximum(raw, 1)
    owner = np.repeat(np.arange(n), width)
    truth = start[:-1][present] + y[present]
    scores = {}
    for name, (logits, _) in arms.items():
        x = np.asarray(logits, dtype=float)
        require(x.shape == owner.shape and np.isfinite(x).all(), "invalid candidate scores")
        actual = np.full(n, -np.inf)
        actual[present] = x[truth]
        above, equal = place(x, actual[owner])
        better = np.bincount(owner[above], minlength=n)[present]
        tied = np.bincount(owner[equal], minlength=n)[present] - 1
        rr = expected_rr(better, tied)
        worst = expected_rr(better + removed[present], tied)
        scores[name] = (rr, worst)

    def interval(a, b=None):
        rr, worst = scores[a]
        if b is None:
            observed, low, high = rr, worst, rr
            any_low, any_high = floor[present], 1.0
            literal_low, literal_high = floor[lost].sum(), lost.sum()
            canonical_low, canonical_high = 0, possible.sum()
        else:
            other, other_worst = scores[b]
            observed, low, high = rr - other, worst - other, rr - other_worst
            any_low, any_high = floor[present] - 1, 1 - floor[present]
            literal_high = (1 - floor[lost]).sum()
            canonical_high = (1 - floor[possible]).sum()
            literal_low, canonical_low = -literal_high, -canonical_high

        def mean(lo, hi):
            return [float(lo / n), float(hi / n)]

        lo, hi = low.sum(), high.sum()
        free_lo = np.where(changed[present], any_low, observed).sum()
        free_hi = np.where(changed[present], any_high, observed).sum()
        return dict(
            certified=float(observed.sum() / n),
            frozen_rivals_only=mean(lo, hi),
            frozen_literal=mean(lo + literal_low, hi + literal_high),
            frozen_canonical=mean(lo + canonical_low, hi + canonical_high),
            rerank_literal=mean(free_lo + literal_low, free_hi + literal_high),
            rerank_canonical=mean(free_lo + canonical_low, free_hi + canonical_high),
        )

    pairs = (*PAIRS, ("full", "tied_within"))
    return dict(
        owners=n,
        counts=counts,
        reach=dict(
            certified=float(present.mean()),
            literal=float(literal.mean()),
            canonical=[float(present.mean()), float((present | possible).mean())],
        ),
        rr25={k: interval(k) for k in scores},
        paired_rr25={f"{a} - {b}": interval(a, b) for a, b in pairs if a in scores and b in scores},
    )
