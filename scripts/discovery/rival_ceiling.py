"""Answer-assisted ceilings and exact attribution of rank movements on a fixed menu.

These are retrospective statistics. No ordering, choice flag or owner-level signal
is returned by the aggregate read.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from casmi import metric
from casmi.eval.replay import require

GROUPS = ("same_same", "same_cross", "different_same", "different_cross", "unsupported_rival")
EPS = 1e-13


def formula_axis(index, vectors, group, slots, support):
    """Decode signed owner/formula addresses, retaining absent rows as unknown."""
    live = index >= 0
    require(
        index.shape == slots.shape == support.shape
        and index.ndim == 1
        and np.issubdtype(index.dtype, np.signedinteger)
        and support.dtype == bool
        and vectors.ndim == 2
        and vectors.shape == (len(group), 16)
        and np.issubdtype(vectors.dtype, np.integer)
        and (vectors >= 0).all()
        and vectors.any(1).all()
        and (index >= -1).all()
        and np.array_equal(np.unique(index[live]), np.arange(len(group)))
        and not (support & ~live).any()
        and np.array_equal(group[index[live]], slots[live]),
        "unbound or missing formula address",
    )
    _, ids = np.unique(vectors, axis=0, return_inverse=True)
    code = np.full(len(index), -1, dtype=np.int64)
    code[live] = ids.reshape(-1)[index[live]]
    return code


def literal(rank):
    """Deterministic paid credit, with 0 denoting an unavailable answer."""
    return ((rank > 0) & (rank <= metric.MAX_RANK)) / np.maximum(rank, 1)


@dataclass(frozen=True)
class Slate:
    owner: np.ndarray
    key: np.ndarray
    truth: np.ndarray
    formula: np.ndarray
    route: np.ndarray
    origin: np.ndarray
    start: np.ndarray
    row: np.ndarray
    present: np.ndarray

    @classmethod
    def make(cls, owner, key, truth, formula, route, origin):
        n = len(owner)
        require(
            n
            and owner.dtype.kind in "iu"
            and owner[0] == 0
            and all(v.shape == (n,) for v in (owner, key, truth, formula, route, origin))
            and np.isin(np.diff(owner.astype(np.int64)), (0, 1)).all()
            and truth.dtype == route.dtype == bool
            and formula.dtype.kind == "i"
            and (formula >= -1).all()
            and np.isin(origin, (0, 1, 2)).all()
            and key.dtype.kind in "UO"
            and not np.isin(key, ("", None)).any(),
            "invalid slate",
        )
        key = key.astype(str, copy=False)
        by_key = np.lexsort((key, owner))
        require(
            not ((np.diff(owner[by_key]) == 0) & (key[by_key[:-1]] == key[by_key[1:]])).any(),
            "duplicate metric key on slate",
        )
        start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
        count = np.add.reduceat(truth.astype(int), start)
        require((count <= 1).all(), "multiple answers")
        # Placeholder at each missing owner's own start cannot reach another slate.
        row = np.where(count, np.maximum.reduceat(np.where(truth, np.arange(n), 0), start), start)
        return cls(owner, key, truth, formula, route, origin, start, row, count.astype(bool))

    def count(self, flags):
        return np.add.reduceat(flags.astype(np.int64), self.start)

    def equal(self, values):
        return (values == values[self.row][self.owner]) & self.present[self.owner]


@dataclass(frozen=True)
class Rank:
    valid: np.ndarray
    eligible: np.ndarray
    above: np.ndarray
    tied: np.ndarray
    below: np.ndarray
    rr: np.ndarray
    first: np.ndarray
    paid: np.ndarray
    place: np.ndarray
    position: np.ndarray
    head: np.ndarray
    literal: np.ndarray

    def within(self, s, mask):
        """Delete all rivals outside the condition. Keep unsupported answers at zero."""
        return self.eligible * metric.expected_rr(s.count(self.above & mask), s.count(self.tied & mask))


def rank(s, score):
    require(
        score.shape == s.owner.shape and score.dtype.kind == "f" and not np.isinf(score).any(),
        "invalid logits",
    )
    valid = np.isfinite(score)
    eligible = s.present & valid[s.row]
    rivals = eligible[s.owner] & valid & ~s.truth
    above, tied = metric.place(score, score[s.row][s.owner])
    above &= rivals
    tied &= rivals
    below = rivals & ~(above | tied)
    b, t = s.count(above), s.count(tied)
    rr = metric.expected_rr(b, t) * eligible
    first = (eligible & (b == 0)) / (1 + t)
    paid = eligible * np.clip((metric.MAX_RANK - b) / (1 + t), 0, 1)
    order = np.lexsort((s.key, -np.where(valid, score, -np.inf), s.owner))
    head = np.where(valid[order[s.start]], order[s.start], -1)
    place = np.zeros(len(score), dtype=int)
    place[order] = 1 + np.arange(len(score)) - s.start[s.owner]
    place[~valid] = 0
    position = np.where(eligible, place[s.row], 0)
    return Rank(
        valid, eligible, above, tied, below, rr, first, paid, place, position, head, literal(position)
    )


def drift(s, old, selected):
    """Count unordered pairs by contingency without enumerating the Cartesian square."""
    require(old.shape == s.owner.shape and (old >= 0).all(), "invalid old formula")
    rows = selected[s.owner]
    known = rows & (s.formula >= 0)

    def pairs(use, *columns):
        _, counts = np.unique(np.column_stack((s.owner, *columns))[use], axis=0, return_counts=True)
        return int(counts @ (counts - 1) // 2)

    total = pairs(rows)
    compare = pairs(known)
    both = pairs(known, old, s.formula)
    rival = known & ~s.truth & s.present[s.owner] & (s.formula[s.row][s.owner] >= 0)
    matched, before = s.equal(s.formula), s.equal(old)
    return dict(
        slots=int(rows.sum()),
        unknown_slots=int((rows & ~known).sum()),
        unknown_answers=int((rows & ~known & s.truth).sum()),
        pairs=total,
        unknown_pairs=total - compare,
        same_both=both,
        same_old_only=pairs(known, old) - both,
        same_signed_only=pairs(known, s.formula) - both,
        answer_rivals=int((rows & ~s.truth & s.present[s.owner]).sum()),
        known_answer_rivals=int(rival.sum()),
        answer_rivals_same_old_only=int((rival & before & ~matched).sum()),
        answer_rivals_same_signed_only=int((rival & ~before & matched).sum()),
    )


def shapley(before, after):
    """RR movement by rival group, conditional on each group's better and tied counts.

    The partial coalition uses post-change counts for its members and pre-change
    counts for everyone else. Each replacement order receives equal weight.
    """
    require(
        before.shape == after.shape
        and before.ndim == 3
        and before.shape[0] == 2
        and 1 <= before.shape[2] <= 8
        and before.dtype.kind == after.dtype.kind == "i"
        and (before >= 0).all()
        and (after >= 0).all(),
        "invalid group counts",
    )
    g = before.shape[2]
    bits = 1 << np.arange(g)
    partitions = np.arange(1 << g)
    members = (partitions[:, None] & bits) != 0
    size = members.sum(axis=1)
    weights = np.array([1 / (g * comb(g - 1, k)) for k in range(g)])
    # 32 coalitions × 839 owners. Avoid materializing 120 full permutations.
    counts = before.sum(axis=2, keepdims=True) + (after - before) @ members.T
    value = metric.expected_rr(*counts)
    credit = np.empty(before.shape[1:], dtype=float)
    for i, bit in enumerate(bits):
        without = partitions[~members[:, i]]
        credit[:, i] = (value[:, without + bit] - value[:, without]) @ weights[size[without]]
    np.testing.assert_allclose(credit.sum(1), value[:, -1] - value[:, 0], rtol=0, atol=1e-13)
    return credit


def decompose(s, d, w, source):
    """Two independent views, each grouping by composition and one source axis."""
    require(d.valid.all() and not (w.valid & (s.formula < 0)).any(), "unidentified supported reversal")
    group = 2 * ~s.equal(s.formula) + (~s.equal(source)).astype(np.int64)
    group[~w.valid] = len(GROUPS) - 1
    both = w.eligible[s.owner]

    def bins(flags):
        return np.column_stack([s.count(flags & both & (group == g)) for g in range(len(GROUPS))])

    def counts(r):
        return np.stack((bins(r.above), bins(r.tied)))

    values = shapley(counts(d), counts(w))
    delta = np.c_[values, -d.rr * ~w.eligible]
    np.testing.assert_allclose(delta.sum(1), w.rr - d.rr, rtol=0, atol=1e-13)
    return dict(zip((*GROUPS, "unsupported_answer"), delta.T, strict=True)), dict(
        gained=bins(d.above & w.below),
        lost=bins(d.below & w.above),
        tie_change=bins(d.tied ^ w.tied),
    )


def exchanges(s, d, w):
    """Best paid RR from moving up once over an explicitly reversed rival."""
    require(d.valid.all(), "transpositions require full Direct")
    reversal = d.above & w.below

    def gain(extra):
        first = np.minimum.reduceat(np.where(reversal & extra, d.place, len(d.place) + 1), s.start)
        return literal(np.minimum(first, d.position)) - d.literal

    same = s.equal(s.formula) & (s.formula >= 0)
    origin = s.equal(s.origin)
    route = s.equal(s.route)
    transposition = gain(True)
    adjacent = gain(d.place == d.position[s.owner] - 1)
    require((transposition >= adjacent).all() and (adjacent >= 0).all(), "invalid exchange")
    return dict(
        intact_literal=np.maximum(0, w.literal - d.literal),
        head_only=(w.position == 1) * (1 - d.literal),
        adjacent=adjacent,
        one_swap=transposition,
        same_formula=gain(same),
        different_formula=gain(~same),
        same_route=gain(route),
        cross_route=gain(~route),
        same_formula_same_route=gain(same & route),
        same_formula_cross_route=gain(same & ~route),
        same_origin=gain(origin),
        cross_origin=gain(~origin),
        same_formula_same_origin=gain(same & origin),
        same_formula_cross_origin=gain(same & ~origin),
    )


def head_conflicts(s, d, w):
    """Partition literal head conflicts using leader descriptors, without truth."""
    live = (d.head >= 0) & (w.head >= 0)
    changed = live & (d.head != w.head)
    old, new = np.maximum(d.head, 0), np.maximum(w.head, 0)
    known = (s.formula[old] >= 0) & (s.formula[new] >= 0)
    same = s.formula[old] == s.formula[new]
    masks = {"all": changed, "unknown_formula": changed & ~known}
    for label, source in (("route", s.route), ("origin", s.origin)):
        equal = source[old] == source[new]
        for match, formula in (("same", same), ("different", ~same)):
            for side, rel in (("same", equal), ("cross", ~equal)):
                masks[f"{match}_{side}_{label}"] = changed & known & formula & rel
        # Direction matters, particularly when the new head has writer-only provenance.
        for a in np.unique(source):
            for b in np.unique(source):
                masks[f"{label}/{int(a)}_to_{int(b)}"] = changed & (source[old] == a) & (source[new] == b)
    return masks


def effects(s, ranks, arm):
    d, w = ranks["D"], ranks[arm]
    other = ranks[{"F": "N", "N": "F"}[arm]]
    p = ranks["P"]
    delta = w.rr - d.rr
    gain, loss = np.maximum(0, delta), np.maximum(0, -delta)
    expected = dict(
        gain=gain,
        loss=loss,
        beyond_other=np.maximum(0, w.rr - np.maximum(d.rr, other.rr)),
        beyond_prior=np.maximum(0, w.rr - np.maximum(d.rr, p.rr)),
        beyond_other_and_prior=np.maximum(0, w.rr - np.maximum.reduce([d.rr, other.rr, p.rr])),
        beyond_readers=np.maximum(0, w.rr - np.maximum.reduce([ranks[k].rr for k in ("D", "J", "DN", "DF")])),
        union_gain=np.maximum(gain, other.rr - d.rr),
        matched_gain=np.maximum(0, w.rr - ranks["matched"].rr),
        matched_loss=np.maximum(0, ranks["matched"].rr - w.rr),
    )
    gains, losses = delta > EPS, delta < -EPS
    crossed = s.count(d.above & w.below)
    first = (w.position == 1) & (d.position != 1)
    spoiled = (d.position == 1) & (w.position != 1)
    buckets = dict(
        from_two=gains & (d.position == 2),
        from_three_to_five=gains & (d.position >= 3) & (d.position <= 5),
        from_six_to_paid=gains & (d.position >= 6) & (d.position <= metric.MAX_RANK),
        from_unpaid=gains & (d.position > metric.MAX_RANK),
        from_literal_first=gains & (d.position == 1),
        no_reversals=gains & (crossed == 0),
        one_reversal=gains & (crossed == 1),
        many_reversals=gains & (crossed >= 2),
        first_rescue=first,
        first_from_two=first & (d.position == 2),
        first_from_three_plus=first & (d.position >= 3),
        first_spoil=spoiled,
        first_prior_agrees=first & (p.position == 1),
        first_other_agrees=first & (other.position == 1),
        first_exclusive=first & (p.position != 1) & (other.position != 1),
        first_all_readers_miss=first
        & np.logical_and.reduce([ranks[k].position != 1 for k in ("J", "DN", "DF")]),
        gains_other_worse=gains & (other.rr < d.rr - EPS),
        losses_other_better=losses & (other.rr > d.rr + EPS),
        unavailable_answer=d.eligible & ~w.eligible,
    )
    return dict(
        expected=expected,
        exchanges=exchanges(s, d, w),
        buckets=buckets,
        heads=head_conflicts(s, d, w),
        route=decompose(s, d, w, s.route),
        origin=decompose(s, d, w, s.origin),
    )


def summarize(ranks, arm, e, weights):
    """Report owner counts and per-scope contributions, including conditional denominators."""
    d, w = ranks["D"], ranks[arm]
    delta = w.rr - d.rr
    gain, loss = e["expected"]["gain"], e["expected"]["loss"]
    use = weights > 0
    require(np.isclose(weights.sum(), 1) and (weights >= 0).all(), "invalid scope weights")

    def count(flags):
        return int((flags & use).sum())

    def mean(v):
        return float(weights @ v)

    def pair_count(x):
        return int(x[use].sum())

    def condition(mask):
        mass = mean(mask)
        gained, lost = mean(mask * gain), mean(mask * loss)
        return dict(
            n=count(mask),
            mass=mass,
            gain=gained,
            loss=lost,
            conditional_gain=gained / mass if mass else None,
            conditional_loss=lost / mass if mass else None,
            wins=count(mask & (delta > EPS)),
            losses=count(mask & (delta < -EPS)),
            first_win=count(mask & (w.position == 1) & (d.position != 1)),
            first_loss=count(mask & (d.position == 1) & (w.position != 1)),
        )

    capture = {}
    for name in ("J", "DN", "DF"):
        reader = ranks[name]
        change = reader.rr - d.rr
        capture[name] = dict(
            overlap=mean(np.clip(change, 0, gain)),
            missed=mean(gain - np.clip(change, 0, gain)),
            harm_on_wins=mean((gain > EPS) * np.maximum(0, -change)),
            extra_on_wins=mean((gain > EPS) * np.maximum(0, change - gain)),
            overlap_count=count((gain > EPS) & (change > EPS)),
            harm_on_wins_count=count((gain > EPS) & (change < -EPS)),
            first_preserved=count((reader.position == 1) & e["buckets"]["first_rescue"]),
            first_on_spoils=count((reader.position == 1) & e["buckets"]["first_spoil"]),
        )
    groups = {}
    for view in ("route", "origin"):
        credit, events = e[view]
        groups[view] = {}
        for i, (k, v) in enumerate(credit.items()):
            groups[view][k] = dict(
                net=mean(v),
                on_wins=mean((gain > EPS) * v),
                on_losses=mean((loss > EPS) * v),
                on_equal=mean((np.abs(delta) <= EPS) * v),
                **({key: pair_count(x[:, i]) for key, x in events.items()} if i < len(GROUPS) else {}),
            )
    return dict(
        **condition(use),
        delta=mean(delta),
        oracle=mean(d.rr + gain),
        loss_per_gain=mean(loss) / mean(gain) if mean(gain) > EPS else None,
        expected={k: mean(v) for k, v in e["expected"].items()},
        first_saved=mean(np.maximum(0, w.first - d.first)),
        first_spoiled=mean(np.maximum(0, d.first - w.first)),
        paid_saved=mean(np.maximum(0, w.paid - d.paid)),
        paid_spoiled=mean(np.maximum(0, d.paid - w.paid)),
        adjacent_and_jump={k: dict(gain=mean(v), n=count(v > EPS)) for k, v in e["exchanges"].items()},
        capture=capture,
        by_rival=groups,
        by_opposition={k: condition(v) for k, v in e["buckets"].items() if count(v)},
        by_heads={k: condition(v) for k, v in e["heads"].items() if k == "all" or count(v)},
    )
