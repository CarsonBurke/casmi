"""Literal fixtures and independent enumeration for paired writer ceilings."""

from itertools import permutations
from math import factorial

import numpy as np
import pytest

from casmi import metric
from scripts.discovery import rival_ceiling as rc


def slate(owner, truth, formula=None, route=None, origin=None, key=None):
    size = len(owner)
    return rc.Slate.make(
        np.array(owner),
        np.array(key) if key is not None else np.arange(size).astype(str),
        np.isin(np.arange(size), truth),
        np.array(formula) if formula is not None else np.ones(size, int),
        np.array(route, bool) if route is not None else np.zeros(size, bool),
        np.array(origin) if origin is not None else np.zeros(size, int),
    )


def rank(s, scores):
    return rc.rank(s, np.array(scores, float))


def test_rank_handles_absent_unsupported_and_unscored_rivals():
    s = slate([0, 0, 0, 1, 1, 2, 2, 3, 3], [2, 5, 7], key=["C", "A", "B", "D", "X", "B", "D", "Y", "X"])
    scores = np.array([np.nan, 3, 3, 1, 0, np.nan, np.nan, -500, -499.999])
    r = rc.rank(s, scores)
    np.testing.assert_array_equal(r.rr, np.nan_to_num(metric.grouped_rr(s.start, s.truth, scores)))
    np.testing.assert_allclose(r.rr, [0.75, 0, 0, 0.75])
    np.testing.assert_allclose(r.literal, [0.5, 0, 0, 0.5])
    np.testing.assert_array_equal(r.head, [1, 3, -1, 8])
    np.testing.assert_array_equal(r.position, [2, 0, 0, 2])
    np.testing.assert_array_equal(r.place, [0, 1, 2, 1, 2, 0, 0, 2, 1])


def test_unsound_axes_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        slate([0, 0], [1], key=["AAA", "AAA"])
    with pytest.raises(ValueError, match="multiple"):
        slate([0, 0], [0, 1])
    with pytest.raises(ValueError, match="invalid"):
        slate([0, 2], [0])
    with pytest.raises(ValueError, match="invalid"):
        slate([0, 1], [0], key=["X", ""])
    with pytest.raises(ValueError, match="logits"):
        rank(slate([0, 1], [0]), [1, np.inf])


def test_true_signed_formula_assignment_and_dropouts():
    vectors = np.eye(16, dtype=np.int16)[[0, 1, 0]]
    i = np.array([2, 2, -1, 0, 1])
    group, slots = np.array([17, 17, 4]), np.array([4, 4, 4, 17, 17])
    raw = rc.formula_axis(i, vectors, group, slots, i >= 0)
    assert raw[0] == raw[1] == raw[3] != raw[4] and raw[2] == -1
    with pytest.raises(ValueError, match="formula"):
        rc.formula_axis(i, vectors, group, slots, np.ones(len(i), bool))
    with pytest.raises(ValueError, match="formula"):
        rc.formula_axis(i, vectors, group, slots[::-1], i >= 0)
    with pytest.raises(ValueError, match="formula"):
        rc.formula_axis(i, np.zeros_like(vectors), group, slots, i >= 0)


def test_pairs_ignore_unknowns_and_do_not_mix_same_formula_across_owners():
    s = slate([0, 0, 0, 0, 1, 1], [0, 5], formula=[2, 2, 3, -1, 2, -1])
    old = np.array([0, 1, 0, 0, 0, 1])
    x = rc.drift(s, old, np.array([True, True]))
    assert x == dict(
        slots=6,
        unknown_slots=2,
        unknown_answers=1,
        pairs=7,
        unknown_pairs=4,
        same_both=0,
        same_old_only=1,
        same_signed_only=1,
        answer_rivals=4,
        known_answer_rivals=2,
        answer_rivals_same_old_only=1,
        answer_rivals_same_signed_only=1,
    )
    assert rc.drift(s, old, np.array([False, True]))["pairs"] == 1


def test_shapley_equals_literal_permutation_average_at_cutoff():
    rng = np.random.default_rng(486)
    before = rng.integers(0, 10, size=(2, 13, 5))
    after = rng.integers(0, 10, size=(2, 13, 5))
    actual = rc.shapley(before, after)

    def credit(counts):
        return np.array(
            [
                sum(1 / k for k in range(int(better) + 1, min(int(better + tied) + 1, 25) + 1))
                / (int(tied) + 1)
                for better, tied in counts.sum(2).T
            ]
        )

    expected = np.zeros_like(actual)
    for order in permutations(range(5)):
        counts = before.copy()
        v = credit(counts)
        for j in order:
            counts[:, :, j] = after[:, :, j]
            new = credit(counts)
            expected[:, j] += new - v
            v = new
    np.testing.assert_allclose(actual, expected / factorial(5), rtol=0, atol=1e-15)


def test_equal_rank_can_contain_reversible_rivals():
    s = slate([0, 0, 0], [0], formula=[2, 2, 3], route=[1, 0, 1], origin=[2, 1, 2])
    d, w = rank(s, [2, 3, 1]), rank(s, [2, 1, 3])
    credit, events = rc.decompose(s, d, w, s.route)
    assert d.rr == w.rr and events["gained"][0, 1] == events["lost"][0, 2] == 1
    np.testing.assert_allclose(credit["same_cross"], [1 / 3])
    np.testing.assert_allclose(credit["different_same"], [-1 / 3])
    operators = rc.exchanges(s, d, w)
    assert operators["intact_literal"] == operators["head_only"] == 0
    assert operators["one_swap"] == operators["same_formula_cross_route"] == operators["adjacent"] == 0.5


def test_redacted_rivals_and_targets_not_strict_reversals():
    s = slate([0, 0, 1, 1, 2, 2], [0, 2, 4], formula=[1, -1, -1, 2, 3, 3])
    d, w = rank(s, [2, 3, 1, 2, 1, 1]), rank(s, [2, np.nan, np.nan, 1, 2, 1])
    credit, events = rc.decompose(s, d, w, s.route)
    np.testing.assert_allclose(credit["unsupported_rival"], [0.5, 0, 0])
    np.testing.assert_allclose(credit["unsupported_answer"], [0, -0.5, 0])
    np.testing.assert_allclose(credit["same_same"], [0, 0, 0.25])
    assert events["tie_change"].sum() == 1 and events["gained"].sum() == 0
    assert rc.exchanges(s, d, w)["one_swap"].sum() == 0
    with pytest.raises(ValueError, match="unidentified"):
        rc.decompose(s, d, d, s.origin)


def test_one_swap_includes_exactly_26_to_25_and_skips_27_to_26():
    s = slate([0] * 27 + [1] * 27, [25, 53])
    values = np.tile(np.arange(27)[::-1], 2)
    altered = values.copy()
    altered[[24, 25, 52, 53]] = values[[25, 24, 53, 52]]
    d, w = rank(s, values), rank(s, altered)
    for key in ("adjacent", "one_swap", "intact_literal"):
        np.testing.assert_allclose(rc.exchanges(s, d, w)[key], [0.04, 0])


def test_exact_swap_ceiling_matches_target_via_any_single_reversed_pair():
    rng = np.random.default_rng(1)
    size = 37
    for _ in range(15):
        s = slate([0] * size, [int(rng.integers(size))])
        a, b = rng.permutation(size), rng.permutation(size)
        d, w = rank(s, a), rank(s, b)
        gains = rc.exchanges(s, d, w)
        ordered = np.argsort(-a)

        def credit(lst, truth=s.truth):
            pos = int(np.flatnonzero(truth[lst])[0]) + 1
            return 1 / pos if pos <= 25 else 0

        base = credit(ordered)
        adjacent = jump = 0
        for i, j in zip(*np.where(np.triu(b[ordered, None] < b[ordered][None, :], 1)), strict=True):
            changed = ordered.copy()
            changed[[i, j]] = ordered[[j, i]]
            diff = credit(changed) - base
            jump = max(jump, diff)
            if j == i + 1:
                adjacent = max(adjacent, diff)
        np.testing.assert_allclose([gains["adjacent"][0], gains["one_swap"][0]], [adjacent, jump])


def test_overlap_and_disagreement_conditions_distinguish_scope_weights():
    s = slate([0, 0, 1, 1, 2, 2], [1, 2, 4], formula=[3, 3, 1, 2, 1, 1], route=[0, 1, 0, 1, 0, 0])
    d = rank(s, [2, 1, 2, 1, 2, 1])
    n = rank(s, [1, 2, 1, 2, 2, 1])
    ranks = dict(D=d, matched=d, N=n, F=d, P=d, J=d, DN=n, DF=d)
    e = rc.effects(s, ranks, "N")
    x = rc.summarize(ranks, "N", e, np.array([0.2, 0.3, 0.5]))
    assert x["first_win"] == x["first_loss"] == 1 and x["wins"] == x["losses"] == 1
    assert x["gain"] == x["expected"]["beyond_other_and_prior"] == 0.1
    assert x["loss"] == 0.15 and x["capture"]["J"]["missed"] == 0.1
    assert x["capture"]["DN"]["overlap"] == 0.1 and x["capture"]["J"]["overlap"] == 0
    assert x["by_heads"]["all"]["conditional_gain"] == 0.2
    assert x["by_heads"]["same_cross_route"]["n"] == 1
    assert x["by_rival"]["route"]["different_cross"]["on_losses"] == pytest.approx(-0.15)


def test_cross_grade_verification_rejects_role_drift():
    from scripts.discovery import rival_ceiling_read as rr

    s = slate([0, 1], [0, 1])
    ranks = dict.fromkeys(rr.NAMES, rank(s, [1.0, 1.0]))
    masks = {k: np.array([j % 2 == 0, j % 2 == 1]) for j, k in enumerate(rr.PRIMARY)}
    perfect = dict(rr=1.0, same=1.0, within_route=1.0, within_origin=1.0, first=1.0, paid=1.0)
    archive = dict(
        summary={k: {label: perfect.copy() for label in rr.NAMES.values()} for k in masks},
        paired=dict(scores=dict(exact=dict.fromkeys(rr.NAMES.values(), 1.0))),
    )
    args = s, ranks, s.formula, s.present, masks, archive
    assert rr.verify(*args)["max_abs_error"] == 0
    archive["summary"]["writer_only"][rr.NAMES["N"]]["rr"] = 0.5
    with pytest.raises(ValueError, match="historical"):
        rr.verify(*args)
