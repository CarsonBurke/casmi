"""Synthetic slot exchange, ordered issuance and input checks."""

from itertools import permutations, product

import numpy as np
import pytest

from casmi.v35.ranking import Ranking, rank
from scripts.v34.slate_judge import Slots


def test_exchange_keeps_unsupported_position_even_inside_a_tied_block():
    start = np.array([0, 4])
    keys = np.array(list("CABD"))
    direct = np.array([9.0, 9.0, 9.0, 7.0])
    challenger = np.array([3.0, 2.0, np.nan, 4.0])
    valid = np.array([True, True, False, True])
    for a in start, keys, direct, challenger, valid:
        a.flags.writeable = False
    result = rank(start, keys, direct, challenger, valid)
    assert isinstance(result, Ranking) and all(not a.flags.writeable for a in result)
    np.testing.assert_array_equal(result.scores, [9, 7, 9, 9])
    np.testing.assert_array_equal(result.start, [0, 4])
    np.testing.assert_array_equal(keys[result.order], list("DBCA"))
    np.testing.assert_array_equal(keys[np.lexsort((keys, -result.scores))], list("BCDA"))


def test_differential_all_support_masks_permutations_and_challenger_ties():
    base = np.array([2.0, 2.0, 0.0, -0.0])
    trial = np.array([1.0, np.nextafter(1.0, 2.0), 1.0, 1.0])
    labels = np.array(list("DACB"))
    cases = list(product(product((False, True), repeat=4), permutations(range(4))))
    masks, perms = (np.asarray(v) for v in zip(*cases, strict=True))
    keys = labels[perms].ravel()
    direct = base[perms].ravel()
    valid = np.take_along_axis(masks, perms, axis=1).ravel()
    offer = np.where(valid, trial[perms].ravel(), np.nan)
    start = np.arange(len(cases) + 1, dtype=np.int64) * 4
    owner = np.repeat(np.arange(len(cases)), 4)
    old = Slots.build(direct, owner, keys, valid).apply(offer)
    actual = rank(start, keys, direct, offer, valid)
    assert old.tobytes() == actual.scores.tobytes()
    np.testing.assert_array_equal(actual.start, start)
    # Independent literal ordering checks the complete key sequence on each owner.
    expected = []
    for mask, _ in cases:
        incumbent = sorted(range(4), key=lambda j: (-base[j], labels[j]))
        movable = sorted((j for j in incumbent if mask[j]), key=lambda j: -trial[j])
        fill = iter(movable)
        expected.extend(labels[next(fill) if mask[j] else j] for j in incumbent)
    np.testing.assert_array_equal(keys[actual.order], expected)


def test_rank_at_cutoff_uses_every_key_and_preserves_short_and_missing_owners():
    start = np.array([0, 0, 27, 29, 29])
    keys = [f"K{i:02d}" for i in range(27)] + ["K01", "K00"]
    direct = np.r_[-np.arange(27, dtype=float), 1.0, 1.0]
    direct[25] = direct[24]
    challenger = direct.copy()
    challenger[23] = np.inf
    challenger[26] = -23.5
    valid = np.isfinite(challenger)
    top = rank(start, keys, direct, challenger, valid)
    np.testing.assert_array_equal(top.order, [*range(24), 26, 28, 27])
    np.testing.assert_array_equal(top.start, [0, 0, 25, 27, 27])
    assert top.scores[26] == top.scores[24] == -24 and top.scores[25] == -26
    first = rank(start, keys, direct, challenger, valid, limit=1)
    np.testing.assert_array_equal(first.order, [0, 28])
    np.testing.assert_array_equal(first.start, [0, 0, 1, 2, 2])
    np.testing.assert_array_equal(first.scores, top.scores)


def test_empty_rosters_and_fully_unsupported_owners():
    for start in (np.array([0]), np.array([0, 0, 0])):
        out = rank(start, [], np.empty(0), np.empty(0), np.empty(0, bool))
        np.testing.assert_array_equal(out.start, start)
        assert not out.order.size and not out.scores.size
    old = np.array([1.0, 3.0, 1.0, 1.0])
    out = rank(np.array([0, 3, 4]), ["D", "A", "B", "B"], old, np.full(4, np.nan), np.zeros(4, bool))
    np.testing.assert_array_equal(out.order, [1, 2, 0, 3])
    np.testing.assert_array_equal(out.scores, old)


@pytest.mark.parametrize(
    "field, bad",
    [
        ("keys", ["A", "A"]),
        ("keys", ["A", ""]),
        ("keys", ["A", None]),
        ("keys", ["A", "B C"]),
        ("keys", ["A", "B\n"]),
        ("keys", ["A", 1]),
        ("keys", [["A", "B"]]),
        ("direct", np.array([1.0, np.nan])),
        ("direct", np.array([1.0, 2.0], np.float32)),
        ("challenger", np.array([np.inf, 2.0])),
        ("challenger", np.array([np.nan, 2.0])),
        ("challenger", np.ones(1)),
        ("valid", np.array([1, 0])),
        ("start", np.array([], np.int64)),
        ("start", np.array([0.0, 2.0])),
        ("start", np.array([1, 2])),
        ("start", np.array([0, 1])),
        ("start", np.array([0, 2, 1, 2])),
        ("limit", 0),
        ("limit", True),
        ("limit", 1.5),
    ],
)
def test_invalid_rosters_or_scores_are_rejected_before_emission(field, bad):
    args = dict(
        start=np.array([0, 2]),
        keys=np.array(["A", "B"], dtype=object),
        direct=np.array([1.0, 2.0]),
        challenger=np.array([2.0, np.nan]),
        valid=np.array([True, False]),
    )
    args[field] = bad
    with pytest.raises(ValueError):
        rank(**args)
