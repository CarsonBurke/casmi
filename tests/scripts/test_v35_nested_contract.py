"""Exercise the nested judge using small anonymous acquisition choices only."""

import numpy as np
import pytest

from scripts.v34.nomination_hold_issue import arrangement
from scripts.v35 import nested_grade as judge
from scripts.v35.nested_view import half

ARMS = ("hard", "nested", "summary")


def _mask(start, second=False):
    """Scatter the prefix of each anonymous list onto the original candidate axis."""
    queries, positions, bounds = arrangement(start, second=second)
    mask = np.zeros(start[-1], dtype=bool)
    for q, a, b in zip(queries, bounds[:-1], bounds[1:], strict=True):
        slots = positions[a:b]
        np.testing.assert_array_equal(np.sort(slots), np.arange(start[q], start[q + 1]))
        mask[slots[: len(slots) // 2]] = True
    return mask


def _tape(start, mask):
    # Fixed ranking scores, separate outside logits for every arm and owner.
    scores = {"visible": mask}
    x = np.arange(start[-1], dtype=np.float64)
    for k, arm in enumerate(ARMS):
        scores[f"{arm}_full"] = x / 4
        scores[f"{arm}_seen"] = np.where(mask, (x - 3) / 2, -np.inf)
        scores[f"{arm}_outside"] = np.repeat(np.arange(start.size - 1) * 0.7 - k, np.diff(start))
    return scores


@pytest.fixture
def example():
    start = np.array([0, 2, 8, 12, 22, 26], np.int64)
    return start, _tape(start, _mask(start))


def test_restore_canonical_slots_before_grading_both_anonymous_orders(example):
    start, expected = example
    np.testing.assert_array_equal(judge.visible(start), expected["visible"])
    for second in (False, True):
        queries, slots, _ = arrangement(start, second=second)
        assert not np.array_equal(queries, np.arange(len(queries)))
        anonymous = {k: x[slots] for k, x in expected.items()}
        with pytest.raises(ValueError):
            judge.validate(start, anonymous)
        restored = {k: x[np.argsort(slots)] for k, x in anonymous.items()}
        judge.validate(start, restored)


def test_grader_agrees_with_physical_view_on_synthetic_candidate_ids(example):
    start, _ = example
    queries, slots, bounds = arrangement(start)
    # Put synthetic slot IDs in one global and give some queries no ions.
    lengths = np.repeat(np.array([0, 1, 2, 0, 3])[queries], np.diff(bounds))
    signals = np.zeros((len(slots), 4), dtype=np.float32)
    signals[:, 0] = slots
    data = {
        "start": bounds,
        "global": signals,
        "ion_off": np.r_[0, lengths.cumsum()],
        "obs": np.zeros((lengths.sum(), 16), dtype=np.float32),
    }
    smaller, _ = half(data)
    retained_slots = np.sort(smaller["global"][:, 0].astype(int))
    np.testing.assert_array_equal(np.flatnonzero(judge.visible(start)), retained_slots)


@pytest.mark.parametrize("replacement", ["complement", "second", "exchange", "no_keys"])
def test_tampered_visible_set_rejected_even_if_all_columns_agree(example, replacement):
    start, scores = example
    mask = scores["visible"].copy()
    if replacement == "complement":
        mask = ~mask
    elif replacement == "second":
        mask = _mask(start, second=True)
    elif replacement == "exchange":
        group = mask[start[1] : start[2]]
        group[[np.flatnonzero(group)[0], np.flatnonzero(~group)[0]]] ^= True
    else:
        mask[:] = False
    assert not np.array_equal(mask, scores["visible"])
    if replacement != "no_keys":
        # Counts alone cannot establish which choice was hidden.
        np.testing.assert_array_equal(np.add.reduceat(mask, start[:-1]), np.diff(start) // 2)
    with pytest.raises(ValueError):
        judge.validate(start, _tape(start, mask))


@pytest.mark.parametrize("arm", ARMS)
def test_every_repeat_of_outside_checked_including_invisible_candidates(example, arm):
    start, scores = example
    name = arm + "_outside"
    for i, value in enumerate(scores[name]):
        damaged = scores[name].copy()
        damaged[i] = np.nextafter(value, np.inf)
        with pytest.raises(ValueError):
            judge.validate(start, {**scores, name: damaged})
    # A uniform nonfinite group satisfies the repetition condition in isolation.
    damaged = scores[name].copy()
    damaged[start[1] : start[2]] = np.inf
    with pytest.raises(ValueError):
        judge.validate(start, {**scores, name: damaged})


@pytest.mark.parametrize(
    "field,is_visible,bad",
    [
        ("seen", True, -np.inf),
        ("seen", False, 0.0),
        ("seen", False, np.inf),
        ("seen", False, np.nan),
        ("full", False, -np.inf),
        ("full", True, np.nan),
    ],
)
def test_hidden_and_visible_score_domains(example, field, is_visible, bad):
    start, scores = example
    i = np.flatnonzero(scores["visible"] == is_visible)[-1]
    for arm in ARMS:
        scores[arm + "_" + field][i] = bad
    with pytest.raises(ValueError):
        judge.validate(start, scores)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("field", ["full", "seen"])
def test_exact_score_change_rejected_even_if_order_unchanged(example, arm, field):
    start, scores = example
    x = scores[arm + "_" + field]
    i = np.flatnonzero(np.isfinite(x))[-1]
    x[i] = np.nextafter(x[i], np.inf)
    with pytest.raises(ValueError):
        judge.validate(start, scores)


@pytest.mark.parametrize(
    "start",
    [
        np.array([], np.int64),
        np.array([0], np.int64),
        np.array([0, 0, 4]),
        np.array([0, 4, 4]),
        np.array([0, 2, 6, 4]),
        np.array([2, 4, 6]),
        np.array([0, 3, 8]),
        np.array([0, 2, 8], dtype=np.uint64),
        np.array([0.0, 2.0]),
        np.array([[0, 2, 4]]),
    ],
)
def test_full_grid_needs_at_least_one_owned_choice_in_each_half(start):
    with pytest.raises(ValueError):
        judge.visible(start)


@pytest.mark.parametrize("tamper", ["extra", "missing", "numeric_mask", "precision", "shape", "short"])
def test_reject_misaligned_or_extra_columns(example, tamper):
    start, scores = example
    if tamper == "extra":
        scores["answer"] = np.zeros_like(scores["visible"])
    elif tamper == "missing":
        del scores["summary_seen"]
    elif tamper == "numeric_mask":
        scores["visible"] = scores["visible"].astype(np.int8)
    elif tamper == "precision":
        scores["nested_full"] = scores["nested_full"].astype(np.float32)
    elif tamper == "shape":
        scores["hard_outside"] = scores["hard_outside"][:, None]
    else:
        scores["summary_full"] = scores["summary_full"][:-1]
    with pytest.raises(ValueError):
        judge.validate(start, scores)


@pytest.mark.parametrize("index", [-1, 1, 8, 26])
def test_missing_or_borrowed_answer_is_invalid_even_if_other_owners_have_keys(example, index):
    start, scores = example
    truth = start[:-1].copy()
    truth[1] = index  # only [2, 8) belongs to this owner
    with pytest.raises(ValueError):
        judge.measure(
            start, truth, scores["visible"], scores["hard_full"], scores["hard_seen"], scores["hard_outside"]
        )


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("hidden", [[True] * 5, [True, False, False, True, False]])
def test_outside_logits_and_answer_visibility_stay_on_the_owner_axis(example, arm, hidden):
    start, scores = example
    mask = scores["visible"]
    full, seen, outside = (scores[arm + "_" + k] for k in ("full", "seen", "outside"))
    truth = []
    rr, conditional = [], []
    for a, b, missing in zip(start[:-1], start[1:], hidden, strict=True):
        slots = np.arange(a, b)
        candidates = slots[mask[slots]]
        target = slots[mask[slots] != missing][0]
        truth.append(target)
        rr.append(0.0 if missing else 1 / len(candidates))  # increasing logits, lowest visible key
        conditional.append(0.0 if missing else np.log(np.exp(seen[candidates] - seen[target]).sum()))
    result = judge.measure(start, np.array(truth), mask, full, seen, outside)
    # An owner contributes once even if it has many visible or hidden keys.
    log_odds = np.arange(len(hidden)) * 0.7 - ARMS.index(arm)
    probability = 1 / (1 + np.exp(-log_odds))
    outside_loss = -np.log(np.where(hidden, probability, 1 - probability))
    np.testing.assert_allclose(result["escape_probability"], probability)
    np.testing.assert_allclose(result["outside_nll"], outside_loss)
    np.testing.assert_allclose(result["joint_nll"], outside_loss + conditional)
    np.testing.assert_allclose(result["brier"], (probability - hidden) ** 2)
    np.testing.assert_allclose(result["seen_rr"], rr)
    np.testing.assert_allclose(result["full_rr"], 1 / (start[1:] - truth))
