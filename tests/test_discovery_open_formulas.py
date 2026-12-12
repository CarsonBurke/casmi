from itertools import product

import numpy as np
import pytest

from casmi.chem import ELEMENT_MASSES, ELEMENTS, formula_vector
from scripts.discovery.open_formulas import FormulaIndex


def _mass(row):
    total = 0.0
    for count, multiplier in zip(row, ELEMENT_MASSES, strict=True):
        total += int(count) * float(multiplier)
    return total


def _oracle(upper, lower):
    ranges = (range(lower.get(e, 0), upper.get(e, 0) + 1) for e in ELEMENTS)
    return {row: _mass(row) for row in product(*ranges) if any(row)}


@pytest.mark.parametrize("page, chunk", [(1, 2), (9, 1), (80, 7), (4096, 4096)])
def test_exact_against_cartesian_including_mixed_halogens_and_offset_pages(page, chunk):
    lower = {"C": 1, "H": 2, "Se": 1}
    upper = {"C": 4, "H": 5, "N": 2, "F": 1, "Cl": 1, "Se": 1, "K": 1}
    index = FormulaIndex(upper, lower=lower, page_rows=page)
    oracle = _oracle(upper, lower)
    masses = sorted(oracle.values())
    assert index.index_rows <= page and index.index_rows * index.probe_rows == len(oracle)
    for lo, hi in [
        (0, 1000),
        (masses[42], masses[-72]),
        (masses[124], masses[124]),
        (np.nextafter(masses[42], np.inf), np.nextafter(masses[-72], -np.inf)),
    ]:
        actual = []
        for batch in index.interval(lo, hi, chunk_size=chunk):
            assert batch.dtype == np.int16 and 0 < len(batch) <= chunk
            actual.extend(map(tuple, batch.tolist()))
        assert sorted(actual) == sorted(row for row, mass in oracle.items() if lo <= mass <= hi)


def test_every_writer_coordinate_is_addressable_and_empty_composition_is_excluded():
    bounds = dict.fromkeys(ELEMENTS, 1)
    index = FormulaIndex(bounds, lower=bounds)
    x = np.ones(len(ELEMENTS), np.int16)
    exact = _mass(x)
    np.testing.assert_array_equal(np.concatenate(list(index.interval(exact, exact))), x[None])
    assert not list(index.interval(0, np.nextafter(exact, -np.inf)))
    assert not list(index.interval(np.nextafter(exact, np.inf), 1e6))
    assert not list(FormulaIndex({}).interval(0, 1e6))
    assert not list(FormulaIndex({"C": 1}).interval(0, 11))
    # Adding two int16 halves must allow the largest legal total count.
    large = FormulaIndex({"H": 32767}, lower={"H": 32766})
    assert large.max_count == 32767
    with pytest.raises(AttributeError):
        large.max_count = 1
    np.testing.assert_array_equal(np.concatenate(list(large.interval(0, 1e6)))[:, 1], [32766, 32767])


def test_writer_radius_has_both_regimes_and_never_falls_back_to_the_nearest():
    index = FormulaIndex({"C": 100}, lower={"C": 1})
    assert len(list(index.writer_window(12.0049))) == 1
    assert not list(index.writer_window(12.0051))
    assert len(list(index.writer_window(1200.017))) == 1
    assert not list(index.writer_window(1200.019))
    for bad in (0, -1, np.nan, np.inf):
        assert not list(index.writer_window(bad))


def test_augmentation_scores_past_512_without_changing_native_or_rescoring_aliases():
    upper = {"C": 50, "H": 90, "N": 8, "O": 16, "P": 2, "S": 3, "F": 3, "Cl": 1, "Br": 1}
    index = FormulaIndex(upper, lower={"C": 1}, page_rows=16384)
    rows = np.concatenate(list(index.writer_window(650.0)))
    assert len(rows) > 513
    native = np.stack([rows[0], formula_vector({"B": 1}), rows[0]])
    seen = []

    def score(x):
        assert len(x) <= 73
        seen.extend(map(tuple, x.tolist()))
        return (x == rows[-1]).all(axis=1).astype(float)

    actual = index.augment(650.0, native, score=score, extra=2, chunk_size=73)
    assert seen == list(map(tuple, rows[1:].tolist()))
    np.testing.assert_array_equal(actual[:3], native)
    np.testing.assert_array_equal(actual[3], rows[-1])
    assert tuple(actual[4]) == min(map(tuple, rows[1:-1].tolist()))
    other = FormulaIndex(upper, lower={"C": 1}, page_rows=22000)
    tied = other.augment(650.0, native, score=score, extra=2, chunk_size=66)
    np.testing.assert_array_equal(tied, actual)


def test_augmentation_empty_menu_and_no_extra_routes():
    index = FormulaIndex({"C": 1})
    c = formula_vector({"C": 1})[None]
    np.testing.assert_array_equal(index.augment(12, [], extra=1, score=lambda x: np.ones(len(x))), c)
    for mass, extra in [(12, 0), (12, 3), (50, 3)]:
        np.testing.assert_array_equal(index.augment(mass, c, extra=extra, score=lambda _: pytest.fail()), c)
    strided = np.zeros((2, len(ELEMENTS) * 2), np.int64)[:, ::2]
    strided[:] = c
    np.testing.assert_array_equal(index.augment(12, strided, extra=3, score=lambda _: pytest.fail()), strided)


@pytest.mark.parametrize("upper", [{"C": -1}, {"Ar": 1}, {"Na": 0.5}, {"H": 32768}, {"N": True}])
def test_malformed_count_bounds(upper):
    with pytest.raises(ValueError):
        FormulaIndex(upper)


def test_invalid_intervals_budgets_and_callback_fail_closed():
    with pytest.raises(ValueError):
        FormulaIndex({}, lower={"C": 5})
    with pytest.raises(ValueError):
        FormulaIndex({}, page_rows=0)
    index = FormulaIndex({"C": 1})
    with pytest.raises(ValueError):
        list(index.interval(0, 4, chunk_size=0))
    for lo, hi in [(np.nan, 1), (0, np.inf), (3, 2)]:
        with pytest.raises(ValueError):
            list(index.interval(lo, hi))
    for callback in (lambda x: np.array([np.nan]), lambda x: np.zeros(2)):
        with pytest.raises(ValueError):
            index.augment(12, [], extra=1, score=callback)
    for malformed in ([[3]], [[-1] * len(ELEMENTS)], np.ones((3, len(ELEMENTS)))):
        with pytest.raises(ValueError):
            index.augment(12, malformed, extra=1, score=lambda _: pytest.fail())


@pytest.mark.parametrize("mode", ["concentrated", "ties", "tail_reversal", "nextafter"])
def test_prefix_bound_matches_exhaustive_with_shared_log_probabilities(mode):
    upper = {"C": 50, "H": 90, "N": 8, "O": 16, "P": 2, "S": 3, "F": 3, "Cl": 1, "Br": 1}
    index = FormulaIndex(upper, lower={"C": 1}, page_rows=16384)
    native = next(index.writer_window(650.0))[:2]
    c, h = np.indices((192, 192))
    if mode == "concentrated":
        prefix = -(c * 192.0 + h)
    elif mode == "tail_reversal":
        prefix = -((c + 3.0 * h) % 7)
    elif mode == "nextafter":
        prefix = np.where(h % 2, np.nextafter(-11.0, 0.0), -11.0)
    else:
        prefix = np.zeros_like(c, dtype=float)
    prefix -= np.logaddexp.reduce(prefix.ravel())
    dense_count = bounded_count = 0

    def tail(rows):
        if mode == "tail_reversal":
            return -((rows[:, 0] + 5.0 * rows[:, 1] + rows[:, 2]) % 13)
        return np.zeros(len(rows))

    def dense(rows):
        nonlocal dense_count
        dense_count += len(rows)
        return prefix[rows[:, 0], rows[:, 1]] + tail(rows)

    def bounded(rows):
        nonlocal bounded_count
        assert 0 < len(rows) <= 19
        bounded_count += len(rows)
        return tail(rows)

    expected = index.augment(650.0, native, score=dense, extra=7, chunk_size=81)
    actual = index.augment_bounded(
        650.0,
        native,
        prefix_lp=prefix,
        tail_lp=bounded,
        extra=7,
        score_batch=19,
        chunk_size=32768 if mode == "concentrated" else 170,
    )
    np.testing.assert_array_equal(actual, expected)
    assert 7 <= bounded_count <= dense_count
    if mode == "ties":
        assert bounded_count == dense_count
    if mode == "concentrated":
        assert bounded_count * 10 < dense_count


def test_prefix_class_checks_and_nonpositive_tails():
    index = FormulaIndex({"C": 1})
    prefix = np.full((192, 192), -15.0)

    def tail(rows):
        return np.zeros(len(rows))

    for malformed in (prefix[0], prefix[:1], prefix[:1, :1], -prefix, np.full_like(prefix, np.nan)):
        with pytest.raises(ValueError):
            index.augment_bounded(12, [], prefix_lp=malformed, tail_lp=tail, extra=1)
    for bad in (0.1, np.inf, np.nan):
        with pytest.raises(ValueError):
            index.augment_bounded(12, [], prefix_lp=prefix, tail_lp=lambda x, v=bad: np.array([v]), extra=1)
    with pytest.raises(ValueError):
        index.augment_bounded(12, [], prefix_lp=prefix, tail_lp=tail, extra=1, score_batch=0)
    with pytest.raises(ValueError):
        index.augment_bounded(12, [formula_vector({"N": 192})], prefix_lp=prefix, tail_lp=tail, extra=1)
    with pytest.raises(ValueError):
        FormulaIndex({"Br": 192}).augment_bounded(12, [], prefix_lp=prefix, tail_lp=tail, extra=1)
