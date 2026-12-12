"""Synthetic protocol checks for canonical residual offer replay."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery.writer_complement import _draws, evaluate, plan, qualify


def test_unseen_round_robin_charges_only_distinct_keys():
    streams = [["seen", "a", "b", "c"], ["a", "seen", "d", "e"]]
    assert plan(["seen"], streams, True) == ["a", "d", "b", "e", "c"]
    assert plan(["seen"], streams, False) == ["seen", "a", "b", "d", "c", "e"]


def test_equal_total_replacement_preserves_incumbent_when_no_offer():
    y = ["C", "C", "N", "C"]
    base = [["A", "C"]] * 4
    offers = [[], ["B"], ["N"], ["C"]]
    added, used = evaluate(y, base, offers, 1, False)
    fixed, replacement = evaluate(y, base, offers, 1, True)
    np.testing.assert_array_equal(added, [True, True, True, True])
    np.testing.assert_array_equal(fixed, [True, False, True, True])
    np.testing.assert_array_equal(used, [0, 1, 1, 0])
    np.testing.assert_array_equal(used, replacement)


def test_native_overlap_consumes_prefix():
    y = ["C"]
    base = [["A", "B"]]
    views = [[["A", "C"]]]

    def reach(residual):
        picks = [plan(b, s, residual) for b, s in zip(base, views, strict=True)]
        return evaluate(y, base, picks, 1, False)

    assert not reach(False)[0][0] and reach(True)[0][0]


def test_partial_support_keeps_only_matching_ordered_scans():
    physical = pl.DataFrame(dict(qid=[0, 1], spectra=[[5], [6, 7]]))
    declared = pl.DataFrame(dict(qid=[1], spectra=[[6, 7]]))
    assert qualify(physical, declared).height == 1
    with pytest.raises(ValueError, match="acquisition order"):
        qualify(physical, declared.with_columns(pl.col("spectra").list.reverse()))


def test_whole_family_repeats_share_one_weight():
    d = _draws(np.array(["x", "y", "x", "z"]))
    np.testing.assert_array_equal(d[:, 0], d[:, 2])
    np.testing.assert_allclose(d.sum(1), 1)
