import numpy as np
import polars as pl
import pytest

from casmi.chem import parse_adduct
from scripts.gems_pl.cached_consensus import vote
from scripts.gems_pl.calibrate import Counts, confidence, minimum_prevalence, precision
from scripts.gems_pl.pack import contexts
from scripts.gems_pl.read_iso import rule_heads, winners
from scripts.gems_pl.windows import ADDUCTS, PPM, windows


def test_open_prevalence_and_uncertainty_change_the_precision_gate():
    assert precision(.10, .15, .005, .008) == pytest.approx(.66079295)
    assert precision(1., .15, .005, .008) == pytest.approx(.967741935)
    lower = confidence(Counts(500, 100, 0, 500, 0))
    assert lower[0] < .2 and lower[1] > 0 and lower[2] > 0
    required = minimum_prevalence(.95, *lower)
    assert required is not None
    assert precision(required, *lower) == pytest.approx(.95)
    assert minimum_prevalence(.95, .05, .01, .001) is None


def test_vote_requires_three_distinct_winners_and_measured_margins():
    truth = np.array([True, False, False])
    supported = np.array([[3., 1., 12.], [2., .1, 5.], [1., -.5, -3.]])
    assert vote(supported, truth)[2]
    tied = supported.copy()
    tied[1, 1] = 1.
    assert vote(tied, truth) == (-np.inf, -np.inf, False)
    supported[:, 1] = [1., np.nan, np.nan]
    assert vote(supported, truth) == (-np.inf, -np.inf, False)


@pytest.mark.parametrize("adduct", ADDUCTS)
def test_mass_windows_use_theoretical_mass_without_truth_formula(adduct):
    mass = np.array([180.0, 200.0, 200.0005, 200.004, 201.0])
    ions = parse_adduct(adduct).ion_mz(mass)
    observed = np.array([ions[1] * (1 - PPM / 2), ions[1] * (1 + 2 * PPM), 182.9])
    lo, hi = windows(mass, observed, adduct)
    for mz, start, stop in zip(observed, lo, hi, strict=True):
        expected = np.flatnonzero(np.abs(mz - ions) <= ions * PPM)
        np.testing.assert_array_equal(np.arange(start, stop), expected)


def test_open_and_closed_contexts_share_rivals_and_include_other_adducts():
    opened = pl.DataFrame({"case_id": [0, 0, 1], "hypothesis": ["H", "Na", "H"], "metric_key": ["a", "b", "c"]})
    truth = pl.DataFrame({"case_id": [0], "hypothesis": ["H"], "metric_key": ["t"], "is_true": [True]})
    rows = contexts(opened, truth)
    assert rows.filter(state="open")["metric_key"].to_list() == ["a", "b", "c"]
    assert rows.filter(state="closed")["metric_key"].to_list() == ["a", "b", "t"]
    assert rows.filter("is_true")["state"].to_list() == ["closed"]


def test_open_acceptance_counts_singletons_and_abstains_on_ties():
    ranked = winners(pl.DataFrame({
        "case_id": [0, 0, 0, 1, 1],
        "state": ["closed", "closed", "open", "open", "open"],
        "score": [4., 2., 5., 3., 3.],
        "is_true": [True, False, False, False, False],
        "grounded": [1., 1., 1., 1., 1.],
    }))
    permissive = rule_heads(ranked, None, 0., None)
    strict = rule_heads(ranked, None, .5, None)
    assert permissive["closed_recall"] == 1.
    assert permissive["open_false_accept"] == .5
    assert strict["open_false_accept"] == 0.
