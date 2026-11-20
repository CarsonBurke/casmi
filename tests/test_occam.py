import json

import numpy as np
import polars as pl
import pytest

from casmi.e2s.occam import (
    I_H,
    attenuation_table,
    explanation_states,
    fit_costs,
    heavy_keys,
    support_features,
    unit_cost_counts,
)
from casmi.inverse.annotate import formula_counts
from scripts.probes import occam


def test_cut_and_shift_tradeoff_pays_cheapest_available_prior():
    fragments = formula_counts(["C4H6", "C4H8", "C3H6"])
    peaks = formula_counts(["C4H8", "C2H2", "C10H20", "C10H22"])
    whole = peaks[-1]
    keys = heavy_keys(peaks)
    states = explanation_states(fragments, np.array([0, 1, 2]), np.array([1, 3, 1]), whole, peaks, keys)
    np.testing.assert_array_equal(states, [(1 << 2) | (1 << 8), 0, 1 << 2, 1])
    assert peaks[0, I_H] == 8
    weights = np.array([0.5, 0.125, 0.125, 0.25])
    histogram = unit_cost_counts(states, weights)
    assert histogram[2] == 0.375
    assert histogram[8] == histogram[0] == 0.25
    any_support, penalized, strict = support_features(states, weights, attenuation_table(1, 0.25))
    assert any_support == 0.875
    assert penalized == pytest.approx(0.25 + 0.625 * np.exp(-0.5))
    assert strict == 0.25


def test_cost_fit_recovers_a_known_decreasing_prior():
    cuts = np.exp(-0.75 * np.arange(3))
    shifts = np.exp(-1.8 * np.arange(4))
    assert fit_costs(np.outer(cuts, shifts) * 100000) == pytest.approx((0.75, 1.8), abs=2e-5)


def test_embargo_checks_key_and_canonical_formula_before_any_evidence_read(tmp_path):
    blocked = ({"key-blocked"}, {"C2H6O"})
    rows = pl.DataFrame({"key": ["key-blocked", "formula-blocked", "permitted", "missing"],
                         "formula": ["CH4", "H6C2O", "CH4", None]})
    assert occam.admitted(rows, "key", "formula", blocked)["key"].to_list() == ["permitted"]
    (tmp_path / "costs.json").write_text(json.dumps({"external_panel_sha256": "different"}))
    with pytest.raises(ValueError, match="different TRAIN or embargo inputs"):
        occam.read_features(tmp_path, blocked, workers=1, stride=1)
