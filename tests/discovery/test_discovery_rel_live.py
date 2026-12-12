"""Physical address, scope and statistical safeguards for historical inference."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.discovery import rel_live as issue
from scripts.discovery import rel_live_grade as grade
from scripts.discovery import rel_live_inputs as inputs


def history():
    values = np.zeros((3, 96, 16), dtype=np.float32)
    values[:, 0, 0] = [1, 2, 3]
    sites = np.zeros((6, 48, 8), np.uint8)
    sites[:, 0, 0] = np.arange(1, 7)
    return inputs.History(
        values,
        sites,
        np.array([2, 4, 4, -1, 0, 0], np.float32),
        np.array([0, 0, 0, 1, 2, 2]),
        np.array([k * 14 for k in "ACBAAB"]),
    )


def test_original_address_does_not_distinguish_candidates_or_break_ties():
    h = history()
    arrays, positions = issue.packed(h)
    values, valid, sites, prices, live = arrays
    np.testing.assert_array_equal(positions, [2, 1, 0, 3, 4, 5])
    np.testing.assert_array_equal(live.sum(1), [3, 1, 2])
    assert not sites[~live].any() and not prices[~live].any()
    assert valid.sum() == len(values)
    np.testing.assert_array_equal(h.keys[h.selected()[0]], np.array([k * 14 for k in "BCA"]))
    order = np.array([1, 2, 0, 5, 4, 3])
    moved = inputs.History(values, h.sites[order], h.prices[order], h.owner[order], h.keys[order])
    reordered, new_positions = issue.packed(moved)
    np.testing.assert_array_equal(order[new_positions], positions)
    for x, y in zip(arrays, reordered, strict=True):
        np.testing.assert_array_equal(x, y)


def test_duplicate_key_blank_owner_and_nonfinite_price_rejected():
    h = history()
    with pytest.raises(ValueError, match="repeated"):
        replace(h, keys=np.array(list("AABBBC"))).selected()
    with pytest.raises(ValueError, match="invalid"):
        replace(h, owner=h.owner * 2).selected()
    h.prices[-1] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        h.selected()


def test_drawings_share_only_a_literal_not_a_metric_key():
    labels = ["C", "CO", "C", "CC"]
    names = inputs.drawing_names(labels, np.array([0, 2, 0, 1]))
    assert names.to_list() == ["C", "CC", "CO"]
    with pytest.raises(ValueError, match="disagree"):
        inputs.drawing_names(labels, np.array([0, 1, 0, 2]))


class Probe(torch.nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(float(coefficient)))

    def read(self, ions, valid, sites, prices, available, *, intervention):
        assert sites.shape[-1] == 4 and sites.dtype == torch.int16
        assert torch.equal(ions[:, :, 0] > 0, valid)
        offset = {"none": 0, "sites": 1, "scans": 2}[intervention]
        result = prices + sites[:, :, 0, 0].float() * self.factor + offset
        return result.masked_fill(~available, -torch.inf), ions[:, 0, 0] + offset


def test_all_arms_restore_their_own_physical_scores_and_query_null_across_chunks():
    h = history()
    models = {"ce": Probe(-2).eval(), "joint": Probe(1).eval()}
    prices, miss = issue.scores(models, h, chunk=2)
    expected = issue.relational.rooted(torch.from_numpy(h.sites))[:, 0, 0].numpy().astype(float)
    np.testing.assert_array_equal(prices[0], h.prices - 2 * expected)
    for i, offset in enumerate((0, 1, 2), 1):
        np.testing.assert_array_equal(prices[i], h.prices + expected + offset)
        np.testing.assert_array_equal(miss[i], h.values[:, 0, 0] + offset)
    with pytest.raises(ValueError, match="unfrozen"):
        issue.scores({"joint": Probe(2)}, h)


def test_failed_reader_on_padding_or_valid_position_invalidates_whole_tape():
    h = history()
    (*_, live), positions = issue.packed(h)
    miss = np.ones((1, 3), np.float32)
    wrong = np.zeros((1, 3, 3), np.float32)
    with pytest.raises(ValueError, match="posterior"):
        issue.restore(wrong, miss, live, positions)
    wrong[:, ~live] = -np.inf
    wrong[0, 2, 0] = -np.inf
    with pytest.raises(ValueError, match="posterior"):
        issue.restore(wrong, miss, live, positions)


def test_categorical_miss_calibration_survives_logits_and_an_absent_owner():
    owner = np.array([0, 0, 1])
    hit = np.array([0, 1, 0], bool)
    price = np.log([1.0, 3, 1])
    miss = np.log([1.0, 2])
    out = grade.posterior(owner, hit, price, miss)
    assert out["nll"] == pytest.approx(-np.mean(np.log([3 / 5, 2 / 3])))
    assert out["miss_brier"] == pytest.approx(np.mean([0.2**2, (1 / 3) ** 2]))
    assert out["predicted_absent"] == 1
    for k, value in grade.posterior(owner, hit, price + 10000, miss + 10000).items():
        assert value == pytest.approx(out[k])
    with pytest.raises(ValueError, match="support"):
        grade.posterior(owner, np.ones(len(hit), bool), price, miss)


def test_family_draws_preserve_primary_mix_for_asymmetric_cell_sizes():
    family = np.repeat(np.arange(25), 4)
    c3 = np.arange(len(family)) % 4 == 3
    masks = {"v13_C1C2": ~c3, "c3": c3}
    rr = {"structure": 0.1 * (~c3), "joint": 0.4 * c3}
    scope = grade.report(family, masks, rr, [("joint", "structure")], family < 24)
    entry = scope["contrasts"]["joint - structure"]["exact"]
    assert scope["n_families"] == 24
    assert entry["simultaneous95"] == pytest.approx([-0.025, -0.025])
    assert entry["delta"] == pytest.approx(-0.025)


def test_shift_uses_scan_once_and_normalizes_owners_before_comparing_tables():
    from scripts.discovery import rel_live_shift as shift

    x = np.zeros((2, 3, 16), np.float32)
    x[0, 0, :10] = [17, -3, 14, 0.5, 5, 0, 2, 1, 1, 1]
    x[1, 0, :10] = [23, 5, 28, 0.5, 5, 0, 1, 1, 1, 2]
    x[1, 1, :10] = [39, 5, 44, 0.5, 5, 1, 1, 1, 1, 2]
    x[1, 2, :10] = [24, 4, 28, 0.25, 2, 0, 1, 1, 1, 2]
    x[:, :, 10] = 45
    fit, support = shift.signature(x)
    assert fit["scans"] == 3 and fit["distinct_regimes"] == 2
    x[1, 1, 10] += 1
    x[1, 2, 1] = -9
    changed, _ = shift.signature(x, support)
    assert changed["novel_regime_scans"] == changed["affected_owners"] == 1
    assert changed["unseen_weight"] == pytest.approx(0.1)
    assert changed["intensity_tv"] == pytest.approx([0, 0.1, 0])
    x[1, 1, 5] = 0
    with pytest.raises(ValueError, match="representative"):
        shift.signature(x, support)
