"""Probability/objective tests only: no neural model is executed on CPU."""
import math

import pytest
import torch

from casmi.forward.data import ITEMS
from casmi.forward.v4 import V4Config, _js, bin_objectives, major_hurdle, parent_train_config, v4_likelihood


def fixture(alias=False, no_signal=False):
    item = [0, 0, 1, 1] if alias else [0, 0]
    bins = [0, 1, 0, 1] if alias else [0, 1]
    probabilities = [0.2, 0.8, 0.2, 0.8] if alias else [0.2, 0.8]
    log_signal = torch.full((2, ITEMS), -torch.inf)
    if not no_signal:
        log_signal[0, :2 if alias else 1] = math.log(0.5) if alias else 0.0
    batch = {"v4_bin_spec": torch.tensor([0, 0, 0, 1]),
             "v4_bin_valid": torch.tensor([True, True, True, False]),
             "v4_bin_penalize": torch.tensor([False, True, True, False]),
             "v4_bin_observed": torch.tensor([True, False, False, False]),
             "v4_bin_width": torch.tensor([0.1, 0.1, 0.1, 0.0]),
             "v4_bin_weight": torch.tensor([1.0, 0.0, 0.0, 0.0]),
             "v4_g_item": torch.tensor(item), "v4_g_bin": torch.tensor(bins),
             "v4_g_valid": torch.ones(len(item), dtype=torch.bool),
             "v4_g_prob": torch.tensor(probabilities),
             "v4_missing_uniform": torch.tensor([0.7, 1.0]),
             "v4_support_valid": torch.tensor([True, False]),
             "row_spec": torch.tensor([0, 1]), "spec_valid": torch.tensor([True, False]),
             "log_range": torch.tensor([0.0, 0.0])}
    return batch, log_signal, torch.tensor([not no_signal, False])


def test_mass_bin_scores_invariant_to_coincident_alias_splitting():
    first = bin_objectives(*fixture(), V4Config(arm="C"))
    split = bin_objectives(*fixture(alias=True), V4Config(arm="C"))
    for key in ("fp_js", "fp_unobserved_hurdle", "fp_penalty", "fp_unmatched_total", "fp_unmatched_l2", "fp_unmatched_max"):
        torch.testing.assert_close(first[key], split[key])
    torch.testing.assert_close(first["raw_unmatched_l2"], 2 * split["raw_unmatched_l2"])
    torch.testing.assert_close(first["raw_unmatched_max"], 2 * split["raw_unmatched_max"])


def test_requested_hurdle_penalizes_major_missing_ion_more_than_diffuse_mass():
    concentrated = major_hurdle(torch.tensor([0.1])).sum()
    diffuse = major_hurdle(torch.full((20,), 0.005)).sum()
    assert concentrated > 10 * diffuse
    expected = 0.1 * math.log1p(math.exp(math.log(10) / 0.5))
    assert concentrated.item() == pytest.approx(expected)


def test_no_valid_items_uniform_fallback_mass_and_finite_objective():
    result = bin_objectives(*fixture(no_signal=True), V4Config(arm="C"))
    assert all(torch.isfinite(x).all() for x in result.values())
    torch.testing.assert_close(result["fp_mass_error"], torch.zeros(2))
    assert result["fp_js"][0] > 0
    assert result["fp_js"][1] == 0


def test_sparse_missing_background_matches_dense_js_reference():
    result = bin_objectives(*fixture(), V4Config(arm="C"))
    p = torch.tensor([0.2, 0.8, 0.0, 0.0], dtype=torch.float64)
    q = torch.tensor([0.982, 0.002, 0.002, 0.014], dtype=torch.float64)
    m = (p + q) / 2
    reference = 0.5 * (torch.special.xlogy(p, p / m) + torch.special.xlogy(q, q / m)).sum()
    assert result["fp_js"][0].item() == pytest.approx(reference.item(), abs=1e-7)
    reverse_kl = torch.special.xlogy(p, p / q).sum()
    assert result["fp_reverse_kl"][0].item() == pytest.approx(reverse_kl.item(), abs=1e-6)
    assert result["fp_observed_mass"][0].item() == pytest.approx(0.2)
    torch.testing.assert_close(result["fp_mass_error"], torch.zeros(2))


def test_probability_objective_gradients_are_finite_and_nonzero():
    batch, _, has_signal = fixture()
    logits = torch.tensor([0.3, -0.2], requires_grad=True)
    log_signal = torch.full((2, ITEMS), -torch.inf)
    log_signal[0, :2] = torch.log_softmax(logits, 0)
    # One item predicts a supported ion, the other an unsupported ion.
    batch["v4_g_item"] = torch.tensor([0, 1])
    batch["v4_g_prob"] = torch.ones(2)
    result = bin_objectives(batch, log_signal, has_signal, V4Config(arm="D"))
    result["fp_penalty"].sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0] < 0 < logits.grad[1]


def test_js_subnormal_and_empty_bin_gradients_remain_finite():
    predicted = torch.tensor([1e-40, 1e-44, 0.0, 1.0], requires_grad=True)
    target = torch.tensor([1e-6, 1e-6, 0.0, 1e-6])
    value = _js(predicted, target).sum()
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(predicted.grad).all()
    assert predicted.grad[0] < 0 and predicted.grad[1] < 0


def test_invalid_policy_and_unknown_parent_options_fail_explicitly():
    with pytest.raises(ValueError, match="arm"):
        V4Config(arm="AB")
    with pytest.raises(ValueError, match="parent training option"):
        parent_train_config({"model": {}, "silently_ignore": 1})


def likelihood_batch(valid=True):
    return {"item_valid": torch.tensor([(1 << ITEMS)-1 if valid else 0]),
            "row_spec": torch.tensor([0]), "peak_spec": torch.tensor([0]),
            "e_peak": torch.tensor([0]) if valid else torch.empty(0, dtype=torch.long),
            "e_item": torch.tensor([0]) if valid else torch.empty(0, dtype=torch.long),
            "e_mz": torch.tensor([100.0]) if valid else torch.empty(0),
            "e_dmz": torch.tensor([0.001]) if valid else torch.empty(0),
            "domain_id": torch.tensor([0]), "mode": torch.tensor([0]),
            "log_range": torch.tensor([math.log(500.0)]), "peak_w": torch.ones(1)}


def test_no_item_likelihood_is_uniform_with_finite_zero_gradients():
    logits = torch.zeros((1, ITEMS), requires_grad=True)
    gate = torch.tensor([-2.0], requires_grad=True)
    out = v4_likelihood(likelihood_batch(False), logits, gate, torch.zeros((1, 2)),
                        torch.tensor([math.log(4.0)]), torch.tensor(math.log(0.0005)))
    assert out["spec_ll"].item() == pytest.approx(-math.log(500.0))
    assert not out["has_signal"].any()
    out["spec_ll"].sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
    torch.testing.assert_close(gate.grad, torch.zeros_like(gate))


def test_finite_item_likelihood_matches_legacy_point_density_law():
    from casmi.forward.likelihood import mixture_likelihood
    logits = torch.linspace(-1.0, 1.0, ITEMS)[None]
    args = (likelihood_batch(), logits, torch.tensor([-2.0]), torch.zeros((1, 2)),
            torch.tensor([math.log(4.0)]), torch.tensor(math.log(0.0005)))
    old, new = mixture_likelihood(*args), v4_likelihood(*args)
    for key in ("spec_ll", "explained", "log_noise", "log_item"):
        torch.testing.assert_close(old[key], new[key])
