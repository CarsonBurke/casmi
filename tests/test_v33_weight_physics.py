"""Small CPU controls for the weight reader and artificial pair contrasts."""

import pytest
import torch

from casmi.v33 import BilateralPairformerConfig, BilateralPairformerV33
from scripts.v33.weight_physics import adam_states, channel_report, fingerprint, motion
from scripts.v33.weight_physics_probe import allocate, contrast, gaussian_edge, inputs, measure


def test_motion_separates_rotation_and_decay_and_handles_zero_init():
    key = "pairformer.layers.0.cand_attn.qkv.weight"
    zero = "pairformer.layers.0.same_formula_bias"
    initial = {key: torch.tensor([2.0, 0]), zero: torch.zeros(1)}
    final = {key: torch.tensor([1.0, 4]), zero: torch.ones(1)}
    report = motion(initial, final, initial)
    m = report["pf.cand_attn"]
    assert m["radial"] == -0.5
    assert m["orth"] == 2
    assert m["online_rel"] == 0
    assert report["layer.0"]["delta"] == pytest.approx(18**0.5)
    assert report["pf.same_formula_bias"]["rel"] is None
    final[key][1] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        motion(initial, final, initial)


def test_fingerprint_rejects_wrong_initialization_and_gradient_in_padded_column():
    ref = torch.ones(128, 440)
    sq = torch.zeros_like(ref)
    raw, ema = ref * 0.5, ref * 0.75
    schedule = [(0.5, 0.5)]
    report = fingerprint(ref, raw, ema, sq, schedule)
    assert report["online"]["exact_elements"] == 3840
    ref[0, -1] = 0
    with pytest.raises(ValueError, match="RNG"):
        fingerprint(ref, raw, ema, sq, schedule)
    sq[2, -1] = 1
    with pytest.raises(ValueError, match="padded"):
        fingerprint(ref, raw, ema, sq, schedule)


def test_adam_order_and_energy_shares():
    m = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW([{"params": list(m.parameters()), "tag": "small"}])
    m(torch.tensor([1.0, 2.0, 0.0])).sum().backward()
    opt.step()
    ck = opt.state_dict()
    states = adam_states(m, [opt], [ck])
    summary = channel_report(states["weight"], {"one": 1, "pair": "x y"})
    assert summary["groups"]["pair"]["share"] == pytest.approx(0.8)
    assert summary["groups"]["pair"]["zero"] == ["y"]
    ck["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError, match="parameter order"):
        adam_states(m, [opt], [ck])


def test_readout_efficiency_and_even_interaction_allocation():
    a = torch.zeros(2, 3)
    b = torch.tensor([[2.0, 3.0, 1.0], [-2.0, 4.0, 0.0]])

    def score(x):
        return x[..., 0] * x[..., 1] + x[..., 2]

    phi = allocate(score, a, b, (1, 1, 1))
    torch.testing.assert_close(phi, torch.tensor([[3.0, 3.0, 1.0], [-4.0, -4.0, 0.0]]).double())
    torch.testing.assert_close(allocate(score, b, a, (1, 1, 1)), -phi)
    with pytest.raises(ValueError):
        allocate(score, a, b, (1, 1))


def test_unique_and_absent_semantics():
    unique = inputs(4, "obs_unique", 0.2, -6)
    assert unique["peak_matched"][:, 0, 0].all()
    assert not unique["peak_matched"][:, 1:, 0].any()
    assert (unique["ll_fwd"][:, 0] > unique["ll_fwd"][:, 1]).all()
    assert not unique["attrib"][:, 1:, 0].any()
    assert not unique["peak_feat"][..., 10].any()
    fixed = inputs(4, "abs_fixed", 0.2, -6)
    torch.testing.assert_close(fixed["ll_fwd"][:, 0], fixed["ll_fwd"][:, 1])
    expected = (fixed["p_pred"][:, 0, 4] / fixed["p_pred"][:, 1, 4]).log()
    torch.testing.assert_close(fixed["attrib"][:, 1, 4, 1] - fixed["attrib"][:, 0, 4, 1], expected)


def test_gaussian_log_likelihood_and_window():
    data = inputs(2, "obs_unique", 0.2, -6)
    calibration = dict(sigma_ppm=2.0, sigma_abs=0.0003, offset_ppm=[0.2, -0.3])
    x, inside = gaussian_edge(data, calibration, 0.01, 0)
    z, _ = gaussian_edge(data, calibration, 0.01, 2)
    _, outside = gaussian_edge(data, calibration, 0.01, 100)
    assert inside.all() and not outside.any()
    torch.testing.assert_close(x[:, 0] - z[:, 0], torch.full((len(x),), 2.0))
    torch.testing.assert_close(x[:, 1:], z[:, 1:])
    batch = inputs(2, "obs_unique", 0.2, -6, edge=(0.01, z))
    torch.testing.assert_close(batch["peak_llr"][:, 0, :4], z)
    assert (batch["peak_llr"][:, 1, 0] == -15.0).all()


def test_real_head_initialization_closure_and_hook_cleanup():
    model = BilateralPairformerV33(
        BilateralPairformerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, frag_post_dim=32)
    ).eval()
    data = inputs(3, "obs_unique", 0.2, -6, template=True)
    cold = measure(model, data)
    assert not cold["phi"].any()
    torch.testing.assert_close(cold["phys"], cold["fwd"])
    with torch.no_grad():
        model.head_out.weight.fill_(0.03)
    trained = measure(model, data)
    assert trained["err"] < 1e-5
    assert trained["phi"].abs().max() > 0
    for intervention in ("intensity", "detector", "candidate_axis"):
        contrast(model, data, intervention)
        torch.testing.assert_close(contrast(model, data, "full"), trained["phys"])
    assert not model.head_norm._forward_pre_hooks
    assert not model.in_proj._forward_pre_hooks
    assert not model.layers[0].cand_attn._forward_hooks
