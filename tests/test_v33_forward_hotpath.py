"""The joint model can skip empty energy lanes and check drift as a batch."""

from dataclasses import replace

import numpy as np
import pytest
import test_joint_forward_pairformer_v33 as fixture
import torch

from casmi.v33 import joint_forward_pairformer as joint

toy_world = fixture.toy_world


def test_compact_guard_matches_individual_fields_and_excludes_unselected_candidates():
    chosen = np.array([[True, False, True], [False, True, False]])
    mask = torch.from_numpy(chosen)
    ref = {
        "ll": torch.ones(2, 3),
        "peak": torch.zeros(2, 3, 7),
        "post": torch.full((2, 3, 7, 17), 3.0),
        "other": torch.full((2, 3), 0.1),
        "off": torch.empty(2, 3, 0),
    }
    grad = {}
    for i, (key, value) in enumerate(ref.items()):
        estimate = value + 1e-6 * (i + 1)
        estimate[~mask] = torch.nan
        grad[key] = estimate.requires_grad_()
    expected = [joint.bitwise_value_replace_checked(ref[k], v, mask)[1:] for k, v in grad.items()]
    assert joint._check_hybrid_grid(ref, grad, chosen) == tuple(np.max(expected, axis=0))
    assert joint._check_hybrid_grid(ref, grad, np.zeros_like(chosen)) == (0.0, 0.0)
    with torch.no_grad():
        grad["post"][1, 1, 3, 9] = torch.nan
    with pytest.raises(RuntimeError, match="divergence on 'post'"):
        joint._check_hybrid_grid(ref, grad, chosen)


def test_compact_guard_keeps_bf16_scale_and_outlier_limits_per_field():
    chosen = np.ones((1, 2), dtype=bool)
    ref = {
        "ll": torch.full((1, 2, 200), 100.0, dtype=torch.bfloat16),
        "p": torch.full((1, 2, 200), 0.25, dtype=torch.bfloat16),
    }
    grad = {k: v.clone().requires_grad_() for k, v in ref.items()}
    with torch.no_grad():
        grad["ll"].add_(0.5)
        grad["p"].add_(0.005)
    peak, rel = joint._check_hybrid_grid(ref, grad, chosen)
    assert peak == 0.5 and 0 < rel < 0.05
    with torch.no_grad():
        grad["p"].add_(0.04)
    with pytest.raises(RuntimeError, match="divergence on 'p'"):
        joint._check_hybrid_grid(ref, grad, chosen)
    # Exceeds only the peak threshold, on a single coordinate.
    with torch.no_grad():
        grad["p"].copy_(ref["p"])
        grad["p"][0, 0, 0] += 0.16
    with pytest.raises(RuntimeError, match="divergence on 'p'"):
        joint._check_hybrid_grid(ref, grad, chosen)


@pytest.mark.parametrize("n_steps", [1, 2, 0], ids=["single", "stepped", "missing"])
def test_active_energy_passes_match_full_scores_and_gradients(toy_world, monkeypatch, n_steps):
    model = fixture._make_joint_model(len(toy_world["adducts"]), k_grad=6)
    model.forward_model.cfg.checkpoint_energies = True
    bag = toy_world["bags"][0]
    packed = toy_world["packed"]
    ce = np.full_like(packed.ce, np.nan)
    ce[bag.scan_ids[0], 0] = 35.0
    ce[bag.scan_ids[1], :n_steps] = [40.0, 20.0][:n_steps]
    packed = replace(packed, ce=ce)
    n_full = model.forward_model.cfg.n_energies
    evaluate_energy = joint._identical_energy_capped_single_k
    calls = []

    def count_energy(*args, **kwargs):
        calls.append(1)
        return evaluate_energy(*args, **kwargs)

    monkeypatch.setattr(joint, "_identical_energy_capped_single_k", count_energy)

    def run(expected_width):
        model.zero_grad(set_to_none=True)
        calls.clear()
        out = model([bag], toy_world["ms"], packed, return_debug=True)
        assert len(calls) == expected_width
        loss, _ = joint.joint_v33_loss(out)
        loss.backward()
        return (
            {key: out[key].detach() for key in ("ll_total", "ll_fwd", "p_pred", "attrib", "frag_post")},
            {key: p.grad for key, p in model.named_parameters() if p.grad is not None},
        )

    sliced = run(n_steps or n_full)
    monkeypatch.setattr(
        joint, "_active_energy_width", lambda live, valid: valid.new_tensor(n_full, dtype=torch.long)
    )
    reference = run(n_full)
    torch.testing.assert_close(sliced, reference)
