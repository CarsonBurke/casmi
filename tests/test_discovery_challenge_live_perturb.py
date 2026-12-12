import pytest
import torch

from scripts.discovery import challenge_live_perturb as perturb


def batch():
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    a = torch.tensor([[115.004, 210.999, 237.861, 0], [159.824, 348.092, 0, 0]])
    pmz = torch.tensor([[245.779, 245.779, 245.779, 0], [364.798, 364.798, 0, 0]])
    indicator = torch.tensor([[0, 0, 1, 0], [0, 1, 0, 0]])
    return dict(
        peak_valid=valid,
        peak_mz=a,
        precursor_mz=pmz,
        rel_int=0.2 * valid,
        log_int=0.67 * valid,
        ce_norm=0.15 * indicator,
        has_ce=valid.float(),
        scan_idx=indicator,
        adduct_id=indicator,
        polarity=indicator,
        instrument_id=indicator,
        bag_iso_feats=torch.zeros(2, 8),
    )


def test_grid_widths_and_rotation_preserve_the_selected_multisets_and_padding():
    x = torch.tensor([102.037, 445.463, 742.714, 1358.822])
    torch.testing.assert_close(perturb.quantize(x, "mz"), torch.tensor([102.04, 445.46, 742.7, 1359.0]))
    torch.testing.assert_close(perturb.quantize(x, "nl"), torch.tensor([102.04, 445.5, 743.0, 1359.0]))
    torch.testing.assert_close(perturb.quantize(x, "pmz"), torch.tensor([102.0, 445.5, 742.5, 1359.0]))
    data = batch()
    pos = perturb.permutation(data["peak_valid"])
    assert pos.tolist() == [[1, 2, 0, 3], [1, 0, 2, 3]]
    aligned = perturb.intervene(data, "rotate_tuple", pos)
    shifted = perturb.intervene(data, "rotate_context", pos)
    assert torch.equal(aligned["peak_valid"], data["peak_valid"])
    for key in perturb.CONTEXT:
        assert torch.equal(aligned[key], shifted[key])
    assert torch.equal(shifted["peak_mz"], data["peak_mz"])
    assert not torch.equal(aligned["peak_mz"], shifted["peak_mz"])
    with pytest.raises(ValueError):
        perturb.intervene(data, "unset", pos)


def test_original_peak_model_order_and_channel_hooks_revert_every_time():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        net = perturb.pack.window.Spec2FPv4Retriever(
            dict(
                d_model=16,
                n_heads=2,
                d_ff=32,
                n_layers=1,
                d_head_hidden=32,
                d_aux_hidden=16,
                d_joint_hidden=16,
                d_joint=8,
                n_mz_freqs=8,
                fp_bits=64,
            )
        ).eval()
    data = batch()
    order = perturb.permutation(data["peak_valid"])
    with torch.inference_mode():
        initial = perturb.measured(net, data, "native", order)
        shuffled = perturb.measured(net, data, "rotate_tuple", order)
        for a, b in zip(initial, shuffled, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        for arm in perturb.MEASURED[2:]:
            changed = perturb.measured(net, data, arm, order)
            assert not torch.equal(initial[0], changed[0])
            assert all(not block._forward_pre_hooks for block in (net.mz_enc, net.nl_enc, net.pmz_enc))
            restored = perturb.measured(net, data, "native", order)
            assert torch.equal(initial[0], restored[0])


def test_cls_precision_control_keeps_subsequent_precursor_treatment_and_original_peak_inputs():
    from scripts.discovery import challenge_live_precision as precision

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(36)
        net = perturb.pack.window.Spec2FPv4Retriever(
            dict(
                d_model=16,
                n_heads=2,
                d_ff=32,
                n_layers=1,
                d_head_hidden=32,
                d_aux_hidden=16,
                d_joint_hidden=16,
                d_joint=8,
                n_mz_freqs=8,
                fp_bits=64,
            )
        ).eval()
    data = batch()
    fixed = precision.FixedMass(net, data)
    order = perturb.permutation(data["peak_valid"])
    with torch.inference_mode():
        for arm in perturb.MEASURED:
            actual = perturb.measured(fixed, data, arm, order)
            base = perturb.measured(net, data, arm, order)
            for a, b in zip(actual, base, strict=True):
                assert torch.equal(a, b)
        assert fixed.shifts().shape == (2, 2)
        fixed.target.add_(0.5)
        changed = perturb.measured(fixed, data, "native", order)
        assert not torch.equal(changed[0], perturb.measured(net, data, "native", order)[0])
