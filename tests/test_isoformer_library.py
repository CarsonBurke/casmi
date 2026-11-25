import math

import pytest
import torch

from casmi.isoformer.library import (
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryAnalogFusion,
    LibraryDonorReadout,
    LibraryEvidence,
)


def _fixture():
    b, k, p, r, d = 2, 3, 4, 2, 6
    h = torch.arange(b * k * p * d, dtype=torch.float32).reshape(b, k, p, d) / 100
    peak = torch.zeros(b, p, r, PEAK_FEATURES)
    peak[..., 0] = 0.8
    peak[:, 0, :, 1] = torch.tensor([0.7, 0.2])
    peak[:, 1, :, 3] = torch.tensor([0.3, 0.6])
    peak[:, 2, :, 5] = torch.tensor([0.5, 0.2])
    matched = peak[..., [1, 3, 5]].sum(-1) > 0
    direct = peak[..., 1] > 0
    donor = torch.arange(b * r * DONOR_FEATURES, dtype=torch.float32).reshape(b, r, DONOR_FEATURES) / 100
    pair = torch.zeros(b, k, r, PAIR_FEATURES)
    pair[:, 0, :, 0] = torch.tensor([0.8, 0.7])
    pair[:, 1, :, 0] = torch.tensor([0.25, 0.5])
    pair[:, 1, :, 1] = -3
    equal = torch.zeros(b, k, r, dtype=torch.bool)
    equal[:, 0, 0] = True
    peak_valid = torch.ones((b, p), dtype=torch.bool)
    cand_valid = torch.ones((b, k), dtype=torch.bool)
    return h, LibraryEvidence(peak, matched, direct, donor, pair, equal), peak_valid, cand_valid


def _trained_fixture(d=6, *, dropout=0.0, separate_alignments=False):
    model = LibraryAnalogFusion(d, width=4, dropout=dropout, separate_alignments=separate_alignments)
    with torch.no_grad():
        model.query.weight.fill_(0.05)
        model.peak_kv.weight.fill_(0.2)
        model.donor_bias.weight.fill_(0.1)
        model.pair_bias.weight.fill_(0.3)
        model.direct_value.weight.fill_(0.2)
        model.out.weight.fill_(0.4)
    return model


@pytest.mark.parametrize("separate_alignments", [False, True])
def test_zero_init_preserves_hidden_and_base_gradient(separate_alignments):
    h, evidence, peak_valid, cand_valid = _fixture()
    h.requires_grad_()
    model = _trained_fixture(separate_alignments=separate_alignments)
    with torch.no_grad():
        model.out.weight.zero_()
    residual = model(h, evidence, peak_valid, cand_valid)
    assert torch.equal(residual, torch.zeros_like(h))
    (h + residual).square().sum().backward()
    assert torch.equal(h.grad, 2 * h)
    assert torch.count_nonzero(model.out.weight.grad) > 0


@pytest.mark.parametrize("separate_alignments", [False, True])
def test_padding_masks_arbitrary_features_and_gradient(separate_alignments):
    h, evidence, peak_valid, cand_valid = _fixture()
    peak_valid[0, 0] = False
    cand_valid[0, 2] = False
    evidence.peak_valid[0, :, 1] = False
    evidence.peak_valid[1] = False
    measured = evidence.peak_valid & peak_valid[..., None]
    clean = _trained_fixture(separate_alignments=separate_alignments).eval()
    expected = clean(h, evidence, peak_valid, cand_valid)
    donor_valid = measured.any(dim=1)
    pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]
    masked = evidence._replace(
        peak=evidence.peak.masked_fill(~measured[..., None], torch.nan),
        donor=evidence.donor.masked_fill(~donor_valid[..., None], torch.nan),
        pair=evidence.pair.masked_fill(~pair_valid[..., None], torch.nan),
    )
    cells = cand_valid[..., None] & measured.any(dim=-1)[:, None, :]
    h = h.masked_fill(~cells[..., None], torch.nan).requires_grad_()
    actual = clean(h, masked, peak_valid, cand_valid)
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual[~cells]) == 0
    actual.sum().backward()
    assert torch.isfinite(h.grad).all()
    assert torch.count_nonzero(h.grad[~cells]) == 0
    assert all(torch.isfinite(p.grad).all() for p in clean.parameters())


@pytest.mark.parametrize("separate_alignments", [False, True])
def test_candidate_and_reference_permutations(separate_alignments):
    h, evidence, peak_valid, cand_valid = _fixture()
    model = _trained_fixture(separate_alignments=separate_alignments).eval()
    expected = model(h, evidence, peak_valid, cand_valid)
    cols, refs = torch.tensor([2, 0, 1]), torch.tensor([1, 0])
    shuffled = LibraryEvidence(
        evidence.peak[:, :, refs], evidence.peak_valid[:, :, refs], evidence.direct[:, :, refs],
        evidence.donor[:, refs], evidence.pair[:, cols][:, :, refs], evidence.same_key[:, cols][:, :, refs],
    )
    actual = model(h[:, cols], shuffled, peak_valid, cand_valid[:, cols])
    torch.testing.assert_close(actual, expected[:, cols])


@pytest.mark.parametrize("separate_alignments", [False, True])
def test_exact_identity_opens_only_a_direct_ion_path(separate_alignments):
    h, evidence, peak_valid, cand_valid = _fixture()
    model = _trained_fixture(separate_alignments=separate_alignments).eval()
    equal = model(h, evidence, peak_valid, cand_valid)
    other = model(h, evidence._replace(same_key=torch.zeros_like(evidence.same_key)), peak_valid, cand_valid)
    assert ((equal - other)[:, 0, 0] > 0).all()
    assert torch.equal(equal[:, :, 1:], other[:, :, 1:])
    assert torch.equal(equal[:, 1:], other[:, 1:])
    weaker = evidence.peak.clone()
    weaker[:, 1, :, 3] /= 3
    downweighted = model(h, evidence._replace(peak=weaker), peak_valid, cand_valid)
    assert (downweighted[:, :, 1] < equal[:, :, 1]).all()
    assert torch.equal(downweighted[:, :, 0], equal[:, :, 0])


def test_dropout_is_a_whole_query_evidence_mask(monkeypatch):
    h, evidence, peak_valid, cand_valid = _fixture()
    model = _trained_fixture(dropout=0.45)
    expected = model.eval()(h, evidence, peak_valid, cand_valid)

    def draw(shape, *, device):
        assert shape == (h.shape[0], 1, 1)
        return torch.tensor([0.1, 0.8], device=device).reshape(shape)

    monkeypatch.setattr(torch, "rand", draw)
    actual = model.train()(h, evidence, peak_valid, cand_valid)
    assert torch.count_nonzero(actual[0]) == 0
    assert torch.equal(actual[1], expected[1])


def test_candidate_chemistry_can_resolve_simultaneous_alignments():
    model = LibraryAnalogFusion(1, width=1, dropout=0, separate_alignments=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.out.weight[0, 0] = 1
        model.peak_kv.weight[1, 1] = 1
        model.peak_kv.weight[1, 3] = 2
        model.peak_kv.weight[1, 5] = 3
        model.alignment_bias[:, 0] = torch.tensor([math.log(4), -math.log(4), 0.0])
    h = torch.zeros(1, 2, 1, 1)
    peak = torch.tensor([[[[1.0, 1.0, 0, 1.0, 0, 1.0, 0]]]])
    active = torch.ones(1, 1, 1, dtype=torch.bool)
    pair = torch.zeros(1, 2, 1, PAIR_FEATURES)
    pair[0, 1, 0, 0] = 1
    evidence = LibraryEvidence(
        peak, active, active, torch.zeros(1, 1, DONOR_FEATURES), pair, torch.zeros(1, 2, 1, dtype=torch.bool),
    )
    residual = model(h, evidence, active.squeeze(-1), torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(residual.flatten(), torch.tensor([1.5, 1.2]))
    residual.sum().backward()
    assert torch.count_nonzero(model.alignment_bias.grad) > 0

    # Distinct local peak states can select different modes even when the
    # two candidates have identical candidate–donor chemistry features.
    with torch.no_grad():
        model.alignment_bias.zero_()
        model.query.weight.fill_(1)
        model.peak_kv.weight[0, 1] = 1
        model.peak_kv.weight[0, 5] = -1
    grounded = torch.tensor([math.log(4), -math.log(4)]).reshape_as(h)
    shared = evidence._replace(pair=torch.zeros_like(pair))
    read = model(grounded, shared, active.squeeze(-1), torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(read.flatten(), torch.tensor([1.08, 2.28]))


def test_legacy_library_parameters_load_strictly_in_default_arm():
    legacy = _trained_fixture()
    assert set(legacy.state_dict()) == {
        "query.weight", "peak_kv.weight", "donor_bias.weight", "pair_bias.weight", "direct_value.weight", "out.weight",
    }
    restored = LibraryAnalogFusion(6, width=4, dropout=0.0)
    restored.load_state_dict(legacy.state_dict())
    inputs = _fixture()
    assert torch.equal(restored(*inputs), legacy(*inputs))


def test_single_direct_hypothesis_preserves_exact_reference_read():
    h, evidence, peak_valid, cand_valid = _fixture()
    peak = evidence.peak.clone()
    peak[..., 3:] = 0
    exact = evidence._replace(peak=peak, peak_valid=evidence.direct)
    legacy = _trained_fixture()
    separate = _trained_fixture(separate_alignments=True)
    expected = legacy(h, exact, peak_valid, cand_valid)
    actual = separate(h, exact, peak_valid, cand_valid)
    torch.testing.assert_close(actual, expected)


def _trained_donor_readout(d=8, *, dropout=0.0):
    model = LibraryDonorReadout(d, d_lib=8, n_heads=2, dropout=dropout)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.15)
    return model


def test_donor_readout_zero_init_and_grad():
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    ctx_mask = torch.ones((b, k), dtype=torch.bool)
    w_peak = torch.full((b, p), 1.0 / p)
    model = LibraryDonorReadout(d, d_lib=8, n_heads=2, dropout=0.0)
    out = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
    assert torch.equal(out, torch.zeros(b, k, d))
    out.sum().backward()
    assert torch.count_nonzero(model.analog_out.weight.grad) > 0
    assert torch.count_nonzero(model.exact_out.weight.grad) > 0


def test_donor_readout_padding_nan_safety():
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    peak_valid[0, 0] = False
    cand_valid[0, 2] = False
    evidence.peak_valid[0, :, 1] = False
    evidence.peak_valid[1] = False
    ctx_mask = cand_valid.clone()
    w_peak = torch.full((b, p), 1.0 / p)
    measured = evidence.peak_valid & peak_valid[..., None]
    donor_valid = measured.any(dim=1)
    pair_valid = cand_valid[:, :, None] & donor_valid[:, None, :]

    model = _trained_donor_readout(d=d).eval()
    expected = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
    masked = evidence._replace(
        peak=evidence.peak.masked_fill(~measured[..., None], torch.nan),
        donor=evidence.donor.masked_fill(~donor_valid[..., None], torch.nan),
        pair=evidence.pair.masked_fill(~pair_valid[..., None], torch.nan),
    )
    w_nan = w_peak.masked_fill(~peak_valid, torch.nan)
    actual = model(masked, peak_valid, cand_valid, ctx_mask, w_nan)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(actual[0, 2]) == 0
    assert torch.count_nonzero(actual[1]) == 0
    actual.sum().backward()
    assert all(torch.isfinite(param.grad).all() for param in model.parameters())


def test_donor_readout_permutations_and_tail_decoy_immunity():
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    ctx_mask = torch.tensor([[True, True, False], [True, True, False]])
    w_peak = torch.linspace(0.1, 0.4, p).expand(b, p)
    model = _trained_donor_readout(d=d).eval()
    expected = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)

    # Candidate & reference permutations
    cols, refs = torch.tensor([2, 0, 1]), torch.tensor([1, 0])
    shuffled = LibraryEvidence(
        evidence.peak[:, :, refs], evidence.peak_valid[:, :, refs], evidence.direct[:, :, refs],
        evidence.donor[:, refs], evidence.pair[:, cols][:, :, refs], evidence.same_key[:, cols][:, :, refs],
    )
    actual = model(shuffled, peak_valid, cand_valid[:, cols], ctx_mask[:, cols], w_peak)
    torch.testing.assert_close(actual, expected[:, cols], atol=1e-5, rtol=1e-5)

    # Tail decoy (ctx_mask=False, col 2) perturbation must NEVER alter ctx_mask candidates (cols 0, 1)
    pair_mod = evidence.pair.clone()
    pair_mod[:, 2, :, 0] = 0.99
    pair_mod[:, 2, :, 1] = 15.0
    actual_mod = model(evidence._replace(pair=pair_mod), peak_valid, cand_valid, ctx_mask, w_peak)
    torch.testing.assert_close(actual_mod[:, :2], expected[:, :2], atol=0.0, rtol=0.0)


def test_donor_readout_analog_exact_separation_and_tanimoto_sensitivity():
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    ctx_mask = cand_valid.clone()
    w_peak = torch.full((b, p), 1.0 / p)
    model = _trained_donor_readout(d=d).eval()

    # Zeroing exact_out leaves purely non-same_key bags untouched
    no_sk = evidence._replace(same_key=torch.zeros_like(evidence.same_key))
    base_no_sk = model(no_sk, peak_valid, cand_valid, ctx_mask, w_peak)
    with torch.no_grad():
        saved_exact = model.exact_out.weight.clone()
        model.exact_out.weight.zero_()
    only_analog = model(no_sk, peak_valid, cand_valid, ctx_mask, w_peak)
    torch.testing.assert_close(only_analog, base_no_sk, atol=0.0, rtol=0.0)

    # Raising candidate 1's Tanimoto strictly changes analog readout
    higher_tan = no_sk.pair.clone()
    higher_tan[:, 1, :, 0] = 0.95
    shifted_analog = model(no_sk._replace(pair=higher_tan), peak_valid, cand_valid, ctx_mask, w_peak)
    assert not torch.allclose(shifted_analog[:, 1], only_analog[:, 1])

    # Restoring exact_out activates same_key candidate (0, 0) without touching exact-free candidates when analog_out=0
    with torch.no_grad():
        model.exact_out.weight.copy_(saved_exact)
        model.analog_out.weight.zero_()
    only_exact = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
    assert torch.count_nonzero(only_exact[:, 0]) > 0
    assert torch.count_nonzero(only_exact[:, 1:]) == 0


def test_donor_readout_independent_branch_dropout(monkeypatch):
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    ctx_mask = cand_valid.clone()
    w_peak = torch.full((b, p), 1.0 / p)
    model = _trained_donor_readout(d=d, dropout=0.25)

    draws = iter([
        torch.tensor([[[0.1]], [[0.9]]]),  # analog: drop b=0, keep b=1
        torch.tensor([[[0.9]], [[0.1]]]),  # exact: keep b=0, drop b=1
    ])
    monkeypatch.setattr(torch, "rand", lambda shape, *, device: next(draws).to(device))
    out = model.train()(evidence, peak_valid, cand_valid, ctx_mask, w_peak)

    # b=0 should equal exact-only; b=1 should equal analog-only
    model.eval()
    with torch.no_grad():
        a_w, e_w = model.analog_out.weight.clone(), model.exact_out.weight.clone()
        model.analog_out.weight.zero_()
        ref_exact = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
        model.analog_out.weight.copy_(a_w)
        model.exact_out.weight.zero_()
        ref_analog = model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
        model.exact_out.weight.copy_(e_w)
    torch.testing.assert_close(out[0], ref_exact[0])
    torch.testing.assert_close(out[1], ref_analog[1])


def test_donor_only_tail_abi_analog_only_and_peak_parity():
    h, evidence, peak_valid, cand_valid = _fixture()
    b, k, p, d = h.shape
    r_peak = evidence.peak.shape[2]
    r_extra = 25 - r_peak
    ctx_mask = cand_valid.clone()
    w_peak = torch.full((b, p), 1.0 / p)
    peak_model = _trained_fixture(d=d, separate_alignments=True).eval()
    donor_model = _trained_donor_readout(d=d).eval()

    # Extend donor/pair/same_key by r_extra tail slots (all masked False initially -> bit-identical to R_peak!)
    donor_ext = torch.cat((evidence.donor, torch.full((b, r_extra, DONOR_FEATURES), float("nan"))), dim=1)
    pair_ext = torch.cat((evidence.pair, torch.full((b, k, r_extra, PAIR_FEATURES), float("nan"))), dim=2)
    sk_ext = torch.cat((evidence.same_key, torch.ones((b, k, r_extra), dtype=torch.bool)), dim=2)
    dv_false = torch.cat((torch.ones((b, r_peak), dtype=torch.bool), torch.zeros((b, r_extra), dtype=torch.bool)), dim=1)
    ev_tail_off = LibraryEvidence(
        evidence.peak, evidence.peak_valid, evidence.direct, donor_ext, pair_ext, sk_ext, dv_false,
    )
    torch.testing.assert_close(peak_model(h, ev_tail_off, peak_valid, cand_valid), peak_model(h, evidence, peak_valid, cand_valid))
    torch.testing.assert_close(
        donor_model(ev_tail_off, peak_valid, cand_valid, ctx_mask, w_peak),
        donor_model(evidence, peak_valid, cand_valid, ctx_mask, w_peak),
        atol=1e-6, rtol=1e-6,
    )

    # Activate tail slot 0 with valid analog features (same_key=False on tail): affects analog readout, leaves peak_model identical!
    donor_on = torch.cat((evidence.donor, torch.full((b, r_extra, DONOR_FEATURES), 0.7)), dim=1)
    pair_on = torch.cat((evidence.pair, torch.zeros((b, k, r_extra, PAIR_FEATURES))), dim=2)
    pair_on[:, 1, r_peak, 0] = 0.92
    sk_on = torch.cat((evidence.same_key, torch.zeros((b, k, r_extra), dtype=torch.bool)), dim=2)
    dv_on = dv_false.clone()
    dv_on[:, r_peak] = True
    ev_tail_on = LibraryEvidence(evidence.peak, evidence.peak_valid, evidence.direct, donor_on, pair_on, sk_on, dv_on)
    torch.testing.assert_close(peak_model(h, ev_tail_on, peak_valid, cand_valid), peak_model(h, evidence, peak_valid, cand_valid))
    out_on = donor_model(ev_tail_on, peak_valid, cand_valid, ctx_mask, w_peak)
    out_base = donor_model(evidence, peak_valid, cand_valid, ctx_mask, w_peak)
    assert torch.isfinite(out_on).all()
    assert not torch.allclose(out_on, out_base)
    unreadable = torch.zeros_like(peak_valid)
    assert not donor_model(ev_tail_on, unreadable, cand_valid, ctx_mask, w_peak).count_nonzero()

    # Even if same_key=True on tail slot, exact_branch MUST stay masked out on tail (zero leak into exact_out!)
    sk_bad = sk_on.clone()
    sk_bad[:, 1, r_peak] = True
    ev_tail_sk = ev_tail_on._replace(same_key=sk_bad)
    with torch.no_grad():
        donor_model.analog_out.weight.zero_()
    torch.testing.assert_close(
        donor_model(ev_tail_sk, peak_valid, cand_valid, ctx_mask, w_peak),
        donor_model(evidence, peak_valid, cand_valid, ctx_mask, w_peak),
        atol=1e-6, rtol=1e-6,
    )


def test_flash_analog_keeps_legacy_parameters_and_zero_initial_scores():
    h, evidence, peak_valid, cand_valid = _fixture()
    d = h.shape[-1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        old = LibraryDonorReadout(d, d_lib=8, n_heads=2, dropout=0.0)
        next_random = torch.rand(4)
        torch.manual_seed(123)
        new = LibraryDonorReadout(d, d_lib=8, n_heads=2, dropout=0.0, flash_analog=True)
        assert torch.equal(torch.rand(4), next_random)
    contrast = new.state_dict()
    assert set(contrast) - set(old.state_dict()) == {"analog_flash_proj.weight"}
    assert all(torch.equal(value, contrast[name]) for name, value in old.state_dict().items())

    old = _trained_donor_readout(d=d).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing == ["analog_flash_proj.weight"] and not unexpected
    flash = torch.tensor([[0.4, 0.7], [0.5, 0.0]])
    augmented = evidence._replace(flash_entropy=flash, same_metric_key=evidence.same_key)
    ctx, w_peak = cand_valid, peak_valid.float()
    expected = old(evidence, peak_valid, cand_valid, ctx, w_peak)
    assert torch.equal(old(augmented, peak_valid, cand_valid, ctx, w_peak), expected)
    assert torch.equal(new(augmented, peak_valid, cand_valid, ctx, w_peak), expected)

    for invalid in (
        evidence, augmented._replace(same_metric_key=None), augmented._replace(flash_entropy=flash[:, :1]),
        augmented._replace(same_metric_key=evidence.same_key.float()),
    ):
        with pytest.raises(ValueError, match="flash_entropy.*same_metric_key"):
            new(invalid, peak_valid, cand_valid, ctx, w_peak)


@pytest.mark.parametrize("width", [2, 25])
def test_flash_analog_features_exclude_literal_self_without_changing_exact_branch(width):
    h, legacy, peak_valid, cand_valid = _fixture()
    b, k, _, d = h.shape
    r_peak = legacy.peak.shape[2]
    tail = width - r_peak
    donor = torch.nn.functional.pad(legacy.donor, (0, 0, 0, tail))
    pair = torch.nn.functional.pad(legacy.pair, (0, 0, 0, tail))
    same_key = torch.nn.functional.pad(legacy.same_key, (0, tail))
    donor_valid = torch.zeros((b, width), dtype=torch.bool)
    donor_valid[:, :r_peak] = True
    flash = torch.zeros((b, width))
    flash[:, :2] = torch.tensor([0.6, 0.3])
    if tail:
        donor_valid[:, -1] = True
        donor[:, -1, :2] = torch.tensor([0.5, 0.7])
        flash[:, -1] = 0.9
        pair[:, :, -1, 0] = 0.9
    own = same_key.clone()
    own[:, 1, -1] = True
    evidence = legacy._replace(
        donor=donor, pair=pair, same_key=same_key, donor_valid=donor_valid,
        flash_entropy=flash, same_metric_key=own,
    )
    model = LibraryDonorReadout(d, d_lib=8, n_heads=2, dropout=0.0, flash_analog=True).eval()
    model.load_state_dict(_trained_donor_readout(d=d).state_dict(), strict=False)
    with torch.no_grad():
        model.analog_flash_proj.weight.fill_(0.15)
    captured = []
    handle = model.analog_flash_proj.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    w_peak = peak_valid.float()
    expected = model(evidence, peak_valid, cand_valid, cand_valid, w_peak)
    handle.remove()
    features, = captured
    admitted = donor_valid[0] & ~own[0, 1]
    admissible_flash = flash[0, admitted]
    tan = pair[0, 1, admitted, 0]
    weights = admissible_flash.pow(4)
    ref_features = torch.stack((
        admissible_flash, torch.ones_like(tan), tan * admissible_flash, tan * weights,
        ((tan * weights).sum() / weights.sum()).expand_as(tan),
    ), dim=-1)
    torch.testing.assert_close(features[0, 1, admitted], ref_features)
    assert not features[0, 1, ~admitted].count_nonzero()

    poisoned = pair.clone()
    poisoned[:, 1, -1] = torch.nan
    assert torch.equal(model(evidence._replace(pair=poisoned), peak_valid, cand_valid, cand_valid, w_peak), expected)
    absent = model(evidence._replace(flash_entropy=torch.zeros_like(flash)), peak_valid, cand_valid, cand_valid, w_peak)
    assert (expected[:, 1] - absent[:, 1]).abs().max() > 1e-5
    expected.sum().backward()
    assert model.analog_flash_proj.weight.grad.count_nonzero()

    # The unsupported literal own donor never enters exact readout. The authorized donor keeps its old read.
    with torch.no_grad():
        model.analog_out.weight.zero_()
    exact = model(evidence, peak_valid, cand_valid, cand_valid, w_peak)
    assert exact[:, 0].count_nonzero()
    assert not exact[:, 1].count_nonzero()
    changed = evidence._replace(flash_entropy=torch.zeros_like(flash), same_metric_key=~own)
    assert torch.equal(model(changed, peak_valid, cand_valid, cand_valid, w_peak), exact)
