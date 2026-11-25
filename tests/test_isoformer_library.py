import math

import pytest
import torch

from casmi.isoformer.library import (
    DONOR_FEATURES,
    PAIR_FEATURES,
    PEAK_FEATURES,
    LibraryAnalogFusion,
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
