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


def _trained_fixture(d=6, *, dropout=0.0):
    model = LibraryAnalogFusion(d, width=4, dropout=dropout)
    with torch.no_grad():
        model.query.weight.fill_(0.05)
        model.peak_kv.weight.fill_(0.2)
        model.donor_bias.weight.fill_(0.1)
        model.pair_bias.weight.fill_(0.3)
        model.direct_value.weight.fill_(0.2)
        model.out.weight.fill_(0.4)
    return model


def test_zero_init_preserves_hidden_and_base_gradient():
    h, evidence, peak_valid, cand_valid = _fixture()
    h.requires_grad_()
    model = _trained_fixture()
    with torch.no_grad():
        model.out.weight.zero_()
    residual = model(h, evidence, peak_valid, cand_valid)
    assert torch.equal(residual, torch.zeros_like(h))
    (h + residual).square().sum().backward()
    assert torch.equal(h.grad, 2 * h)
    assert torch.count_nonzero(model.out.weight.grad) > 0


def test_padding_masks_arbitrary_features_and_gradient():
    h, evidence, peak_valid, cand_valid = _fixture()
    peak_valid[0, 0] = False
    cand_valid[0, 2] = False
    evidence.peak_valid[0, :, 1] = False
    evidence.peak_valid[1] = False
    measured = evidence.peak_valid & peak_valid[..., None]
    clean = _trained_fixture().eval()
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


def test_candidate_and_reference_permutations():
    h, evidence, peak_valid, cand_valid = _fixture()
    model = _trained_fixture().eval()
    expected = model(h, evidence, peak_valid, cand_valid)
    cols, refs = torch.tensor([2, 0, 1]), torch.tensor([1, 0])
    shuffled = LibraryEvidence(
        evidence.peak[:, :, refs], evidence.peak_valid[:, :, refs], evidence.direct[:, :, refs],
        evidence.donor[:, refs], evidence.pair[:, cols][:, :, refs], evidence.same_key[:, cols][:, :, refs],
    )
    actual = model(h[:, cols], shuffled, peak_valid, cand_valid[:, cols])
    torch.testing.assert_close(actual, expected[:, cols])


def test_exact_identity_opens_only_a_direct_ion_path():
    h, evidence, peak_valid, cand_valid = _fixture()
    model = _trained_fixture().eval()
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
