import numpy as np
import torch

from casmi.chem import ELEMENTS
from casmi.spec2fp.odds import linear_terms, log_ratio
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.substructure import SubstructureTrunk, acquisition_features, unpack_bits


def test_packed_msbf_bits_and_centered_odds():
    packed = torch.tensor([[129], [64], [254]], dtype=torch.uint8)
    bits = unpack_bits(packed)
    np.testing.assert_array_equal(bits, np.unpackbits(packed.numpy(), axis=-1))
    prior = torch.randn(2, 8)
    residual = torch.randn(2, 8)
    reference = torch.randn(2, 8)
    logits = prior + residual - reference
    slope, offset = linear_terms(prior, residual - reference)
    got = log_ratio(bits, slope, offset)
    expected = (torch.distributions.Bernoulli(logits=logits[:, None]).log_prob(bits[None].float())
                - torch.distributions.Bernoulli(logits=prior[:, None]).log_prob(bits[None].float())).sum(-1)
    torch.testing.assert_close(got, expected)
    assert torch.equal(got.argsort(-1), (slope @ bits.float().T).argsort(-1))


def test_analog_bce_is_masked_and_supervises_spectrum():
    cfg = SpecWorldConfig(d_model=32, n_heads=4, spec_layers=1, d_slot=8, dropout=0.)
    model = SubstructureTrunk(cfg, n_adducts=2, bits=8)
    spec = SpecAnalogBatch(
        torch.tensor([[40., 72.], [41., 75.]]), torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.long),
        torch.ones(2, 2, dtype=torch.bool), torch.zeros(2, 1, dtype=torch.long), torch.full((2, 1, 3), 20.),
        torch.full((2, 1), 100.), torch.ones(2, 1, dtype=torch.long),
        torch.tensor([[[40., 72.]], [[41., 75.]]]), torch.ones(2, 1, 2),
        torch.full((2, 1), 100.), torch.tensor([[False], [True]]),
        analog_adduct=torch.zeros(2, 1, dtype=torch.long),
    )
    formula = torch.ones(2, len(ELEMENTS))
    absent = torch.zeros(2, 1, 8)
    changed = torch.ones_like(absent)
    _, prior, null = model(spec, formula, absent)
    _, _, transfer = model(spec, formula, changed)
    torch.testing.assert_close(transfer[0], null[0])
    assert not torch.allclose(transfer[1], null[1])
    nuisance = acquisition_features(formula, spec, 2)
    assert torch.isfinite(nuisance).all()
    posterior_loss = torch.nn.functional.binary_cross_entropy_with_logits(prior.detach() + transfer, formula[:, :8])
    posterior_loss.backward()
    assert model.prior[0].weight.grad is None
    assert model.peak_proj.weight.grad.abs().sum() > 0
    assert model.donor_structure.weight.grad.abs().sum() > 0


def test_alignment_weights_distinguish_own_donor_fingerprints():
    from dataclasses import replace

    from scripts.specworld.train_substructure_v5 import mask_acquisition

    cfg = SpecWorldConfig(d_model=32, n_heads=4, spec_layers=1, d_slot=8, dropout=0.)
    model = SubstructureTrunk(cfg, n_adducts=2, bits=8, aligned_donors=True)
    spec = SpecAnalogBatch(
        torch.tensor([[40., 72.]]), torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.long), torch.full((1, 1, 3), 20.),
        torch.full((1, 1), 100.), torch.ones(1, 1, dtype=torch.long),
        torch.tensor([[[40., 72.], [51., 62.]]]), torch.ones(1, 2, 2),
        torch.full((1, 2), 100.), torch.tensor([[True, True]]),
        analog_adduct=torch.zeros(1, 2, dtype=torch.long),
    )
    formula = torch.ones(1, len(ELEMENTS))
    donor = torch.ones(1, 2, 8)
    donor[:, 0] = 0
    state, _, residual = model(spec, formula, donor)
    torch.testing.assert_close(state.analog_support, torch.tensor([[1., 0.]]))
    _, _, permuted = model(spec, formula, donor.flip(1))
    assert not torch.allclose(residual, permuted)
    _, same = model.bit_logits(replace(state, analog_support=None), spec, formula, donor)
    _, other = model.bit_logits(replace(state, analog_support=None), spec, formula, donor.flip(1))
    torch.testing.assert_close(same, other)
    dropped = mask_acquisition(spec, torch.tensor([True]), torch.tensor([[True, False]]))
    assert dropped.scan_ce.isnan().all()
    assert torch.equal(dropped.analog_valid, torch.tensor([[False, True]]))
    assert spec.scan_ce.isfinite().all() and spec.analog_valid.all()
    _, _, without_dropped_fp = model(dropped, formula, donor)
    _, _, with_changed_dropped_fp = model(dropped, formula, torch.ones_like(donor))
    torch.testing.assert_close(without_dropped_fp, with_changed_dropped_fp)


def test_shared_spectrum_context_preserves_each_formula_bit_law():
    cfg = SpecWorldConfig(d_model=32, n_heads=4, spec_layers=1, d_slot=8, dropout=0.)
    model = SubstructureTrunk(cfg, n_adducts=2, bits=8, aligned_donors=True)
    query = torch.arange(64).reshape(2, 32).float() / 16
    supports = torch.tensor([[.7, .2], [0., 0.]])
    valid = torch.tensor([[True, True], [False, False]])
    donor = torch.arange(32).reshape(2, 2, 8) % 2
    formula = torch.arange(4 * len(ELEMENTS)).reshape(4, -1).float() / 32
    selected = torch.tensor([1, 0, 1, 0])
    shared = model.bit_context(query, supports, valid, donor)
    separate = model.bit_logits_from_query(query[selected], supports[selected], valid[selected], formula, donor[selected])
    supplied = model.bit_logits_from_context(tuple(field[selected] for field in shared), formula)
    for actual, expected in zip(supplied, separate, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)


def test_formula_geometry_uses_the_same_projection_on_fixed_and_whole():
    from casmi.chem import MORGAN_BITS
    from scripts.specworld.evaluate_substructure_v2 import formula_geometry

    rng = np.random.default_rng(0)
    bits = (rng.uniform(size=(40, MORGAN_BITS)) > .975).astype(np.uint8)
    packed = np.packbits(bits, axis=1).view(np.uint64)
    w = rng.normal(size=(5, MORGAN_BITS))
    actual, raw = formula_geometry(packed, None, w)
    fixed, _ = formula_geometry(packed, packed[[8, 13, 15, 37]], w)
    np.testing.assert_allclose(raw, bits @ w.T, atol=1e-10)
    np.testing.assert_allclose(actual.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose((bits.sum(1) - bits.sum(1).mean()) @ actual, 0, atol=1e-10)
    np.testing.assert_allclose(fixed, actual[[8, 13, 15, 37]], atol=1e-10)


def test_empirical_null_standardization_matches_direct_drawing_scores():
    from scripts.specworld.null_standardize import covariance, quadratic_variance

    rng = torch.Generator().manual_seed(81)
    wrong = torch.randn(33, 12, generator=rng) * torch.arange(1, 13)
    bits = torch.randint(0, 2, (15, 12), generator=rng).float()
    bits[:, 0] = 1
    weights, cov = covariance(wrong)
    mu = weights @ bits.T
    sd = quadratic_variance(bits, cov).sqrt()
    observed = wrong @ bits.T
    torch.testing.assert_close(mu, observed.mean(0))
    torch.testing.assert_close(sd, observed.std(0, correction=0))
    projected = (observed - mu) / sd
    torch.testing.assert_close(projected.mean(0), torch.zeros(15), atol=1e-6, rtol=0)
    torch.testing.assert_close(projected.std(0, correction=0), torch.ones(15))


def test_sparse_extra_families_match_packed_msb_and_restore_drawing_order():
    from scripts.specworld.evaluate_substructure_families import candidate_scale, stream_shard
    from scripts.specworld.substructure_families import (
        CANDIDATE_L2_SCALE,
        EXTRA_BITS,
        pack_presence,
        packed_nnz,
    )

    ind = np.array([0, 15, 2048, 5, 4096, EXTRA_BITS + 9, 33], dtype=np.uint16)
    off = np.array([0, 3, 6, 7], dtype=np.int64)
    rows = np.array([2, 0, 1], dtype=np.int64)
    bits = np.unpackbits(pack_presence(ind, off, rows), axis=1)
    weights = np.random.default_rng(7).normal(size=(3, EXTRA_BITS)).astype(np.float32)
    group = np.array([0, 0, 1], dtype=np.int32)
    row_off = np.array([0, 2, 3], dtype=np.int64)
    query_off = np.array([0, 2, 3], dtype=np.int64)
    score_off = np.array([0, 4, 5], dtype=np.int64)
    out = np.full(5, np.nan)
    stream_shard(ind, off, np.arange(3), np.argsort(rows), group, row_off, query_off, score_off, weights, out)
    expected = np.r_[(bits[:2] @ weights[:2].T).ravel(), bits[-1] @ weights[-1]]
    np.testing.assert_allclose(out, expected, atol=1e-7)
    counts = np.empty(len(rows), dtype=np.uint16)
    stream_shard(ind, off, np.arange(3), np.argsort(rows), group, row_off, query_off, score_off, weights, out, counts)
    np.testing.assert_array_equal(counts, packed_nnz(np.packbits(bits, axis=1)))
    np.testing.assert_allclose(out, expected, atol=1e-7)
    np.testing.assert_allclose(candidate_scale(counts), CANDIDATE_L2_SCALE / np.linalg.norm(bits, axis=1))


def test_projected_exact_null_variance_agrees_with_direct_projected_bits():
    from scripts.specworld.null_standardize import covariance, quadratic_variance
    from scripts.specworld.substructure_swap import projected_variances, remove_modes

    rng = torch.Generator().manual_seed(79)
    bank = torch.randn(71, 18, generator=rng)
    _, cov = covariance(bank)
    basis = torch.linalg.qr(torch.randn(18, 7, generator=rng))[0]
    feature = (torch.rand(11, 18, generator=rng) > .7).float()
    sizes = (0, 2, 5, 7)
    got = projected_variances(feature, cov, basis, sizes)
    expected = torch.stack([quadratic_variance(remove_modes(feature, basis[:, :k]), cov) for k in sizes], dim=-1)
    torch.testing.assert_close(got, expected)


def test_source_calibration_pins_database_gauge_and_improves_conditional_fit():
    from scripts.specworld.substructure_source import estimate

    qpos = np.repeat(np.arange(9), 3)
    n = len(qpos)
    feature = np.column_stack((np.ones(n), np.tile([1., 0., 0.], 9), np.tile([.3, .3, .8], 9)))
    truth = np.tile([True, False, False], 9)
    coefficient, receipt = estimate(np.zeros(n), qpos, feature, truth)
    assert coefficient[0] == 0
    assert coefficient[1] > 0
    assert receipt["competitive_queries"] == 9
    assert receipt["fit_nll_with_ridge"] < receipt["frozen_nll"]


def test_native_sparse_odds_match_dense_scores_and_mask_missing_rivals():
    from scripts.specworld.train_substructure_v5 import sparse_scores

    w = torch.arange(12, dtype=torch.float32).reshape(2, 6).requires_grad_()
    off = torch.tensor([0, 2, 3, 6])
    idx = torch.tensor([1, 4, 5, 0, 3, 4], dtype=torch.int16)
    choices = torch.tensor([[0, 2, -1], [1, 0, -1]])
    scores = sparse_scores(w, choices, off, idx, 3)
    torch.testing.assert_close(scores, torch.tensor([[5., 7., 0.], [11., 17., 0.]]))
    scores.sum().backward()
    torch.testing.assert_close(w.grad, torch.tensor([[1., 1., 0., 1., 2., 0.], [0., 1., 0., 0., 1., 1.]]))


def test_signed_listwise_swap_masks_singleton_and_detaches_real_rank_reference():
    from scripts.specworld.train_substructure_v5 import contrastive_terms

    r = torch.tensor([[1., 2., -1.], [4., 0., 0.]], requires_grad=True)
    w = torch.tensor([[1., -.5, 2.], [8., 7., 6.]], requires_grad=True)
    valid = torch.tensor([[True, True, True], [True, False, False]])
    live = torch.tensor([True, True])
    rank, spread, drift, hinge = contrastive_terms(r, w, valid, live, live)
    torch.testing.assert_close(rank, r[0].logsumexp(0) - r[0, 0])
    (spread + drift + hinge).backward()
    assert r.grad is None
    assert w.grad[0].abs().sum() > 0 and w.grad[1].abs().sum() == 0


def test_swap_vetoes_opposite_donor_copy_roots():
    from scripts.specworld.pack_substructure_v5 import safe_pair

    key = np.array([1, 2])
    form = np.array([3, 4])
    roots = np.array([[7, 8], [4, 5]])
    donors = np.array([[9, 1], [2, 3]])
    donor_keys = np.array([[13, 14], [17, 18]])
    assert safe_pair(0, 1, key, form, roots, donors, donor_keys)
    donors[1, 0] = 8
    assert not safe_pair(0, 1, key, form, roots, donors, donor_keys)
