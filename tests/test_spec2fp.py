import torch
from torch.nn import functional as F

from casmi.chem import ELEMENTS
from casmi.spec2fp.model import Evidence, Spec2FP, phase_features
from casmi.spec2fp.odds import bit_loss, linear_terms, log_ratio


def test_factorized_log_ratio_matches_joint_bit_score_with_formula_offset():
    prior = torch.tensor([[-2.0, 1.0, 3.0], [4.0, -1.0, 2.0]])
    residual = torch.tensor([[1.5, 2.0, -1.0], [-2.5, 1.0, 2.0]])
    bits = torch.tensor([[[1, 0, 1], [0, 0, 0]], [[1, 0, 1], [0, 0, 0]]])
    weights = torch.tensor([0.5, 2.0, 1.0])
    slope, offset = linear_terms(prior, residual, weights)
    got = log_ratio(bits, slope, offset)
    sign = bits * 2 - 1
    want = ((F.logsigmoid(sign * (prior + residual)[:, None]) -
             F.logsigmoid(sign * prior[:, None])) * weights).sum(-1)
    torch.testing.assert_close(got, want)
    assert not torch.isclose(got[0, 1], got[1, 1])


def test_posterior_loss_leaves_the_formula_only_prior_independent():
    p = torch.tensor([[0.2, .5]], requires_grad=True)
    d = torch.tensor([[.3, 1.]], requires_grad=True)
    _, post = bit_loss(p, d, torch.tensor([[0, 1]]))
    post.backward()
    assert p.grad is None
    assert d.grad is not None


def test_relative_features_match_signed_composition_difference():
    phase = torch.tensor([[[[0.2, .4], [0.3, 1.2], [0.8, -0.5]]]])
    weight = torch.tensor([[[.3, -.7], [.1, 1.1]]])
    support = torch.tensor([[True, True, False]])
    q, k = phase_features(phase, support, weight)
    diff = phase[..., :, None, :] - phase[..., None, :, :]
    want = (diff.cos() * weight[:, None, None, :, 0] + diff.sin() * weight[:, None, None, :, 1]).sum(-1)
    want = want * (support[:, None, :, None] & support[:, None, None, :])
    torch.testing.assert_close(q @ k.transpose(-1, -2), want)


def test_masked_spectrum_has_exactly_zero_score_and_contrast():
    model = Spec2FP(bits=8, adducts=2, width=32, heads=2, depth=2, bands=4)
    b, p, e = 2, 3, len(ELEMENTS)
    model.eval()
    formula = torch.ones(b, e)
    mz = torch.arange(p).float().expand(b, p) + 100
    valid = torch.tensor([[True, True, True], [False, False, False]])
    spectrum = Evidence(formula, torch.ones(b, p, e), valid, mz, mz + 10,
                        torch.ones(b, p), torch.zeros(b, p), torch.zeros(b, p, dtype=torch.long), valid)
    out = model(spectrum)
    assert torch.isfinite(out.prior).all()
    torch.testing.assert_close(out.prior[0], out.prior[1])
    assert torch.count_nonzero(out.residual[1]) == torch.count_nonzero(out.contrast[1]) == 0
    assert torch.count_nonzero(out.residual[0]) > 0


def test_packed_targets_have_exact_score_and_leave_empty_drawings_unscored():
    from scripts.spec2fp.score import score_batch

    packed = torch.tensor([[0b10000001], [0], [0b00000010]], dtype=torch.uint8)
    shifts = torch.arange(8, dtype=torch.uint8)
    slopes = torch.arange(16).float().reshape(2, 8)
    offsets = torch.tensor([0.25, -0.5])
    contrast = torch.ones(2, 2)
    projection = torch.ones(2, 8, dtype=torch.bfloat16)
    score = score_batch(packed, torch.tensor([0, 1, 2]), torch.tensor([0, 0, 1]),
                        shifts, slopes, offsets, -offsets, contrast, projection)
    torch.testing.assert_close(score[[0, 2], 0], torch.tensor([7.25, 8.5]))
    assert score[1].isnan().all()


def test_acquisition_cap_preserves_public_scans_and_restricts_enveda_occurrences():
    from scripts.spec2fp.train import cap_enveda

    enveda = torch.tensor([False, False, False, False, False, False, True, True])
    keep = torch.tensor([3, 2, 3, 1, 1, 2, 3, 3])
    capped = cap_enveda(keep, enveda)
    torch.testing.assert_close(capped[~enveda], keep[~enveda])
    assert capped[enveda].sum() == 4
    assert 4 * capped[enveda].sum() <= capped.sum()


def test_shuffle_changes_peak_associations_within_acquisition():
    from scripts.spec2fp.score import shuffled

    formula = torch.full((1, 1), 12)
    positions = torch.tensor([0, 1, 2, 64, 65])
    valid = torch.zeros((1, 96), dtype=torch.bool)
    valid[:, positions] = True
    mz = torch.arange(96).float().reshape(1, 96) + 10
    precursor = torch.full_like(mz, 199.)
    weights = torch.linspace(1, .1, 96).reshape(1, 96)
    ce = torch.zeros_like(mz)
    adduct = torch.zeros_like(mz, dtype=torch.long)
    fragment = torch.arange(96).reshape(1, 96, 1)
    evidence = Evidence(formula, fragment, valid, mz, precursor, weights, ce, adduct, valid)
    change = shuffled(evidence, torch.tensor([0]), torch.tensor([2]))
    torch.testing.assert_close(change.mz, mz)
    torch.testing.assert_close(change.precursor, precursor)
    torch.testing.assert_close(change.valid, valid)
    assert (change.fragment[valid] != fragment[valid]).all()
    for group in (slice(0, 3), slice(64, 66)):
        torch.testing.assert_close(change.weight[:, group].sort().values, weights[:, group].sort().values)


def test_internal_pack_reuses_annotations_in_physical_bag_order(tmp_path):
    import numpy as np
    import polars as pl

    from scripts.spec2fp.eval_pack import stored_peaks

    archives = []
    for name, row, mz in (("writer", 7, [101., 200.]), ("supplement", 3, [123.])):
        root = tmp_path / name
        root.mkdir()
        size = len(mz)
        alt = np.zeros((size, 4, len(ELEMENTS)), dtype=np.uint8)
        alt[:, 0, 0] = row
        for field, arr in {"peak_off": [0, size], "p_mz": mz, "p_w": np.ones(size, np.float32),
                           "p_alt": alt, "p_n": np.full(size, 2, np.uint8)}.items():
            np.save(root / f"{field}.npy", arr)
        archives.append((root, pl.DataFrame({"spec_row": [row], "pack_row": [0]})))
    off, mz, weight, fragment, count = stored_peaks(np.array([3, 7]), archives)
    np.testing.assert_equal(off, [0, 1, 3])
    np.testing.assert_equal(mz, [123., 101., 200.])
    np.testing.assert_equal(weight, [1., 1., 1.])
    np.testing.assert_equal(fragment[:, 0], [3, 7, 7])
    np.testing.assert_equal(count, [2, 2, 2])
