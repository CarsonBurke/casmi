import itertools

import numpy as np
import pytest
import torch

from casmi.setrank import SetRank
from casmi.setrank_decision import calibration, monotone_class_prior, portfolio, posterior
from casmi.setrank_features import EDIT_MEASURED, ONE_EDIT, SHARED_SCAFFOLD, pair_features, spectrum_regime


def test_setrank_permutation_and_padding_with_omission():
    model = SetRank(readers=2, candidate_features=1, spectrum_features=3, width=16).eval()
    readers = torch.tensor([[[1.5, 2.0], [0.5, torch.nan], [2.5, 3.0], [4.5, 9.0]]])
    descriptor = torch.tensor([[[10.0], [20.0], [15.0], [7.0]]])
    spectrum = torch.tensor([[2.0, 3.5, torch.nan]])
    formula = torch.tensor([[0, 0, 1, -1]])
    similarity = torch.tensor([[[255, 170, 15, 88], [170, 255, 42, 88],
                                [15, 42, 255, 88], [88, 88, 88, 88]]], dtype=torch.uint8)
    flags = torch.zeros_like(similarity)
    flags[:, 0, 1] = flags[:, 1, 0] = SHARED_SCAFFOLD | EDIT_MEASURED | ONE_EDIT
    p = [3, 1, 2, 0]
    with torch.no_grad():
        logits = model(readers, descriptor, spectrum, formula, similarity, flags)
        permuted = model(readers[:, p], descriptor[:, p], spectrum, formula[:, p],
                         similarity[:, p][:, :, p], flags[:, p][:, :, p])
        shorter = model(readers[:, :3], descriptor[:, :3], spectrum, formula[:, :3],
                        similarity[:, :3, :3], flags[:, :3, :3])
        assert torch.allclose(permuted, logits[:, [*p, 4]], atol=1e-6)
        assert torch.allclose(shorter, logits[:, [0, 1, 2, 4]], atol=1e-6)
        assert torch.isneginf(logits[0, 3])
        missing = model(readers, descriptor, spectrum, formula.fill_(-1), similarity, flags)
        assert missing.softmax(1).tolist() == [[0.0, 0.0, 0.0, 0.0, 1.0]]


def test_structural_bias_trains_and_scores_stay_fp32():
    model = SetRank(1, 1, 1, width=16)
    readers = torch.tensor([[[1.0], [0.8], [1.2]]])
    descriptors = torch.ones_like(readers)
    spectrum = torch.ones((1, 1))
    formula = torch.zeros((1, 3), dtype=torch.int)
    fingerprints = torch.tensor([[[255, 32, 160], [32, 255, 11], [160, 11, 255]]], dtype=torch.uint8)
    flags = torch.zeros_like(fingerprints)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(readers, descriptors, spectrum, formula, fingerprints, flags)
        changed_pair = model(readers, descriptors, spectrum, formula, torch.zeros_like(fingerprints), flags)
        assert logits.dtype == torch.float32
        assert not torch.allclose(logits, changed_pair)
        loss = -logits.log_softmax(dim=1)[0, 2]
    loss.backward()
    for layer in model.attention:
        assert layer.bias.weight.grad[0, 0].abs() > 0


def test_class_formula_posterior_pools_aliases_and_reserves_omission():
    masses = {("F1", "C2"): .30, ("F1", "C3"): .40, ("F2", "C3"): .20}
    hit = {("F1", "C2"): .50, ("F1", "C3"): .50, ("F2", "C3"): .25}
    result = posterior(
        ["a", "b", "b", "c", "b", None],
        ["F1", "F1", "F1", "F1", "F2", "F2"],
        ["C2", "C3", "C3", "C3", "C3", "C3"],
        np.array([1, -4, 0, 0, 1, 2]), masses, hit,
    )
    assert result.keys == ("a", "b", "c")
    assert result.rows.tolist() == [0, 2, 3]
    np.testing.assert_allclose(result.probability, [.15, .15, .10])
    assert result.omitted == pytest.approx(.60)
    assert set(portfolio(result, 2)) == {0, 2}


def test_class_prior_reserves_novel_mass_and_increases_library_mass():
    masses = [.18, .5, .32]
    low = monotone_class_prior(masses, 0.0, 1.0, unseen_floor=.05)
    high = monotone_class_prior(masses, 10.0, 1.0, unseen_floor=.05)
    assert high[0] > low[0]
    assert .05 <= high[2] < low[2]
    assert high.sum() == pytest.approx(1)


def test_portfolio_with_prefix_constraints_matches_exhaustive_search():
    mass = {("F", "C2"): .7, ("F", "C3"): .3}
    result = posterior(["a", "b", "c", "d", "e"], ["F"] * 5, ["C2"] * 3 + ["C3"] * 2,
                       np.array([1.4, 1.2, 1.1, -.9, .2]), mass, dict.fromkeys(mass, 1))
    groups = np.array(result.classes) == "C3"
    ranks = np.arange(1, 5)
    bounds = [(0, 1), (1, 1), (1, 2), (2, 2)]
    feasible = []
    for p in itertools.permutations(range(5), 4):
        counts = groups[list(p)].cumsum()
        if all(lo <= n <= hi for n, (lo, hi) in zip(counts, bounds, strict=True)):
            feasible.append(np.sum(result.probability[list(p)] / ranks))
    got = portfolio(result, limit=4, c3_prefix=bounds)
    assert np.sum(result.probability[got] / ranks) == pytest.approx(max(feasible))
    with pytest.raises(ValueError, match="cannot meet"):
        portfolio(result, limit=3, c3_prefix=[(1, 1), (2, 2), (3, 3)])


def test_cpu_pair_features_mark_measured_edges_without_empty_scaffold_matches():
    fingerprints = np.zeros((4, 32), dtype=np.uint64)
    fingerprints[:, 0] = [3, 4, 1, 1]
    sim, flags = pair_features(fingerprints, ["c1ccccc1", "", "c1ccccc1", None], {(0, 2): 1, (1, 3): 3})
    assert sim[0, 2] == sim[2, 0] == 128
    assert flags[0, 2] == flags[2, 0] == SHARED_SCAFFOLD | EDIT_MEASURED | ONE_EDIT
    assert flags[1, 3] == flags[3, 1] == EDIT_MEASURED
    assert flags[0, 1] == 0


def test_regime_uses_raw_signal_without_source_metadata():
    class Scans:
        precursor_mz = np.array([100., 200.])

        def peaks(self, i):
            return None, (np.array([9., 0.]) if i == 0 else np.array([9., 9., np.nan]))

    np.testing.assert_allclose(spectrum_regime(Scans(), [0, 1]), [2, 150., np.log(2) / 2])
    np.testing.assert_allclose(spectrum_regime(Scans(), []), [0, np.nan, np.nan])


def test_calibration_accounts_for_omission():
    masses = {("F", "C3"): 1.}
    result = posterior(["a"], ["F"], ["C3"], np.array([1.]), masses, {("F", "C3"): .2})
    metrics = calibration([result, result], ["a", "unlisted"])
    assert metrics["ece"] == pytest.approx(.3)
    assert metrics["nll"] == pytest.approx(-np.log(.2 * .8) / 2)
