"""Numerical identities for frozen source and candidate interventions."""

import numpy as np
import torch

from casmi.rival_v3 import RivalPosteriorV3
from scripts.posterior import proposal_intervention as intervention


def test_permutations_never_cross_query_formula_or_evidence_band():
    rng = np.random.default_rng(17)
    owner = np.repeat(np.arange(3), 25)
    formula = np.tile(np.r_[np.ones(16), np.zeros(9)], 3).astype(np.int64)
    evidence = np.arange(len(owner)).astype(float)
    groups = intervention.strata(owner, formula, evidence, rng)
    for name, group in groups.items():
        perm = intervention.permutation(group, rng)
        assert np.array_equal(np.sort(perm), np.arange(len(owner)))
        assert np.array_equal(owner[perm], owner)
        if name != "bag":
            assert np.array_equal(formula[perm], formula)
        if name == "local":
            assert abs(evidence[perm] - evidence).max() <= 7
            assert perm[16] == 16


def test_recovered_interventions_match_full_model_with_single_source_rows():
    torch.manual_seed(77)
    net = RivalPosteriorV3().eval()
    net.proposal[-1].weight.data.normal_(std=0.12)
    x = torch.rand(3, 8, 16)
    extra = torch.rand(3, 8, 17)
    gen = torch.tensor([[1, 0, 1, 0, 0, 1, 0, 0], [1] * 8, [0] * 8], dtype=torch.bool)
    valid = torch.ones_like(gen)
    valid[:, -1] = False
    group = torch.zeros_like(gen, dtype=torch.long)
    owner = np.nonzero(valid.numpy())[0]
    g = gen[valid].numpy()
    with torch.inference_mode():
        scores, evidence, outside = net(x, gen, valid, group, extra, False, True)
        e = evidence[valid]
        spectral = torch.cat((x[valid][:, :5], e[:, None]), -1)[g]
        delta = intervention.residual(net.proposal, extra[valid][g, 8:], spectral)
        logits = scores[valid].numpy().astype(float)
        probe = intervention.Intervention(logits, e.numpy().astype(float), g, owner, 3, delta)
        a, b = probe.changes(delta)
        assert not a.any() and not b.any()
        miss = (outside[:, 0] - scores.logsumexp(1)).sigmoid()
        p, _ = intervention.base_probabilities(logits, miss.numpy().astype(float), g, owner)
        for swap, active in [(extra.flip(1), True), (torch.zeros_like(extra), True), (extra, False)]:
            y, _, u = net(x, gen, valid, group, swap, False, active)
            d = (
                intervention.residual(net.proposal, swap[valid][g, 8:], spectral)
                if active
                else np.zeros_like(delta)
            )
            source, conditional = probe.changes(d)
            altered = logits.copy()
            altered[g] += conditional
            _, before = intervention.base_probabilities(logits, miss.numpy(), g, owner)
            _, after = intervention.base_probabilities(altered, miss.numpy(), g, owner)
            np.testing.assert_allclose(before, after, atol=1e-9)
            altered[g] += source[owner[g]]
            np.testing.assert_allclose(altered, y[valid].numpy(), atol=2e-6)
            updated_miss = (u[:, 0] - y.logsumexp(1)).sigmoid()
            direct, _ = intervention.base_probabilities(
                y[valid].double().numpy(), updated_miss.numpy().astype(float), g, owner
            )
            np.testing.assert_allclose(intervention.rescale(p, source), direct, atol=2e-6)
            assert source[-1] == 0


def test_source_nll_and_brier_are_calculated_under_the_route_labels():
    p = np.array([[0.5, 0.4, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
    a = intervention.calibration(p, np.arange(3), np.array([0.125, 0.375]))
    np.testing.assert_allclose(a["nll_sources"], -np.log([0.5, 0.8, 0.7]).mean())
    assert a["nll_given_generated"] == 0.25
    np.testing.assert_allclose(a["brier_missing"], (0.1**2 + 0.1**2 + 0.3**2) / 3)


def test_match_route_status_without_decoder_metadata():
    from scripts.posterior.proposal_purity import subdivisions

    q = np.array([0, 0, 0, 0, 0, 0, 1])
    f = np.array([0, 0, 0, 0, 0, 1, 0])
    p = np.zeros((7, 9), np.float32)
    p[[1, 2, 3, 4, 5, 6], 6] = [2, 3, 1, 4, 1, 4]
    p[[1, 2, 5, 6], 0] = 1
    p[3, 1] = 1
    g = subdivisions(q, f, p)
    assert len(np.unique(g["zero_fixed"])) == 4
    h = g["flags_fixed"]
    assert h[1] == h[2]
    assert len(np.unique(h[[0, 1, 3, 4, 5, 6]])) == 6
