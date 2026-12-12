from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.v33.context_evidence import _clusters, _intervals, _rank
from scripts.v33.context_evidence_inputs import Inputs, Roster, _features, closure, held_cohort
from scripts.v33.context_evidence_model import ARMS, _source_gap, corroboration, fit


def slate(n=64):
    rng = torch.Generator().manual_seed(17)
    valid = torch.ones(n, 8, dtype=torch.bool)
    valid[:, 7] = False
    gen = torch.tensor([0, 0, 0, 0, 1, 1, 1, 0], dtype=torch.bool).expand(n, -1)
    cells = torch.tensor([0, 0, 1, 1, 2, 2, 3, 0]).expand(n, -1)
    e = torch.randn(n, 8, 3, generator=rng)
    e = e - e.amax(1, keepdim=True)
    prior = torch.rand(n, 8, 8, generator=rng) * (~gen)[..., None]
    proposal = torch.rand(n, 8, 9, generator=rng) * gen[..., None]
    true = e.sum(-1) + 4 * prior[..., 0] + 4 * proposal[..., 0]
    target = true.masked_fill(~valid, -torch.inf).argmax(1)
    return Inputs(valid, gen, cells, e, prior, proposal), target


def test_physical_forward_recovered_and_source_masks_enforced():
    x = np.zeros((1, 4, 16), dtype=np.float32)
    e = torch.tensor([0.0, -3, -5])
    d = torch.tensor([2.0, -4, 1])
    x[0, :3, 0] = e.asinh().numpy()
    x[0, :3, 1] = d.asinh().numpy()
    row = dict(x=x, valid=np.array([[True, True, True, False]]), gen=np.array([[True, False, True, False]]))
    group = dict(group=np.array([[0, 1, 0, 0]]), extra=np.zeros((1, 4, 17), np.float32))
    physical = _features(row, group)
    torch.testing.assert_close(physical.evidence[0, :3, 1], (e - d - (e - d).max()).asinh())
    x[0, 0, -1] = 1
    with pytest.raises(ValueError, match="source feature"):
        _features(row, group)


def test_agreement_requires_concordant_evidence_and_is_formula_shift_invariant():
    data, _ = slate(1)
    e = torch.tensor([[2.0, 0, 0, 0, 2, 2, 3, 10000]])
    d = torch.tensor([[1.0, -1, 0, 0, 5, 0, 1, 300]])
    base = corroboration(e, d, data)
    prior = torch.cat((2 * d[0, :2].softmax(-1), torch.ones(2)))
    expected = (prior * e[0, :4].softmax(-1)).sum().log()
    torch.testing.assert_close(base[0], expected)
    assert base > 0 and corroboration(e, -d, data) < 0
    torch.testing.assert_close(corroboration(e, d + data.cell * 40, data), base)
    torch.testing.assert_close(corroboration(e, data.cell.float(), data), torch.zeros(1))
    torch.testing.assert_close(corroboration(e, d, replace(data, valid=data.gen)), torch.zeros(1))
    idx = torch.arange(8).repeat_interleave(2)
    doubled = Inputs(**{k: v[:, idx] for k, v in vars(data).items()})
    torch.testing.assert_close(corroboration(e[:, idx], d[:, idx], doubled), base)


def test_conditioned_matches_prior_and_proposal_edits_and_row_permutations():
    data, target = slate()
    model = fit(data, target)
    scores = model.predict(data)
    altered = model.predict(replace(data, proposal=torch.zeros_like(data.proposal)))
    idx = [2, 6, 5, 1, 4, 3, 0, 7]
    permuted = Inputs(**{k: v[:, idx] for k, v in vars(data).items()})
    torch.testing.assert_close(model.predict(permuted), scores[:, idx])
    for arm in ("normalized", "agreement"):
        j = ARMS.index(arm)
        torch.testing.assert_close(_source_gap(scores[..., j], data), _source_gap(altered[..., j], data))
    n, z = (ARMS.index(k) for k in ("normalized", "normalized_clear"))
    torch.testing.assert_close(_source_gap(scores[..., n], data), _source_gap(scores[..., z], data))
    assert model.agreement.agreement > 0 and (model.physical > 0).all()
    assert model.prior[0] > 0 and model.proposal[0] > 0
    target[-1] = 8
    torch.testing.assert_close(
        fit(data, target).physical, fit(data.select(slice(None, -1)), target[:-1]).physical
    )


def test_misses_ties_and_single_source_denominators():
    data, target = slate(4)
    target[0] = 8
    valid = data.valid.clone()
    valid[1, 4:] = False
    target[1] = 0
    data = replace(data, valid=valid)
    stats = _rank(torch.zeros(4, 8, len(ARMS)), data, target)
    assert not stats["rr25"][0].any() and np.isnan(stats["source_nll"][:2]).all()
    assert (stats["top_gen"][1] == 0).all()
    np.testing.assert_allclose(stats["rr25"][2], np.mean(1 / np.arange(1, 8)))
    np.testing.assert_allclose(stats["top_gen"][2], 3 / 7)


def test_held_cohort_purges_transitive_peers_and_truth_rivals():
    groups = [{"A", "scan:1"}, {"scan:1", "B", "fam"}, {"fam", "C"}, {"D"}, {"E"}]
    data = Roster(
        np.array(list("abbbb")),
        np.zeros(5, bool),
        np.array(list("12342")),
        [{k} for k in "ABCDE"],
        groups,
        [set(), set(), set(), {"C"}, set()],
    )
    keep = np.ones(5, bool)
    train, held, counts = held_cohort(data, keep, "a")
    assert counts == {"related": 2, "rival": 1} and held.tolist() == [True] + [False] * 4
    assert train.tolist() == [False] * 4 + [True] and closure(groups, held).sum() == 3
    g = _clusters(data)
    assert g[0] == g[4] and g[3] != g[4]
    out = _intervals(g, {"same": np.ones(5), "other": np.arange(5.0)})
    np.testing.assert_allclose(out["same"], np.ones(3))
    assert out["other"][1] < 2 < out["other"][2]


def test_factorial_holds_requested_marginals_and_conditionals():
    from scripts.v33.context_evidence_controls import fit_controls

    data, target = slate(24)
    model = fit(data, target)
    pre = model.predict(data)
    additional = fit_controls(model, data, target).predict(model, data, pre)
    assert additional.isfinite().all()
    partition, cell, peak, _ = additional.unbind(-1)
    normalized, pooled = (pre[..., ARMS.index(arm)] for arm in ("normalized", "pooled"))
    torch.testing.assert_close(_source_gap(partition, data), _source_gap(cell, data))
    torch.testing.assert_close(_source_gap(peak, data), _source_gap(normalized, data))
    for generated in (True, False):
        mask = data.valid & (data.gen == generated)
        for a, b in ((partition, pooled), (cell, normalized), (peak, pooled)):
            torch.testing.assert_close(
                a.masked_fill(~mask, -torch.inf).softmax(-1), b.masked_fill(~mask, -torch.inf).softmax(-1)
            )


def test_learned_sharpness_preserves_marginal_and_exchange_preserves_each_order():
    from scripts.v33.context_evidence_controls import concentrate, fit_controls, fit_sharpness

    data, truth = slate(39)
    model = fit(data, truth)
    control = fit_controls(model, data, truth)
    primary = model.predict(data)
    scores = torch.cat((primary, control.predict(model, data, primary)), -1)
    slopes = fit_sharpness(model, control, data, truth)
    assert slopes.shape == (2, 2) and (slopes > 0).all()
    old = scores[..., -1]
    normalized = scores[..., ARMS.index("normalized")]
    scaled_a, scaled_b, swap_a, swap_b = concentrate(data, scores, slopes).unbind(-1)
    for key, other, scaled, swapped in (
        (old, normalized, scaled_a, swap_a),
        (normalized, old, scaled_b, swap_b),
    ):
        for p in (scaled, swapped):
            torch.testing.assert_close(_source_gap(key, data), _source_gap(p, data))
        for source in (False, True):
            removed = ~data.valid | (data.gen != source)
            prior = key.masked_fill(removed, -torch.inf)
            assert torch.equal(prior.argsort(), scaled.masked_fill(removed, -torch.inf).argsort())
            torch.testing.assert_close(
                other.masked_fill(removed, -torch.inf).softmax(-1),
                swapped.masked_fill(removed, -torch.inf).softmax(-1),
            )
