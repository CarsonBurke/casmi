"""Synthetic formula, proposal, nuisance and numerical checks for the groups comparison."""

import json

import numpy as np
import polars as pl
import pytest
import torch
from torch.nn import functional as F

from casmi.rival import RivalPosterior, objective
from casmi.rival_v3 import (
    RivalPosteriorV3,
    grouped_objective,
    member_weights,
    update_source,
    within_group,
)
from scripts.posterior import prepare_groups, protocol


def fixture():
    rng = torch.Generator().manual_seed(88)
    x = torch.rand(4, 6, 16, generator=rng)
    extra = torch.rand(4, 6, 17, generator=rng)
    generated = torch.tensor([[0, 0, 1, 1, 0, 0], [1] * 6, [0] * 6, [0, 1, 1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.ones_like(generated)
    valid[:, -1] = False
    group = torch.tensor([[0, 0, 1, 1, 2, 4], [0, 1, 2, 0, 2, 0], [1, 0, 2, 1, 1, 0], [0, 1, 2, 3, 0, 2]])
    return x, generated, valid, group, extra


def test_conditional_update_preserves_every_group_even_with_large_margins():
    _, _, valid, group, _ = fixture()
    logits = torch.arange(valid.numel()).view_as(valid).float().mul(300).requires_grad_()
    change = torch.randn_like(logits).mul(800).requires_grad_()
    new = within_group(logits, change, group, valid)
    assert torch.isneginf(new[~valid]).all()
    for row in range(len(group)):
        for g in group[row, valid[row]].unique():
            select = valid[row] & (group[row] == g)
            a, b = new[row, select], logits[row, select]
            torch.testing.assert_close(a.logsumexp(0), b.logsumexp(0), rtol=0, atol=0.001)
            torch.testing.assert_close(a.log_softmax(0), (b + change[row, select]).log_softmax(0))
    new[valid].sum().backward()
    assert torch.isfinite(change.grad).all() and not change.grad[~valid].any()
    assert torch.isfinite(logits.grad).all()


def test_source_update_uses_measurement_partition_for_marginal_and_prior_for_local():
    x, gen, valid, _, _ = fixture()
    logits = x[..., 0] + x[..., 8]
    e, change = x[..., 2], x[..., 3]
    out = update_source(logits, e, change, gen, valid)
    for row in range(len(x)):
        for source in (True, False):
            mask = valid[row] & (gen[row] == source)
            if not mask.any():
                continue
            ratio = (e[row, mask].softmax(0) * change[row, mask].exp()).sum()
            base = logits[row, mask]
            expected = (base + change[row, mask]).softmax(0) * base.exp().sum() * ratio
            torch.testing.assert_close(out[row, mask].exp(), expected)


def test_all_off_reproduces_source_open_on_the_first_adamw_update():
    x, gen, valid, group, extra = fixture()
    target = torch.tensor([1, 3, 6, -100])
    torch.manual_seed(9)
    old = RivalPosterior()
    torch.manual_seed(9)
    new = RivalPosteriorV3()
    a = old(x, gen, valid, True, False, True, False)
    b = new(x, gen, valid, group, extra, False, False)
    for u, v in zip(a, b, strict=True):
        assert torch.equal(u, v)
    left = objective(*a, target, torch.tensor(True))
    right = grouped_objective(
        *b, target, torch.tensor(True), gen, member_weights(x, gen, target), torch.ones(4), False
    )
    assert torch.equal(left, right)
    for model, loss in [(old, left), (new, right)]:
        loss.backward()
        torch.optim.AdamW(model.parameters(), lr=0.003).step()
    for name, p in old.named_parameters():
        assert torch.equal(p, new.get_parameter(name)), name


def test_permutation_padding_and_catalogue_independence():
    x, gen, valid, group, extra = fixture()
    model = RivalPosteriorV3()
    with torch.no_grad():
        for module in (model.family, model.isomer, model.proposal):
            module[-1].weight.normal_(std=0.2)
    a = model(x, gen, valid, group, extra, True, True)
    b = model(x.flip(1), gen.flip(1), valid.flip(1), 5 - group.flip(1), extra.flip(1), True, True)
    for v, w in zip(a, b, strict=True):
        torch.testing.assert_close(v, w.flip(1))
    x[..., 8:] = 0
    c = model(x, gen, valid, group, extra, True, True)
    d = model(x, ~gen, valid, group, 2 * extra, False, True)
    assert torch.equal(a[1], c[1]) and torch.equal(a[1], d[1])
    for mask in (valid & gen, valid & ~gen):
        torch.testing.assert_close(
            a[0].masked_fill(~mask, -torch.inf).logsumexp(1), c[0].masked_fill(~mask, -torch.inf).logsumexp(1)
        )
    (c[0][valid].sum() + c[2].sum()).backward()
    assert all(p.grad is None for p in [*model.evidence.parameters(), *model.spectral.parameters()])


def test_balance_only_reweights_observed_catalogue_placement():
    target = torch.tensor([0, 0, 0, 0, 0, 1, 3, -100])
    x = torch.zeros(len(target), 3, 16)
    x[2:5, 0, 8] = 1
    x[[1, 3, 4], 0, 11] = 1
    gen = torch.zeros(x.shape[:2], dtype=torch.bool)
    gen[:, 1] = True
    weights = member_weights(x, gen, target)
    torch.testing.assert_close(weights, torch.tensor([1.25, 1.25, 1.25, 0.625, 0.625, 1, 1, 1]))
    logits = torch.randn(len(target), 3, requires_grad=True)
    outside = torch.randn(len(target), 1, requires_grad=True)
    keep = torch.tensor([[True], [True], [True], [True], [False], [True], [True], [True]])
    args = (logits, logits.detach(), outside, target, torch.tensor(True))
    change = grouped_objective(*args, gen, weights, keep, True) - objective(*args)
    expected = F.cross_entropy(logits[:4, [0, 2]], target[:4], reduction="none")
    torch.testing.assert_close(change, ((weights[:4] - 1) * expected).sum() / 7)
    change.backward()
    assert not logits.grad[:, 1].any() and not logits.grad[4:].any() and not outside.grad.any()


def test_observations_blind_to_answer_and_undefined_on_catalogue_rows():
    rows = pl.DataFrame(
        dict(
            query_id=["q"] * 4,
            metric_key=list("ABCD"),
            formula=["XYZ", "XYZ", "XYZ", "ABC"],
            **{k: [1, 1, 1, 1] for k in prepare_groups.SUPPORT},
        )
    )
    base = dict(valid=np.ones((1, 4), bool), x=np.zeros((1, 4, 16)), gen=np.array([[0, 0, 1, 1]], bool))
    base["x"][0, 2, 0] = 3
    a, _ = prepare_groups.observations(rows, base)
    b, _ = prepare_groups.observations(
        rows.with_columns(is_true=pl.Series([0, 0, 1, 0])), dict(base, target=[1])
    )
    np.testing.assert_equal(a, b)
    assert a["group"][0, 0] == a["group"][0, 1] != a["group"][0, 2]
    assert np.all(a["extra"][0, :3, 0] == 3)
    assert not a["extra"][0, :2, 8:].any() and a["extra"][0, 2:, 8:].all()


def test_missing_formula_uses_cached_atom_counts_and_charge(monkeypatch):
    class Store:
        def found(self, smiles):
            return pl.DataFrame({"smiles": ["a"], "row": [0]})

        def columns(self):
            return {"atom_off": np.array([0, 2]), "atom_feat": np.array([[0, 0, 3, 2], [3, 0, 0, 1]])}

    monkeypatch.setattr(prepare_groups, "mol_cache", Store)
    data = pl.DataFrame(dict(smiles=["a", "b"], formula=["", "CH3O-"]))
    assert prepare_groups.recover_formulas(data)["formula"].to_list() == ["CH3O-", "CH3O-"]


def test_receipt_must_bind_formula_features_and_source(tmp_path):
    folder = tmp_path / "group_inputs"
    folder.mkdir()
    meta = {
        "outputs": protocol.GROUP_INPUTS,
        "train": {"n_unknown": 0},
        "test": {"n_unknown": 0},
        "source_sha256": protocol.digest(protocol.Path(prepare_groups.__file__)),
        "receipt": "first",
    }
    (folder / "audit.json").write_text(json.dumps(meta))
    protocol.verify_group_inputs(tmp_path, "first")
    with pytest.raises(ValueError, match="different formula"):
        protocol.verify_group_inputs(tmp_path, "second")


def test_full_graph_bfloat16_forward_backward():
    x, gen, valid, group, extra = fixture()
    net = RivalPosteriorV3()
    compiled = torch.compile(net, backend="eager", dynamic=False, fullgraph=True)
    fn = torch.compile(grouped_objective, backend="eager", dynamic=False, fullgraph=True)
    target = torch.tensor([0, 6, 1, -100])
    yes = torch.tensor(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = compiled(x, gen, valid, group, extra, yes, yes)
        loss = fn(
            *output,
            target,
            yes,
            gen,
            member_weights(x, gen, target),
            torch.ones(4, 1, 1, dtype=torch.bool),
            yes,
        )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
