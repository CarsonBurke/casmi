"""CPU tests cover objective algebra only; neural/capture execution is opt-in CUDA."""

from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from casmi.inverse.annotate import N_ELEMENTS
from casmi.inverse.data import InverseShape
from casmi.inverse.objectives import (
    SIGReg,
    adjusted_logits,
    negative_probability_mass,
    owned_formula_mask,
    singular_participation,
    supervised_contrastive_loss,
)
from casmi.inverse.train import (
    OBJECTIVE_DEFAULTS,
    InverseTrainConfig,
    canonical_objective_config,
    contrastive_loss,
    stats_names,
    validate_objective_config,
)


def batch(B=3, C=3):
    M = B * C + 1
    hashes = torch.arange(1, M + 1)
    return {
        "spec_valid": torch.ones(B, dtype=torch.bool),
        "mol_valid": torch.arange(M) < M - 1,
        "mol_hash": hashes,
        "target_hash": hashes[torch.arange(B) * C],
        "mol_formula": torch.tensor([[i // C + 1, 2] for i in range(M)]),
    }


def ce(logits, b):
    B, M = logits.shape
    target = torch.arange(B) * ((M - 1) // B)
    keep = b["mol_valid"][None] & (
        (b["mol_hash"][None] != b["target_hash"][:, None]) | (torch.arange(M)[None] == target[:, None])
    )
    return F.cross_entropy(logits.masked_fill(~keep, -torch.inf), target)


@pytest.mark.parametrize("topk", [0, 1, 32])
def test_column_bias_value_and_gradient_invariance(topk):
    b = batch()
    raw = (torch.arange(30, dtype=torch.float64).view(3, 10).sin() * 2).requires_grad_()
    shift = torch.linspace(-2, 2, 10, dtype=torch.float64).requires_grad_()
    reference, rows, _ = adjusted_logits(raw, b, 1, topk)
    moved, moved_rows, _ = adjusted_logits(raw + shift[None], b, 1, topk)
    assert rows.all() and torch.equal(rows, moved_rows)
    torch.testing.assert_close(reference[:, :-1], moved[:, :-1], atol=2e-15, rtol=2e-15)
    first, second = ce(reference, b), ce(moved, b)
    torch.testing.assert_close(first, second, atol=2e-15, rtol=2e-15)
    torch.testing.assert_close(
        torch.autograd.grad(second, shift, retain_graph=True)[0], torch.zeros_like(shift), atol=1e-15, rtol=0
    )
    torch.testing.assert_close(
        torch.autograd.grad(first, raw)[0], torch.autograd.grad(second, raw)[0], atol=1e-15, rtol=0
    )


def test_both_global_and_owned_losses_cancel_the_column_nuisance():
    b = batch()
    parent = torch.arange(30).view(3, 10).sin()
    shift = torch.linspace(-2, 2, 10, requires_grad=True)
    spec = torch.cat([torch.ones(3, 1), torch.eye(3)], 1)
    mol = torch.cat([shift[:, None], parent.T], 1)
    loss, stats = supervised_contrastive_loss(
        {"spec": spec, "mol": mol},
        torch.tensor(1.0),
        b,
        0,
        iso_infonce_weight=1.0,
        csls_alpha=1.0,
        csls_topk=32,
    )
    assert loss.isfinite() and stats.shape == (11,)
    torch.testing.assert_close(
        torch.autograd.grad(loss, shift)[0], torch.zeros_like(shift), atol=2e-7, rtol=0
    )


def test_detached_hub_has_same_values_but_wrong_nuisance_gradient():
    b = batch()
    raw = torch.arange(30, dtype=torch.float64).view(3, 10).sin()
    shift = torch.linspace(-1, 1, 10, dtype=torch.float64).requires_grad_()
    x = raw + shift[None]
    corrected, _, _ = adjusted_logits(x, b, 1, 0)
    detached = x - (x - corrected).detach()
    torch.testing.assert_close(detached, corrected)
    assert torch.autograd.grad(ce(detached, b), shift)[0].abs().max() > 0.01


def test_topk_uses_finite_references_and_whole_row_empty_fallback():
    b = batch(B=2, C=2)
    raw = torch.tensor([[2.0, 3.0, 4.0, 5.0, float("nan")], [7.0, 8.0, 9.0, 10.0, float("nan")]])
    got, rows, count = adjusted_logits(raw, b, 1, 32)
    assert rows.all()
    assert count.tolist() == [1, 1, 1, 1, 0]
    torch.testing.assert_close(got[:, :4], torch.tensor([[-5.0, -5.0, 0.0, 0.0], [0.0, 0.0, 5.0, 5.0]]))
    b["mol_hash"][1] = b["target_hash"][1]  # no off-diagonal ref for this eligible row-0 decoy
    got, rows, _ = adjusted_logits(raw, b, 1, 32)
    assert not rows[0]
    torch.testing.assert_close(got[0, :4], raw[0, :4])
    single = batch(B=1, C=2)
    x = torch.tensor([[2.0, 1.0, 1000.0]])
    got, rows, count = adjusted_logits(x, single, 1, 32)
    assert not rows.any() and not count.any()
    torch.testing.assert_close(got, x)


def test_owned_formula_and_metric_masks_and_padding_are_static():
    b = batch(B=2, C=4)
    b["mol_hash"][1] = b["target_hash"][0]
    b["mol_formula"][2] = torch.tensor([9, 9])
    b["mol_valid"][3] = False
    b["mol_hash"][6] = b["mol_hash"][5]
    assert owned_formula_mask(b, 2, 4).tolist() == [[True, False, False, False], [True, True, False, True]]
    b["mol_valid"][4] = False
    out = {"spec": torch.randn(2, 8, requires_grad=True), "mol": torch.randn(9, 8, requires_grad=True)}
    out["spec"].data[1] = float("nan")
    out["mol"].data[~b["mol_valid"]] = float("nan")
    loss, stats = supervised_contrastive_loss(
        out, torch.tensor(2.0), b, 0, iso_infonce_weight=1, csls_alpha=1, csls_topk=32
    )
    assert loss.isfinite() and stats.isfinite().all()
    loss.backward()
    assert out["spec"].grad.isfinite().all() and out["mol"].grad.isfinite().all()
    assert not out["spec"].grad[1].any()


def test_zero_defaults_preserve_legacy_loss_rng_and_stats():
    b = batch()
    torch.manual_seed(5)
    out = {
        "spec": torch.randn(3, 8, requires_grad=True),
        "mol": torch.randn(10, 8, requires_grad=True),
        "cross": torch.randn(3, 3, requires_grad=True),
    }
    rng = torch.get_rng_state().clone()
    loss, stats = contrastive_loss(out, torch.tensor(2.0), b, 0.7)
    explicit, explicit_stats = contrastive_loss(
        out, torch.tensor(2.0), b, 0.7, iso_infonce_weight=0.0, csls_alpha=0.0, csls_topk=0, sigreg_weight=0.0
    )
    assert torch.equal(loss, explicit) and torch.equal(stats, explicit_stats)
    assert torch.equal(rng, torch.get_rng_state())
    assert stats.shape == (4,) and stats_names(True) == ["loss", "acc", "cross_loss", "cross_acc"]
    a = torch.autograd.grad(loss, tuple(out.values()), retain_graph=True)
    d = torch.autograd.grad(explicit, tuple(out.values()))
    assert all(torch.equal(x, y) for x, y in zip(a, d, strict=True))
    legacy = canonical_objective_config({"legacy": 7})
    assert legacy == {"legacy": 7, **OBJECTIVE_DEFAULTS}
    assert {k: legacy[k] for k in ("iso_infonce_weight", "csls_alpha", "csls_topk", "sigreg_weight",
                                   "fp_weight_decay", "fp_bit_dropout")} == dict.fromkeys(
        ("iso_infonce_weight", "csls_alpha", "csls_topk", "sigreg_weight", "fp_weight_decay", "fp_bit_dropout"), 0)
    assert canonical_objective_config({"mined": 8})["mined"] == 8


def test_shape_default_record_and_layout_remain_legacy_and_opt_in_retains_formula():
    kwargs = dict(spectra=2, rows=2, row_len=8, peaks=2, mols=7, entries=8, ce_values=1)
    old = InverseShape(**kwargs)
    new = InverseShape(**kwargs, formula_metadata=True)
    assert asdict(old) == asdict(new)
    # A record omits the shared-list fields at their defaults, so shapes recorded before them still compare.
    assert old.record() == {k: v for k, v in asdict(old).items() if k not in ("pairs", "cross_only")}
    assert old != new and hash(old) == hash(tuple(old.record().items()))
    assert "mol_formula" not in old.fields() and new.fields()["mol_formula"][1] == (7, N_ELEMENTS)
    assert new.record()["formula_metadata"] is True
    assert InverseShape(**new.record()).fields() == new.fields()


def test_weighted_ecf_padding_and_weight_scaling_equivalence_and_gradients():
    reg = SIGReg(3)
    directions = torch.eye(3)
    z = torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 1.0], [8.0, 2.0, 6.0]], requires_grad=True)
    a = reg.weighted(z, torch.tensor([1.0, 2.0, 3.0]), directions)
    padded = torch.cat([z.detach(), torch.full((2, 3), float("nan"))]).requires_grad_()
    b = reg.weighted(padded, torch.tensor([0.1, 0.2, 0.3, 0.0, 0.0]), directions)
    torch.testing.assert_close(a, b)
    ga, gb = torch.autograd.grad(a, z)[0], torch.autograd.grad(b, padded)[0]
    torch.testing.assert_close(ga, gb[:3], atol=1e-5, rtol=1e-5)
    assert not gb[3:].any() and gb.isfinite().all()
    for weights in (torch.zeros(5), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])):
        empty = reg.weighted(padded, weights, directions)
        assert empty.isfinite() and empty == 0
    constant = reg.weighted(torch.ones(3, 3), torch.ones(3), directions)
    assert constant.isfinite() and constant > 0


def test_full_supervised_regularizer_masks_invalid_raw_features_and_empty_pairs():
    b = batch()
    b["spec_valid"][2] = False
    b["mol_valid"][5] = False
    out = {
        "spec": torch.randn(3, 4, requires_grad=True),
        "mol": torch.randn(10, 4, requires_grad=True),
        "spec_raw": torch.randn(3, 4, requires_grad=True),
        "mol_raw": torch.randn(10, 4, requires_grad=True),
    }
    with torch.no_grad():
        out["spec"][2] = float("nan")
        out["spec_raw"][2] = float("nan")
        out["mol"][~b["mol_valid"]] = float("nan")
        out["mol_raw"][~b["mol_valid"]] = float("nan")
    loss, stats = supervised_contrastive_loss(
        out,
        torch.tensor(2.0),
        b,
        0,
        iso_infonce_weight=1,
        csls_alpha=1,
        csls_topk=32,
        sigreg_weight=0.05,
        sigreg=SIGReg(8),
    )
    assert loss.isfinite() and stats.isfinite().all()
    gradients = torch.autograd.grad(loss, tuple(out.values()), retain_graph=True)
    assert all(g.isfinite().all() for g in gradients)
    assert not gradients[2][2].any() and not gradients[3][6:].any()
    b["spec_valid"][:] = False
    empty, stats = supervised_contrastive_loss(
        out,
        torch.tensor(2.0),
        b,
        0,
        iso_infonce_weight=1,
        csls_alpha=1,
        csls_topk=32,
        sigreg_weight=0.05,
        sigreg=SIGReg(8),
    )
    assert empty == 0 and stats.isfinite().all()
    assert all(not g.any() for g in torch.autograd.grad(empty, tuple(out.values())))


def test_unweighted_pretraining_sigreg_path_preserves_formula_and_rng():
    reg = SIGReg(3)
    z = torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 1.0], [8.0, 2.0, 6.0]])
    torch.manual_seed(8)
    a = torch.randn(3, 3)
    a = a / a.norm(dim=0)
    phase = (z @ a)[..., None] * reg.t
    expected = (
        ((phase.cos().mean(0) - reg.phi).square() + phase.sin().mean(0).square()) @ reg.w * len(z)
    ).mean()
    state = torch.get_rng_state()
    torch.manual_seed(8)
    assert torch.equal(reg(z), expected) and torch.equal(torch.get_rng_state(), state)


def test_parent_negative_count_does_not_establish_probability_gradient_mass():
    b = batch(B=3, C=3)
    raw = torch.full((3, 10), -10.0)
    for i in range(3):
        raw[i, i * 3 : i * 3 + 3] = 10.0
    mass = negative_probability_mass(raw, b)
    assert mass["owned_same_formula"] > 0.6 and mass["different_formula"] < 1e-7
    torch.testing.assert_close(
        sum(
            mass[k]
            for k in ["positive", "owned_same_formula", "other_owner_same_formula", "different_formula"]
        ),
        torch.tensor(1.0),
    )


def test_singular_participation_has_centered_group_ceiling_and_is_not_entropy():
    z = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, -2.0, -3.0, -4.0]])
    torch.testing.assert_close(singular_participation(z, torch.ones(2)), torch.tensor(0.25))
    assert singular_participation(torch.ones(2, 4), torch.ones(2)) == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_regularizer_and_participation_use_float_statistics(dtype):
    values = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 1.0], [5.0, 1.0, 4.0]], dtype=dtype)
    weights = torch.ones(3)
    reg = SIGReg(3)
    assert reg.weighted(values, weights, torch.eye(3)).dtype == torch.float32
    torch.testing.assert_close(
        singular_participation(values, weights), singular_participation(values.float(), weights)
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("iso_infonce_weight", -1.0),
        ("csls_alpha", float("nan")),
        ("sigreg_weight", float("inf")),
        ("csls_topk", -1),
        ("csls_topk", 1.5),
        ("csls_topk", True),
    ],
)
def test_invalid_objective_config_fails_before_any_neural_execution(name, value):
    cfg = InverseTrainConfig()
    setattr(cfg, name, value)
    with pytest.raises(ValueError, match=name):
        validate_objective_config(cfg)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_WS9_CUDA_TESTS") != "1", reason="root must admit a queued CUDA lease explicitly"
)
@pytest.mark.parametrize("graph_tower", [False, True])
def test_cuda_raw_api_and_actual_graph_sigreg_rng_replay(graph_tower):
    from functools import partial

    from casmi.cuda_graph import StaticBatch
    from casmi.inverse.model import InverseConfig, InverseModel, hidden_matrices
    from casmi.inverse.train import ContrastiveStep, InverseTrainConfig
    from casmi.training import make_optimizers, set_lr_scale

    assert torch.cuda.is_available()
    shape = InverseShape(
        spectra=3,
        rows=3,
        row_len=8,
        peaks=2,
        mols=10,
        entries=16,
        ce_values=1,
        graph_rows=3 if graph_tower else 0,
        graph_row_len=24,
        formula_metadata=True,
    )
    buf = np.zeros(shape.layout()[1], np.uint8)
    v = shape.views(buf)
    v["tok_spec"][:] = -1
    v["fp_row"][:] = 9
    cpu_batch = batch()
    for key in cpu_batch:
        if key == "mol_formula":
            v[key][:, :2] = cpu_batch[key].numpy()
        else:
            v[key][:] = cpu_batch[key].numpy()
    for i in range(3):
        v["spec_tok"][i] = i * 8
        v["tok_spec"][i, 0] = i
        v["tok_cond"][i, 0] = True
    v["precursor_mz"][:] = 300
    v["fp_idx"][:9] = np.arange(9)
    v["fp_val"][:9] = 1
    v["fp_row"][:9] = np.arange(9)
    if graph_tower:
        from casmi.inverse.data import pack_first_fit
        from casmi.molgraph import GraphStore, encode, pack_graphs, reset_graphs

        records = [
            encode(smiles) for smiles in ["CO", "CC", "CN", "CCO", "CCC", "CCN", "CCCO", "CCCC", "CCCN"]
        ]
        graphs = GraphStore(
            np.concatenate(records), np.r_[0, np.cumsum([len(x) for x in records])].astype(np.int64)
        )
        reset_graphs(v, 9)
        assert pack_graphs(graphs, np.arange(9), np.arange(9), v, pack_first_fit).all()
    with torch.device("cuda"):
        model = InverseModel(
            InverseConfig(
                d_model=32,
                n_layers=1,
                n_heads=4,
                d_embed=16,
                mol_hidden=64,
                dropout=0.0,
                lib_dropout=0.0,
                n_adducts=3,
                mol_tower="graph" if graph_tower else "fp",
                graph_d=16,
                graph_layers=1,
                graph_heads=4,
            )
        )
    static = StaticBatch(shape, torch.device("cuda"))
    static.load(torch.from_numpy(buf).cuda())
    keys = tuple(model.state_dict())
    legacy_fwd = torch.compile(model, dynamic=False, fullgraph=True)
    raw_fwd = torch.compile(partial(model, return_raw=True), dynamic=False, fullgraph=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        # Default forward unpacks the public two-value encode/three-value molecules APIs.
        legacy, raw = legacy_fwd(static.views), raw_fwd(static.views)
    assert tuple(model.state_dict()) == keys and set(legacy) == {"spec", "mol"}
    assert torch.equal(legacy["spec"], raw["spec"]) and torch.equal(legacy["mol"], raw["mol"])
    cfg = InverseTrainConfig(model=model.cfg)
    opts = make_optimizers(model, hidden_matrices(model), cfg)
    set_lr_scale(opts, 0.0)
    reg = SIGReg(16).cuda()
    fwd = torch.compile(partial(model, return_raw=True), dynamic=False, fullgraph=True)
    loss = torch.compile(
        partial(
            contrastive_loss,
            cross_weight=0.0,
            iso_infonce_weight=1.0,
            csls_alpha=1.0,
            csls_topk=32,
            sigreg_weight=0.05,
            sigreg=reg,
        ),
        dynamic=False,
        fullgraph=True,
    )
    step = ContrastiveStep(
        model, fwd, loss, opts, None, static, len(stats_names(False, supervised=True)), warmup=1
    )
    losses = []
    for _ in range(4):
        before = step.totals.clone()
        step(torch.from_numpy(buf))
        losses.append((step.totals - before)[-2].item())
    assert step.graph is not None and all(np.isfinite(losses))
    assert len(set(losses[1:])) > 1
