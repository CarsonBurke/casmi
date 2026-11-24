"""Fingerprint policy tests; actual neural execution requires an explicit queued CUDA lease."""

from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from casmi.inverse.model import FP_DIM, InverseConfig, InverseModel, fingerprint_matrix, hidden_matrices
from casmi.inverse.regularization import (
    fingerprint_encoder,
    make_inverse_optimizers,
    override_fingerprint_decay,
)
from casmi.inverse.train import InverseTrainConfig, canonical_objective_config, validate_objective_config


def test_zero_sparse_dropout_is_exact_legacy_math_and_does_not_consume_rng():
    idx, count, row = torch.tensor([1, 2, 3, 0]), torch.tensor([1, 7, 255, 0]), torch.tensor([0, 1, 1, 2])
    rng = torch.get_rng_state()
    got = fingerprint_matrix(idx, count, row, 3, torch.bfloat16)
    expected = torch.zeros(3, FP_DIM, dtype=torch.bfloat16)
    expected.index_put_((row.long(), idx.long()), torch.log1p(count.float()).to(torch.bfloat16))
    assert torch.equal(got, expected) and torch.equal(rng, torch.get_rng_state())


def test_sparse_dropout_drops_bits_after_log_and_preserves_shape_padding_and_expectation():
    idx = torch.arange(FP_DIM).repeat(8)
    row = torch.arange(8).repeat_interleave(FP_DIM)
    count = torch.full_like(idx, 3)
    count[-FP_DIM:] = 0  # an entire dummy row remains zero under any mask
    rng = torch.get_rng_state()
    try:
        torch.manual_seed(0)
        got = fingerprint_matrix(idx, count, row, 8, torch.float32, 0.5)
    finally:
        torch.set_rng_state(rng)
    amplitude = 2 * torch.log1p(torch.tensor(3.0))
    assert got.shape == (8, FP_DIM) and not got[-1].any()
    assert torch.all((got == 0) | (got == amplitude))
    assert abs(got[:-1].mean().item() - amplitude.item() / 2) < 0.02


def test_adamw_override_changes_only_fingerprint_and_preserves_other_group_metadata():
    fp, bias, norm, embedding, linear = [
        torch.nn.Parameter(torch.empty(2, 2, device="meta")) for _ in range(5)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": [linear], "weight_decay": 0.05, "lr": 0.01},
            {
                "params": [fp, bias, norm, embedding],
                "weight_decay": 0.0,
                "lr": torch.tensor(0.02, device="meta"),
                "base_lr": 0.02,
                "betas": (0.8, 0.9),
            },
        ]
    )
    old_decay, old_plain = optimizer.param_groups
    old_lr = old_plain["lr"]
    override_fingerprint_decay(optimizer, fp, 0.1)
    assert optimizer.param_groups[:2] == [old_decay, old_plain]
    assert old_decay["params"][0] is linear and old_decay["weight_decay"] == 0.05
    assert all(a is b for a, b in zip(old_plain["params"], [bias, norm, embedding], strict=True))
    assert old_plain["weight_decay"] == 0 and old_plain["lr"] is old_lr
    added = optimizer.param_groups[-1]
    assert added["params"] == [fp] and added["weight_decay"] == 0.1
    assert added["lr"] is not old_lr and added["base_lr"] == 0.02 and added["betas"] == (0.8, 0.9)
    for key in old_plain.keys() - {"params", "weight_decay", "lr"}:
        assert added[key] == old_plain[key]
    assert sum(len(g["params"]) for g in optimizer.param_groups) == 5


def test_zero_override_preserves_optimizer_groups_identity_and_state_layout():
    fp, bias = [torch.nn.Parameter(torch.empty(2, device="meta")) for _ in range(2)]
    optimizer = torch.optim.AdamW([{"params": [fp, bias], "weight_decay": 0.0}])
    groups, group, params = (
        optimizer.param_groups,
        optimizer.param_groups[0],
        optimizer.param_groups[0]["params"],
    )
    before = optimizer.state_dict()
    override_fingerprint_decay(optimizer, fp, 0.0)
    assert optimizer.param_groups is groups and groups[0] is group and group["params"] is params
    assert optimizer.state_dict() == before


def test_singleton_override_needs_no_extra_group_and_missing_parameter_is_rejected():
    fp, other = [torch.nn.Parameter(torch.empty(2, device="meta")) for _ in range(2)]
    optimizer = torch.optim.AdamW([{"params": [fp], "weight_decay": 0.0}])
    override_fingerprint_decay(optimizer, fp, 0.2)
    assert len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["weight_decay"] == 0.2
    with pytest.raises(ValueError, match="exactly one"):
        override_fingerprint_decay(optimizer, other, 0.2)


@pytest.mark.parametrize("graph", [False, True])
def test_default_factory_delegates_legacy_groups_and_keeps_raw_table_out_of_muon(monkeypatch, graph):
    # Construction on meta inspects policy and state only; no neural CPU execution.
    with torch.device("meta"):
        model = InverseModel(InverseConfig(mol_tower="graph" if graph else "fp"))
    encoder = fingerprint_encoder(model)
    state_keys = tuple(model.state_dict())
    hidden = hidden_matrices(model)
    assert all(p is not encoder.fp_weight for p in hidden)
    cfg = InverseTrainConfig(model=model.cfg)
    sentinel = [object(), object()]
    seen = []

    def legacy_factory(m, h, c, lr_scale=None, blocks=None):
        assert not lr_scale and not blocks, "without muon_parity every hidden matrix is stepped as one"
        seen.append((m, h, c))
        return sentinel

    monkeypatch.setattr("casmi.inverse.regularization.make_optimizers", legacy_factory)
    rng = torch.get_rng_state()
    assert make_inverse_optimizers(model, cfg) is sentinel
    assert seen[0][0] is model and seen[0][2] is cfg
    assert all(a is b for a, b in zip(seen[0][1], hidden, strict=True))
    assert encoder.fp_bit_dropout == 0.0 and tuple(model.state_dict()) == state_keys
    assert torch.equal(rng, torch.get_rng_state())
    assert "fp_bit_dropout" not in asdict(model.cfg)


def test_legacy_config_only_fills_known_zero_defaults_and_retains_ws9_fields():
    cfg = asdict(InverseTrainConfig(iso_infonce_weight=1.0, csls_alpha=1.0, csls_topk=32, sigreg_weight=0.05))
    legacy = {k: v for k, v in cfg.items() if k not in {"fp_weight_decay", "fp_bit_dropout"}}
    assert canonical_objective_config(legacy) == canonical_objective_config(cfg)
    changed = dict(legacy, fp_weight_decay=0.1)
    assert canonical_objective_config(changed) != canonical_objective_config(cfg)
    moved = dict(legacy, spectra_on_host=not cfg["spectra_on_host"])  # placement: a resume may change it
    assert canonical_objective_config(moved) == canonical_objective_config(cfg)
    moved = dict(legacy, molecules_on_host=not cfg["molecules_on_host"])
    assert canonical_objective_config(moved) == canonical_objective_config(cfg)
    assert canonical_objective_config({k: v for k, v in legacy.items() if k != "molecules_on_host"}) == \
        canonical_objective_config(cfg)  # a run recorded before the field
    assert canonical_objective_config(dict(legacy, unknown_legacy_field=9))["unknown_legacy_field"] == 9
    older_model = dict(legacy, model={k: v for k, v in cfg["model"].items() if k != "condition"})
    assert canonical_objective_config(older_model) == canonical_objective_config(cfg)  # a model field added since
    physics = dict(cfg, model=dict(cfg["model"], condition="physics", lib_dropout=0.0, domain_dropout=0.0,
                                   serve_domain=""))
    assert canonical_objective_config(physics) != canonical_objective_config(cfg)


@pytest.mark.parametrize(
    "name,value",
    [
        ("fp_weight_decay", -1),
        ("fp_weight_decay", float("inf")),
        ("fp_weight_decay", True),
        ("fp_bit_dropout", -0.1),
        ("fp_bit_dropout", 1.0),
        ("fp_bit_dropout", float("nan")),
        ("max_grad_norm", 0.0),
        ("max_grad_norm", float("nan")),
        ("max_grad_norm", True),
    ],
)
def test_invalid_fingerprint_recipe_is_rejected_before_neural_execution(name, value):
    cfg = InverseTrainConfig()
    setattr(cfg, name, value)
    with pytest.raises(ValueError, match=name):
        validate_objective_config(cfg)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_WS8_CUDA_TESTS") != "1", reason="root must admit a queued CUDA lease explicitly"
)
@pytest.mark.parametrize("graph_tower", [False, True])
def test_compiled_bf16_train_eval_and_captured_sparse_dropout_with_fp_adamw(graph_tower):
    from casmi.cuda_graph import StaticBatch
    from casmi.inverse.data import InverseShape
    from casmi.training import make_optimizers, set_lr_scale

    assert torch.cuda.is_available()
    shape = InverseShape(
        spectra=3,
        rows=3,
        row_len=8,
        peaks=2,
        mols=10,
        entries=1024,
        ce_values=1,
        graph_rows=3 if graph_tower else 0,
        graph_row_len=24,
    )
    buf = np.zeros(shape.layout()[1], np.uint8)
    views = shape.views(buf)
    views["fp_row"][:] = 9
    views["mol_valid"][:9] = True
    views["fp_idx"][: 9 * 96] = np.tile(np.arange(96), 9)
    views["fp_val"][: 9 * 96] = 3
    views["fp_row"][: 9 * 96] = np.repeat(np.arange(9), 96)
    if graph_tower:
        from casmi.inverse.data import pack_first_fit
        from casmi.molgraph import GraphStore, encode, pack_graphs, reset_graphs

        records = [encode(s) for s in ["CO", "CC", "CN", "CCO", "CCC", "CCN", "CCCO", "CCCC", "CCCN"]]
        graphs = GraphStore(
            np.concatenate(records), np.r_[0, np.cumsum([len(x) for x in records])].astype(np.int64)
        )
        reset_graphs(views, 9)
        assert pack_graphs(graphs, np.arange(9), np.arange(9), views, pack_first_fit).all()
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
                mol_tower="graph" if graph_tower else "fp",
                graph_d=16,
                graph_layers=1,
                graph_heads=4,
            )
        )
    keys = tuple(model.state_dict())
    encoder = fingerprint_encoder(model)
    zero = InverseTrainConfig(model=model.cfg)
    legacy_opts = make_optimizers(model, hidden_matrices(model), zero)
    rng = torch.cuda.get_rng_state()
    zero_opts = make_inverse_optimizers(model, zero)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    for old, new in zip(legacy_opts, zero_opts, strict=True):
        old_state = old.state_dict()
        new.load_state_dict(old_state)  # the old optimizer state needs no group migration
        for left, right in zip(old_state["param_groups"], new.state_dict()["param_groups"], strict=True):
            assert left.keys() == right.keys()
            for key in left:
                if isinstance(left[key], torch.Tensor):
                    assert torch.equal(left[key], right[key])
                else:
                    assert left[key] == right[key]
    static = StaticBatch(shape, torch.device("cuda"))
    static.load(torch.from_numpy(buf).cuda())
    forward = torch.compile(model.molecules, dynamic=False, fullgraph=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        legacy = forward(static.views)[0].clone()
        rng = torch.cuda.get_rng_state()
        same = forward(static.views)[0]
    assert torch.equal(legacy, same) and torch.equal(rng, torch.cuda.get_rng_state())
    cfg = InverseTrainConfig(model=model.cfg, fp_weight_decay=0.1, fp_bit_dropout=0.5)
    opts = make_inverse_optimizers(model, cfg)
    assert tuple(model.state_dict()) == keys
    assert all(p is not encoder.fp_weight for g in opts[0].param_groups for p in g["params"])
    fp_group = next(g for g in opts[1].param_groups if any(p is encoder.fp_weight for p in g["params"]))
    assert len(fp_group["params"]) == 1 and fp_group["weight_decay"] == 0.1
    # A zero gradient isolates the actual decoupled AdamW decay; no statistical efficacy claim.
    before = encoder.fp_weight.detach().clone()
    encoder.fp_weight.grad = torch.zeros_like(encoder.fp_weight)
    opts[1].step()
    torch.testing.assert_close(
        encoder.fp_weight, before * (1 - cfg.lr * cfg.fp_weight_decay), atol=1e-7, rtol=1e-6
    )
    state = opts[1].state_dict()
    replacement = make_inverse_optimizers(model, cfg)[1]
    replacement.load_state_dict(state)
    assert len(replacement.param_groups) == len(opts[1].param_groups)
    torch.testing.assert_close(
        replacement.state[encoder.fp_weight]["exp_avg"], opts[1].state[encoder.fp_weight]["exp_avg"]
    )
    set_lr_scale(opts, 0.0)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        first = forward(static.views)[0].clone()
        rng = torch.cuda.get_rng_state()
        second = forward(static.views)[0]
    assert torch.equal(first, second) and torch.equal(rng, torch.cuda.get_rng_state())
    model.train()
    target = torch.randn(9, 16, device="cuda")

    def step():
        for opt in opts:
            opt.zero_grad(set_to_none=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = forward(static.views)[0]
            loss = (output[:9].float() * target).sum()
        loss.backward()
        for opt in opts:
            opt.step()
        return loss

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    losses = []
    for _ in range(4):
        graph.replay()
        losses.append(loss.item())
    assert all(np.isfinite(losses)) and len(set(losses)) > 1
    assert encoder.fp_weight.grad.isfinite().all()


def test_ema_selection_epochs_schedule_and_guards():
    from casmi.inverse.train import evaluation_steps

    assert evaluation_steps(InverseTrainConfig(epochs=7.0), 10, 70) == [10, 20, 30, 40, 50, 60, 70]
    staged = InverseTrainConfig(epochs=7.0, ema_selection_epochs=[5, 7])
    validate_objective_config(staged)
    assert evaluation_steps(staged, 10, 70) == [50, 70]
    assert evaluation_steps(InverseTrainConfig(epochs=7.5, ema_selection_epochs=[5]), 10, 75) == [50, 75]
    # ema_eval_epochs are more selection epochs: every evaluated epoch is a candidate
    logged = InverseTrainConfig(epochs=7.0, ema_selection_epochs=[5, 7], ema_eval_epochs=[1, 2, 3, 4, 5, 6, 7])
    validate_objective_config(logged)
    assert evaluation_steps(logged, 10, 70) == [10, 20, 30, 40, 50, 60, 70]
    for bad in (dict(ema_eval_epochs=[0]), dict(ema_eval_epochs=[3.0]), dict(ema_eval_epochs=[2], ema_selection_epochs=[])):
        with pytest.raises(ValueError, match="ema_eval_epochs"):
            validate_objective_config(InverseTrainConfig(epochs=7.0, **({"ema_selection_epochs": [5, 7]} | bad)))
    for bad in (dict(ema_epochs=0.0), dict(init_model="runs/x/best.pt"), dict(ema_selection_epochs=[0]),
                dict(ema_selection_epochs=[8]), dict(ema_selection_epochs=[5.0]), dict(ema_selection_epochs=[True])):
        cfg = InverseTrainConfig(epochs=7.0, **({"ema_selection_epochs": [5, 7]} | bad))
        with pytest.raises(ValueError, match="epoch selection"):
            validate_objective_config(cfg)


def test_mixed_channel_selection_does_not_depend_on_the_retrieval_scale(monkeypatch):
    """val_mix_mrr searches the cross head's weight, so a checkpoint ranks the same at any learned scale the grid
    spans (here 16x apart: 16 grid steps), where the plain sum (val_mrr) moves with it; the weight moves with the
    scale. Every metric is a finite float, as the JSON record requires."""
    from types import SimpleNamespace

    from casmi.inverse.train import DECOY, OWNER, IsomerEval

    ev = object.__new__(IsomerEval)
    ev.prefix, ev.mols = "", SimpleNamespace(enabled_sources={OWNER, DECOY})
    ev.cand_src = np.array([OWNER, DECOY, DECOY] * 2)
    ev.cand_spec, ev.first, ev.specs = np.repeat([0, 1], 3), np.array([0, 3]), np.arange(2)
    ev.cand_row = np.arange(len(ev.cand_src))  # the per-spectrum ranks key each spectrum by its truth's row
    cos = torch.tensor([0.9, 0.5, 0.95, 0.2, 0.8, 0.1])  # the cosine ranks both truths 2nd
    cross = torch.tensor([3.0, 0.0, 0.0, 2.0, 0.0, 1.0])  # the cross head ranks both first
    got = {}
    for scale in (5.0, 80.0):
        monkeypatch.setattr(ev, "scores", lambda *_, s=scale: (s * cos, cross))
        got[scale] = ev(None, scale, "cpu")
        assert all(np.isfinite(v) for v in got[scale].values())
    assert got[5.0]["val_sum_mrr"] != got[80.0]["val_sum_mrr"]
    assert got[5.0]["val_mix_mrr"] == got[80.0]["val_mix_mrr"] == 1.0
    w = {k: m["val_mix_cross_share"] / (1 - m["val_mix_cross_share"]) for k, m in got.items()}
    assert w[5.0] == pytest.approx(2 ** (3 / 4)) and w[80.0] == pytest.approx(16 * w[5.0])  # first w past 0.3 scale
    ce = [got[5.0][f"val_isomer_ce_x{f:g}"] for f in (0.5, 1, 2)]
    assert ce[1] == got[5.0]["val_isomer_ce"] and len(set(ce)) == 3


def test_validation_reports_each_librarys_mrr_and_fit_ranks_same_formula_alone(monkeypatch):
    from types import SimpleNamespace

    from casmi.inverse.train import DECOY, FOREIGN, OWNER, IsomerEval
    from casmi.spectra import LIBS

    ev = object.__new__(IsomerEval)
    ev.prefix, ev.mols = "", SimpleNamespace(enabled_sources={OWNER, DECOY, FOREIGN})
    ev.cand_src = np.array([OWNER, DECOY, DECOY] * 3)
    ev.cand_spec, ev.first, ev.specs = np.repeat([0, 1, 2], 3), np.array([0, 3, 6]), np.arange(3)
    ev.cand_row = np.arange(len(ev.cand_src))
    ev.libs = np.array([2, 5, 2])
    score = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 2.0, 0.0])  # ranks 1, 3, 2
    monkeypatch.setattr(ev, "scores", lambda *_: (score, None))
    m = ev(None, 1.0, "cpu")
    assert m[f"val_lib/{LIBS[2]}_mrr"] == pytest.approx((1 + 1 / 2) / 2)
    assert m[f"val_lib/{LIBS[5]}_mrr"] == pytest.approx(1 / 3)
    assert "val_mixed_isomer_mrr" in m
    ev.same_formula_only, ev.prefix = True, "fit"
    m = ev(None, 1.0, "cpu")
    assert not any(k.startswith(("fit_mixed", "val")) for k in m) and f"fit_lib/{LIBS[2]}_mrr" in m


def test_unclipped_runs_validate_and_older_runs_resume_clipped():
    from casmi.inverse.train import canonical_objective_config

    validate_objective_config(InverseTrainConfig(max_grad_norm=float("inf")))
    recorded = asdict(InverseTrainConfig())
    del recorded["max_grad_norm"]  # a run from before the field: it clipped at 1
    assert canonical_objective_config(recorded) == canonical_objective_config(asdict(InverseTrainConfig()))
    assert canonical_objective_config(recorded) != canonical_objective_config(asdict(InverseTrainConfig(max_grad_norm=float("inf"))))


def test_gradient_norms_of_the_spectrum_encoders_children_and_layers_add_up():
    """grad/spec stays, and its children's and layers' norms (expanded) make it up."""
    from casmi.inverse.model import InverseModel
    from casmi.training import GradNorms

    torch.manual_seed(0)
    model = InverseModel(InverseConfig(d_model=32, n_layers=2, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3))
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    norms = GradNorms(model, ("spec", "spec.layers"))
    got = dict(zip(norms.names, (v.item() for v in norms()), strict=True))
    assert {"grad/spec", "grad/mol", "grad/spec.layers", "grad/spec.layers.0", "grad/spec.layers.1", "grad/spec.cond",
            "grad/spec.peak_in", "grad/spec.out"} <= set(got)
    children = [v for k, v in got.items() if k.startswith("grad/spec.") and k.count(".") == 1]
    assert np.isclose(np.sqrt(np.sum(np.square(children))), got["grad/spec"], rtol=1e-5)
    layers = [got["grad/spec.layers.0"], got["grad/spec.layers.1"]]
    assert np.isclose(np.hypot(*layers), got["grad/spec.layers"], rtol=1e-5)
    assert GradNorms(model).names == [k for k in norms.names if "." not in k]
    with pytest.raises(ValueError, match="no submodules"):
        GradNorms(model, ("spectrum",))


def test_muon_parity_splits_fused_projections_and_doubles_c_proj_against_c_fc():
    from casmi.inverse.model import CrossAttention
    from casmi.optim import Muon
    from casmi.transformer import TransformerBlock

    model = InverseModel(InverseConfig(d_model=32, n_layers=1, n_heads=4, d_embed=16, mol_hidden=64, n_adducts=3,
                                       mol_tower="graph", cross_layers=1))
    blocks = [m for m in model.modules() if isinstance(m, TransformerBlock)]
    cross = [m for m in model.modules() if isinstance(m, CrossAttention)]
    assert blocks and cross
    plain = make_inverse_optimizers(model, InverseTrainConfig(model=model.cfg))[0]
    assert {g["blocks"] for g in plain.param_groups} == {1}
    muon = make_inverse_optimizers(model, InverseTrainConfig(model=model.cfg, muon_parity=True))[0]
    assert isinstance(muon, Muon)
    group = {id(p): g for g in muon.param_groups for p in g["params"]}
    shape_scale = lambda w: max(1.0, w.shape[0] / w.shape[1]) ** 0.5  # noqa: E731
    for m in blocks:
        assert group[id(m.qkv.weight)]["blocks"] == 3 and group[id(m.out.weight)]["blocks"] == 1
        fc, proj = m.ffn[0].weight, m.ffn[-1].weight
        # The step's rate: the group's learning rate times Muon's shape scale.
        assert group[id(proj)]["base_lr"] * shape_scale(proj) == pytest.approx(2 * group[id(fc)]["base_lr"] * shape_scale(fc))
    assert all(group[id(m.kv.weight)]["blocks"] == 2 and group[id(m.q.weight)]["blocks"] == 1 for m in cross)


def test_a_stalled_run_dumps_every_threads_stack_and_progress_holds_it_off(monkeypatch, capfd):
    import time

    from casmi.inverse.train import STALL_DUMP, progress, watching_stalls

    monkeypatch.setenv(STALL_DUMP, "0.1")
    with watching_stalls():
        for _ in range(6):  # progress more often than the period: no dump
            time.sleep(0.03)
            progress()
        assert "most recent call first" not in capfd.readouterr().err
        time.sleep(0.35)  # a stall: a dump, repeated
    assert capfd.readouterr().err.count("most recent call first") >= 2
    time.sleep(0.15)  # cancelled on leaving
    assert capfd.readouterr().err == ""
    monkeypatch.delenv(STALL_DUMP)
    monkeypatch.delenv("MLQ_JOB_ID", raising=False)
    with watching_stalls():  # off outside mlq by default
        time.sleep(0.15)
    assert capfd.readouterr().err == ""


def test_the_cull_reference_curve_takes_the_better_of_raw_and_ema_at_each_step(tmp_path):
    import json

    from casmi.inverse.train import reference_curve

    rows = [{"step": 10, "metrics": {"ema_val_mix_mrr": 0.7}},
            {"step": 20, "metrics": {"val_mix_mrr": 0.75, "ema_val_mix_mrr": 0.72}},
            {"step": 30, "metrics": {"val_mrr": 0.5}}]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = InverseTrainConfig(select="val_mix_mrr", cull_reference=str(tmp_path))
    assert reference_curve(cfg) == {10: 0.7, 20: 0.75}
