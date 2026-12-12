"""Numerical agreement and shape contracts for ordered compact scoring."""

from dataclasses import asdict, replace

import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepack_joint_batch_host
from casmi.v33.serve_pipeline import load_joint_v33_checkpoint
from scripts.v33 import profile_ordered_grid as cost
from scripts.v33 import train_joint_v33 as trainer


def _case(world):
    model = _make_joint_model(len(world["adducts"]), k_grad=1)
    model.forward_model.cfg = replace(
        model.forward_model.cfg,
        checkpoint_cascade=True,
        checkpoint_energies=True,
    )
    model.joint_cfg = replace(model.joint_cfg, k_top_frac=1.0)
    return model, (world["bags"][:1], world["ms"], world["packed"])


def _force_miss(monkeypatch):
    original = joint._sample_k_grad_rows

    def select(scores, valid, **kwargs):
        preferred = torch.zeros_like(scores)
        preferred[:, 1] = 1
        return original(preferred, valid, **kwargs)

    monkeypatch.setattr(joint, "_sample_k_grad_rows", select)


@pytest.mark.parametrize("mode", ["native", "ordered", "matched"])
def test_only_the_matched_option_expands_the_compact_shapes(toy_world, monkeypatch, mode):
    _force_miss(monkeypatch)
    model, args = _case(toy_world)
    cfg = replace(
        model.joint_cfg, ordered_grid_reductions=mode == "ordered", matched_k_grad_replay=mode == "matched"
    )
    model.joint_cfg = cfg
    calls = []
    reduce_rows = joint._sum_rows
    score = joint.score_bag_candidates_differentiable
    checks = []

    def reduction(values, index, size, stable, **kwargs):
        assert stable == (mode != "native")
        checks.append((torch.is_grad_enabled(), values.ndim))
        return reduce_rows(values, index, size, stable, **kwargs)

    def observe(fwd, batch, matching, **kwargs):
        calls.append(
            (torch.is_grad_enabled(), int(batch["spec_valid"].sum()), bool(kwargs.get("likelihood_only")))
        )
        return score(fwd, batch, matching, **kwargs)

    monkeypatch.setattr(joint, "_sum_rows", reduction)
    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", observe)
    out = model(*args, return_debug=True)
    assert out["peak_is_absent"].any() and not out["is_in_k_grad"][0, 0]
    n = len(args[0][0].scan_ids)
    assert calls[0] == (False, n * 6, False)
    assert calls[1] == (True, n * (6 if mode == "matched" else 1), False)
    if mode != "matched":
        assert calls[2:] == [(True, n, True)]
    assert set(checks) == {(False, 1), (False, 2), (True, 1), (True, 2)}
    loss, _ = joint.joint_v33_loss(out)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.forward_model.parameters())
    if mode != "matched":
        calls.clear()
        model(*args, k_grad_override=6)
        assert calls == [(True, n * 6, False)]
    calls.clear()
    with torch.no_grad():
        model.eval()(*args)
    assert calls == [(False, n * 6, False)]


def test_ordered_option_keeps_guard_against_real_shape_drift(toy_world, monkeypatch):
    model, args = _case(toy_world)
    cfg = replace(model.joint_cfg, ordered_grid_reductions=True)
    model.joint_cfg = cfg
    for change in (dict(fast_eval_kernels=True), dict(identical_numerics=False)):
        with pytest.raises(ValueError, match="Ordered"):
            replace(cfg, **change)
    score = joint.score_bag_candidates_differentiable

    def corrupt(*args, **kwargs):
        result = score(*args, **kwargs)
        if torch.is_grad_enabled():
            result["obs_h_post"] = result["obs_h_post"] + 0.5
        return result

    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", corrupt)
    with pytest.raises(RuntimeError, match="frag_post"):
        model(*args)


def test_checkpoint_inherits_ordering_and_keeps_paired_probe_separate(toy_world, tmp_path):
    model, args = _case(toy_world)
    parsed = trainer.build_arg_parser().parse_args(
        [
            "--forward-ckpt",
            "f",
            "--spectra-store",
            "s",
            "--train-bags",
            "t",
            "--out-dir",
            "o",
            "--ordered-grid-reductions",
            "--grad-reuse-mib",
            "1024",
            "--audit-k-grad-replay-pair",
            "--k-total",
            "6",
            "--k-grad",
            "2",
            "--frag-post-dim",
            "16",
            "--max-scans-per-bag",
            "2",
            "--max-obs-peaks",
            "16",
            "--max-absent-peaks",
            "8",
        ]
    )
    _, cfg = trainer.build_configs_from_args(parsed)
    assert cfg.uses_ordered_grid and not cfg.matched_k_grad_replay and cfg.grad_reuse_bytes == 1 << 30
    model.joint_cfg = cfg
    path = tmp_path / "ema.pt"
    torch.save(
        {
            "adducts": toy_world["adducts"],
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(cfg),
            "ema_model_state_dict": model.state_dict(),
        },
        path,
    )
    restored, _, meta = load_joint_v33_checkpoint(path, device="cpu", fast_eval_kernels=True)
    assert meta["ordered_grid_reductions"] and not meta["fast_eval_kernels"]
    assert restored.joint_cfg.ordered_grid_reductions and not restored.joint_cfg.matched_k_grad_replay
    with torch.no_grad():
        expected, actual = model.eval()(*args), restored(*args)
    for key in ("ll_fwd", "ll_phys", "ll_total"):
        assert torch.equal(actual[key], expected[key])
    checkpoint = {"epoch": 2, "training_args": {"seed": 2026, "val_batch_size": 1}}
    report = trainer._replay_numerics(model, *args, checkpoint, parsed)
    assert model.joint_cfg is cfg
    first, second = (report["cases"][mode]["k_grad_probe_auc"] for mode in ("ordered", "matched"))
    assert not first["matched_k_grad_replay"] and second["matched_k_grad_replay"]
    assert first["ordered_grid_reductions"] and second["ordered_grid_reductions"]
    assert first["selected_mask_sha256"] == second["selected_mask_sha256"]
    assert first["passed"] and second["passed"]


def test_cost_probe_reuses_inputs_and_removes_diagnostics_before_timing(toy_world, monkeypatch):
    _force_miss(monkeypatch)
    model, args = _case(toy_world)
    cfg = model.joint_cfg
    pack = prepack_joint_batch_host(*args, cfg, model.pairformer.cfg, training=True, batch_seed=110)
    run = cost.retention._run
    score = joint.score_bag_candidates_differentiable
    modes = []

    def observe(m, case, prepared, device, *, timed):
        assert prepared.host_all is pack.host_all and m.joint_cfg is prepared.joint_cfg
        assert (joint.score_bag_candidates_differentiable is score) == timed
        c = m.joint_cfg
        modes.append(("R" if c.grad_reuse_bytes else "O" if c.uses_ordered_grid else "N", timed))
        return run(m, case, prepared, device, timed=timed)

    events = []
    monkeypatch.setattr(cost.retention, "_run", observe)
    monkeypatch.setattr(cost.p, "_emit", lambda event, **fields: events.append((event, fields)))
    result = cost.profile(model, (0, args[2], args[0], pack), torch.device("cpu"))
    assert modes == [(arm, i >= 3) for i, arm in enumerate("NORNORRON")]
    assert result["passed"] and result["avoided_calls"] > 0
    assert [r["pair"] for event, r in events if event == "measurement"] == [
        None,
        "O/N",
        "R/O",
        "R/O",
        "O/O",
        "N/N",
    ]
    assert events[0][1]["diagnostics"]["R"]["aux"]["energy_pairs"]
    assert model.joint_cfg is cfg and all(p.grad is None for p in model.parameters())
