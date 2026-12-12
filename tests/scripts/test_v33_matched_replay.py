"""Numerical reference for replaying a sampled Jacobian on the original Forward shapes."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import toy_world as toy_world
from test_v33_cleavage import _joint

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepack_joint_batch_host
from casmi.v33.ion_index import peak_edges
from casmi.v33.sampled_grid import SampledGrid
from casmi.v33.serve_pipeline import load_joint_v33_checkpoint
from scripts.v33 import train_joint_v33 as trainer


def _case(world, *, estimator="subset", chunks=False):
    model = _joint(world, "aligned")
    model.joint_cfg = replace(
        model.joint_cfg, matched_k_grad_replay=True, k_grad_estimator=estimator,
        eval_max_pairs=1 if chunks else 320_000,
    )
    return model, (world["bags"][:1], world["ms"], world["packed"])


def test_compact_absent_sources_index_scored_queries_even_when_scans_are_interleaved():
    device = torch.device("cpu")
    mask = np.array([[False, True, True], [True, False, False]])
    subset = SampledGrid.from_mask(mask, None, device)
    candidates = [(0, 0, 0, 0), (1, 0, 2, 1), (2, 1, 0, 0), (3, 0, 1, 0)]
    absent = [
        dict(n_abs=3, abs_scan_idx=[0, 1, 0], abs_mz=[30., 40., 50.]),
        dict(n_abs=2, abs_scan_idx=[0, 0], abs_mz=[75., 80.]),
    ]
    args = dict(observed_counts=np.array([5, 11]))
    scans, mz, _ = peak_edges(candidates, absent, device, **args)
    sources, _, destination = peak_edges(candidates, absent, device, sampled_slots=subset.slots, **args)
    assert sources.tolist() == [2, 3, 4, 5, 6]
    assert scans[sources].tolist() == [1, 2, 2, 3, 3]
    assert mz[sources].tolist() == [40., 75., 80., 30., 50.]
    assert [axis.tolist() for axis in destination] == [[0, 1, 1, 0, 0], [1, 0, 0, 0, 0], [6, 11, 12, 5, 7]]


def test_matched_shapes_and_independent_drift_guard(toy_world, monkeypatch):
    model, args = _case(toy_world)
    score = joint.score_bag_candidates_differentiable
    shapes = []
    corrupt_grad = False

    def controlled(fwd, batch, matching, **kwargs):
        out = score(fwd, batch, matching, **kwargs)
        if not kwargs.get("likelihood_only"):
            shapes.append((id(batch), int(batch["spec_valid"].sum()), torch.is_grad_enabled()))
            # Simulate a shape-sensitive kernel, then inject a genuine same-shape bug.
            if shapes[-1][1] != shapes[0][1] or (corrupt_grad and torch.is_grad_enabled()):
                out["obs_h_post"] = out["obs_h_post"] + 0.5
        return out

    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", controlled)
    cfg = model.joint_cfg
    model.joint_cfg = replace(cfg, matched_k_grad_replay=False)
    with pytest.raises(RuntimeError, match="frag_post"):
        model(*args)
    assert shapes[0][1] > shapes[1][1]
    shapes.clear()
    model.joint_cfg = cfg
    out = model(*args, return_debug=True)
    assert len(shapes) == 2 and shapes[0][:2] == shapes[1][:2]
    assert not shapes[0][2] and shapes[1][2]
    assert out["pre_sub_max_abs_diff"] == out["pre_sub_max_rel_diff"] == 0
    corrupt_grad = True
    with pytest.raises(RuntimeError, match="frag_post"):
        model(*args)


def test_checkpointed_bf16_chunk_replay_keeps_selected_and_absent_sites(toy_world):
    model, args = _case(toy_world, chunks=True)
    args = ([joint.take_bag_candidates(args[0][0], np.array([0, 1]))], *args[1:])
    model.joint_cfg = replace(model.joint_cfg, k_grad=1)
    cfg = model.joint_cfg
    packed = prepack_joint_batch_host(*args, cfg, model.pairformer.cfg, training=True, batch_seed=1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(*args, prepacked_all=packed, return_debug=True)
        loss, _ = joint.joint_v33_loss(out)
    assert out["peak_is_absent"].any() and out["is_in_k_grad"].sum() == cfg.k_grad
    assert out["pre_sub_max_abs_diff"] == out["pre_sub_max_rel_diff"] == 0
    assert "pre_sub_field_cleavage" in out
    loss.backward()
    for module in (model.forward_model, model.pairformer.cleavage):
        gradients = [p.grad for p in module.parameters() if p.grad is not None]
        assert sum(g.abs().sum() for g in gradients) > 0
    model.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        served = model(*args, return_debug=True)
    for field in ("ll_fwd", "peak_ll", "attrib", "frag_post", "p_pred", "cleavage", "ll_phys"):
        torch.testing.assert_close(out[field], served[field], atol=0, rtol=0)


@pytest.mark.parametrize("estimator", ["subset", "importance_cv"])
def test_matched_jacobian_agrees_with_compact_paths_including_missed_truth(toy_world, estimator):
    model, args = _case(toy_world, estimator=estimator)
    cfg = replace(model.joint_cfg, k_top_frac=0.0, k_grad=2)

    # Construct a guaranteed miss without making the selector depend on truth.
    with torch.no_grad():
        probe = model(*args)
    selected = joint.select_k_grad_indices(
        probe["ll_fwd"], probe["cand_valid"], k_grad=2, k_top_frac=0, generator=torch.Generator().manual_seed(3),
    )
    missed = int((~selected[0]).nonzero()[0, 0])
    args = ([replace(args[0][0], target=missed)], *args[1:])

    def run(matched):
        model.zero_grad(set_to_none=True)
        model.joint_cfg = replace(cfg, matched_k_grad_replay=matched)
        out = model(*args, generator=torch.Generator().manual_seed(3))
        loss, _ = joint.joint_v33_loss(out)
        loss.backward()
        return out, {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    ordinary, grad = run(False)
    matched, actual = run(True)
    assert not ordinary["is_in_k_grad"][0, missed]
    assert torch.equal(ordinary["is_in_k_grad"], matched["is_in_k_grad"])
    assert grad.keys() == actual.keys()
    for key in ("ll_fwd", "ll_total", "aux_nll_truth"):
        torch.testing.assert_close(ordinary[key], matched[key])
    for name in grad:
        torch.testing.assert_close(actual[name], grad[name], atol=2e-5, rtol=2e-4, msg=name)


def test_audit_exposes_per_field_drift_with_unmodified_gates(toy_world):
    model, args = _case(toy_world)
    report = joint.audit_k_grad_numerics_parity(model, toy_world["bags"][:2], *args[1:], amp_bf16=True)
    assert report["matched_k_grad_replay"] and report["passed"]
    assert {"cleavage", "ll_fwd", "attrib", "frag_post"} <= report["pre_sub_per_key"].keys()
    assert all(x == {"abs": 0, "rel": 0} for x in report["pre_sub_per_key"].values())
    assert report["pre_sub_max_rel_limit"] == 0.05
    assert report["hybrid_max_abs_diff"] == 0
    with pytest.raises(ValueError, match="Matched"):
        replace(model.joint_cfg, fast_eval_kernels=True)


@pytest.mark.parametrize("chunks", [False, True])
def test_compact_matched_replay_equals_dense_mask_with_missed_and_missing_truths(toy_world, monkeypatch, chunks):
    model, args = _case(toy_world, estimator="importance_cv", chunks=chunks)
    model.joint_cfg = replace(model.joint_cfg, k_grad=2, max_scans_per_bag=1)
    x, y = toy_world["bags"][:2]
    bags = [joint.take_bag_candidates(x, np.arange(4)), replace(joint.take_bag_candidates(y, np.arange(1)), target=-1)]
    # The first candidate is the missed truth. The final candidate in that
    # bag contributes values but has neither supervised nor ranking gradient.
    weights = torch.tensor([[0., 3., 1., 0.], [1., 0., 0., 0.]])
    scatter = model._scatter_subset_to_grid
    widths = []

    def traced(*a, **kw):
        grid = scatter(*a, **kw)
        if torch.is_grad_enabled():
            widths.append(grid["frag_post"].shape[1])
        return grid

    monkeypatch.setattr(model, "_scatter_subset_to_grid", traced)

    def run(dense):
        def fixed_draw(scores, valid, **kwargs):
            return (valid if dense else weights.bool()), weights

        monkeypatch.setattr(joint, "_sample_k_grad_rows", fixed_draw)
        widths.clear()
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(bags, *args[1:], return_debug=True)
            loss, _ = joint.joint_v33_loss(out)
        assert widths == [4 if dense else 2] * ((5 if dense else 4) if chunks else 1)
        assert out["pre_sub_max_abs_diff"] == out["pre_sub_max_rel_diff"] == 0
        assert out["target"].tolist() == [0, -1]
        loss.backward()
        return out, {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}

    reference, full = run(True)
    compact, grad = run(False)
    assert torch.equal(compact["is_in_k_grad"], weights.bool())
    for key in ("ll_fwd", "ll_total", "frag_post", "cleavage", "aux_nll_truth"):
        torch.testing.assert_close(compact[key], reference[key], atol=0, rtol=0)
    assert full.keys() == grad.keys()
    for key in full:
        torch.testing.assert_close(grad[key], full[key], atol=0, rtol=0, msg=key)


@pytest.mark.parametrize("matched", [False, True])
def test_trainer_flag_round_trips_the_ema_serving_backend(toy_world, tmp_path, matched):
    args = trainer.build_arg_parser().parse_args([
        "--forward-ckpt", "f", "--spectra-store", "s", "--train-bags", "t", "--out-dir", "o",
        "--k-total", "6", "--k-grad", "2", "--frag-post-dim", "16", "--cleavage-mode", "aligned",
        "--max-scans-per-bag", "2", "--max-obs-peaks", "16", "--max-absent-peaks", "8",
        *(["--matched-k-grad-replay"] if matched else []),
    ])
    _, cfg = trainer.build_configs_from_args(args)
    assert cfg.matched_k_grad_replay is matched
    model, batch = _case(toy_world)
    model.joint_cfg = cfg
    path = tmp_path / "ema.pt"
    torch.save({
        "adducts": toy_world["adducts"], "forward_cfg": asdict(model.forward_model.cfg),
        "pairformer_cfg": asdict(model.pairformer.cfg), "joint_cfg": asdict(cfg),
        "ema_model_state_dict": model.state_dict(),
    }, path)
    restored, _, meta = load_joint_v33_checkpoint(path, device="cpu")
    assert meta["used_ema"] and restored.joint_cfg.matched_k_grad_replay is matched
    assert restored.joint_cfg.fast_eval_kernels is (not matched)
    if matched:
        assert meta["fast_eval_kernels"] is False
        with torch.no_grad():
            expected, actual = model.eval()(*batch), restored(*batch)
        for key in ("ll_fwd", "ll_phys", "ll_total"):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


@pytest.mark.parametrize("paired,saved", [(False, False), (False, True), (True, False)])
def test_numerics_only_reuses_checkpoint_epoch_and_probe_without_training(toy_world, tmp_path, monkeypatch, paired, saved):
    m, _ = _case(toy_world)
    bags = toy_world["bags"]
    torch.save({
        "config": asdict(m.forward_model.cfg), "weights": m.forward_model.state_dict(),
        "oof_exclusion": {"split_mode": "skeleton_disjoint_v1", "excluded_folds": [2, 3],
                          "n_skeleton_folds": 4, "ik14_overlap": 0, "skel_overlap": 0},
    }, tmp_path / "forward.pt")
    torch.save({
        "training_args": {"seed": 2026, "val_batch_size": 2}, "epoch": 5,
        "joint_cfg": asdict(replace(m.joint_cfg, matched_k_grad_replay=saved)),
        "pairformer_cfg": asdict(m.pairformer.cfg), "ema_model_state_dict": m.state_dict(),
    }, tmp_path / "joint.pt")
    torch.save(toy_world["packed"], tmp_path / "spectra.pt")
    for name, fold, rows in (("train", 0, bags[::2]), ("dev", 2, bags[1::2])):
        torch.save({"bags": [replace(b, fold_id=fold) for b in rows]}, tmp_path / f"{name}.pt")
    (tmp_path / "truth").write_text("IK14_00\nIK14_02\nIK14_05\n")
    np.save(tmp_path / "ik14.npy", np.array([f"IK14_{i:02d}" for i in range(10)], dtype="S14"))
    np.save(tmp_path / "skel.npy", np.arange(100, 110, dtype=np.uint64))
    monkeypatch.setattr(trainer, "build_joint_v33_optimizers", lambda *a, **k: pytest.fail("started training"))
    report = trainer.main([
        "--forward-ckpt", str(tmp_path / "forward.pt"), "--init-joint-ckpt", str(tmp_path / "joint.pt"),
        "--mol-store", str(toy_world["store_dir"]), "--spectra-store", str(tmp_path / "spectra.pt"),
        "--train-bags", str(tmp_path / "train.pt"), "--val-bags", str(tmp_path / "dev.pt"),
        "--train-truth-ik14-file", str(tmp_path / "truth"), "--isomers-dir", str(tmp_path),
        "--allow-in-sample-forward-train", "--out-dir", str(tmp_path), "--device", "cpu",
        "--audit-k-grad-replay-pair" if paired else "--audit-k-grad-numerics-only",
        *(["--matched-k-grad-replay"] if not saved and not paired else []),
    ])
    assert report["probe_seed"] == 2112 and report["checkpoint_epoch"] == 5
    if paired:
        normal, matched = (report["cases"][mode]["k_grad_probe_auc"] for mode in ("normal", "matched"))
        assert not normal["matched_k_grad_replay"]
        assert normal["selected_mask_sha256"] == matched["selected_mask_sha256"]
    result = matched if paired else report["k_grad_probe_auc"]
    assert result["matched_k_grad_replay"] and result["passed"] and result["hybrid_per_key"]["cleavage"] == 0
    assert (tmp_path / "k_grad_numerics.json").is_file() and not (tmp_path / "last.pt").exists()
