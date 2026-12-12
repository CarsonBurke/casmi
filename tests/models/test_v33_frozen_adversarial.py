"""Exercise the boundary between model-invariant grids and fresh training state."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepack_joint_batch_host, prepare_joint_inputs
from casmi.v33.bilateral_pairformer import ModelEMA
from casmi.v33.frozen_grid import FrozenGrid


def _frozen(world):
    return _make_joint_model(
        len(world["adducts"]),
        freeze_forward=True,
        dropout=0.11,
        prior_clear_prob=0.3,
    ).train()


def _inputs(model, sp, bag, seed=1):
    return prepare_joint_inputs(
        [bag],
        sp,
        model.joint_cfg,
        model.pairformer.cfg,
        training=True,
        batch_seed=seed,
    )


def test_epoch_replay_keeps_ema_dropout_bridge_context_and_new_truth_live(toy_world, tmp_path, monkeypatch):
    model = _frozen(toy_world)
    # Split a candidate's scans across chunks. Require a real absent axis.
    model.joint_cfg = replace(model.joint_cfg, eval_max_pairs=1, absent_min_p_pred=0.001)
    ms, sp = toy_world["ms"], toy_world["packed"]
    bag = joint.take_bag_candidates(toy_world["bags"][0], np.array([0, 1]))
    ema = ModelEMA(model)
    calls = []
    score = joint.score_bag_candidates_differentiable

    def counted(*args, **kwargs):
        calls.append(torch.is_grad_enabled())
        return score(*args, **kwargs)

    monkeypatch.setattr(joint, "score_bag_candidates_differentiable", counted)

    def run(b, seed):
        torch.manual_seed(seed)
        model.train()
        model.zero_grad(set_to_none=True)
        packed = prepack_joint_batch_host(
            [b],
            ms,
            sp,
            model.joint_cfg,
            model.pairformer.cfg,
            training=True,
            batch_seed=seed,
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model([b], ms, sp, prepacked_all=packed, return_debug=True)
            loss, _ = joint.joint_v33_loss(out)
        loss.backward()
        assert out["peak_is_absent"].any()
        return {
            **out,
            "dropout_state": torch.get_rng_state(),
            "loss": loss.detach(),
            **{name: p.grad for name, p in model.named_parameters() if p.grad is not None},
        }

    with closing(FrozenGrid(model, ms, sp, tmp_path)) as cache:
        model.frozen_grid = cache
        initial = run(bag, 1)
        n = len(calls)
        assert n >= 4 and not any(calls)
        with torch.no_grad():
            model.frag_post_proj[1].bias.add_(0.33)
        ema.update(model)
        # Only the physical calculation is reusable. These changed fields must
        # feed the current judge even though none affects the absent axis.
        updated = replace(
            bag,
            target=1,
            templates=None,
            cand_phys_extra=bag.cand_phys_extra + 0.21,
            ctx_feat=bag.ctx_feat + 0.75,
        )
        replay = run(updated, 2)
        assert cache.hits == 1 and len(calls) == n
        assert not torch.equal(initial["target"], replay["target"])
        assert not torch.equal(initial["frag_post"], replay["frag_post"])
        model.frozen_grid = None
        fresh = run(updated, 2)
        assert len(calls) == 2 * n
        assert fresh.keys() == replay.keys()
        for k in fresh:
            assert torch.equal(fresh[k], replay[k]), k
        # EMA validation writes and restores Forward. Even restoring the
        # same values invalidates this per-model, training-only cache.
        model.frozen_grid = cache
        with ema.average_parameters(model):
            model.eval()
            with torch.no_grad():
                model([updated], ms, sp)
        assert len(calls) > 2 * n and cache.hits == 1
        with pytest.raises(ValueError, match="changed"):
            run(updated, 3)


@pytest.mark.parametrize("side_effect", ["rng", "buffer"])
def test_reject_side_effects_inside_physics_even_without_declared_dropout(side_effect, toy_world, tmp_path):
    model = _frozen(toy_world)
    ms, sp = toy_world["ms"], toy_world["packed"]
    fwd = model.forward_model
    fwd.register_buffer("counter", torch.zeros(()), persistent=False)

    def hook(module, args):
        if side_effect == "rng":
            torch.rand(())
        else:
            fwd.counter.add_(1)

    with closing(FrozenGrid(model, ms, sp, tmp_path)) as cache:
        model.frozen_grid = cache
        with (
            fwd.frag_proj.register_forward_pre_hook(hook),
            pytest.raises(ValueError, match="randomness|updated"),
        ):
            model(toy_world["bags"][:1], ms, sp)
        assert cache.stats()["entries"] == cache.stats()["bytes"] == 0


def test_key_binds_truncated_order_censoring_scan_bytes_and_precision(toy_world, tmp_path):
    model = _frozen(toy_world)
    model.joint_cfg = replace(model.joint_cfg, k_total=3, k_grad=1)
    ms, original = toy_world["ms"], toy_world["packed"]
    sp = replace(original, ce=original.ce.copy(), mz=original.mz.copy(), w=original.w.copy())
    bag = toy_world["bags"][0]
    first = _inputs(model, sp, bag)
    other = _inputs(model, sp, bag, seed=2)
    assert not np.array_equal(first.bag_cands[0], other.bag_cands[0])
    device = torch.device("cpu")
    # Verify transport of signed zero and the indices of selected posterior
    # rows. Numeric equality alone would miss signed-zero loss.
    moments = torch.zeros(1, 3, 4, 3)
    moments[0, 1, 1, 0] = -0.0
    moments[0, 2, 3, 1] = -0.25
    grid = {"ll_fwd": torch.arange(3, dtype=torch.float32).unsqueeze(0), "frag_post": moments}
    with closing(FrozenGrid(model, ms, sp, tmp_path)) as cache:

        def put(inputs):
            assert cache.lookup(model, inputs, ms, sp, device) is None
            cache.insert(grid, [{"n_abs": 0}])

        put(first)
        put(other)
        put(_inputs(model, sp, replace(bag, scan_suppressed_mz=[np.array([41.0]), None])))
        put(_inputs(model, sp, replace(bag, scan_instrument_ids=np.array([1, 2]))))
        put(_inputs(model, sp, replace(bag, scan_ids=bag.scan_ids[::-1].copy())))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            put(first)
        sid = int(bag.scan_ids[0])
        for array, idx in (
            (sp.w, int(sp.off[sid])),
            (sp.mz, int(sp.off[sid])),
            (sp.ce, (sid, 0)),
        ):
            saved = array[idx]
            array[idx] = 76.125
            put(_inputs(model, sp, bag))
            array[idx] = saved
        restored, _ = cache.lookup(model, _inputs(model, sp, bag), ms, sp, device)
        assert cache.stats()["entries"] == 9 and cache.hits == 1
        assert torch.equal(restored["frag_post"].view(torch.int32), moments.view(torch.int32))
        next(model.forward_model.parameters()).requires_grad_(True)
        with pytest.raises(ValueError, match="changed"):
            cache.lookup(model, first, ms, sp, device)
