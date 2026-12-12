"""Opt-in replacement of predicted absences by actual observations."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33 import joint_forward_pairformer as joint
from casmi.v33.async_pack import prepack_joint_batch_host
from casmi.v33.bilateral_pairformer import BilateralPairformerConfig
from casmi.v33.rule4_trace import fingerprint, trace_model
from scripts.v33 import train_joint_v33 as train
from scripts.v33.profile_measured_first import measure


def test_flag_is_opt_in_and_preserved_by_checkpoint_config(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    parser = train.build_arg_parser()
    args = ["--forward-ckpt", "none", "--spectra-store", "none", "--train-bags", "none", "--out-dir", "none"]
    pc, old = train.build_configs_from_args(parser.parse_args(args))
    pc_new, cfg = train.build_configs_from_args(parser.parse_args([*args, "--measured-first"]))
    assert pc_new == pc
    assert not old.measured_first
    assert cfg == replace(old, measured_first=True) == type(cfg)(**asdict(cfg))
    previous = asdict(old)
    del previous["measured_first"]
    assert old == type(cfg)(**previous)
    assert old.peak_limits(pc, 64) == (64, 64)
    assert cfg.peak_limits(pc, 32) == (128, 64)
    assert cfg.peak_limits(pc, 108) == (128, 20)
    assert cfg.peak_limits(pc, 128) == (128, 0)
    assert cfg.peak_limits(replace(pc, use_absent_peaks=False)) == (64, 0)
    assert cfg.peak_limits(replace(pc, max_obs_peaks=4, max_absent_peaks=2), 5) == (6, 1)


def _batch(world):
    model = _make_joint_model(len(world["adducts"]))
    bag, spectra = world["bags"][0], world["packed"]
    sizes = np.diff(spectra.off)[bag.scan_ids]
    assert len(sizes) == 2 and sizes.max() >= 2 and sizes.min() >= 1
    peak_count = int(sizes.max())
    single = replace(bag, scan_ids=bag.scan_ids[[sizes.argmax()]])
    model.joint_cfg = replace(
        model.joint_cfg,
        max_obs_peaks=peak_count - 1,
        max_absent_peaks=2,
        separate_precursor_peak=False,
        absent_min_p_pred=0,
        measured_first=True,
    )
    return model, world["ms"], spectra, [bag, single], peak_count


def test_full_and_partial_budget_in_same_pack_matches_explicit_limits(toy_world):
    model, ms, sp, bags, n = _batch(toy_world)
    model.eval()
    cfg = model.joint_cfg
    pack = prepack_joint_batch_host(bags, ms, sp, cfg, model.pairformer.cfg, training=False)
    assert [o["n_obs"] for o in pack.obs_infos] == [n + 1, n]
    with torch.no_grad():
        result = model(bags, ms, sp, prepacked_all=pack, return_debug=True)
        # Explicit single-slate allocations must agree with joint budget selection.
        for i, absences in enumerate((0, 1)):
            model.joint_cfg = replace(
                cfg, measured_first=False, max_obs_peaks=n + 1 - absences, max_absent_peaks=absences
            )
            # The tiny fixture's static reader cap can be smaller than the combined limit.
            model.pairformer.cfg = replace(model.pairformer.cfg, max_obs_peaks=n + 1)
            ref = model([bags[i]], ms, sp, return_debug=True)
            assert int(result["peak_is_absent"][i].sum()) == absences
            for key in ("peak_valid", "peak_is_absent", "p_pred", "ll_total"):
                torch.testing.assert_close(result[key][i], ref[key][0], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("k_grad", [0, 3, 6])
def test_full_observation_axis_skips_absent_discovery_in_all_modes(toy_world, monkeypatch, k_grad):
    model, ms, sp, bags, n = _batch(toy_world)

    def forbidden(*args, **kwargs):
        raise AssertionError("A full measured slate has no absence slots")

    monkeypatch.setattr(joint, "_sparse_discovery_ions", forbidden)
    model.train(k_grad > 0)
    out = model(bags[:1], ms, sp, k_grad_override=k_grad, return_debug=True)
    assert not out["peak_is_absent"].any() and out["peak_valid"].sum() == n + 1
    if k_grad:
        loss, _ = joint.joint_v33_loss(out)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.forward_model.parameters())


def test_tiny_census_and_fold_guard(toy_world):
    model, _, sp, bags, n = _batch(toy_world)
    cfg = replace(model.joint_cfg, measured_first=False)
    pc = BilateralPairformerConfig()
    with pytest.raises(ValueError, match="fold"):
        measure(replace(bags[0], fold_id=0), sp, cfg, pc)
    r = measure(replace(bags[0], fold_id=1), sp, cfg, pc)
    assert r["old"] == n - 1 and r["new"] == n + 1 and r["capacity_new"] == 0
    assert r["weight_lost_old"] >= r["weight_lost_new"]


def test_sparse_trace_preserves_values_and_detects_changed_policy(toy_world):
    model, ms, sp, bags, n = _batch(toy_world)
    model.eval()
    traces = []
    for enabled in (False, True):
        cfg = replace(model.joint_cfg, measured_first=enabled, max_obs_peaks=n)
        model.joint_cfg = cfg
        log = {}
        with torch.no_grad(), trace_model(model, bags[1:], ["q"], log):
            model(bags[1:], ms, sp)
        traces.append(log["q"])
    previous = fingerprint(cfg.absent_min_p_pred, cfg.absent_rank_mode, cfg.max_absent_peaks)
    assert traces[0].pop("axis_policy") == previous
    assert traces[1].pop("axis_policy") != previous
    assert traces[0] == traces[1]
