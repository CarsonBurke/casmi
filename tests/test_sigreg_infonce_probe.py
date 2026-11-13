"""Frozen head-probe cohort and cache contracts, without neural CPU execution."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.studies import sigreg_infonce_probe as p


def test_negative_roster_is_distinct_excludes_owner_and_preserves_hard_priority():
    keys = np.array(["owner", "owner", "hard", "hard", "decoy", "other"])
    got = p.select_negatives("owner", [1, 2, 3], np.array([0, 3, 4, 5]), keys, 17)
    assert got[0] == 2
    assert {keys[i] for i in got} == {"hard", "decoy", "other"}
    assert got == p.select_negatives("owner", [1, 2, 3], np.array([0, 3, 4, 5]), keys, 17)
    assert len(p.select_negatives("owner", [2, 4, 5], np.zeros(0, np.int64), keys, 17, count=1)) == 1


def test_static_head_batch_padding_preserves_invalid_rows():
    shape = p.ProbeShape(4)
    batch = shape.views(shape.collate(np.array([12, 7]), np.array([3, 9])).numpy())
    np.testing.assert_array_equal(batch["spec_row"], [12, 7, -1, -1])
    np.testing.assert_array_equal(batch["owner_row"], [3, 9, -1, -1])
    with pytest.raises(ValueError):
        shape.collate(np.array([1, 2]), np.array([1]))
    with pytest.raises(ValueError):
        shape.collate(np.arange(5), np.arange(5))


def test_frozen_probe_plan_rejects_changed_payload_and_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "ROOT", tmp_path)
    source = tmp_path / "source"
    source.write_text("original")
    out = tmp_path / "cache"
    out.mkdir()
    np.savez(out / "plan.npz", sample=np.array([1, 2]))
    metadata = {
        "payloads": {"plan.npz": p.digest(out / "plan.npz")},
        "inputs": {"source": p.digest(source)},
        "input_stats": {"source": p.file_stat(source)},
    }
    p.atomic_json(out / "plan.json", metadata)
    arrays, _ = p.read_plan(out)
    np.testing.assert_array_equal(arrays["sample"], [1, 2])
    source.write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        p.read_plan(out)
    source.write_text("original")
    np.savez(out / "plan.npz", sample=np.array([9]))
    with pytest.raises(ValueError, match="payload changed"):
        p.read_plan(out)


def test_atomic_manifest_rejects_nonfinite_metadata(tmp_path):
    path = tmp_path / "metadata.json"
    p.atomic_json(path, {"complete": False})
    with pytest.raises(ValueError):
        p.atomic_json(path, {"seconds": float("nan")})
    assert json.loads(path.read_text()) == {"complete": False}


def test_checkpoint_preserves_pending_eval_and_random_state(tmp_path, monkeypatch):
    # Serialization only: no model is executed, and the GPU RNG reader is a test stub.
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    model = SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([3.0])})
    optimizer = SimpleNamespace(state_dict=lambda: {"lr": 1e-4})
    path = tmp_path / "resume.pt"
    p.save_adaptation(path, {"steps": 7}, {}, "iso", model, optimizer, 7, [{"loss": 1.0}], 5.0, 6.0)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["position"] == loaded["binding"]["steps"]  # completed fit, evaluation still pending
    assert loaded["arm"] == "iso" and loaded["results"] == {}
    assert torch.equal(loaded["rng_cpu"], loaded["rng_cuda"])
    assert loaded["job_seconds"] == 6.0


def test_feature_progress_requires_exact_payload_shape_dtype_and_digest(tmp_path):
    path = tmp_path / "features.npy"
    record = {"complete": False, "completed": [0]}
    with pytest.raises(ValueError, match="no payload"):
        p.feature_array(path, (2, 3), record)
    np.save(path, np.ones((2, 3), np.float16))
    with pytest.raises(ValueError, match="shape/dtype"):
        p.feature_array(path, (2, 3), record)
    # An orphan file is recomputed completely, with the declared dtype.
    array = p.feature_array(path, (2, 3), None)
    assert array.dtype == np.float32
    array[:] = 1.0
    array.flush()
    record = {"complete": True, "sha256": p.digest(path)}
    p.feature_array(path, (2, 3), record)
    array[0, 0] = 2.0
    array.flush()
    with pytest.raises(ValueError, match="payload changed"):
        p.feature_array(path, (2, 3), record)


def test_complete_epoch_stream_has_no_repeated_anchor_identity_and_resumes_exactly():
    identity = np.array([10, 10, 20, 20, 30, 40, 40, 50, 50, 60])
    batches = p.epoch_batches(identity, 3, 0)
    assert sorted(np.concatenate(batches).tolist()) == list(range(len(identity)))
    assert all(len(np.unique(identity[rows])) == len(rows) for rows in batches)
    again = p.epoch_batches(identity, 3, 0)
    for left, right in zip(batches[2:], again[2:], strict=True):
        np.testing.assert_array_equal(left, right)
    assert len(p.epoch_batches(identity, 3, 1)) == len(batches)


@pytest.mark.gpu
@pytest.mark.skipif(
    os.environ.get("CASMI_WS9_CUDA_TESTS") != "1", reason="root must admit a queued CUDA lease explicitly"
)
@pytest.mark.parametrize("arm", ["global", "sigreg"])
def test_compiled_gradient_audit_with_donated_buffers_preserves_state_and_training(arm):
    """Exercise the actual audit + subsequent optimizer/capture with donation ON."""
    import torch._functorch.config as functorch_config

    from casmi.forward.reductions import require_native_bf16

    require_native_bf16()
    device = torch.device("cuda")
    torch.manual_seed(0)
    B, M = 4, 4 * p.C
    state = {
        "spec.out.weight": torch.randn(512, 384, device=device) / 384**0.5,
        "spec.out.bias": torch.zeros(512, device=device),
        "mol.out.weight": torch.randn(512, 256, device=device) / 256**0.5,
        "mol.out.bias": torch.zeros(512, device=device),
        "log_scale": torch.tensor(2.0, device=device),
    }
    heads = p.Heads(state).to(device)
    plan = {
        "train_candidates": torch.arange(M, device=device).view(B, p.C),
        "mol_usable": torch.ones(M, dtype=torch.bool, device=device),
        "mol_hash": torch.arange(M, device=device) + 100,
        "spec_hash": torch.arange(B, device=device) * p.C + 100,
        "mol_formula": torch.stack(
            [torch.arange(M, device=device) // p.C + 1, torch.ones(M, dtype=torch.long, device=device)], dim=1
        ).to(torch.int16),
    }
    shape = p.ProbeShape(B)
    buf = shape.collate(np.arange(B), np.arange(B))
    original = {name: value.detach().clone() for name, value in heads.state_dict().items()}
    features = (torch.randn(B, 384, device=device), torch.randn(M, 256, device=device))
    with functorch_config.patch(donated_buffer=True):
        step = p.HeadStep(heads, *features, plan, arm, shape, 1e-4)
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        first = p.gradient_audit(step, buf)
        second = p.gradient_audit(step, buf)
        assert torch.equal(torch.get_rng_state(), cpu_rng)
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng)
        assert not step.opt.state and all(parameter.grad is None for parameter in heads.parameters())
        for name, value in heads.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)
        for name in (
            "global_loss",
            "total_loss",
            *(["sigreg_spec", "sigreg_mol", "sigreg_residual"] if arm == "sigreg" else []),
        ):
            assert first[name]["value"] == pytest.approx(second[name]["value"], rel=1e-6, abs=1e-7)
            assert first[name]["gradient_norm"] == pytest.approx(
                second[name]["gradient_norm"], rel=1e-6, abs=1e-7
            )
        reconstructed = sum(
            first[name]["value"] * first[name]["coefficient"]
            for name in ("global_loss", "iso_loss", "sigreg_spec", "sigreg_mol", "sigreg_residual")
            if name in first
        )
        assert first["total_loss"]["value"] == pytest.approx(reconstructed, rel=2e-6, abs=1e-6)
        for _ in range(4):
            step(buf)
        assert step.graph is not None and step.opt.state
        assert torch.isfinite(step.stats).all() and torch.isfinite(step.gradient)
        assert any(not torch.equal(value, original[name]) for name, value in heads.state_dict().items())
