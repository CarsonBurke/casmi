"""Projection contract for independent paired-ion observations."""

import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.v33 import response_inputs as issue


def sample():
    return {
        "x": np.zeros((6, 2, 78), np.float32),
        "q": np.zeros((6, 8), np.float32),
        "off": np.array([0, 2, 2, 3, 6], np.int64),
        "y": np.array([0, 2, 0, 1, 1, 2], np.int64),
        "prior": np.arange(6, dtype=np.float32),
    }


def test_projection_keeps_empty_scans_and_rejects_crossed_or_invalid_labels():
    a = sample()
    issue.validate(a, 6, 4)
    for y in (1, -1, 3):
        a["y"][0] = y
        with pytest.raises(ValueError, match="orientation"):
            issue.validate(a, 6, 4)
    a = sample()
    a["off"][2] = 1
    with pytest.raises(ValueError, match="offsets"):
        issue.validate(a, 6, 4)


def test_projection_requires_all_columns_and_excludes_unregistered_inputs():
    a = sample()
    with pytest.raises(ValueError, match="complete paired data"):
        issue.validate({**a, "metadata": a["y"]}, 6, 4)
    with pytest.raises(ValueError, match="layout"):
        issue.validate({**a, "x": a["x"][:, :, :60]}, 6, 4)
    with pytest.raises(ValueError, match="layout"):
        issue.validate({**a, "q": a["q"].astype(float)}, 6, 4)
    for field in ("x", "q", "prior"):
        b = sample()
        b[field].flat[-1] = np.nan
        with pytest.raises(ValueError, match="nonfinite"):
            issue.validate(b, 6, 4)


def test_baseline_matches_original_order_ignores_linked_columns_and_flips_sign(tmp_path, monkeypatch):
    rng = np.random.default_rng(321)
    x = rng.standard_normal((8, 2, 78), dtype=np.float32)
    q = rng.standard_normal((8, 8), dtype=np.float32)
    test = np.array([False, True, False, True, True, False, True, False])
    path = tmp_path / "weights.npz"
    model = issue.base.Direction(60).eval()
    np.savez(path, **{"local_query." + k: v.detach().numpy() for k, v in model.state_dict().items()})
    monkeypatch.setattr(issue.fit, "PARAMETERS", path)
    prior = issue.baseline(x, q, test)
    assert prior.dtype == np.float32
    with torch.no_grad():
        ref = model(torch.from_numpy(x[:, :, :60]), torch.from_numpy(q)).numpy()
    np.testing.assert_allclose(prior, ref, atol=1e-6)
    x[:, :, 60:] = 1e5
    np.testing.assert_array_equal(issue.baseline(x, q, test), prior)
    np.testing.assert_allclose(issue.baseline(x[:, ::-1].copy(), q, test), -prior, atol=1e-7)


def test_receiving_split_preserves_half_credit_and_rejects_reversed_control():
    # Empty training scan and two held pairs, with exactly one held tie.
    n = np.array([2, 1, 1, 0, 1, 2])
    held = np.array([True, False, True])
    groups = {"near": np.array([True, True])}
    control = dict(single=0.875, exchange=1.0, both=0.5, ties=0.25, strict=0.75)
    reference = {"results": {"near": {"local": {"query": control}}}}
    prior = np.array([3, -1, -1, 7, 0, -3, 1], dtype=np.float32)
    metrics = issue.reproduce(prior, n, held, groups, reference)
    assert metrics["near"] == {"pairs": 2, **control}
    with pytest.raises(ValueError, match="changed local_query"):
        issue.reproduce(-prior, n, held, groups, reference)


def test_atomic_receipt_binds_every_byte_and_refuses_existing_projection(tmp_path):
    root = tmp_path / "response"
    data = sample()
    digest = issue.publish(root, data, {"version": 1})
    contents = (root / "receipt.json").read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    receipt = json.loads(contents)
    assert set(receipt["files"]) == {name + ".npy" for name in data}
    for name, a in data.items():
        key = name + ".npy"
        assert receipt["files"][key] == hashlib.sha256((root / key).read_bytes()).hexdigest()
        assert receipt["shapes"][key] == list(a.shape)
        assert receipt["dtypes"][key] == str(a.dtype)
        np.testing.assert_array_equal(np.load(root / key, mmap_mode="r"), a)
    with pytest.raises(ValueError, match="already present"):
        issue.publish(root, data, {})
    assert (root / "receipt.json").read_bytes() == contents


def test_failed_serialization_never_exposes_receipt(tmp_path):
    with pytest.raises(ValueError):
        issue.publish(tmp_path, sample(), {"bad": float("nan")})
    assert not list(tmp_path.iterdir())
