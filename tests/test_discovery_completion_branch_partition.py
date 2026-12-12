"""Exact grouped costs survive normalization, including empty and deterministic rosters."""

import numpy as np
import torch

from scripts.discovery import rel_completion_branch_partition as law


def test_inverse_scale_preserves_empty_singleton_and_tied_choices(tmp_path):
    ptr = np.array([0, 0, 2, 3, 6, 6], np.int32)
    slots = np.array([2, 1, -1, 0, 2, 2], np.int32)
    scores = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    scores[0] = 0
    scores[2] = -190
    doc = law.write(tmp_path, scores, ptr, slots)
    assert doc["singletons"] == 1 and doc["positions"] == 6
    logp = np.fromfile(tmp_path / "logp", np.float32).reshape(-1, 6)
    with np.load(tmp_path / "questions.npz") as result:
        scale = result["logz"]
        assert np.isneginf(scale[[0, 4]]).all()
        assert np.isnan(scale[2]).all()
        assert (logp[2] == 0).all()
        np.testing.assert_array_equal(logp[4], logp[5])
        for cell in [1, 3]:
            loc = slice(*ptr[cell : cell + 2])
            np.testing.assert_allclose(np.exp(logp[loc]).sum(0), 1, atol=1e-6)
            np.testing.assert_allclose(logp[loc] + scale[cell], scores.numpy()[slots[loc] + 1], atol=1e-5)
