"""Only one acquisition contributes to each physical feature vector."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from scripts.v33 import response_physics as physics
from scripts.v33 import response_physics_inputs as source


def test_ordered_selection_ties_and_empty_query():
    sp = SimpleNamespace(
        mz=np.r_[0.1, 2, 2, np.arange(4.0, 52.0), 500.0, 9],
        w=np.r_[0.1, 0.0, 1.0, np.ones(48), 1.0, 1.0],
        off=np.array([0, 52, 53]),
        precursor_mz=np.array([500, 10]),
    )
    peaks = SimpleNamespace(off=np.array([0, 48, 48]), mz=sp.mz[2:50])
    np.testing.assert_array_equal(source.peak_slots(sp, [0, 1], peaks), np.arange(2, 50))
    peaks.mz = peaks.mz[::-1]
    with pytest.raises(ValueError, match="order"):
        source.peak_slots(sp, [0, 1], peaks)


def test_queries_without_peaks_keep_both_global_scores_and_missing_predictions_are_explicit():
    values = torch.arange(1.0, 5.0)
    result = {name: values.clone() for name in physics.GLOBAL_CHANNELS}
    for k in ("obs_peak_matched", "obs_peak_explained", "obs_peak_llr", "obs_peak_ll", "obs_w_safe"):
        result[k] = values.clone()
    result["obs_p_pred"] = torch.tensor([0, 0.3, 0.5, 0.9])
    result["obs_attrib_6"] = torch.zeros(4, 6)
    obs, g = physics.extract(result, 2, [[0, 1]], [0])
    assert g.shape == (2, 2, 4) and obs.shape == (1, 2, 16)
    np.testing.assert_array_equal(g[:, :, 0], [[1, 2], [3, 4]])
    np.testing.assert_array_equal(obs[0, :, 6], [1, 0])
    np.testing.assert_array_equal(obs[0, :, -1], g[0, :, 0])
    assert obs[0, 0, 5] == 0 and np.isfinite(obs).all()
    result["obs_peak_ll"][0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        physics.extract(result, 2, [[0, 1]], [0])


def test_budget_keeps_pair_together_including_dominant_pair():
    result = list(source.blocks(np.array([3, 2, 2, 2, 8, 7, 1, 1, 1, 1]), fragments=10, instances=4))
    assert result == [slice(0, 4), slice(4, 6), slice(6, 10)]


def test_issued_pair_scores_are_exactly_independent_single_acquisitions(toy_world, monkeypatch):
    monkeypatch.setattr(physics, "grant", lambda: 2)
    sp, ms = toy_world["packed"], toy_world["ms"]
    ids = np.concatenate([b.scan_ids[:2] for b in toy_world["bags"][:2]])
    rows = np.array([1, 0, 3, 2])
    model = _make_joint_model(len(toy_world["adducts"])).eval().forward_model
    check_issued(model, ms, sp, ids, rows)


def check_issued(model, ms, sp, ids, rows):
    peaks = source.observations(sp, ids)
    slots = source.peak_slots(sp, ids, peaks)
    cpu = torch.device("cpu")
    obs, g = physics._score(model, ms, sp, ids, rows, peaks.off, slots, cpu, paired=True)
    assert obs.shape == (len(peaks.mz), 2, 16) and g.shape == (len(ids), 2, 4)
    assert obs.dtype == g.dtype == np.float32
    assert np.isfinite(obs).all() and np.isfinite(g).all()
    for selected in (np.array([0, 3]), np.array([1, 2])):
        singles = source.observations(sp, ids[selected])
        local, scores = physics.score_queries(model, ms, sp, ids[selected], rows.reshape(2, 2), singles, cpu)
        np.testing.assert_array_equal(g[selected], scores)
        for i, q in enumerate(selected):
            sl = slice(peaks.off[q], peaks.off[q + 1])
            np.testing.assert_array_equal(obs[sl], local[singles.off[i] : singles.off[i + 1]])
            np.testing.assert_array_equal(obs[sl, :, 15], np.broadcast_to(g[q, :, 0], obs[sl, :, 15].shape))
