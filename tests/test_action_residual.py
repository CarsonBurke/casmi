"""Representation, masking and initialization contracts; no neural forward pass."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.action_evidence.data import sha256
from casmi.action_evidence.model import ActionEvidence, EvidenceConfig
from casmi.action_evidence.runtime import (
    accumulate_occurrences,
    anchored_mean,
    baseline_binding,
    candidate_scores,
    features,
)


def test_residual_projection_is_exactly_zero_and_old_head_remains_nonzero():
    torch.manual_seed(0)
    full = ActionEvidence(EvidenceConfig(residual=True))
    torch.manual_seed(0)
    summary = ActionEvidence(EvidenceConfig(residual=True, peak_messages=False))
    for model in (full, summary):
        assert torch.count_nonzero(model.local[-1].weight) == 0
        assert torch.count_nonzero(model.local[-1].bias) == 0
    assert list(full.state_dict()) == list(summary.state_dict())
    assert all(torch.equal(value, summary.state_dict()[name]) for name, value in full.state_dict().items())
    assert summary.cfg.relations and not summary.cfg.peak_messages
    assert torch.count_nonzero(ActionEvidence(EvidenceConfig()).local[-1].weight) > 0


def batch():
    return {'baseline_ll': torch.tensor([[[-2., float('-inf'), -4.],
                                         [float('nan'), -7., -3.], [float('-inf')] * 3]]),
            'baseline_valid': torch.tensor([[[True, False, True], [False, True, True], [False] * 3]]),
            'acquisition_valid': torch.tensor([[False, True, True]]),
            'valid': torch.tensor([[[False, False], [True, True], [False, False]]])}


def test_zero_correction_equals_baseline_with_candidate_specific_and_empty_support():
    b = batch()
    b['baseline_ll'].requires_grad_(True)
    zero = torch.zeros_like(b['baseline_ll'])
    scores, local = anchored_mean(zero, zero[..., None].expand(1, 3, 3, 2), b)
    baseline, baseline_local = candidate_scores(None, b)
    assert torch.equal(scores, baseline)
    assert torch.equal(local, baseline_local)
    assert not scores.requires_grad  # Full-fragment incumbent is detached.
    assert scores[0, :2].tolist() == [-3., -5.]
    assert torch.isneginf(scores[0, 2])
    assert torch.count_nonzero(local) == 0


def test_missing_residual_geometry_or_observations_never_removes_baseline():
    b = batch()
    delta = torch.full_like(b['baseline_ll'], 6.)
    scores, local = anchored_mean(delta, delta[..., None].expand(1, 3, 3, 2), b)
    assert scores[0, 0] == -3.  # No action geometry, but baseline remains rankable.
    assert scores[0, 1] == 1.  # Two valid baseline occurrences receive +6.
    assert torch.count_nonzero(local[0, 0]) == 0
    b['acquisition_valid'][:] = False
    scores, _ = anchored_mean(delta, delta[..., None].expand(1, 3, 3, 2), b)
    assert scores[0, :2].tolist() == [-3., -5.]


def test_features_bind_exact_occurrence_and_preserve_baseline_without_action_support():
    observed = SimpleNamespace(valid=lambda *_: np.array([False, False]),
        spectrum_index={7: 0, 8: 1}, peaks=np.zeros((2, 256, 4), np.float32),
        peak_valid=np.zeros((2, 256), bool))
    store = SimpleNamespace(fragments=2, dimension=3, molecule=lambda *_, **__: None)
    calls = []

    def lookup(q, rows, specs, start):
        calls.append((q, rows, specs, start))
        return np.array([[float('-inf'), -4.]], np.float32), np.array([[False, True]])

    row = {'smiles': 'CC', 'metric_key': 'K'}
    out = features(store, observed, 'q', [row], [7, 8], 2, 4,
                   baseline=SimpleNamespace(lookup=lookup), acquisition_start=4)
    assert calls == [('q', [row], [7, 8], 4)]
    assert out['candidate_valid'].tolist() == [True, False]
    assert not out['valid'].any()
    assert not out['acquisition_valid'].any()
    assert out['baseline_ll'].tolist() == [[0., -4., 0., 0.], [0.] * 4]


def test_supported_nonfinite_baseline_is_rejected():
    observed = SimpleNamespace(valid=lambda *_: np.array([True]))
    store = SimpleNamespace(fragments=2, dimension=3)
    baseline = SimpleNamespace(lookup=lambda *_: (np.array([[float('nan')]]), np.array([[True]])))
    with pytest.raises(ValueError, match='nonfinite'):
        features(store, observed, 'q', [{'smiles': 'CC'}], [0], 1, 1, baseline=baseline)


def test_multiwindow_candidate_counts_preserve_full_query_mean():
    summed, local_sum, counts = np.zeros(3), np.zeros((3, 2)), np.zeros(3, np.int64)
    # Candidate A supports positions0,1,2,3,4; B only positions1,4,5;
    # candidate C has no support in either window and remains unsupported.
    accumulate_occurrences(summed, local_sum, counts, np.array([-2.5, -8., -np.inf]),
                           np.zeros((3, 2)), np.array([4, 1, 0]))
    accumulate_occurrences(summed, local_sum, counts, np.array([-5., -2., -np.inf]),
                           np.zeros((3, 2)), np.array([1, 2, 0]))
    assert counts.tolist() == [5, 3, 0]
    np.testing.assert_array_equal(summed[:2] / counts[:2], [-3., -4.])
    assert np.isfinite(summed).all() and summed[2] == 0


def test_baseline_binding_uses_captured_marker_and_refuses_mutation(tmp_path):
    marker = tmp_path / 'complete.json'
    marker.write_text('{}')
    cache = SimpleNamespace(directory=tmp_path, manifest_path=marker, manifest_sha256=sha256(marker))
    assert baseline_binding(cache)['complete_sha256'] == cache.manifest_sha256
    marker.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='marker changed'):
        baseline_binding(cache)
