"""Real-list metric invariants and acquisition aggregation without model execution."""
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.inverse.ranking import ShortlistEval
from casmi.spectra import LIB_INDEX


def test_acquisitions_average_joint_before_query_macro(monkeypatch):
    evaluator = object.__new__(ShortlistEval)
    evaluator.queries = pl.DataFrame({'qid': [1, 2, 3, 4], 'cell': ['npC2', 'npC3', 'pubC2', 'pubC3'],
                                     'metric_key': ['a', 'b', 'c', 'absent']})
    evaluator.candidates = pl.DataFrame({'qid': [1, 1, 2, 3, 4], 'metric_key': ['a', 'wrong', 'b', 'c', 'd']})
    evaluator.owner = np.array([0, 1, 0, 1, 2, 3, 4])
    # Candidate a wins only after aggregating its two complementary acquisitions.
    bi = torch.tensor([2., 5., 8., 2., 1., 1., 1.])
    cross = torch.tensor([1., 0., 1., 0., 0., 0., 0.])
    monkeypatch.setattr(evaluator, 'scores', lambda *args: (bi, cross))
    result = evaluator(fake_forward(), 1., 'cpu')
    np.testing.assert_allclose(evaluator.last_scores, [6., 3.5, 1., 1., 1.])
    assert result['ranking_macro_mrr25'] == .75
    assert result['ranking/pubC3/missing_truth'] == 1


def test_unscored_candidate_remains_unusable_in_denominator(monkeypatch):
    evaluator = object.__new__(ShortlistEval)
    evaluator.queries = pl.DataFrame({'qid': [1, 2, 3, 4], 'cell': ['npC2', 'npC3', 'pubC2', 'pubC3'],
                                     'metric_key': ['a', 'b', 'c', 'd']})
    evaluator.candidates = pl.DataFrame({'qid': [1, 2, 3, 4], 'metric_key': ['a', 'b', 'c', 'd']})
    evaluator.owner = np.array([0, 1, 2])
    monkeypatch.setattr(evaluator, 'scores', lambda *args: (torch.ones(3), None))
    result = evaluator(fake_forward(), 1., 'cpu')
    assert np.isnan(evaluator.last_scores[-1])
    assert result['ranking_macro_mrr25'] == .75
    assert result['ranking/pubC3/unusable_truth'] == 1


def fake_forward():
    encoder = SimpleNamespace(redirectable=True, lib_seen=torch.tensor([True, False, True]),
                              unseen_lib=torch.tensor(LIB_INDEX["unknown"]))
    return SimpleNamespace(model=SimpleNamespace(spec=encoder))


def test_physics_encoder_is_scored_without_library_conditioning(monkeypatch):
    evaluator = object.__new__(ShortlistEval)
    evaluator.queries = pl.DataFrame({'qid': [1, 2, 3, 4], 'cell': ['npC2', 'npC3', 'pubC2', 'pubC3'],
                                     'metric_key': ['a', 'b', 'c', 'd']})
    evaluator.candidates = pl.DataFrame({'qid': [1, 1, 2, 3, 4], 'metric_key': ['a', 'wrong', 'b', 'c', 'd']})
    evaluator.owner = np.array([0, 1, 2, 3, 4])
    monkeypatch.setattr(evaluator, 'scores', lambda *args: (torch.tensor([1., 2., 1., 1., 1.]), None))
    physics = SimpleNamespace(model=SimpleNamespace(spec=SimpleNamespace(redirectable=False)))  # no library buffers
    result = evaluator(physics, 1., 'cpu')
    np.testing.assert_allclose(evaluator.last_scores, [1., 2., 1., 1., 1.])
    assert result['ranking_macro_mrr25'] == .875


def test_library_conditioning_restores_buffer_on_failure(monkeypatch):
    import pytest
    evaluator = object.__new__(ShortlistEval)
    forward = fake_forward()
    original = forward.model.spec.lib_seen.clone()
    pointer = forward.model.spec.lib_seen.data_ptr()
    def failing_scores(*args):
        assert not forward.model.spec.lib_seen.any()
        raise RuntimeError('intentional evaluation failure')
    monkeypatch.setattr(evaluator, 'scores', failing_scores)
    with pytest.raises(RuntimeError, match='intentional'):
        evaluator(forward, 1., 'cpu')
    assert forward.model.spec.lib_seen.data_ptr() == pointer
    assert torch.equal(forward.model.spec.lib_seen, original)
