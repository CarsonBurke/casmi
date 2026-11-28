import numpy as np
import polars as pl
import pytest
import torch

from casmi.specworld.union_ranker import UnionRanker, center_features, union_objective
from scripts.specworld.score_union_ranker import score_features


def test_center_observed_channels_and_missingness():
    features = torch.tensor([[[2., 9.], [4., float("nan")], [100., 100.]]])
    valid = torch.tensor([[True, True, False]])
    expected = torch.tensor([[[-1., 0., 0., -.5], [1., 0., 0., .5], [0., 0., 0., 0.]]])
    torch.testing.assert_close(center_features(features, valid), expected)


def test_attention_is_equivariant_and_padding_is_inert():
    model = UnionRanker(3)
    features = torch.randn(2, 5, 3)
    valid = torch.tensor([[True, True, True, False, True], [False] * 5])
    score = model(features, valid)
    order = torch.tensor([4, 1, 0, 3, 2])
    torch.testing.assert_close(score[:, order], model(features[:, order], valid[:, order]))
    shortened = valid[0]
    torch.testing.assert_close(score[0, shortened], model(features[:1, shortened], valid[:1, shortened])[0])
    assert score[1].eq(0).all()
    changed = features.clone()
    changed[0, 1] += 10.
    assert not torch.isclose(score[0, 0], model(changed, valid)[0, 0])


def test_exact_key_loss_with_missing_target_and_empty_padding():
    right = torch.tensor([[0., 1., 2.], [1., 0., 0.], [0., 0., 0.]], requires_grad=True)
    wrong = torch.zeros_like(right, requires_grad=True)
    valid = torch.tensor([[True, True, True], [True, True, False], [False, False, False]])
    target = torch.tensor([1, -1, -1])
    loss, metrics = union_objective(right, wrong, valid, target)
    expected = torch.logsumexp(right[0], dim=0) - 1.
    torch.testing.assert_close(metrics, torch.stack((expected, *right.new_zeros(3))))
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert right.grad.isfinite().all() and wrong.grad.isfinite().all()
    assert right.grad[0, 1] < 0 and right.grad[1:].eq(0).all()


def test_swap_scores_penalize_wrong_truth_and_agreement():
    right = torch.tensor([[1., 0., -2.], [1., 0., 0.]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    target = torch.tensor([0, 0])
    _, metrics = union_objective(right, right, valid, target)
    assert metrics[1] > 0 and metrics[3] > 0
    torch.testing.assert_close(metrics[2], torch.tensor(1.))
    with pytest.raises(RuntimeError, match="union target"):
        union_objective(right, right, valid, torch.tensor([0, 2]))


def test_inference_transforms_match_packing_scale():
    raw = pl.DataFrame({"substructure_rank": [1, None], "physics_v5": [-.3, .8]})
    transforms = {"raw_features": raw.columns, "rank_features": ["substructure_rank"],
                  "membership_ranks": ["substructure_rank"]}
    expected = np.asarray([[np.log(2), -.3, 1], [np.nan, .8, 0]], dtype=np.float16)
    np.testing.assert_array_equal(score_features(raw, transforms), expected)


def test_unpaired_queries_keep_supervision_without_null_penalty():
    logits = torch.tensor([[1., 0., -2.]])
    valid = torch.ones_like(logits, dtype=torch.bool)
    _, terms = union_objective(logits, logits, valid, torch.tensor([0]), has_swap=torch.tensor([False]))
    assert terms[0] > 0
    assert terms[1:].eq(0).all()
