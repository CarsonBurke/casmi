import math
from dataclasses import asdict

import numpy as np
import polars as pl
import pytest
import torch

from casmi.forward.train import Progress
from casmi.forward.v4_resume_audit import tensor_comparison
from casmi.forward.v4_train import (
    SessionProgress,
    V4TrainConfig,
    expected_ranking_metrics,
    immutable_config,
    module_gradient_statistics,
    positive_losses,
    rank_loss,
    require_train_phase,
    schedule_evaluation,
    session_due,
)


def test_negative_candidate_likelihood_is_not_a_generative_target():
    ll = torch.tensor([2.0, -100.0, 500.0, -20.0, math.nan], requires_grad=True)
    fp = torch.tensor([0.3, 100.0, 100.0, 100.0, math.nan], requires_grad=True)
    batch = {"positive_spec": torch.tensor([True, False, False, False, False]),
             "spec_valid": torch.tensor([True, True, True, True, False])}
    loss, nll, penalty, n = positive_losses({"spec_ll": ll, "fp_penalty": fp}, batch, 1.0, 1.0)
    assert n.item() == 1
    assert nll.item() == -2
    assert penalty.item() == pytest.approx(0.3)
    assert loss.item() == pytest.approx(-1.7)
    loss.backward()
    torch.testing.assert_close(ll.grad, torch.tensor([-1.0, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(fp.grad, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))


def test_atomic_rank_group_and_benign_dummy_have_correct_ce_gradient():
    values = torch.tensor([3.0, 1.0, 2.0, 0.0, math.nan], requires_grad=True)
    batch = {"spec_valid": torch.tensor([True, True, True, True, False]),
             "spec_group": torch.tensor([0, 0, 0, 0, 1]),
             "spec_slot": torch.tensor([0, 1, 2, 3, 0]), "group_valid": torch.tensor([True, False])}
    out = {"spec_ll": values, "fp_penalty": torch.zeros(5)}
    result = rank_loss(out, batch, 1, 1)
    expected = torch.logsumexp(values[:4], 0) - values[0]
    torch.testing.assert_close(result, expected)
    result.backward()
    assert values.grad[-1] == 0
    assert values.grad[0] < 0
    assert (values.grad[1:4] > 0).all()


def test_head_gradient_cosine_measures_incremental_rank_gradient():
    # Scalar objective fixtures test the accounting without running a neural model.
    parameter = torch.tensor([1.0, 2.0], requires_grad=True)
    generative = torch.tensor([2.0, -1.0])
    parameter.grad = torch.tensor([0.0, 0.0])  # rank exactly opposes generative
    summary = module_gradient_statistics([("fragment", [parameter])], {id(parameter): generative})
    torch.testing.assert_close(summary, torch.tensor([math.sqrt(5), math.sqrt(5), -1.0]))


def test_pending_evaluation_survives_serialization_and_blocks_next_update():
    p = SessionProgress(train=Progress(step=7, batches=7, in_epoch=3), epoch=2, positive_exposure=80)
    schedule_evaluation(p)
    p.evaluation_cursor = 5
    saved = asdict(p)
    resumed = SessionProgress(**{k: v for k, v in saved.items() if k != "train"},
                              train=Progress(**saved["train"]))
    assert resumed == p
    with pytest.raises(RuntimeError, match="finish pending evaluate"):
        require_train_phase(resumed)
    with pytest.raises(RuntimeError):
        schedule_evaluation(resumed)
    assert resumed.train.step == 7 and resumed.evaluation_cursor == 5


def test_only_operational_limits_can_change_on_resume():
    a = V4TrainConfig()
    b = V4TrainConfig(session_minutes=6.0, checkpoint_minutes=1.0, workers=2, evaluation_chunk_batches=1)
    assert immutable_config(a) == immutable_config(b)
    b.rank_temperature = 2
    assert immutable_config(a) != immutable_config(b)
    assert session_due(100.0, 1, now=160)
    assert not session_due(100.0, 1, now=159)


def test_expected_ties_collapse_duplicate_metric_keys_before_ranking():
    cells = ["npC2", "npC3", "pubC2", "pubC3"]
    queries = pl.DataFrame({"qid": [0, 1, 2, 3], "cell": cells, "metric_key": ["truth"] * 4})
    candidates = pl.DataFrame({"qid": [q for q in range(4) for _ in range(3)],
                               "metric_key": ["truth", "rival", "rival"] * 4})
    out = expected_ranking_metrics(queries, candidates, np.ones(12))
    assert out["ranking_macro_expected_mrr25"] == 0.75
    assert out["ranking_macro_expected_top1"] == 0.5


def test_unusable_truth_is_zero_in_all_query_expected_rr():
    queries = pl.DataFrame({"qid": [0, 1, 2, 3], "cell": ["npC2", "npC3", "pubC2", "pubC3"],
                            "metric_key": ["truth"] * 4})
    candidates = pl.DataFrame({"qid": [0, 1, 2, 3], "metric_key": ["truth"] * 4})
    result = expected_ranking_metrics(queries, candidates, np.array([1.0, 1.0, math.nan, 1.0]))
    assert result["ranking_macro_expected_mrr25"] == 0.75


def test_resume_numerical_envelope_is_absolute_plus_relative_without_relaxation():
    reference = {"weight": torch.tensor([0.0, 100.0], dtype=torch.float64), "step": torch.tensor(8)}
    within = {"weight": torch.tensor([0.9e-6, 100.00099], dtype=torch.float64), "step": torch.tensor(8)}
    result = tensor_comparison(reference, within)
    assert result["passed"] and result["max_scaled_error"] < 1
    assert result["max_abs"] == pytest.approx(0.00099)
    outside = {"weight": torch.tensor([2e-6, 100.0], dtype=torch.float64), "step": torch.tensor(8)}
    failed = tensor_comparison(reference, outside)
    assert not failed["passed"] and failed["violating_elements"] == 1
    assert failed["max_scaled_error"] == 2
    outside["weight"][0] = math.nan
    assert tensor_comparison(reference, outside)["nonfinite_elements"] == 1
