"""Model-free checks for fixed-exposure learning-curve accounting."""

import pytest

from casmi.action_evidence.runtime import training_epoch_metrics


def test_identity_weighted_curve_handles_unequal_windows_and_last_batch():
    # Identity A has one window; B has three. Their online window CE values
    # are 1 and [3, 6, 9], giving equal-identity mean (1 + 6) / 2 = 3.5.
    losses, weights = [1., 3., 6., 9.], [1., 1 / 3, 1 / 3, 1 / 3]
    objective_sum = 0.
    for start in (0, 3):
        part = list(zip(losses[start:start + 3], weights[start:start + 3], strict=True))
        batch_loss = sum(loss * weight for loss, weight in part) / len(part) * (4 / 2)
        objective_sum += batch_loss * len(part)
    row = training_epoch_metrics(1, objective_sum, 4, 2, 2., [])
    assert row["loss"] == pytest.approx(3.5)
    assert row["loss"] != pytest.approx(sum(losses) / 4)
    assert row["optimizer_steps"] == row["cumulative_optimizer_steps"] == 2
    assert row["query_windows_per_second"] == 2.


def test_resume_curve_counts_completed_steps_without_recounting_old_epochs():
    previous = [training_epoch_metrics(1, 12., 4, 2, 1., [])]
    row = training_epoch_metrics(2, 8., 4, 2, 2., previous)
    assert row["epoch"] == 2
    assert row["loss"] == 2.
    assert row["cumulative_optimizer_steps"] == 4
    assert len(previous) == 1
    assert previous[0]["cumulative_optimizer_steps"] == 2


@pytest.mark.parametrize("windows,steps,seconds", [(0, 1, 1.), (1, 0, 1.), (1, 1, 0.)])
def test_curve_requires_completed_training_exposure(windows, steps, seconds):
    with pytest.raises(ValueError, match="completed exposure"):
        training_epoch_metrics(1, 0., windows, steps, seconds, [])
