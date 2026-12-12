import numpy as np
import torch

from casmi.inverse import completion_placement_model as law
from scripts.discovery import rel_completion_placement_issue as issue
from scripts.discovery import rel_completion_placement_targets as raw


def test_ragged_mapping_preserves_distinct_questions_and_lengths():
    piece = dict(
        jobs=np.zeros((3, 2)),
        ptr=np.array([0, 2, 3, 5]),
        counts=np.array([[0, 0, 0, 2], [0, 0, 0, 3], [0, 0, 0, 1]]),
        owners=np.array([10, 2, 5, 7, 4]),
        spectrum=np.zeros((9, 26)),
    )
    jobs, counts, seat = raw.mapping(piece)
    assert jobs.tolist() == [0, 0, 1, 2, 2]
    assert counts.tolist() == [2, 2, 3, 1, 1]
    assert seat.tolist() == [0, 1, 0, 1, 2, 3, 4, 5, 5]
    assert raw.addresses(np.r_[0, counts.cumsum()], piece["owners"] <= 5).tolist() == [2, 3, 4, 5, 6, 8]


def test_stress_and_synthetic_training_never_use_hidden_scores():
    meta = dict(
        counts=np.array([3, 1, 4, 2, 4, 7]),
        rule=np.array([-1, -1, -1, -1, 1, -1]),
        group=np.array([1, 1, 1, 3, 4, 5]),
        parent=np.array([6, 8, 9, 10, 11, 12]),
    )
    held = dict(group=np.array([1, 2]), parent=np.array([3, 12]))
    y = dict(target=np.zeros(6), indexed=np.array([True, False, False, True, True, True]))
    s = issue.eligible(meta, held, y, True)
    assert np.flatnonzero(s["base"]).tolist() == [0, 2, 3, 5]
    assert np.flatnonzero(s["away"]).tolist() == [3]
    assert np.flatnonzero(s["synthetic"]).tolist() == [0, 3, 5]
    assert issue.weights(np.array([8, 1, 8, 9])).tolist() == [0.5, 1, 0.5, 1]


def test_legal_set_contrasts_have_no_address_or_gauge_signal():
    lists = law.Lists.of(torch.tensor([3, 2, 1]), 6)
    x = torch.arange(6 * 56, dtype=torch.float64).view(6, 56).square()
    expected = law.design(x, lists)
    assert expected.shape == (6, 64)
    perm = torch.tensor([2, 0, 1, 4, 3, 5])
    shift = lists.expand(torch.tensor([10.0, 8, -30]))[:, None]
    torch.testing.assert_close(law.design(x[perm] + shift, lists), expected[perm], atol=1e-8, rtol=1e-9)
    # The synthetic priors stop before the first fragment measurement.
    altered = x.clone()
    altered[:, 44:] *= 2
    torch.testing.assert_close(law.design(altered, lists)[:, law.COLS["one"]], expected[:, law.COLS["one"]])
    assert not torch.equal(law.design(altered, lists)[:, law.COLS["paired"]], expected[:, law.COLS["paired"]])


def test_weighted_gradient_and_information_match_exact_finite_roster():
    counts = torch.tensor([2, 3])
    labels = law.Label.of(law.Lists.of(counts, 5), torch.tensor([1, 0]), torch.tensor([1.0, 0.5]))
    x = torch.tensor([[0, 1], [1, 2], [2, 0], [1, 4], [0, 3]], dtype=torch.float64)
    theta = torch.tensor([0.6, -1.2], dtype=torch.float64, requires_grad=True)

    def reference(beta):
        score = x @ beta
        a = score[:2].logsumexp(0) - score[1]
        b = score[2:].logsumexp(0) - score[2]
        return a + 0.5 * b + 0.5 * beta.square().sum()

    value, grad, hessian, _ = law.derivatives(x, labels, theta.detach())
    torch.testing.assert_close(value, reference(theta))
    torch.testing.assert_close(grad, torch.autograd.functional.jacobian(reference, theta))
    torch.testing.assert_close(hessian, torch.autograd.functional.hessian(reference, theta))
