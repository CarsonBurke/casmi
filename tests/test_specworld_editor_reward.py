import numpy as np
import pytest
import torch

from casmi.specworld.contracts import JudgeOut
from casmi.specworld.editor_reward import asymmetric_rewards, editor_policy_loss, judge_draw_posterior

TRUTH = "LFQSCWFLJHTTHZ"
WRONG = "OKKJLVBELUTLKV"
OTHER = "XLYOFNOQVPJJNP"


def _judge() -> JudgeOut:
    # Spectral probability is 2/5, 1/5, 0, with 2/5 left for the absent class.
    spectral = torch.tensor([[np.log(2), 0., 99.]], dtype=torch.float32, requires_grad=True)
    return JudgeOut(
        spec_logits=spectral,
        total_logits=torch.tensor([[0., 99., -torch.inf]]),
        absent_logit=torch.tensor([np.log(2)], dtype=torch.float32, requires_grad=True),
        p_absent=torch.ones(1),
        diff_matrix=torch.zeros((1, 2, 2)),
        diff_indices=torch.tensor([[0, 1]]),
    )


def test_exact_hit_credit_is_not_split_and_wrong_penalty_is_group_relative() -> None:
    keys = np.array([
        [TRUTH, TRUTH.encode(), WRONG, WRONG, WRONG, OTHER, TRUTH, None],
        [WRONG, TRUTH, WRONG, WRONG, TRUTH, WRONG, None, OTHER],
    ], dtype=object)
    valid = torch.tensor([
        [True, True, True, True, False, True, True, True],
        [True, True, True, True, True, True, False, True],
    ])
    exact = torch.tensor([
        [True, True, True, True, True, False, False, True],
        [False, True, True, True, True, True, True, True],
    ])
    expected = torch.tensor([
        [1., 1., 0., -.25, -.5, -.5, -.5, -.5],
        [-.5, 1., 0., -.25, 1., -.25, -.5, 0.],
    ])
    torch.testing.assert_close(asymmetric_rewards(keys, valid, exact, [TRUTH, TRUTH]), expected)
    assert keys[0, 7] is None
    with pytest.raises(ValueError, match="resolved truth key"):
        asymmetric_rewards(keys, valid, exact, [TRUTH, None])


def test_spectral_posterior_verifies_keys_and_excludes_source_prior() -> None:
    judge = _judge()
    draw_keys = [[TRUTH, WRONG, TRUTH, None]]
    bag_keys = [[TRUTH, WRONG, OTHER]]
    candidate_valid = torch.tensor([[True, True, False]])
    outcome = judge_draw_posterior(judge, torch.tensor([[0, 1, 0, -1]]), draw_keys, bag_keys, candidate_valid)
    torch.testing.assert_close(outcome, torch.tensor([[.4, .2, .4, 0.]]))
    assert not outcome.requires_grad

    for indices, error in (([[0, 0, 0, -1]], "different metric key"),
                           ([[0, 1, 0, 2]], "padded"),
                           ([[0, 1, 0, 3]], "outside")):
        with pytest.raises(ValueError, match=error):
            judge_draw_posterior(judge, torch.tensor(indices), draw_keys, bag_keys, candidate_valid)


def test_policy_loss_prefers_verified_exact_hits_and_masks_padding() -> None:
    judge = _judge()
    draws = [[TRUTH, WRONG, TRUTH, None]]
    base_rewards = torch.tensor([[1., 0., 1., -.5]])
    active = torch.tensor([[True, True, True, False]])
    log_probs = torch.tensor([[-2., -1., -2., -torch.inf]], requires_grad=True)
    standard = editor_policy_loss(log_probs, base_rewards, active=active)
    standard_gradient, = torch.autograd.grad(standard, log_probs)
    preference = editor_policy_loss(
        log_probs, base_rewards, active=active, judge=judge, draw_to_bag=torch.tensor([[0, 1, 0, -1]]),
        draw_keys=draws, bag_keys=[[TRUTH, WRONG, OTHER]], candidate_valid=torch.tensor([[True, True, False]]),
        judge_weight=.3,
    )
    preference.backward()
    assert preference.isfinite()
    assert judge.spec_logits.grad is None and judge.absent_logit.grad is None
    torch.testing.assert_close(log_probs.grad - standard_gradient, torch.tensor([[-.04, 0., -.04, 0.]]))
    assert editor_policy_loss(log_probs, base_rewards, active=torch.zeros_like(active)) == 0.
