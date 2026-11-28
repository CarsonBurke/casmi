from itertools import product

import numpy as np
import pytest
import torch

from casmi.specworld.contracts import JudgeOut
from casmi.specworld.editor_reward import (
    asymmetric_rewards,
    editor_policy_credit,
    judge_draw_posterior,
    ripo_surrogate,
)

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
    behavior = log_probs.detach()
    standard_credit = editor_policy_credit(base_rewards, active=active)
    standard = -ripo_surrogate(log_probs, behavior, standard_credit, .05).sum()
    standard_gradient, = torch.autograd.grad(standard, log_probs)
    credit = editor_policy_credit(
        base_rewards, active=active, judge=judge, draw_to_bag=torch.tensor([[0, 1, 0, -1]]),
        draw_keys=draws, bag_keys=[[TRUTH, WRONG, OTHER]], candidate_valid=torch.tensor([[True, True, False]]),
        judge_weight=.3,
    )
    preference = -ripo_surrogate(log_probs, behavior, credit, .05).sum()
    preference.backward()
    assert preference.isfinite()
    assert judge.spec_logits.grad is None and judge.absent_logit.grad is None
    torch.testing.assert_close(log_probs.grad - standard_gradient, torch.tensor([[-.04, 0., -.04, 0.]]))
    assert not editor_policy_credit(base_rewards, active=torch.zeros_like(active)).any()


@pytest.mark.parametrize("success_prob", [.01, .35, .9])
def test_maxrl_on_policy_gradient_matches_harmonic_pass_gradient(success_prob):
    draws = 4
    logit = torch.logit(torch.tensor(success_prob)).requires_grad_()
    grad = 0.
    for outcomes in product((0, 1), repeat=draws):
        rewards = torch.tensor([outcomes], dtype=torch.float32)
        passed = sum(outcomes)
        probability = success_prob**passed * (1 - success_prob)**(draws - passed)
        log_probs = torch.nn.functional.logsigmoid(torch.where(rewards.bool(), logit, -logit))
        credit = editor_policy_credit(rewards)
        score = ripo_surrogate(log_probs, log_probs.detach(), credit, .05).sum()
        grad += probability * torch.autograd.grad(score, logit)[0]
    q = success_prob
    expected = q * (1 - q) * sum((1 - q)**i for i in range(draws - 1))
    torch.testing.assert_close(grad, torch.tensor(expected))


def test_ripo_clip_uses_behavior_probability_and_advantage_sign():
    behavior = torch.tensor([[.8, .01, .8, .01, 0.]]).log().requires_grad_()
    current = torch.tensor([[.99, .022, .4, .001, 1.]]).log().requires_grad_()
    credit = torch.tensor([[1., 1., -1., -1., 0.]])
    result = ripo_surrogate(current, behavior, credit, .02)
    cap = (.02 / .8)**.5
    torch.testing.assert_close(result, torch.tensor([[1 + cap, 2.2, -(1 - cap), -.1, 0.]]))
    result.sum().backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0., 2.2, 0., -.1, 0.]]))
    assert behavior.grad is None


def test_wrong_only_group_keeps_penalty_without_inventing_exact_hit_credit():
    credit = editor_policy_credit(torch.tensor([[0., -.25, -.5, 0.], [1., 1., 0., -.25]]))
    torch.testing.assert_close(credit, torch.tensor([[0., -.0625, -.125, 0.], [.25, .25, -.25, -.3125]]))



def test_centered_maxrl_excludes_padding_and_drops_zero_variation_groups():
    rewards = torch.tensor([[1., 0., 0., 1.], [1., 1., 1., 1.], [0., 0., 0., 0.]])
    active = torch.tensor([[True, True, True, False], [True] * 4, [True] * 4])
    expected = torch.tensor([[2 / 3, -1 / 3, -1 / 3, 0.], [0.] * 4, [0.] * 4])
    torch.testing.assert_close(editor_policy_credit(rewards, active=active), expected)
