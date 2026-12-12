"""Check complementary supervision independently of batched training."""

import pytest
import torch

from casmi.inverse import acquisition, isomer, pair_objective


def test_each_rival_can_be_excluded_by_a_different_half():
    x = torch.zeros((3, 3), dtype=torch.double, requires_grad=True)
    a = torch.tensor([[0, -3, 1], [0, 0, 0], [0, 0, 0]], dtype=x.dtype, requires_grad=True)
    b = a.detach()[:, [0, 2, 1]].requires_grad_()
    live = torch.ones(3, dtype=torch.bool)
    change, regret = acquisition.coverage(x, a, b, live)
    expect = torch.tensor([0, -3, -3], dtype=x.dtype).logsumexp(0) - torch.log(x.new_tensor(3))
    torch.testing.assert_close(change[0], expect)
    ga, gb = torch.autograd.grad(change[0], (a, b))
    assert ga[0, 1] > 0 and ga[0, 2] == 0 and gb[0, 1] == 0 and gb[0, 2] > 0
    gx, ga, gb = torch.autograd.grad(regret.sum(), (x, a, b), allow_unused=True)
    assert ga is None and gb is None
    delta = (0.5 - torch.sigmoid(x.new_tensor(-3))) / 3
    torch.testing.assert_close(gx[0], delta * x.new_tensor([-2, 1, 1]))
    torch.testing.assert_close(gx[1:], torch.zeros_like(gx[1:]))


def test_bernoulli_regret_matches_explicit_kl_and_masks_padding():
    rows = torch.arange(25, dtype=torch.double).reshape(5, 5)
    x = rows.cos().requires_grad_()
    a, b = (rows / 2).sin(), (rows * 3).cos()
    live = torch.tensor([True, False, True, True, False])
    change, regret = acquisition.coverage(x, a, b, live)
    for i in [0, 2, 3]:
        ref = torch.zeros((), dtype=x.dtype)
        weights = x[i, live].softmax(0).detach()
        for j, w in zip([0, 2, 3], weights, strict=True):
            p = torch.sigmoid(x[i, j] - x[i, i])
            t = min(torch.sigmoid(y[i, j] - y[i, i]) for y in (a, b))
            if p > t:
                ref += w * (t * (t / p).log() + (1 - t) * ((1 - t) / (1 - p)).log())
        torch.testing.assert_close(regret[i], ref)
    assert not regret[~live].any() and not change[~live].any()
    gx = torch.autograd.grad((change + regret).sum(), x)[0]
    assert not gx[~live].any() and not gx[:, ~live].any()
    torch.testing.assert_close(gx.sum(1), torch.zeros(5, dtype=x.dtype))


def test_no_cost_for_more_evidence_and_invariance_to_view_offsets():
    raw = torch.eye(3, requires_grad=True) * 4
    half = torch.eye(3)
    active = torch.ones(3, dtype=torch.bool)
    change, penalty = acquisition.coverage(raw, half, 2 * half, active)
    assert not penalty.any()
    assert not torch.autograd.grad(penalty.sum(), raw)[0].any()
    shift = torch.tensor([50.0, -20, 100])[:, None]
    got = acquisition.coverage(raw + shift, 2 * half - shift, half + shift, active)
    torch.testing.assert_close(got, (change, penalty))
    for v in acquisition.coverage(raw, half, 2 * half, ~active):
        assert v.isfinite().all() and not v.any()


def fixture():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38232)
        model = isomer.Isomer("catalogue", width=9, channels=(4, 4, 4, 4), hidden=8).eval()
    idx = torch.tensor([[2, 7], [8, 3], [5, 3], [1, 7], [2, 7]])
    w = torch.tensor([[0.2, 0.6], [0.9, 0.1], [0.3, 0.2], [0.5, 0.9], [0.2, 0.6]])
    y = torch.eye(16)[[1, 8, 3, 7, 1]]
    g = torch.tensor([1, 1, 1, 2, 1])
    valid = torch.arange(len(g)) < 4
    neg = torch.eye(16)[[0, 2, 6, 11, 4]]
    groups = torch.tensor([1, -1, 2, 1, 5])
    mass = torch.tensor([0.6, 0, 0.3, 0.6, 1])
    return model, (idx, w, y, g, valid, neg, groups, mass)


@pytest.mark.parametrize("kernel", ["dense", "bag"])
def test_identical_observations_recover_control_loss_and_gradient(kernel):
    model, args = fixture()
    ref = pair_objective.objective(model, *args, kernel=kernel)
    got = acquisition.objective(model, *args, views=(args[:2], args[:2]), kernel=kernel)
    torch.testing.assert_close(ref, got)
    grad = torch.autograd.grad(got[0], tuple(model.parameters()))
    grads = torch.autograd.grad(ref[0], tuple(model.parameters()))
    for observed, expected in zip(grad, grads, strict=True):
        torch.testing.assert_close(observed, expected, rtol=5e-5, atol=1e-5)


@pytest.mark.parametrize("bf16", [False, True])
def test_hooks_receive_only_full_query_and_unchanged_catalogue_diagnostics(bf16):
    model, args = fixture()
    idx, w, y, groups, valid, *_ = args
    seen = []
    original = model.negative_scores

    def negatives(q, negative):
        seen.append("negative")
        assert q.shape[0] == len(idx)
        return original(q, negative)

    def extension(scores, other, composition, live, negative_group, log_weight):
        seen.append("expanded")
        assert scores.shape == (len(y), len(y)) and other.shape == (len(y), len(args[5]))
        return isomer._expanded(scores, other, composition, live, negative_group, log_weight) + live * 2

    def add(logits, bits, composition, live, prior):
        seen.append("extra")
        assert logits.shape == y.shape and bits is y and composition is groups and live is valid
        assert prior is model.prior
        return logits.new_tensor(3)

    views = ((idx, w.flip(1)), (idx.flip(0), w))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        control = pair_objective.objective(model, *args)
        reference = acquisition.objective(model, *args, views=views)
        model.negative_scores = negatives
        actual = acquisition.objective(model, *args, views=views, expanded=extension, extra=add)
    assert seen == ["negative", "expanded", "extra"]
    torch.testing.assert_close(control[1:], reference[1:], rtol=0, atol=0)
    torch.testing.assert_close(actual - reference, reference.new_tensor([11, 0, 0, 0, 8]))
    actual[0].backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
