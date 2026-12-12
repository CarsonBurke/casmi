"""Exact conditional mass likelihood on all sparse windows."""

from types import SimpleNamespace

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import recurrence_contrast as model
from casmi.inverse import scan_marks


def records():
    return SimpleNamespace(
        family=torch.tensor([0, 0, 0, 0, 1, 1, 2, 3, 3, 3, 0], dtype=torch.int32),
        phase=torch.tensor([0, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0], dtype=torch.int32),
        family_candidate=torch.tensor([0, 1, 1, 2, 0], dtype=torch.int32),
        families=5,
        live=torch.arange(11) < 10,
        second=torch.arange(11) % 2 == 0,
        link=torch.tensor(
            [[0, 1], [1, 0], [2, 1], [2, 0], [0, 1], [1, 0], [1, 2], [1, 0], [1, 2], [2, 0], [0, 0]],
            dtype=torch.int32,
        ),
        features=torch.randn(11, 32).bfloat16(),
    )


def test_location_partition_matches_exact_and_gradient_ignores_padding():
    rows = records()
    rates = torch.tensor([1.0, 1.0, 1.0, 1.0, 6.0, 3.0, 5.0, 3.0, 3.0, 3.0, 500.0], requires_grad=True)
    direct = model.compare(rows, rates, 3, normalize=False)
    torch.testing.assert_close(direct, torch.log(torch.tensor([3.0, 6.0, 4.0])))
    score = model.compare(rows, rates, 3)
    assert score[2] == 0
    num = torch.stack([1 + rates[0] + rates[3], 1 + rates[6], 1 + rates[7]])
    denom = torch.stack(
        [1 + rates[:4].sum() / 3, (1 + rates[4:6].sum() / 3) * (1 + rates[6] / 3), 1 + rates[7:10].sum() / 3]
    )
    reference = (num / denom).log()
    torch.testing.assert_close(score, reference)
    grad = torch.autograd.grad(score.sum(), rates)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(reference.sum(), rates)[0])
    assert grad[-1] == 0
    vals = torch.stack([model.compare(rows, rates, 3, center=c) for c in (0, 1, 2)])
    torch.testing.assert_close(vals[:, 0].exp().sum(), torch.tensor(3.0))


@pytest.mark.parametrize("arm", model.ARMS)
def test_shared_sites_permutation_and_erasure(arm):
    rows = records()
    rows.family_candidate.zero_()
    args = (*_args()[:-1], torch.randn(1, 2, 48).bfloat16())
    net = model.Reader(arm)
    reference = scan_marks.Reader("quality")
    reference.load_state_dict({k: net.state_dict()[k] for k in reference.state_dict()})
    score, base, above, below = net(*args, rows, controls=True)
    torch.testing.assert_close(base, reference(*args))
    for item in (score, base, above, below):
        assert torch.isfinite(item).all() and not item[0, 1:].any()
    _, mass = net.evaluate(*args, rows)
    switched = SimpleNamespace(**{**vars(rows), "phase": (rows.phase + 1) % 3})
    torch.testing.assert_close(net.evaluate(*args, switched)[1], mass)
    torch.testing.assert_close(net(*args, switched), below)
    score.sum().backward()
    assert net.omitted.intensity[-1].weight.grad.abs().sum() > 0
    if net.omitted.chemistry is not None:
        assert net.omitted.chemistry.weight.grad.abs().sum() > 0
    if arm != "conditional":
        assert not net.omitted.attributes.weight.grad[:, 30:].any()
    rows.live.zero_()
    torch.testing.assert_close(net(*args, rows), base)
