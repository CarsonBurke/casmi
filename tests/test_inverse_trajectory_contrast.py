"""Measured origin ratios, class invariance and exact chemistry replay."""

import numpy as np
import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import trajectory_contrast as model
from casmi.inverse import trajectory_contrast_classes as classes
from casmi.inverse import trajectory_shift, trajectory_site


def test_different_and_identical_claims_are_distinct():
    groups = np.array([[3, 4, 3, 3, 4, -1], [8, 8, 8, 8, 8, 8]])
    first = np.zeros((3, 2, 6), np.uint32)
    second = np.zeros_like(first)
    first[1, 0, 3] = 1 << 31
    second[2, 0, 2] = 1 << 31
    second[1, 1, ::2] = 10
    ans = classes.classify(groups, first, second)
    assert ans["direct"].tolist() == [[0, 1, 0, 3, 1, -1], [0, 0, 0, 0, 0, 0]]
    assert ans["exact"].tolist() == [[0, 1, 2, 3, 1, -1], [0, 1, 0, 1, 0, 1]]
    first[1, 0, -1] = 1
    with pytest.raises(ValueError, match="occupancy"):
        classes.classify(groups, first, second)


def test_every_class_preserves_mass_arbitrary_labels_and_padding():
    labels = np.array([[0, 2, 0, 2, 4, -1], [5, 6, 4, 3, 1, 5]], np.int8)
    z = np.array([[4, 0, -3, -0.3, 7, 0], [2, 3, 2, 3, 2, 1]], np.float64)
    d = np.array([[3.1, 4, -2, 9, 1, 0], [1, -5, 2, 3, -6, -1]], np.float32)
    out = classes.restore(z, d, labels)
    x = torch.from_numpy(z).requires_grad_()
    u = torch.from_numpy(d.astype(np.float64)).requires_grad_()
    axis = torch.from_numpy(labels)
    real = classes.adjust(x, u, axis)
    torch.testing.assert_close(real, torch.from_numpy(out), rtol=0, atol=1e-12)
    assert torch.equal(classes.adjust(x, u * 0, axis), x)
    for idx, row in enumerate(labels):
        for group in np.unique(row):
            cols = row == group
            old, new = z[idx, cols], out[idx, cols]
            assert np.logaddexp.reduce(old) == pytest.approx(np.logaddexp.reduce(new))
            if len(old) == 1:
                assert np.array_equal(old, new)
            else:
                np.testing.assert_allclose(new - new[0], old + d[idx, cols] - old[0] - d[idx, cols][0])
    (gradient,) = torch.autograd.grad(real.sum(), u)
    assert gradient[0, 4:].abs().sum() == 0 and gradient[0, :4].abs().sum() > 0
    restricted = classes.restore(z[:, :3], d[:, :3], labels[:, :3])
    assert np.array_equal(restricted[0, [0, 2]], out[0, [0, 2]])
    assert restricted[0, 1] == z[0, 1] and restricted[0, 1] != out[0, 1]


def test_marked_ratio_matches_positive_mixture():
    route = torch.randn(12, model.WIDTH, requires_grad=True)
    query = torch.randn_like(route, requires_grad=True)
    original = torch.rand(12)
    weight = torch.rand(2, 3)
    scans = torch.tensor([1.0, 2.0])
    ratio = model.perturbation(route, query)
    total = original.reshape(6, 2).sum(1)
    shifted = (original * (1 + ratio)).reshape(6, 2).sum(1)
    direct = ((shifted.log1p() - total.log1p()).view(2, 3) * weight).sum(1) * scans.rsqrt()
    actual = model.effect(total, (original * ratio).reshape(6, 2).sum(1), weight, scans)
    torch.testing.assert_close(actual[:, 0], direct, atol=1e-6, rtol=0)
    left = torch.autograd.grad(direct.sum(), (route, query), retain_graph=True)
    right = torch.autograd.grad(actual.sum(), (route, query))
    torch.testing.assert_close(left, right)


@pytest.mark.parametrize("arm", classes.ARMS)
def test_initial_scores_and_gradient(arm):
    one, peaks, env, two, neighbors, counts = _args()
    n = 2 * (len(one[0].cut) + len(two.batch.ring))
    graph = trajectory_site.Graph(
        torch.randn(n, 32),
        torch.full((2, n), -1, dtype=torch.int32),
        torch.randn(len(two.marks), 16),
        torch.zeros((), dtype=torch.bool),
    )
    args = (
        one,
        peaks,
        env,
        two,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8),
        torch.ones(1),
        counts.primary,
        graph,
    )
    net = model.Reader(arm)
    control = trajectory_shift.Reader("six")
    control.load_state_dict({k: net.state_dict()[k] for k in control.state_dict()})
    expected = control(*args)
    y = net(*args, reverse=True)
    assert torch.equal(expected, y[0]) and not y[1:].count_nonzero()
    y[1].sum().backward()
    assert net.key[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.key[-1].weight.add_(0.1 * net.key[-1].weight.grad)
    z = net(*args)
    assert torch.equal(z[0], expected) and z[1].abs().sum() > 0
