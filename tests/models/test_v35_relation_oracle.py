"""Literal three-edge walks on tiny masked candidate-by-ion grids."""

import itertools

import numpy as np
import pytest
import torch

from casmi.v35.relational import exchange


def _walks(a, b, v, valid, live, weights, paired):
    """Enumerate walks, accumulating their value and three partials by hand."""
    out, da, db, dv = (np.zeros_like(a) for _ in range(4))
    for scan, head in np.ndindex(a.shape[:2]):
        keys = np.flatnonzero(valid[scan])
        peaks = np.flatnonzero(live[scan])
        choices = len(keys) * len(peaks) ** (1 if paired else 2)
        for i, p in itertools.product(keys, peaks):
            dest = scan, head, i, p
            for j, q in itertools.product(keys, peaks):
                for r in (q,) if paired else peaks:
                    left = scan, head, i, q
                    middle = scan, head, j, r
                    right = scan, head, j, p
                    x, y, z = a[left], b[middle], v[right]
                    out[dest] += x * y * z / choices
                    scale = weights[dest] / choices
                    da[left] += scale * y * z
                    db[middle] += scale * x * z
                    dv[right] += scale * x * y
    return out, da, db, dv


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("more_keys", [True, False])
def test_exchange_and_jacobian_against_walks(paired, more_keys):
    # Uneven supports, internal holes, empty supports, and one single-cell scan.
    valid = np.array([[1, 0, 1], [1, 1, 1], [0, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    live = np.array([[0, 1, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=bool)
    if more_keys:
        valid, live = live, valid
    shape = (len(valid), 2, valid.shape[1], live.shape[1])
    rng = np.random.default_rng(729)
    arrays = rng.standard_normal((3, *shape))
    keep = valid[:, None, :, None] & live[:, None, None, :]
    arrays *= np.where(keep, 1.0, 1000.0)
    # Signed upstream gradients deliberately include every padded destination.
    weights = rng.standard_normal(shape)
    values, *expected = _walks(*arrays, valid, live, weights, paired)
    inputs = [torch.tensor(x, requires_grad=True) for x in arrays]
    actual = exchange(*inputs, torch.from_numpy(valid), torch.from_numpy(live), paired=paired)
    torch.testing.assert_close(actual, torch.from_numpy(values), atol=1e-13, rtol=1e-12)
    gradients = torch.autograd.grad(actual, inputs, grad_outputs=torch.from_numpy(weights))
    for got, want in zip(gradients, expected, strict=True):
        torch.testing.assert_close(got, torch.from_numpy(want), atol=1e-13, rtol=1e-12)


def test_joint_relation_survives_identical_row_and_column_statistics():
    # Two disconnected squares and one eight-cycle have the same degree at every
    # vertex. Even the full incident edges of candidate 0 and ion 3 are unchanged.
    x = torch.tensor(
        [
            [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
            [[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 1]],
        ],
        dtype=torch.double,
    )[:, None]
    for axis in (-1, -2):
        a, b = x.sort(dim=axis).values
        assert torch.equal(a, b)
    assert torch.equal(x[0, :, 0, :], x[1, :, 0, :])
    assert torch.equal(x[0, :, :, 3], x[1, :, :, 3])

    valid = torch.ones((2, 4), dtype=torch.bool)
    live = valid.clone()
    independent = exchange(x, x, x, valid, live, paired=False)
    joint = exchange(x, x, x, valid, live, paired=True)
    assert torch.equal(independent, torch.full_like(x, 1 / 8))
    # Edge (0,3) is absent in both. Only the cycle connects candidate 0 to
    # ion 3 in three steps, via ion 1 and candidate 2.
    assert joint[:, 0, 0, 3].tolist() == [0, 1 / 16]
    # Uniform pooling would discard the distinction. Conditioning on the
    # original cell before pooling retains it.
    assert torch.equal(joint[0].mean(-1), joint[1].mean(-1))
    assert (joint * x).sum(-1)[:, 0, 0].tolist() == [8 / 16, 6 / 16]


def test_joint_can_distinguish_competitors_within_one_regular_slate():
    # A square and an eight-cycle in a single contest. Every row and column
    # has two positives, but only the first two candidates share both ions.
    square = torch.ones((2, 2), dtype=torch.double)
    cycle = torch.eye(4, dtype=torch.double)
    x = torch.block_diag(square, cycle + cycle.roll(1, 1))[None, None]
    valid = torch.ones((1, 6), dtype=torch.bool)

    def read(paired):
        return (x * exchange(x, x, x, valid, valid, paired=paired)).sum(-1).flatten()

    torch.testing.assert_close(read(False), x.new_full((6,), 2 / 27))
    torch.testing.assert_close(read(True), x.new_tensor([8, 8, 6, 6, 6, 6]) / 36)
