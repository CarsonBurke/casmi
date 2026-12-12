import numpy as np
import torch

from scripts.discovery import ion_depth as m


def test_reaction_depth_and_permutation():
    rows = np.array([[80, 20], [20, 80], [60, 40]], np.int32)

    def measure(rows):
        cols = rows.copy()
        cols[:, 1] += m.BINS
        return m.moments(
            np.array([0, 2, 3]), np.arange(4) * 2, cols.ravel(), np.full(6, 2**-0.5, np.float32)
        ).reshape(2, 2, -1)

    observed = measure(rows)
    np.testing.assert_allclose(measure(rows[[1, 0, 2]]), observed)
    expected = np.zeros_like(observed)
    for k, (front, back) in enumerate(rows):
        v = (2**-0.5) / (1 if k == 2 else 2)
        idx = [front, m.BINS + back]
        expected[int(k == 2), 0, idx] = v
        if k != 2:
            expected[0, 1, idx] = v * (back / 100 - 0.5) / np.hypot(0.3, 0.05)
    np.testing.assert_allclose(observed, expected, atol=1.0e-7)


def test_pooled_erases_depth():
    net = m.Trajectory(width=16, spectral=8, hidden=8, channels=(8,))
    net.path = torch.nn.Linear(m.WIDTH, 8, bias=False)
    ids = torch.tensor([[0, 2, 16]])
    a = torch.rand((1, 3 + 2 * m.WIDTH))
    a[0, 2] = 0
    b = a.clone()
    b[:, 3 + m.WIDTH :] *= -1
    torch.testing.assert_close(net.project(ids, a), net.project(ids, b))
    net.path = torch.nn.Linear(2 * m.WIDTH, 8, bias=False)
    net.project(ids, a).sum().backward()
    assert net.path.weight.grad[:, m.WIDTH :].abs().sum() > 0
    assert not torch.equal(net.project(ids, a), net.project(ids, b))
