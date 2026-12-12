import torch

from scripts.discovery import retrieval_frame as frame
from scripts.discovery import retrieval_frame_moments as moments


def test_centered_kernel_gradient_and_tail():
    q = torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0], [7.0, 9.0]], requires_grad=True)
    c = torch.tensor([[3.0, 2.0], [1.0, 2.0], [4.0, 8.0], [0.0, 3.0]], requires_grad=True)
    live = torch.tensor([True, True, True, False])
    groups = torch.tensor([1, 1, 2, 3])

    def centered(x):
        sel = x[:3] - x[:3].mean(0)
        return sel / sel.square().sum(1).mean().sqrt()

    a, b = centered(q), centered(c)
    u, v = a[:2] @ a[2], b[:2] @ b[2]
    target = (48 * (u.square() + v.square()).mean(), 96 * (u - v).square().mean())
    for x, y in zip(frame.penalties(q, c, groups, live), target, strict=True):
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(
            torch.autograd.grad(x, (q, c), retain_graph=True),
            torch.autograd.grad(y, (q, c), retain_graph=True),
        )
    assert all(t.item() == 0 for t in frame.penalties(q, c, groups * 0, live))


def test_geometry_matches_all_pairs():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    c = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    report = moments.geometry(q, c)
    for k, a, b in (("original", q, c), ("centered", q - q.mean(0), c - c.mean(0))):
        expected = (a @ b.T).square().mean().sqrt() * 24
        torch.testing.assert_close(torch.tensor(report[k]["rms"]), expected)
