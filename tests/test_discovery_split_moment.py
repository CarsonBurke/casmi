import torch

from scripts.discovery import split_moment as m


def test_swap_and_complement():
    ids = torch.tensor([4, 1, 2, 3])
    p, a, b = m.sample(ids, 5, torch.tensor([0.9, 0.1, 0.4, 0.8]), torch.tensor([True, False]))
    assert p.tolist() == [1, 2] and a.tolist() == [6, 2] and b.tolist() == [1, 7]


def test_replicates_and_padding():
    a, b, k = (torch.randn(5, 16) for _ in range(3))
    live = torch.tensor([True, True, True, True, False])
    groups = torch.tensor([1, 2, 1, 3, 4])
    ref = m.frame.penalties(a, k, groups, live)[1]
    for arm in m.ARMS:
        torch.testing.assert_close(m.discrepancy(a, a, k, groups, live, arm), ref)
    paired = m.discrepancy(a, b, k, groups, live, "paired")
    cross = m.discrepancy(a, b, k, groups, live, "cross")
    assert cross <= paired
    b[-1] += 100
    torch.testing.assert_close(m.discrepancy(b, a, k, groups, live, "cross"), cross)
    torch.testing.assert_close(m.discrepancy(b, a, k, groups, live, "paired"), paired)
