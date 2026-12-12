import torch

from scripts.discovery.atom_events_test import cases, oracle, paths, stats


def test_joint():
    x = torch.arange(1.0, 17.0).view(4, 1, 4)
    a, b = [
        sum(stats(x, [edge], torch.ones(1)) for edge in pair) for pair in [[(0, 2), (1, 3)], [(0, 3), (1, 2)]]
    ]
    assert (a[:, [0, 1, 2, 3, 5, 6]] == b[:, [0, 1, 2, 3, 5, 6]]).all()
    assert (a[:, [4, 7]] != b[:, [4, 7]]).all()


def test_enumeration():
    assert len(list(paths([(0, 1), (1, 2), (2, 3)]))) == 9
    _, _, q = cases("cpu")
    out = oracle(torch.ones(1, 4, 8, 4, 4), q)
    assert out[0, 1, 0, 1, 1] == 4
    assert out[0, 2, 3, 1, 1] == 4
    assert out[0, 3, 4, 2, 1] == 4
