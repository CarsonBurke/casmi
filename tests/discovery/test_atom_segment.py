import torch

from scripts.discovery.atom_segment_test import cases, paired


def test_triangular_index_and_complements():
    table = paired.triangle("cpu").int()
    for n in (2, 5, 16, 128):
        pairs = table[: n * (n - 1) // 2]
        i, j = pairs & 255, (pairs >> 8) & 255
        assert (i > j).all() and i.max() < n and len(pairs.unique()) == len(pairs)
    one, two, _ = cases("cpu")
    torch.testing.assert_close(one.mass.sum(-1), one.total[1].expand(6))
    assert (two.prefix.diff() > 0).all()
