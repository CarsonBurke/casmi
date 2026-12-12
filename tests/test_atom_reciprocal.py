import torch

from scripts.discovery.atom_reciprocal import blocks


def test_complete_measured_choices():
    counts = torch.tensor([1, 2, 9, 8, 17, 151])
    f = torch.arange(len(counts)).repeat_interleave(counts)
    rows = torch.arange(len(f))
    slot = rows * 128 + 17
    used, positions, labels = blocks(rows.flip(0), f, slot)
    assert used.sort().values.equal(rows[1:])
    assert positions.gather(1, labels[:, None]).flatten().equal(slot[used])
    assert (positions.ge(0).sum(1) >= 2).all()
    lookup = dict(zip(used.tolist(), positions.tolist(), strict=True))
    for i, choices in lookup.items():
        others = [j // 128 for j in choices if j >= 0]
        assert len(others) == len(set(others))
        assert all(f[j] == f[i] and lookup[j] == choices for j in others)
