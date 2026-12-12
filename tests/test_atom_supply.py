from types import SimpleNamespace

import torch

from scripts.discovery import atom_supply as s


def test_addresses_and_offsets():
    def tiny(n):
        x = SimpleNamespace(
            mz=torch.arange(2 * n),
            intensity=torch.ones(2 * n),
            pmz=torch.arange(n),
            charge=torch.ones(n),
            adduct=torch.zeros(n),
            ce=torch.zeros(n, 6),
            owner_offsets=torch.arange(n + 1),
        )
        return SimpleNamespace(x=x, table=torch.zeros(n, 1, 2, 2, dtype=torch.int32))

    combined = s.combine(tiny(4), tiny(2))
    assert torch.equal(combined.x.owner_offsets, torch.arange(7))
    assert (combined.table[4:] == torch.tensor([8, 4])).all()
    assert not combined.table[:4].any()


def test_schedule():
    for n in (256, 302):
        size = torch.arange(n) % 122 + 1
        batches, widths = s.schedule(torch.arange(n), size)
        assert batches.unique().numel() == n
        assert max(widths) == 128
        for row, L in zip(batches, widths, strict=True):
            assert row.unique().numel() == len(row)
            assert max(size[row]) <= L
