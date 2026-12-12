"""A local drawing zero must stay padding in graph, K1 and K2 arrays."""

import torch

from scripts.discovery import atom_sibling_store as store


def test_rebase_all_axes():
    def ints(x):
        return torch.tensor(x, dtype=torch.int32)

    def bytes_(x):
        return torch.tensor(x, dtype=torch.uint8)

    def shorts(x):
        return torch.tensor(x, dtype=torch.int16)

    def graph(width):
        index = torch.zeros((2, width), dtype=torch.int32)
        index[0, 0] = 1
        index[1, -1] = 1
        return store.graphs.GraphTable(
            index.flatten(),
            ints([0, 0, 4]),
            ints([0, 0, 4]),
            ints([0] * 4),
            ints([(1 << 16) + a + (b << 8) for a, b in ((0, 1), (1, 2), (2, 0), (2, 3))]),
        )

    first = store.one.BridgeTable(
        ints([0, 0, 1]), bytes_([2]), bytes_([3]), torch.tensor([[36.0, 12.0]]), torch.tensor([0.0, 48.0])
    )
    second = store.two.TwoTable(
        shorts([16384 + 3 + 3 * 128]),
        ints([0, 0, 3]),
        bytes_([1, 2, 1]),
        bytes_([0, 0, 2]),
        torch.tensor([0.0, 12.0, 36.0]),
        ints([[0, 0], [0, 3]]),
        shorts([1, 2, 258]),
    )
    base = store.segment.Inputs(graph(128), first, second)
    joined = store._join(base, graph(16), first, second)
    assert joined.table.index.nonzero().flatten().tolist() == [0, 128, 271, 287]
    assert joined.table._ids(ints([0, 128, 129, 271, 287, -1])).tolist() == [1, 2, 0, 1, 2, 0]
    assert joined.table.atom_off.tolist() == joined.table.bond_off.tolist() == [0, 0, 4, 8]
    assert joined.lengths(ints([0, 128, 129, 271, 287, -1])).tolist() == [4, 4, 0, 4, 4, 0]
    k1, k2, _ = joined.physical
    assert k1.offsets.tolist() == [0, 0, 1, 2]
    assert k1.total.tolist() == [0.0, 48.0, 48.0]
    assert k2.offsets.tolist() == [0, 0, 3, 6]
    assert k2.layout.tolist() == [[0, 0], [0, 3], [3, 3]]
    assert k2.pairs.tolist() == [1, 2, 258, 1, 2, 258]
    assert k2.span.tolist() == [16771, 16771]
    assert second.layout.tolist() == [[0, 0], [0, 3]]
