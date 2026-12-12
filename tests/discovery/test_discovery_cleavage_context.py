"""Test injective endpoint enrichment and graph separation at each local radius."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import cleavage_context as ctx


def chain():
    # Synthetic endpoint at site 0. Differences can occur elsewhere in the
    # graph, without changing the directed physical inventory of the test cut.
    index = np.array([[1, 2]], np.int32)
    g = np.zeros((3, 48, 8), np.uint8)
    g[1:, :6, :4] = [1, 65, 2, 4]
    for i in range(5):
        g[1:, i, 4] = i + 2
        g[1:, i + 1, 5] = i + 1
    before = np.zeros((3, 24), np.uint8)
    before[1:, 5:10] = [6, 128, 0, 6, 14]
    cut = np.zeros((2, 24), np.uint8)
    cut[:, :10] = [0, 1, 0, 0, 1, 1, 128, 0, 1, 3]
    b = SimpleNamespace(
        index=index,
        whole=before,
        cuts=cut,
        cut_off=np.array([0, 0, 1, 2], np.int32),
        hit_off=np.array([0, 1, 2], np.int32),
        hits=np.zeros((2, 8), np.uint8),
    )
    return b, g


def outcomes(b, g):
    seq = ctx.compare(b, g, np.array([0]), np.array([1]), np.array([2], np.uint8))
    return {k: int(y[0]) for k, y, _ in seq}


def test_preserves_initial_and_all_assignment_symmetries():
    b, g = chain()
    g[2, :, 4:] = g[2, :, 4:][:, ::-1]
    assert set(outcomes(b, g).values()) == {2}


@pytest.mark.parametrize("position", [2, 3, 4, 5])
def test_direct_vs_two_hop_vs_global(position):
    b, g = chain()
    g[2, position, 0] = 3
    actual = outcomes(b, g)
    assert actual["raw_endpoint"] == 2
    for name, radius in (("typed_bond", 1), ("direct", 1), ("r1", 1), ("r12", 2), ("r123", 3)):
        assert actual[name] == (0 if position <= 1 + radius else 2)
    assert actual["all_sites"] == 0


def test_neighbor_degree_is_distinct_from_element_and_bond():
    b, g = chain()
    g[2, 2, 2] += 1
    values = outcomes(b, g)
    assert values["typed_bond"] == 2 and values["direct"] == values["r1"] == 0


def test_site_vocabulary_has_three_nonoverlapping_bytes():
    ix = np.arange(5)
    label = np.array([1, 257, 65537, 2**23 - 1, 0], np.uint32)
    table = ctx.table((5, 1, 8), ix, ix * 0, label)
    assert np.all(table[:, 0, 2] < 128)
    assert len(np.unique(table[:, 0, :4], axis=0)) == 5
    with pytest.raises(ValueError, match="too large"):
        ctx.table((5, 1, 8), ix, ix * 0, label + 1)
