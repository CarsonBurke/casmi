"""Independent atom-set oracle for measured single-cut parentage."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.discovery import fragment_lineage as tree
from scripts.discovery import fragment_lineage_census as diagnostic


def chain(atoms=6, bonds=None):
    bonds = list(range(atoms - 1)) if bonds is None else bonds
    full = np.zeros(24, np.uint8)
    full[5], full[8], full[9] = atoms, atoms, atoms
    cuts = np.zeros((len(bonds), 24), np.uint8)
    mask = np.empty((len(bonds), 2), np.uint64)
    arms = {}
    for i, left in enumerate(bonds):
        x = set(range(left + 1, atoms))
        arms[i, 0] = x
        arms[i, 1] = set(range(atoms)) - x
        cuts[i, 4] = 1
        cuts[i, 5] = cuts[i, 8] = cuts[i, 9] = len(x)
        m = sum(1 << k for k in x)
        mask[i] = m & (2**64 - 1), m >> 64
    return full, cuts, mask, arms


def hit(*fields):
    return [*fields, 0, 0, 0, 0]


def run(graph, one, two, values, labels=None):
    full, cut, mask, _ = graph
    first, second = [np.asarray(x, np.uint8).reshape(-1, 8) for x in (one, two)]
    n = len(one) + len(two)
    if labels is None:
        labels = np.zeros(n, np.uint8)
    occupied = np.zeros((4, tree.WORDS), np.uint64)
    counts = np.zeros(4, np.int64)
    out = np.zeros((max(1, n * n), 2), np.int32)
    size = tree.edges(
        values,
        tree.compact(values),
        full,
        0,
        cut,
        mask,
        (first, labels[: len(one)]),
        (second, labels[len(one) :]),
        tree.workspace(n),
        occupied,
        counts,
        out,
        0,
    )
    assert size == counts.sum()
    pairs = set(map(tuple, out[:size].tolist()))
    assert len(pairs) == size
    return pairs, occupied, counts


@pytest.mark.parametrize("atoms,bonds", [(6, None), (128, [0, 63, 64, 126])])
def test_exact_single_cut_reach(atoms, bonds):
    graph = chain(atoms, bonds)
    arms = graph[3]
    n = len(arms) // 2
    one, two = [], []
    parts = []
    # A path is an interval. A single additional bridge removes a prefix or suffix.
    for (i, direction), part in arms.items():
        one.append(hit(len(parts), i, direction, 4))
        parts.append(part)
    for i in range(n):
        for j in range(i + 1, n):
            two.append(hit(len(parts), 6, i, j))
            parts.append(arms[i, 0] & arms[j, 1])
    expected = {
        (i, j)
        for i, parent in enumerate(parts)
        for j, child in enumerate(parts)
        if child < parent and (min(child) == min(parent) or max(child) == max(parent))
    }
    values = np.zeros((96, 16), np.float32)
    values[: len(parts), 0] = [len(p) * 13 for p in parts]
    # Include a ring path with a valid peak but unrelated bond addresses.
    actual, _, counts = run(graph, one, [*two, hit(0, 6 + 64, 155, 226)], values)
    assert actual == expected
    assert (counts > 0).tolist() == [True, True, False, True]


def test_disjoint_arms_exactly_two_possible_parents():
    # The central charged component is the complement of two disjoint leaves.
    full, cuts, mask, arms = chain(4, [0, 2])
    mask[0, 0] = 2
    cuts[0, 5] = cuts[0, 8] = cuts[0, 9] = 1
    one = [hit(0, 0, 1, 4), hit(0, 1, 1, 4)]
    two = [hit(1, 6 + 32, 0, 1)]
    values = np.zeros((96, 16), np.float32)
    values[:2, 0] = 39, 26
    actual, occupied, counts = run((full, cuts, mask, arms), one, two, values)
    assert actual == {(0, 2), (1, 2)}
    assert counts.tolist() == [0, 2, 0, 0]
    assert occupied.sum() == 2  # One measured edge at bit 1, not two.


def test_reject_cross_scan_wrong_carrier_isotope_unaffordable_h_or_equal_peak():
    graph = chain(5)
    values = np.zeros((96, 16), np.float32)
    values[:7, 0] = [60, 59, 62, 58, 61, 39, 39]
    values[1, 5] = 48898
    one = [
        hit(0, 0, 0, 4),
        hit(1, 0, 0, 4),
        hit(2, 0, 0, 4 + 8),
        hit(3, 0, 0, 4),
        hit(4, 0, 0, 3),
        hit(5, 0, 0, 4),
    ]
    two = [hit(6, 7, 0, 3)]
    labels = np.array([0, 0, 0, 1, 0, 0, 0], np.uint8)
    assert run(graph, one, two, values, labels)[0] == {(0, 6)}
    graph[1][3, 9] = 0
    assert not run(graph, one, two, values, labels)[0]


def test_ties_different_ancestry_on_identical_peak_support():
    # In candidate 1 the daughter is inside the primary and in 2 it is outside.
    full, cuts, mask, _ = chain(5)
    geom = (
        np.stack([full] * 3),
        np.array([0, 0, 4, 8], np.int32),
        np.tile(cuts, (2, 1)),
        np.tile(mask, (2, 1)),
    )
    values = np.zeros((2, 96, 16), np.float32)
    values[:, :2, 0] = [52, 26]
    index = np.array([[1, 0, 0], [0, 2, 0]], np.int32)
    offsets = np.array([0, 1, 1, 1, 1, 2, 2], np.int32)

    def pack(*records):
        return offsets, np.array(records, np.uint8), np.zeros(len(records), np.uint8)

    result = diagnostic.census(
        np.array([0, 2]),
        np.array([0]),
        index,
        values,
        geom,
        pack(hit(0, 0, 0, 4), hit(0, 3, 1, 4)),
        pack(hit(1, 6, 0, 2), hit(1, 6, 0, 2)),
        2,
    )
    got = dict(zip(diagnostic.FIELDS, result[0], strict=True))
    assert got["tied"] == got["different"] == got["different_primary_chain"] == 1
    assert got["different_with_chain_parent"] == 0


def test_branch_can_escape_central_product():
    full, cuts, mask, arms = chain(4, [0, 1, 2])
    mask[:, 0] = [2, 4, 8]
    cuts[:, 5] = cuts[:, 8] = cuts[:, 9] = 1
    one = [hit(1, 2, 0, 4)]
    two = [hit(0, 6 + 32, 0, 1)]
    values = np.zeros((96, 16), np.float32)
    values[:2, 0] = 26, 13
    actual, _, counts = run((full, cuts, mask, arms), one, two, values)
    assert actual == {(1, 0)}
    assert counts.tolist() == [0, 0, 1, 0]


def test_lossless_group_orders_and_empty_slots():
    from scripts.discovery import fragment_lineage_project as producer

    full, cuts, mask, _ = chain(5)
    graph = (np.stack([full] * 2), np.array([0, 0, 4], np.int32), cuts, mask)
    values = np.zeros((2, 96, 16), np.float32)
    values[:, :2, 0] = [52, 26]
    index = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], np.int32)
    offsets = np.r_[0, index.ravel().cumsum()].astype(np.int32)
    primary = (offsets, np.array([hit(0, 0, 0, 4)] * 5, np.uint8), np.zeros(5, np.uint8))
    secondary = (
        offsets * 2,
        np.array([hit(1, 70, 0, 2), hit(1, 6, 0, 2)] * 5, np.uint8),
        np.zeros(10, np.uint8),
    )
    lengths, codes, counts, events = producer.project(0, 2, 2, index, values, graph, primary, secondary, 3)
    assert lengths.tolist() == [1, 2, 1, 1]
    assert codes.tolist() == [[0, 2], [0, 3], [1, 5], [0, 2], [0, 2]]
    assert counts.tolist() == [0, 5, 0, 0]
    assert events == 15
    assert producer.grouping(offsets * 16000, offsets * 16000, 4) == 2
    assert producer.grouping(offsets * 30000, offsets * 17000, 4) == 1
    with pytest.raises(ValueError, match="wider"):
        producer.grouping(offsets * 50000, offsets * 18000, 4)
