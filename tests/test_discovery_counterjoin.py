import numpy as np

from scripts.discovery import counterjoin_vocab as vocab


def chain(n):
    atom = np.zeros((n, 9), np.int8)
    atom[:, 2] = 2
    atom[[0, -1], 2] = 3
    edges = np.array([(j, j + 1) for j in range(n - 1)], np.uint8)
    feat = np.zeros((n - 1, 3), np.int8)
    feat[:, 0] = 1
    return atom, edges, feat


def test_unbounded_fit_projection_and_both_heavy_sides():
    assert not vocab.split(chain(5))
    assert [s[0][0] for s in vocab.split(chain(6))] == [3, 3]
    sides = vocab.split(chain(9))
    assert [s[0][0] for s in sides] == [3, 6, 4, 5, 5, 4, 6, 3]
    for a, b in zip(sides[::2], sides[1::2], strict=True):
        assert (a[1] + b[1])[:2].tolist() == [9, 20]
    assert min(s[0][0] for s in vocab.split(chain(48))) == 16


def test_reciprocal_same_inventory_cut_swaps():
    from scripts.discovery import counterjoin_pairs as pairing

    examples = []
    for atom_index in [1, 2]:
        graph = chain(8)
        graph[0][atom_index, 0] = 3
        graph[0][atom_index, 2] = 0
        graph[0][7 - atom_index, 0] = 2
        graph[0][7 - atom_index, 2] = 1
        candidates = vocab.split(graph)
        examples.extend([pair for pair in candidates if pair[0][0] == 4])
    matrix = np.zeros((4, 16), np.int32)
    for k, (raw, _) in enumerate(examples):
        matrix[k, : len(raw)] = raw
    v = dict(
        key=matrix,
        length=np.array([len(x) for x, _ in examples], np.int32),
        inventory=np.stack([f for _, f in examples]),
        owners=np.array([1, 2]),
        cuts=np.array([[0, 0, 1], [1, 2, 3]], np.int32),
    )
    pairs, witness, orientation, stats = pairing.choose(v)
    assert len(pairs) == 1 and set(pairs[0]) == {0, 1}
    assert stats["offered_participants"] == 2
    assert set(witness[0]) == {0, 1, 2, 3} and orientation.shape == (1, 2)


def test_commit_retains_symmetric_witness_or_drops_both():
    from scripts.discovery import counterjoin_issue as issue

    pair = np.array([[0, 1], [1, 2], [0, 2]], np.int32)
    values = np.array([[3, 4], [5, 6], [3, 5]], np.int32)
    tags = np.array([[0, 1], [1, 1], [0, 1]], np.int8)
    ok, index, peer, other, _ = issue.commit(pair, tags, values, np.array([True, False, True]), 3)
    assert ok.tolist() == [True, False, False]
    assert index[:, 0].tolist() == [3, 4, -1]
    assert peer[:, 0].tolist() == [1, 0, -1] and other[:, 0].tolist() == [4, 3, -1]
    a = np.zeros((3, 1152), np.uint8)
    a[1, -1] = 1
    a[2, 42] = 1
    h = issue.hashes(a.view(np.uint64))
    assert h[0] == h[1] != h[2]
    halves = vocab.split(chain(6))
    key = np.stack([x for x, _ in halves])
    physical, skeleton = issue.unique_products(
        key, np.array([len(key[0])] * 2, np.int32), np.array([0], np.int32), np.array([1], np.int32)
    )
    assert physical[0] and skeleton[0]


def test_strict_pair_reader_refuses_mismatched_counter():
    import pytest

    from scripts.discovery import counterjoin

    index = np.array([[1, -1, -1, -1], [0, -1, -1, -1]], np.int32)
    s = counterjoin.Support(
        np.array([4, 7], np.uint32),
        np.ones((2, 1152), np.uint8),
        index,
        index.copy(),
        index[::-1].copy(),
        np.array([[0, 1, 1, 0]], np.int32),
    )
    counterjoin.validate(s)
    s.pairs[0, 2] = 0
    with pytest.raises(ValueError, match="asymmetric"):
        counterjoin.validate(s)
    s.partner[1, 2] = 0
    with pytest.raises(ValueError, match="mask mismatch"):
        counterjoin.validate(s)
