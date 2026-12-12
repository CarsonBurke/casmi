import numpy as np
import pytest

from scripts.discovery import inverse_writer as writer


def ethanol():
    atoms = np.zeros((3, 9), np.int8)
    atoms[:, 0] = [0, 0, 3]
    atoms[:, 2] = [3, 2, 1]
    edges = np.array([[0, 1], [1, 2]], np.uint8)
    features = np.array([[1, 0, 0], [1, 0, 0]], np.int8)
    return atoms, edges, features


def test_piece_preserves_attachment_and_heavy_formula():
    atoms, e, f = ethanol()
    items = writer.pieces(atoms, e, f)
    assert len(items) == 4
    assert sorted(tuple(v) for _, v in items) == [(0, 1, 0, 1), (1, 3, 0, 0), (1, 3, 0, 1), (2, 5, 0, 0)]
    for code, _ in items:
        assert (code[1 : 1 + code[0]] >= writer.PORT).sum() == 1
    assert sorted(v.tobytes() for v, _ in items) == sorted(
        v.tobytes() for v, _ in writer.pieces(atoms[::-1].copy(), 2 - e, f)
    )


def test_rejects_invalid_and_ring_cuts():
    atoms, e, f = ethanol()
    with pytest.raises(ValueError, match="disconnected"):
        writer.pieces(atoms, e[:1], f[:1])
    e = np.vstack([e, np.array([[2, 0]], np.uint8)])
    f = np.ones((3, 3), np.int8)
    assert not writer.pieces(atoms, e, f)
    f[2, 2] = 0
    with pytest.raises(ValueError, match="ring"):
        writer.pieces(atoms, e, f)


def test_joins_require_distinct_donors_and_count_pairs_once():
    inv = np.array([[1, 2, 0, 0]] * 3)
    source = np.array([1, 1, 2])
    freq = np.array([1, 1, 3])
    lhs, rhs = next(writer.joins(writer.postings(inv), inv[0] * 2, source, freq))
    assert list(zip(lhs, rhs, strict=True)) == [(0, 2), (1, 2), (2, 2)]


def test_stitch_roundtrip_and_permutation():
    from scripts.discovery import frontier_real_model as source
    from scripts.discovery import inverse_writer_bits as pack

    atoms, e, f = ethanol()
    fragments = writer.pieces(atoms, e, f)
    codes = [c for c, _ in fragments]
    length = np.array([len(c) for c in codes])
    key = np.zeros((4, length.max()), np.int32)
    for i, c in enumerate(codes):
        key[i, : len(c)] = c
    a, b = np.array([0, 1, 2, 3], np.int32), np.array([1, 0, 3, 2], np.int32)
    exact = pack.certificates(key, length, a, b)
    chosen, inv = pack.unique(exact)
    assert len(chosen) == 1 and not inv.any()
    expected = source.key(np.array([0, 0, 2]), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]))
    assert exact[0, : exact[0, -1]].tobytes() + b"!" == expected
    bits = pack.encode(key, length, a, b)
    assert np.all(bits == bits[:1])
    assert np.unpackbits(bits[0])[:2048].sum() == 6
    assert np.unpackbits(bits[0])[6144:8192].sum() == 3
    assert not np.unpackbits(bits[0])[8192:].any()


def test_bad_grammar_without_open_port():
    from scripts.discovery import inverse_writer_bits as pack

    bad = np.array([1, 6], np.int32)
    with pytest.raises(ValueError, match="missing connection"):
        pack.stitch(bad, bad)


def test_writer_tiles_cover_all_and_only_comparisons():
    from scripts.discovery.inverse_writer_score import windows

    group = np.array([1, 0, 2, 3, 5, 4, 0])
    off = np.array([0, 5, 7, 7, 12, 12, 17])
    expected = np.concatenate([np.arange(off[i], off[i + 1]) for i in group])
    pos = np.concatenate([np.full(off[i + 1] - off[i], j) for j, i in enumerate(group)])
    for width in (1, 4, 5, 17):
        hits = np.zeros(len(expected), int)
        for sl, ids, slices in windows(group, off, width):
            for owner, (sub, out) in zip(ids, slices, strict=True):
                assert np.all(pos[out] == owner)
                np.testing.assert_array_equal(np.arange(sl.start, sl.stop)[sub], expected[out])
                hits[out] += 1
        assert (hits == 1).all()


def test_writer_judge_missing_empty_and_rank_26():
    from scripts.discovery.inverse_writer_grade import placement

    assert not placement(np.zeros(0, bool)).any()
    assert not placement(np.zeros(5, bool)).any()
    line = np.zeros(26, bool)
    line[-1] = True
    np.testing.assert_array_equal(placement(line), [0, 0, 1, 1, 0])
    line[24] = True
    np.testing.assert_allclose(placement(line), [0, 1, 1, 1, 1 / 25])


def test_orders_cover_each_formula_and_reject_duplicates():
    from scripts.discovery.inverse_writer_grade import lock

    x = np.array([[1, 2], [2, 2], [3, 2]], np.int32)
    data = dict(
        off=np.array([0, 2, 2, 3]),
        group=np.array([2, 1, 0, 0]),
        exact=x,
        popularity=np.array([0.0, 1.0, 2.0]),
    )
    score = np.array([[9, 8, 8, 7, 9], [6, 5, 6, 9, 1]], float)
    rows = lock(data, score)
    assert rows[0][0].tolist() == [2] and rows[1][0].size == 0
    assert [r.tolist() for r in rows[2]] == [[0, 1], [1, 0], [1, 0]]
    assert rows[3][0].tolist() == [1, 0]
    x[0] = x[1]
    with pytest.raises(ValueError, match="duplicated"):
        lock(data, score)


def test_reverse_reach_exactness_and_two_sources():
    from scripts.discovery import inverse_writer_bound as proof

    graph = ethanol()
    pairs, hint, ok = proof.target_pieces(graph)
    assert ok and len(pairs) == 2
    actual, _ = proof.lookup(*graph, np.array(sorted(hint), np.int64))
    expected = writer.pieces(*graph)
    assert [a.tobytes() for _, a in actual] == [a.tobytes() for a, _ in expected]
    a, b, _ = pairs[0]
    assert proof.active(pairs, {a: {1}, b: {1}}) == 0
    assert proof.active(pairs, {a: {1, 2}, b: {1}}) == 1
    assert proof.active(pairs, {a: {1}, b: {2}}) == 1
    assert proof.active(pairs, {a: {2}}) == 0


def test_reverse_matches_disjoint_ports_and_filters_unreachable_keys():
    from scripts.discovery import inverse_writer_bound as proof

    graph = ethanol()
    empty, ok = proof.lookup(*graph, np.array([0], np.int64))
    assert not empty and ok
    atoms, e, feat = graph
    atoms[2, 0] = 6
    free, ok = proof.lookup(atoms, e, feat, np.array([], np.int64))
    assert len(free) == 4 and ok
    atoms[2, 0] = 1
    free, ok = proof.lookup(atoms, e, feat, np.array([], np.int64))
    assert not free and not ok


def test_balanced_grammar_requires_reciprocal_heavy_inventory():
    from scripts.discovery import inverse_writer_absent as absent

    graph = ethanol()
    items = absent.halves(*graph, 1, 13, np.full(16, 40, np.int32))
    small = writer.pieces(*graph)
    assert [a.tobytes() for a, _ in items] == [b.tobytes() for b, _ in small]
    inventory = np.zeros((6, 16), np.int16)
    inventory[:, 0] = [1, 3, 4, 5, 6, 8]
    q = np.zeros((1, 16), np.int32)
    q[:, 0] = 9
    assert list(absent.pairs(absent.shape_index(inventory), q)) == [[(1, 4), (2, 3)]]


def test_generalized_ethyl_and_methyl_cap_match_training_channel():
    from scripts.discovery import inverse_writer_absent_bits as wide
    from scripts.discovery import inverse_writer_bits as fixed

    pieces = writer.pieces(*ethanol())
    key = np.zeros((4, 10), np.int32)
    lengths = np.array([len(c) for c, _ in pieces], np.int32)
    for i, (c, _) in enumerate(pieces):
        key[i, : len(c)] = c
    a, b = np.array([0, 1, 2, 3], np.int32), np.array([1, 0, 3, 2], np.int32)
    one = wide.encode(key, lengths, a, b)
    np.testing.assert_array_equal(one, fixed.encode(key, lengths, a, b))
    cap = wide.encode(key, lengths, a[1:2], np.array([-1], np.int32))
    np.testing.assert_array_equal(cap, one[1:2])


def test_cross_owner_masks_and_tie_order_wide():
    from scripts.discovery import inverse_writer_absent_issue as issue

    specs = np.array([[0, 0], [0, 1]], np.int64)
    off = np.array([0, 2, 4], np.int64)
    order = np.arange(4, dtype=np.int32)
    freq = np.array([2, 1, 1, 4], np.int32)
    source = np.array([0, 1, 1, 3], np.int32)
    score = np.array([1.0, 3.0, 4.0, -1.0], np.float32)
    args = (specs, off, order, source, freq, score)
    a = issue.BASE
    expected = [2, 1, 0, a + 3, 3]
    assert issue.best(*args, False, 8).tolist() == expected
    assert issue.best(*args, False, 2).tolist() == expected[:2]
    assert issue.best(*args, True, 8).tolist() == [3, 0, a + 3, 1, 2]


def test_menu_scoping_with_shared_physical_projection():
    from scripts.discovery import inverse_writer_absent_issue as issue

    arms = [np.array(x) for x in ([2, 4], [2, 1], [5, 1])]
    slots, src, popularity = issue.address(
        arms, np.array([1, 2, 3, 4, 5]), np.array([0, 1, 2, 1, 0]), np.array([1.0, 2.0, 100.0, 4.0, 5.0])
    )
    assert slots.tolist() == [0, 1]
    assert src.tolist() == [6, 3]
    assert popularity.tolist() == [6.0, 6.0]
    pieces = writer.pieces(*ethanol())
    key = np.zeros((4, 10), np.int32)
    lengths = np.array([len(c) for c, _ in pieces], np.int32)
    for i, (c, _) in enumerate(pieces):
        key[i, : len(c)] = c
    a, b = np.array([0, 1, 2, 3], np.int32), np.array([1, 0, 3, 2], np.int32)
    certs = issue.certify(key, lengths, a, b)
    assert len(np.unique(certs, axis=0)) == 1
