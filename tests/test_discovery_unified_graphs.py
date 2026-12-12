import numpy as np
import pytest

from scripts.discovery import unified_graphs as graphs


def inputs():
    # Three rooted chains. First two have identical inventory and distinct attachment sites.
    edge = graphs.pack.bits.BOND_LABELS
    port = graphs.grammar.PORT
    c = 6 + (16 << 8)
    ch, ch2, ch3 = (c + (i << 13) for i in (1, 2, 3))
    oh = ch + 2
    keys = np.array(
        [
            [3, ch2 + port, ch2, ch3, edge + 1, 5 * edge + 1],
            [3, ch3, ch + port, ch3, edge + 1, 5 * edge + 1],
            [3, ch2 + port, ch2, oh, edge + 1, 5 * edge + 1],
        ],
        np.int32,
    )
    length = np.full(3, keys.shape[1], np.int32)
    lex = dict(
        key=keys,
        length=length,
        inventory=np.array([[3, 7, 0], [3, 7, 0], [2, 5, 1]], np.int16),
        source=np.arange(3, dtype=np.int32),
        freq=np.full(3, 2, np.int32),
        formula=np.array([[6, 14, 0]], np.int32),
        group=np.array([0]),
    )
    idx = np.array([0], np.int32)
    old = dict(
        off=np.array([0, 1]),
        first=idx,
        last=idx,
        exact=graphs.search.certify(keys, length, idx, idx),
        group=np.array([0]),
    )
    packed = np.full((1, graphs.pack.bits.WIDTH), 255, np.uint8)
    return lex, old, packed


def test_private_menus_empty_owner_and_reused_features(tmp_path, monkeypatch):
    monkeypatch.setattr(graphs.search, "K", 1)
    lex, prior, cached = inputs()
    # A new formula sorts ahead of the cached one. A third has no legal proposals.
    formula = np.array([[6, 14, 0], [5, 12, 1], [6, 14, 0], [8, 18, 0], [6, 14, 0]], np.int32)
    prices = np.array([[2, 0, 1], [0, 2, 1], [0, 2, 1], [0, 0, 0], [2, 0, 1]], np.float32)
    out = graphs.write(tmp_path, formula, prices, lex, prior, cached)
    assert out["ptr"].tolist() == [0, 1, 2, 3, 3, 4]
    assert out["group"].tolist() == [1, 0, 1, 2, 1]
    assert out["off"].tolist() == [0, 1, 3, 3]
    i, j, k, repeat = out["slots"]
    assert i == repeat and j == 0 and i != k
    assert out["old"][[i, j, k]].tolist() == [0, -1, -1]
    bits = np.fromfile(tmp_path / "bits.u8", dtype=np.uint8).reshape(3, -1)
    exact = np.fromfile(tmp_path / "exact.i32", dtype=np.int32).reshape(3, -1)
    np.testing.assert_array_equal(bits[[i]], cached)
    np.testing.assert_array_equal(exact[[i]], prior["exact"])
    args = lex["key"], lex["length"], np.array([1, 1], np.int32), np.array([2, 1], np.int32)
    np.testing.assert_array_equal(bits[[j, k]], graphs.pack.encode(*args))
    np.testing.assert_array_equal(exact[[j, k]], graphs.search.certify(*args))
    assert exact[1].tobytes() < exact[2].tobytes()


def test_no_valid_group_retains_every_owner(tmp_path):
    lex, prior, cached = inputs()
    formula = np.array([[8, 18, 0], [7, 16, 0]], np.int32)
    out = graphs.write(tmp_path, formula, np.ones((2, 3), np.float32), lex, prior, cached)
    assert out["ptr"].tolist() == [0, 0, 0]
    assert out["slots"].size == out["old"].size == 0
    assert (tmp_path / "bits.u8").read_bytes() == (tmp_path / "exact.i32").read_bytes() == b""


def test_reject_incompatible_prior_or_price_axes(tmp_path, monkeypatch):
    lex, prior, _ = inputs()
    prior["group"][0] = 1
    with pytest.raises(ValueError, match="misaligned"):
        graphs.align(lex["formula"], lex, prior)
    monkeypatch.setattr(graphs.pack, "load", lambda: lex)
    with pytest.raises(ValueError, match="price axis"):
        graphs.build(np.array([99]), lex["formula"], np.ones((1, 2), np.float32), tmp_path)
