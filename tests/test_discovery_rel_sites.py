import numpy as np
import pytest

from scripts.discovery import rel_sites as sites


def chain(n, *, aromatic=False):
    atoms = np.zeros((n, 9), np.int8)
    atoms[:, 1] = 2
    atoms[:, 2] = 2
    atoms[:, 7] = 3
    atoms[:, 8] = 4
    atoms[[0, -1], 1] = 1
    atoms[[0, -1], 2] = 3
    if aromatic:
        atoms[:, 4:8] = (1, 1, 6, 2)
        atoms[:, 1] = 2
        atoms[:, 2] = 1
    count = n - 1 + aromatic
    i = np.arange(count, dtype=np.uint8)
    edges = np.column_stack((i, (i + 1) % n))
    features = np.zeros((count, 3), np.int8)
    features[:, 0] = 4 if aromatic else 1
    return atoms, edges, features


def build(*graphs):
    atoms, edges, feat = zip(*graphs, strict=True)
    arrays = dict(
        status=np.zeros(len(atoms), np.uint8),
        atom_off=np.r_[0, np.cumsum(list(map(len, atoms)))],
        atom=np.concatenate(atoms),
        bond_off=np.r_[0, np.cumsum(list(map(len, edges)))],
        bond=np.concatenate(edges),
        bond_feat=np.concatenate(feat),
    )
    for array in arrays.values():
        array.flags.writeable = False
    return arrays


def unpack(sites):
    out = set()
    for i, r in enumerate(sites):
        if r[0] == 0:
            assert not r.any()
        for edge in r[4:]:
            if edge:
                addr = int(edge & 63) - 1
                assert addr != i and 0 <= addr < len(sites)
                out.add((i, addr, int(edge >> 6) + 1))
    assert out == {(v, u, k) for u, v, k in out}
    return out


def test_alignment_bond_and_chemistry(monkeypatch):
    a, b, f = chain(5)
    a[0, 0], a[0, 2], a[0, 3] = 3, 0, -1
    f[1, 0], f[3, 0] = 2, 3
    columns = build((a, b, f), chain(6, aromatic=True))
    monkeypatch.setattr(sites, "BLOCK", 2)
    rows = np.array([[1, -1, 0], [0, 1, -1]], np.int32)
    stats = {}
    packed = sites.encode(columns, rows, stats=stats)
    assert packed.shape == (2, 3, 48, 8) and packed.dtype == np.uint8
    assert stats["exact_topology"] == stats["unique"] == 2
    assert stats["slots"] == 4 and stats["pad"] == 2
    assert stats["bonds"] == stats["kept_bonds"] == 10
    assert not packed[rows < 0].any()
    np.testing.assert_array_equal(packed[0, 0], packed[1, 1])
    np.testing.assert_array_equal(packed[0, 2], packed[1, 0])
    np.testing.assert_array_equal(packed[0, 2, 0], [4, 56, 1, 48, 2, 0, 0, 0])
    np.testing.assert_array_equal(packed[0, 0, 0], [1, 65, 26, 38, 194, 198, 0, 0])
    for drawing, kinds in ((packed[0, 2], [1, 2, 1, 3]), (packed[0, 0], [4] * 6)):
        assert {edge for edge in unpack(drawing) if edge[0] < edge[1]} == {
            (min(i, (i + 1) % 6), max(i, (i + 1) % 6), k) for i, k in enumerate(kinds)
        }


def test_quotient_maintains_connected_chain_preserving_heteroatom():
    a, b, f = chain(60)
    a[-1, 0], a[-1, 2] = 3, 1
    columns = build((a, b, f))
    for k in (24, 32, 48):
        stats = {}
        x = sites.encode(columns, np.uint32(0), sites=k, stats=stats)
        assert len(unpack(x)) == 2 * (k - 1)
        assert (x[:, 2] & 128).any()
        assert (x[:, 0] == 4).sum() == 1
        assert stats["oversized"] == 1
        assert stats["excess_atoms"] == len(a) - k
        assert stats["unrepresented_atoms"] == 0
        assert stats["exact_topology"] == 0


def test_oversubscribed_adjacency_never_produces_half_edges():
    a, b, f = chain(7)
    b[:, 0] = 0
    a[0, 1] = 6
    columns = build((a, b, f))
    stats = {}
    x = sites.encode(columns, 0, stats=stats)
    assert len(unpack(x)) == 8
    assert (x[:, 2] & 64).sum() == 3 * 64
    assert stats["overflow_small"] == 1


def test_short_dimension_and_isolated_components():
    a, b, f = chain(5)
    columns = build((a, b[:0], f[:0]))
    stats = {}
    x = sites.encode(columns, 0, sites=1, stats=stats)
    assert len(unpack(x)) == 0 and stats["unrepresented_atoms"] == 4
    assert sites.encode(columns, np.empty((0, 5), int)).shape == (0, 5, 48, 8)
    assert not sites.encode(columns, [-1]).any()


@pytest.mark.parametrize("sids", [[-2], [1], np.array([2**64 - 1], np.uint64), np.array([0.1]), ["0"]])
def test_rejects_invalid_address(sids):
    with pytest.raises(ValueError):
        sites.encode(build(chain(5)), sids)


@pytest.mark.parametrize("field", ["atom_off", "atom", "bond", "bond_feat", "status"])
def test_rejects_invalid_graph(field):
    columns = build(chain(5))
    columns[field].flags.writeable = True
    columns[field].flat[0] = 35
    columns[field].flags.writeable = False
    with pytest.raises(ValueError):
        sites.encode(columns, [0])


def test_missing_drawn_store_refused():
    with pytest.raises(ValueError, match="drawing generation"):
        sites.read(0)
