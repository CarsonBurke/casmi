import numpy as np
import pytest

from scripts.discovery import atom_twins_graph as g


def ring(tips):
    base = 16 << 11
    a = np.array(
        [
            base
            | (4 << 26)
            | (2 << 23)
            | (1 << 16)
            | (1 << 17)
            | (6 << 19)
            | ((3 << 4) if i in tips else ((2 << 4) | (1 << 7)))
            for i in range(6)
        ]
        + [base | (1 << 4) | x for x in tips.values()],
        np.int32,
    )
    b = np.array(
        [i | (((i + 1) % 6) << 8) | (16 << 16) for i in range(6)]
        + [k | ((6 + i) << 8) | (1 << 16) for i, k in enumerate(tips)],
        np.int32,
    )
    return a, b


def moves(a, b):
    out = np.full((8, 5), -1, np.int16)
    keys = np.zeros(8, np.uint64)
    g.choose(a, b, out, keys)
    k = sum(out[:, 0] >= 0)
    return out[:k], keys[:k]


@pytest.mark.slow(reason="Compiles Numba kernels for reversible branches.")
def test_positions_and_inverse():
    a, b = ring({0: 6, 1: 7})
    edits, keys = moves(a, b)
    assert len(edits) == 3 and len(set(keys)) == 3
    # Ortho/meta/para and multiplicity 2,2,1.
    assert sorted(edits[:, 4]) == [1, 2, 2]
    for (i, s, t, j, _), key in zip(edits, keys, strict=True):
        atom, bond = a.copy(), b.copy()
        g.edit(atom, bond, i, s, t, j)
        assert g.fingerprint(atom, bond, False) == key
        assert np.array_equal(np.sort(atom), np.sort(a))
        assert set(moves(atom, bond)[1]) == set(keys)
        g.edit(atom, bond, i, t, s, j)
        assert np.array_equal(a, atom) and np.array_equal(b, bond)
    a, b = ring({0: 6})
    assert len(moves(a, b)[0]) == 0


@pytest.mark.slow(reason="Compiles Numba kernels for reversible branches.")
def test_pair_and_permutation():
    a, b = ring({0: 6, 1: 6, 2: 6, 3: 7, 4: 7, 5: 7})
    edits, keys = moves(a, b)
    assert len(edits) == 2 and edits[1, 3] >= 0
    reverse = np.arange(len(a) - 1, -1, -1, dtype=np.int32)
    perm = ((b >> 16) << 16) | (reverse[b & 255] << 8) | reverse[(b >> 8) & 255]
    assert set(moves(a[reverse], perm[::-1].copy())[1]) == set(keys)
    assert g.fingerprint(a, b, True) == g.fingerprint(a[reverse], perm, True)
    i, s, t, j, _ = edits[1]
    alt = b.copy()
    g.edit(a, alt, i, s, t, j)
    assert g.fingerprint(a, alt, False) != keys[0]
    g.edit(a, alt, i, t, s, j)
    assert np.array_equal(alt, b)


@pytest.mark.slow(reason="Compiles reciprocal selection.")
def test_full_reselection():
    from scripts.discovery.atom_twins_symmetry import reciprocal

    def accepted(a, b):
        edits = np.full((8, 5), -1, np.int16)
        keys = np.zeros(8, np.uint64)
        g.choose(a, b, edits, keys)
        return reciprocal(a, b, edits, keys)

    assert accepted(*ring({0: 6, 1: 7}))
    # Three possible binary arrangements modulo D6. At least one preferred
    # pair cannot form an involution, even though every single swap reverses.
    classes = [(0, 1, 2), (0, 1, 3), (0, 2, 4)]
    flags = [accepted(*ring({i: 6 if i in group else 7 for i in range(6)})) for group in classes]
    assert sum(flags) == 2
