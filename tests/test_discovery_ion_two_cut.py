"""Exhaustive synthetic bond-cut, charge, order and event oracle."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem, fragments
from scripts.discovery import ion_bridge_graph as k1
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_graph as graph
from scripts.discovery import ion_two_cut_match as match


def connected_parts(n, edge, i, j):
    """Enumerate connected components with exactly the selected boundary."""
    adj = [set() for _ in range(n)]
    for k, (a, b) in enumerate(edge.tolist()):
        if k not in (i, j):
            adj[a].add(b)
            adj[b].add(a)
    unseen = set(range(n))
    while unseen:
        part = {unseen.pop()}
        fringe = list(part)
        while fringe:
            for atom in adj[fringe.pop()] & unseen:
                part.add(atom)
                unseen.remove(atom)
                fringe.append(atom)
        bonds = []
        for a, b in edge[[i, j]].tolist():
            if (a in part) == (b in part):
                break
            bonds.append((a, b) if a in part else (b, a))
        if len(bonds) == 2:
            yield tuple(sorted(bonds)), sorted(part)


def drawing(n=12):
    # A fused cycle, another triangle, and bridge substituents.
    atom = np.zeros((n, 9), np.int8)
    atom[:, 2] = 1
    atom[0, [0, 3]] = 2, 1
    atom[3, [0, 3]] = 3, -1
    atom[1:7, 4] = 1
    bonds = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 1),
        (5, 6),
        (6, 7),
        (7, 3),
        (4, 8),
        (8, 9),
        (9, 10),
        (10, 8),
    ]
    bonds.extend((i - 1, i) for i in range(11, n))
    if n > 64:
        bonds.extend([(n - 1, n - 4)])
    edge = np.asarray(bonds, np.uint8)
    feat = np.zeros((len(edge), 3), np.int8)
    feat[:, 0] = 1
    feat[1:9, 0] = 4
    feat[1:9, 2] = 1
    feat[10:13, 2] = 1
    if n > 64:
        feat[-4:, 2] = 1
    return atom, edge, feat


def inventory(atoms, edges, feat, *, use=False, corrupt=False):
    n = len(atoms)
    ao, bo = np.array([0, n]), np.array([0, len(edges)])
    for col in (atoms, edges, feat, ao, bo):
        col.setflags(write=False)
    whole, atom, off, cuts, mask = k1._prepare(
        np.array([0], np.int32), np.array([False]), np.array([0], np.uint8), ao, atoms, bo, edges, feat
    )
    k1._finish(whole, atom, off, cuts, mask)
    body = SimpleNamespace(
        whole=np.vstack([np.zeros_like(whole), whole]), cut_off=np.r_[np.int32(0), off], cuts=cuts, mask=mask
    )
    if use:
        lo, hi, kind, _, over = fragments.enumerate_fragments(n, edges[:, 0], edges[:, 1], 2, 32768)
        assert not over
        low, high = lo[kind == 2], hi[kind == 2]
        if corrupt:
            low.fill(0)
    else:
        low = high = np.zeros(0, np.uint64)
    off, ring, group, counts = graph.block(
        ao,
        atoms,
        bo,
        edges,
        feat,
        np.array([0], np.int32),
        np.array([1], np.int32),
        body.whole,
        body.cut_off,
        np.array([-1, 0 if use else -1]),
        np.array([0, len(low)]),
        low,
        high,
    )
    return body, k2.Inventory(
        np.r_[np.int32(0), off], ring, group, np.vstack([np.zeros_like(counts), counts])
    )


def theoretical(atoms, edges):
    for i, j in combinations(range(len(edges)), 2):
        for key, rows in connected_parts(len(atoms), edges, i, j):
            raw = atoms[rows]
            counts = np.bincount(raw[:, 0], minlength=16)
            counts[1] += raw[:, 2].sum()
            yield key, tuple([len(raw), raw[:, 3].sum(), raw[:, 4].sum(), *counts])


def theory_ring(inventory, whole):
    a = inventory.ring.astype(int)
    a[:, 6] -= 128
    p = whole.astype(int)
    p[6] -= 128
    for i, j in combinations(range(len(a)), 2):
        if inventory.group[i] != inventory.group[j]:
            continue
        edges = [(a[j, 2], a[j, 3]), (a[i, 3], a[i, 2])]
        x = a[j, 5:] - a[i, 5:]
        yield tuple(sorted(edges)), tuple(x)
        yield tuple(sorted((v, u) for u, v in edges)), tuple(p[5:] - x)


@pytest.mark.slow(reason="first-call native graph and K2 matcher compilation")
def test_independent_fused_graph_boundary_oracle():
    for reverse in (False, True):
        atoms, edges, feat = drawing()
        if reverse:
            order = np.random.default_rng(5).permutation(len(edges))
            edges = edges[order][:, ::-1].copy()
            feat = feat[order]
        body, ring = inventory(atoms, edges, feat)
        expected = dict(theoretical(atoms, edges))
        actual = dict(theory_ring(ring, body.whole[1]))
        assert len(actual) == ring.exposure[1, 1]
        assert len(expected) == ring.exposure[1].sum()
        assert all(expected[k] == counts for k, counts in actual.items())
        # Exact cached membership including nontrivial, nonsorted bond pairs.
        _, cached = inventory(atoms, edges, feat, use=True)
        for name in ("ring", "group", "ring_off", "exposure"):
            np.testing.assert_array_equal(getattr(ring, name), getattr(cached, name))
    with pytest.raises(ValueError, match="partition"):
        inventory(atoms, edges, feat, use=True, corrupt=True)


@pytest.mark.slow(reason="64-bit boundary and quotient specialization")
@pytest.mark.parametrize("size", [64, 68, 128])
def test_128_atom_high_word_and_quotient(size):
    _, plain = inventory(*drawing(size))
    _, cached = inventory(*drawing(size), use=True)
    np.testing.assert_array_equal(plain.ring, cached.ring)
    assert np.all(plain.ring[:, :2] < 48)
    assert cached.ring[:, 2:4].max() == (10 if size == 64 else size - 1)


def chain():
    atoms = np.zeros((6, 9), np.int8)
    atoms[:, 2] = [2, 2, 2, 3, 2, 2]
    atoms[0, 0] = 2
    atoms[5, 0] = 3
    edge = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]], np.uint8)
    feat = np.array([[1, 0, 0], [3, 0, 0], [1, 0, 0], [3, 0, 0], [1, 0, 0]], np.int8)
    return atoms, edge, feat


def compositions(body, ring, adduct):
    delta = adduct[:16].astype(int)
    whole = body.whole[1, 8:].astype(int)
    z = int(adduct[16])
    pmz = (whole + delta) @ chem.ELEMENT_MASSES - z * chem.ELECTRON
    for i, j in combinations(range(len(body.cuts)), 2):
        x, y = body.cuts[[i, j]].astype(int)
        budget = x[4] + y[4]
        side = x[8:] - y[8:]
        seen = set()
        for carrier in (0, 1):
            for h in range(-budget, budget + 1):
                change = delta.copy() if carrier else chem.formula_vector({"H": z}).astype(int)
                change[1] += h
                if tuple(change) in seen or min(side + change) < 0 or min(whole + delta - side - change) < 0:
                    continue
                seen.add(tuple(change))
                mz = (side + change) @ chem.ELEMENT_MASSES - z * chem.ELECTRON
                yield (i, j, 6 + h + 16 * carrier), (mz, pmz - mz, pmz)


@pytest.mark.slow(reason="first-call indexed event and dense valence oracle")
def test_every_charge_and_transfer_against_independent_oracle():
    body, ring = inventory(*chain())
    table = match.single.carriers()
    for code, adduct in enumerate(table):
        all_marks = dict(compositions(body, ring, adduct))
        masses = np.array(list(all_marks.values()))
        if not len(masses):
            # The precursor itself cannot contain the atoms lost by
            # the declared adduct. Reject the entire channel.
            assert (body.whole[1, 8:].astype(int) + adduct[:16] < 0).any()
            continue
        n = len(masses)
        values = np.zeros(((n + 95) // 96, 96, 16), np.float32)
        values.reshape(-1, 16)[:n, :3] = masses
        values.reshape(-1, 16)[:n, 6:8] = code, adduct[16]
        index = np.zeros((len(values), 2), np.int32)
        index[:, 0] = 1
        off, hits = match.block(index, values, body, ring, table, hint=0)
        assert not np.diff(off)[1::2].any()
        for row in range(len(values)):
            marks = hits[off[2 * row] : off[2 * row + 1]]
            for peak in range(min(n - 96 * row, 96)):
                m = masses[96 * row + peak]
                expected = {k for k, v in all_marks.items() if abs(v[0] - m[0]) < 0.02}
                actual = [(i, j, c) for _, c, i, j in marks[marks[:, 0] == peak, :4]]
                assert len(actual) == len(set(actual)) == len(expected)
                assert set(actual) == expected


def products(atoms, edges, feat, adduct):
    """Neutral connected sets with both cuts as the boundary, once per chemical product."""
    delta = adduct[:16].astype(int)
    z = int(adduct[16])
    mass = chem.ELEMENT_MASSES
    whole = np.bincount(atoms[:, 0], minlength=16)
    whole[1] += atoms[:, 2].sum()
    pmz = (whole + delta) @ mass - z * chem.ELECTRON
    result = {}
    for i, j in combinations(range(len(edges)), 2):
        order = sum(2 if f == 4 else int(f) for f in feat[[i, j], 0])
        for key, rows in connected_parts(len(atoms), edges, i, j):
            raw = atoms[rows]
            side = np.bincount(raw[:, 0], minlength=16)
            side[1] += raw[:, 2].sum()
            seen = set()
            for carrier in (0, 1):
                for h in range(-order, order + 1):
                    change = delta.copy() if carrier else chem.formula_vector({"H": z}).astype(int)
                    change[1] += h
                    if (
                        tuple(change) in seen
                        or min(side + change) < 0
                        or min(whole + delta - side - change) < 0
                    ):
                        continue
                    seen.add(tuple(change))
                    mz = (side + change) @ mass - z * chem.ELECTRON
                    result[(key, h + 16 * carrier + 6)] = (mz, pmz - mz, pmz)
    return result


def decode(mark, body, ring):
    peak, combo, i, j = map(int, mark[:4])
    mode = combo >> 5
    rows = ring.ring if mode >= 2 else body.cuts
    bonds = rows[[i, j], 2:4].copy()
    if mode == 1 or mode == 3:
        bonds[0] = bonds[0, ::-1]
    if mode <= 2:
        bonds[1] = bonds[1, ::-1]
    return tuple(sorted(map(tuple, bonds.tolist()))), combo & 31


@pytest.mark.parametrize("reverse", [False, True])
def test_oracle_symmetric_orientations_disjoint_bridges_and_complement(reverse):
    atoms, edges, feat = drawing()
    if reverse:
        # Root (atom zero) is now in the middle, giving disjoint K1 branches.
        order = np.roll(np.arange(len(atoms)), -4)
        atoms = atoms[order]
        edges = np.argsort(order)[edges[::-1, ::-1]].astype(np.uint8)
        feat = feat[::-1].copy()
    body, ring = inventory(atoms, edges, feat)
    table = match.single.carriers()
    code = 6
    oracle = products(atoms, edges, feat, table[code])
    chemistry = np.unique(np.array(list(oracle.values())), axis=0)
    # Include witnesses where only the complementary mass matches.
    n = len(chemistry)
    rows = (n + 95) // 96
    values = np.zeros((rows, 96, 16), np.float32)
    flat = values.reshape(-1, 16)
    flat[:n, :3] = chemistry
    flat[:n, 6:8] = code, 1
    flat[:n:3, 0] += 0.060
    flat[:n:3, 2] += 0.060
    flat[1:n:3, 1] -= 0.060
    flat[1:n:3, 2] -= 0.060
    index = np.ones((rows, 2), np.int32)
    off, hits = match.block(index, values, body, ring, table, hint=0)
    for q in range(rows):
        a, b, c = off[2 * q : 2 * q + 3]
        np.testing.assert_array_equal(hits[a:b], hits[b:c])
        for p, peak in enumerate(values[q]):
            if not peak[0]:
                continue
            expected = {k for k, v in oracle.items() if min(abs(v[0] - peak[0]), abs(v[1] - peak[1])) < 0.020}
            observed = [decode(h, body, ring) for h in hits[a:b] if h[0] == p]
            assert set(observed) == expected
            assert len(observed) == len(expected)
    assert set(hits[:, 1] >> 5) >= {2, 3}
    if reverse:
        assert 1 in hits[:, 1] >> 5


def test_disconnected_and_monoisotopic_only():
    atoms, edges, feat = drawing()
    body, ring = inventory(atoms, edges[:-1], feat[:-1])
    assert body.whole[1, 0] and not ring.exposure.any() and not len(ring.ring)
    table = match.single.carriers()
    body, ring = inventory(*chain())
    code = 6
    key, mass = next(compositions(body, ring, table[code]))
    values = np.zeros((1, 96, 16), np.float32)
    values[0, :2, :3] = mass
    values[0, :2, 6:8] = code, 1
    # A resolved carbon isotope shifts the ion and hence also the loss.
    # The original nominal assignment is unavailable at this mass.
    values[0, 1, 0] += 1.003355
    values[0, 1, 1] -= 1.003355
    _, hits = match.block(np.ones((1, 1), np.int32), values, body, ring, table)
    assert [p for p, c, i, j in hits[:, :4] if (i, j, c) == key] == [0]
