import numpy as np

from casmi.inverse import completion as c
from casmi.inverse import completion_density as d
from casmi.inverse import completion_rewire as r
from casmi.structure.certify import certificate, csr_of
from scripts.discovery import inverse_writer_absent_issue as search
from scripts.discovery import inverse_writer_bits as bits
from scripts.discovery import rel_sites


def example():
    def side(labels):
        bonds = np.array([[0, 1], [1, 2]])
        atoms = 4096 + np.asarray(labels) + np.array([2, 2, 3]) * c.H
        if labels[0] == 8:
            atoms[0] -= 2 * c.H
        atoms[0] += c.PORT
        return certificate(atoms, *csr_of(3, bonds, np.ones(2, np.int64))).astype(np.int32)

    keys = np.stack((side([6, 6, 6]), side([8, 6, 6])))
    lengths = np.full(2, 6)
    cuts = np.column_stack((np.arange(8), np.zeros(8, np.int64), np.ones(8, np.int64)))
    return keys, lengths, cuts


def test_alternatives_match_actual_port_exchange():
    keys, lengths, _ = example()
    contexts, ptr = r.assignments(keys, lengths)
    for j, key in enumerate(keys):
        args = c.graph(key)
        alternatives = [key, *(c.trial(*args, move) for move in c.repairs(*args, False))]
        expected = d.classes(np.stack(alternatives), np.full(len(alternatives), len(key)))
        assert np.array_equal(contexts[ptr[j] : ptr[j + 1]], expected)


def test_independent_reproduction_and_occupancy():
    keys, lengths, cuts = example()
    rows = search.certify(keys, lengths, np.array([0, 1, 1]), np.array([1, 0, 1]))
    old = d.log_density(rows, *d.fit(d.classes(keys, lengths), cuts))
    table = r.fit(keys, lengths, cuts)
    values = r.scores(rows, table)
    assert np.allclose(values[:, 0], old[:, 0])
    assert values[0, 1] > 0 and values[2, 1] <= 0
    assert np.array_equal(values[0], values[1])
    assert values[0, 2] == 1 and values[0, -1] == 6


def test_site_and_exact_readers_agree_on_atom_counts_and_bonds():
    keys, lengths, cuts = example()
    labels, edges, order = bits.stitch(*keys)
    atoms = np.zeros((6, 9), np.int8)
    atoms[:, 0] = np.where((labels & 255) == 8, 3, 0)
    atoms[:, 1] = np.bincount(edges.ravel())
    atoms[:, 2] = (labels >> 13) & 31
    packed = np.zeros((3, 48, 8), np.uint8)
    rel_sites._pack(atoms, edges, order.reshape(-1, 1), packed[1])
    packed[2] = packed[1]
    packed[2, 2, 2] |= 128
    exact = search.certify(keys, lengths, np.array([0]), np.array([1]))
    table = r.fit(keys, lengths, cuts)
    site_scores = r.sites(packed, table)
    assert not site_scores[0].any() and site_scores[2, 2] == -2
    assert np.array_equal(site_scores[1], r.scores(exact, table)[0])
