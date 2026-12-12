"""Exhaustive small graph controls for molecular bridge completion."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

from casmi.chem import MONOISOTOPIC
from casmi.structure.graph import drawn_graph
from scripts.discovery.complement_grammar import Connector, describe


def graph(smiles):
    return tuple(v.astype(np.int64) for v in drawn_graph(Chem.MolFromSmiles(smiles)))


@pytest.mark.parametrize("middle,n", [("C(=O)", 0), ("NC(C(=O)O)", 1), ("NCc1ccc(cc1)", 2), ("C=CC", 1)])
def test_oriented_connector_extracts_only_path_cuts(middle, n):
    capped = "C" + middle + "C"
    _, _, mass, _, _, prefix = describe(Connector(middle, True, 0.5), graph(capped))
    assert len(prefix) == n
    assert abs(mass + 2 * (12 + 3 * MONOISOTOPIC["H"]) - ExactMolWt(Chem.MolFromSmiles(capped))) < 1e-5


def test_best_first_is_exact_cartesian_order_with_ties():
    from scripts.discovery.complement_search import Groups, ordered_triples

    g = Groups(np.array([10.0, 10.0, 11.0, 11.0]), np.zeros(4, np.int32)).rank(np.array([0.5, 0.4, 0.1, 0.4]))
    m = Groups(np.array([20.0, 20.0, 20.0, 21.0, 21.0]), np.zeros(5, np.int32)).rank(
        np.array([0.2, 0.1, 0.2, 0.15, 0.3])
    )
    triples = np.array([[0, 0, 0], [0, 1, 1], [1, 1, 0], [1, 1, 1]])
    base = np.array([1.0, 2.0, 2.0, 0.5])
    emitted = list(ordered_triples(triples, base, g, m))
    expected = {}
    for (i, k, j), val in zip(triples, base, strict=True):
        for a in g.at(i):
            for b in m.at(j):
                expected[a, k, b] = val + g.energy[a] - g.best[i] + m.energy[b] - m.best[j]
    assert len(expected) == len(emitted)
    assert {x[1:] for x in emitted} == set(expected)
    assert np.allclose([x[0] for x in emitted], sorted(expected.values(), reverse=True))
    assert all(np.isclose(v, expected[a, k, b]) for v, a, k, b in emitted)


def test_insertion_connectivity_and_activation():
    import polars as pl

    from casmi.chem import PROTON
    from scripts.discovery.complement_grammar import catalog
    from scripts.discovery.complement_search import Ends, Groups, proposals
    from scripts.discovery.cross_source_grammar import Unit
    from scripts.discovery.cross_source_grammar import catalog as primitive_catalog
    from scripts.discovery.cross_source_index import values
    from scripts.discovery.cross_source_mixed import Mixed
    from scripts.discovery.cross_source_mixed_index import expand
    from scripts.discovery.far_proposer_grammar import index

    units = [Unit("acid", "chain", "O=C(O)C", 0.0), Unit("base", "amine", "NC", 0.0)]
    fragments = primitive_catalog(units, {v.parent: graph(v.parent) for v in units})
    sites = {}
    for name in ("acid", "base"):
        off, mass, weight = values(fragments[name]["drawing"])
        sites.update({name + "_offset": off, name + "_masses": mass, name + "_weight": weight})
    tables = list(fragments.values())
    originals, _ = index([graph("CO")])
    measured, _, _ = expand(originals)
    search = Mixed(tables, sites, measured)
    groups = Groups(search.mass, search.atom)
    links = catalog(
        [Connector("N", True, 0.1), Connector("C(=O)", False, 0.1)],
        {"CNC": graph("CNC"), "CC(=O)C": graph("CC(=O)C")},
    )
    closure = Ends(tables, links)
    product = "CNC(C)=O"
    frame = pl.DataFrame(
        {
            "adduct": ["[M+H]+"],
            "precursor_mz": [ExactMolWt(Chem.MolFromSmiles(product)) + PROTON],
            "ms2_mzs": [[43.018, 55.0]],
            "ms2_normalized_intensities": [[1.0, 0.01]],
        }
    )
    result = proposals(search, closure, groups, frame, np.array([0.5]))
    # The same acetamide arises through both typed linker directions and consumes only one output.
    smiles = [Chem.MolToSmiles(Chem.MolFromSmiles(v)) for v in result["extended"]]
    assert smiles.count(product) == 1
    assert result["routes"] >= 2
    assert len(set(smiles)) == len(smiles)


def test_precursor_window_union_is_disjoint():
    from scripts.discovery.complement_search import ranges

    front = np.array([1.0, 1.002, 1.003, 2.0, 4.0])
    right = np.array([1.0, 2.0])
    centres = np.array([2.0, 2.003, 3.001])
    blocks, total = ranges(front, right, centres)
    pairs = [(i, j) for j, lo, hi in blocks for i in range(lo, hi)]
    assert len(pairs) == len(set(pairs)) == total
    assert set(pairs) == {
        (i, j)
        for i, x in enumerate(front)
        for j, y in enumerate(right)
        if np.min(abs(centres - (x + y))) <= 0.005
    }


def test_ion_acceleration_matches_full_sorted_search():
    from scripts.discovery.complement_search import end_signal, upper_prefix
    from scripts.discovery.cross_source_search import endpoint

    x = np.arange(9.0, 777.0, 0.18)
    y = np.cos(x) ** 2
    bins = np.searchsorted(x, np.arange(int(x[-1]) + 1, dtype=np.float64))
    for m in np.r_[x[::29], x[::37] - 0.005, x[::17] + 0.005, x[::47] / (1.0 - 0.00002), 2000.0]:
        for acid in (True, False):
            assert end_signal(x, y, bins, m, acid) == endpoint(x, y, m, acid)
    ties = np.round(y, 2)
    prefix = upper_prefix(ties)
    assert np.array_equal(prefix, np.argsort(-ties, kind="stable")[: len(prefix)])


@pytest.mark.parametrize("bridge", ["N", "N(CC)CC", "NCc1ccc(cc1)", "C(=O)O"])
def test_middle_heavy_certificate_is_recovered_from_product(bridge):
    from scripts.discovery.complement_judge import center, sides

    mol = graph("C" + bridge + "C")
    _, target, *_ = describe(Connector(bridge, True, 0.5), mol)
    candidates = {p.outside: p for p in sides(mol)}
    left = candidates[1]
    right = candidates[1 << (len(mol[0]) - 1)]
    assert center(mol, left, right) == target


def test_shortest_supported_pair_does_not_confuse_cyclic_and_acyclic_gaps():
    from scripts.discovery.complement_judge import Gap

    gap = Gap()
    assert gap.smallest < 0
    gap.include(12, True)
    gap.include(14, False)
    assert (gap.smallest, gap.acyclic, gap.cyclic) == (12, 14, 12)
    gap.include(0, False)
    assert (gap.smallest, gap.acyclic, gap.cyclic) == (0, 0, 12)


def test_direct_count_factorization_matches_tied_cartesian_pairs():
    from scripts.discovery.complement_margin import count

    groups = np.array([[0, 0, 0], [0, 1, 0]], np.int32)
    energy = np.array([4.0, 5.0])
    axis = (np.array([2.0, 1.0, 1.0]), np.array([50.0]), np.array([0, 3]), np.arange(3), np.array([2.0]))
    # Within first class one route above 3 and four tied. In the second, five above 3.
    assert count(groups, energy, *axis, *axis, np.array([10.0, 11.0]), 3.0, 110.0, 0) == (6, 1, 1, 4)
