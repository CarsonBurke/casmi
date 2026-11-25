
import numpy as np

from casmi.absent.evolve import _build_wire, _unpack
from casmi.absent.shift_seed import Site, annotate, assemble, fragment_table, motif_index, routes, site_scores
from casmi.chem import MONOISOTOPIC, PROTON
from casmi.generate.delta import counts, graph_counts
from casmi.generate.switch import to_smiles


def record(smiles):
    return _unpack(_build_wire(smiles))


def test_exact_attachment_detachment_and_guarded_motif_swap():
    phenol, cresol, aniline = map(record, ("Oc1ccccc1", "Cc1ccc(O)cc1", "Nc1ccccc1"))
    index = motif_index([phenol, cresol, aniline])
    for parent, formula, expected in (
        (phenol, "C7H8O", "Cc1ccc(O)cc1"),
        (cresol, "C6H6O", "Oc1ccccc1"),
        (phenol, "C6H7N", "Nc1ccccc1"),
    ):
        target = counts(formula)
        products = [assemble(parent, route) for route in routes(parent, target, index)]
        assert all(graph_counts(product) == target for product in products)
        assert expected in {to_smiles(product) for product in products}
    assert not routes(phenol, counts("C6H6O"), index)


def test_site_hypotheses_respect_whole_motif_and_ambiguous_assignments():
    site = Site(anchor=1, removed=0b1100, formula=0)
    masks = ((0b0011,), (0b1100,), (0b1110,), (0b0110,))
    real, perm = site_scores([site], masks, np.ones(4), 2, np.array([2, 3, 0, 1]))
    assert np.allclose(real, [0.5])
    assert np.allclose(perm, [-0.5])
    uncertain = ((0b0011, 0b1110), (0b0011, 0b1110))
    real, _ = site_scores([site], uncertain, np.ones(2), 1, np.array([1, 0]))
    assert not real[0]
    deletion = Site(anchor=1, removed=0b1100, formula=0, deletion=True)
    real, _ = site_scores([deletion], ((0b0011,), (0b1110,)), np.ones(2), 1, np.array([1, 0]))
    assert np.allclose(real, [0.5])


def test_fragments_are_in_the_same_atom_order_as_the_donor_sites():
    graph = record("Oc1ccccc1").graph
    table = fragment_table(graph)
    mass = MONOISOTOPIC["O"] + MONOISOTOPIC["H"] + PROTON
    (oxygen,) = annotate(table, "[M+H]+", np.array([mass]))
    assert oxygen == (1,)
    precursor = 6 * MONOISOTOPIC["C"] + 6 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"] + PROTON
    assert annotate(table, "[M+H]+", np.array([precursor])) == ((),)


def test_issue_keeps_metric_unique_budget_and_collapses_different_drawings():
    from scripts.editsearch.c3_shift_seed import _rank

    def pair(values):
        return tuple((value, "donor") for value in values)

    result = [(("clean_z", 4), {"a": pair([3, 1, 2]), "b": pair([2, 4, 1]), "c": pair([1, 2, 3])})]
    rows = _rank(result, {"a": "same", "b": "same", "c": "other"}, {4: "C2H6"})
    assert rows.filter(arm="formula")["smiles"].to_list() == ["a", "c"]
    assert rows.filter(arm="shift")["smiles"].to_list() == ["b", "c"]
    assert rows.filter(arm="shuffle")["smiles"].to_list() == ["c", "a"]
