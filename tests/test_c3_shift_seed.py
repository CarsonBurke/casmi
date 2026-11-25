
import numpy as np

from casmi.absent.evolve import _build_wire, _unpack
from casmi.absent.shift_seed import (
    Site,
    annotate,
    assemble,
    atom_site_posterior,
    atom_site_scores,
    fragment_table,
    motif_index,
    routes,
    site_scores,
)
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


def test_atom_site_signed_evidence_and_posterior_conserve_mass():
    anchors = (0, 67)
    right, shuffled = atom_site_scores(68, ((1,), (1 << 67,)), np.ones(2), 1, np.array([1, 0]), anchors=anchors)
    assert np.allclose(right[list(anchors)], shuffled[list(reversed(anchors))])
    posterior = atom_site_posterior(right, anchors=anchors)
    assert np.allclose(posterior[list(anchors)], [0.20, 0.80])
    assert np.isclose(posterior.sum(), 1)
    assert not posterior[1:67].any()
    assert np.isclose(np.exp(right[list(anchors)]).mean(), 1)


def test_atom_site_ambiguity_preserves_symmetry_and_missing_channel_is_uniform():
    right, _ = atom_site_scores(3, ((0b100,), (0b001, 0b010)), np.ones(2), 1, np.array([1, 0]))
    assert right[0] == right[1] > right[2]
    for masks in (((0b01, 0b10), (0b10, 0b01)), ((), (0b01,))):
        right, shuffled = atom_site_scores(2, masks, np.ones(2), 1, np.array([1, 0]))
        assert np.allclose(right, 0)
        assert np.allclose(shuffled, 0)
        assert np.allclose(atom_site_posterior(right), [0.5, 0.5])


def test_atom_site_null_preserves_missing_annotations_and_both_channels_weights():
    masks = ((1,), (), (2,), (4,))
    weights = np.array([1., 2., 3., 4.])
    right, shuffled = atom_site_scores(3, masks, weights, 2, np.array([3, 0, 1, 2]))
    control, _ = atom_site_scores(3, ((4,), (), (1,), (2,)), weights, 2, np.arange(4))
    assert np.allclose(shuffled, control)
    assert right[2] > right[1] > right[0]
    scaled_by_channel, _ = atom_site_scores(3, masks, weights * [3., 3., 2., 2.], 2, np.arange(4))
    assert np.allclose(right, scaled_by_channel)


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
