import numpy as np

from casmi.chem import ELEMENT_INDEX, formula_mass, formula_vector, parse_formula
from casmi.generate.formula_loss import LOSS_MASS, loss_edges, loss_evidence
from casmi.inverse.annotate import RDBE_WEIGHT


def _vector(formula):
    return formula_vector(parse_formula(formula)).astype(np.int64)


def _water():
    return formula_mass(parse_formula("H2O"))


def test_loss_edges_find_acyclic_water_loss_on_unsorted_peaks():
    mz = np.array([80. + _water(), 80., 201., 80. + _water() + .0004])
    parents, losses = loss_edges(mz, 6., .0005)
    assert parents.dtype == losses.dtype == np.dtype(np.int16)
    assert parents[1].tolist() == [0, 3]
    assert np.allclose(LOSS_MASS[losses[1]], _water())
    assert np.all(parents[[0, 2, 3]] == -1)


def _scores(parent, *, parent_error=0., assigned=True, child_peak=0., loss="H2O"):
    parent_formula = parse_formula(parent)
    parent_mass = formula_mass(parent_formula) + formula_mass(parse_formula("H"))
    known_loss = formula_mass(parse_formula(loss))
    masses = np.array([parent_mass, parent_mass - known_loss + child_peak])
    parents, losses = loss_edges(masses, 6., .0005)
    heavy = np.array([ELEMENT_INDEX["C"], ELEMENT_INDEX["O"]])
    digits = np.array([[parent_formula["C"], parent_formula.get("O", 0)]], dtype=np.int16)
    return loss_evidence(
        masses, parents, losses, np.array([0 if assigned else -1, -1]), np.array([parent_formula["H"], 0]),
        masses - np.array([parent_error, 0.]), np.array([4., 0.]), heavy, digits, _vector("C10H20O2"),
        _vector("H"), _vector("H"), (2 * RDBE_WEIGHT).astype(np.int64), 6., .0005, .75, np.array([4., 2.]),
    )


def test_loss_emission_uses_candidate_parent_and_preserves_one_child_score():
    supported = _scores("C4H8O")
    unsupported = _scores("C4H8")
    unassigned = _scores("C4H8O", assigned=False)
    assert supported[0] == unsupported[0] == unassigned[0] == 4.
    assert supported[1] > unassigned[1] == 2. > unsupported[1] > 0.
    assert np.array_equal(_scores("C4H8O", child_peak=.03), unassigned)


def test_loss_emission_rejects_incompatible_valence_and_mass_predictions():
    # C4H12O is on the radical-compatible valence bound. Subtracting
    # CO yields C3H12, which falls below the bound despite positive counts.
    invalid_child = _scores("C4H12O", loss="CO")
    mismatched_child = _scores("C4H8O", parent_error=.004)
    assert 0. < invalid_child[1] < 2.
    assert 0. < mismatched_child[1] < 2.
