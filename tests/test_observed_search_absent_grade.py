from types import SimpleNamespace

import numpy as np

from casmi import chem
from scripts.discovery import observed_search_absent_grade as grade


def test_uncovered_negative_slot_never_matches_padding():
    raw = np.zeros(2, grade.issue.archive.ARCHIVE)
    raw["score"] = [-1.0, -1.0]
    n = 3
    shape = (n, 5, 4)
    table = dict(
        off=np.array([0, 1, 1, 2]),
        counts=np.array([[1, 0, 1, 1, 1], [1, 0, 1, 1, 1]]),
        positions=np.full((*shape, 128), -1),
        delta=np.zeros(2),
        normalizer=np.full(shape, -1.0),
        confidence=np.zeros(shape),
        live=np.ones((n, 5)),
    )
    table["positions"][[0, 2], 0, :, 0] = 0
    assignment = np.array([0, -1, 1])
    a = grade.outcomes(raw, table, assignment, np.array([0, 0, 1]))
    assert a["active"].tolist() == [True, False, False]
    assert a["rank"][:, 0].tolist() == [1, 0, 0]


def test_carrier_and_no_measurement():
    adduct = ("[M+H]+",)
    x = chem.formula_vector(chem.parse_formula("C6H12O6"))
    pmz = chem.parse_adduct(adduct[0]).ion_mz(x @ chem.ELEMENT_MASSES)
    batch = SimpleNamespace(counts=np.array([1, 1, 0]), mz=np.array([pmz, pmz + 7]), adduct=np.array([0, 0]))
    valid, found = grade.viable(np.tile(x, (3, 1)), batch, adduct)
    assert valid.all() and found.tolist() == [True, False, False]
