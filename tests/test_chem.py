"""Formula and adduct parsing."""

import pytest

from casmi.chem import adduct_carrier, parse_adduct, parse_formula


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("C6H12O6", {"C": 6, "H": 12, "O": 6}),
        ("C30H60N3O3+3", {"C": 30, "H": 60, "N": 3, "O": 3}),
        ("C5H6N+", {"C": 5, "H": 6, "N": 1}),
        ("C2H3O2-", {"C": 2, "H": 3, "O": 2}),
        ("C10H14N2-2", {"C": 10, "H": 14, "N": 2}),
        ("CHCl3", {"C": 1, "H": 1, "Cl": 3}),
    ],
)
def test_parse_formula(formula, expected):
    assert parse_formula(formula) == expected


def test_parse_formula_rejects_garbage():
    with pytest.raises(ValueError):
        parse_formula("C6H12O6x")


def test_adducts():
    assert parse_adduct("[M+H]+").charge == 1
    assert parse_adduct("[2M+Na]+").n_mol == 2
    assert parse_adduct("foo") is None
    assert adduct_carrier("[M+Na]+") == (0, {"Na": 1})
    assert adduct_carrier("[M-2H2O+H]+") == (2, None)
    assert adduct_carrier("[M+CH2O2-H]-") == (0, {"C": 1, "H": 1, "O": 2})
