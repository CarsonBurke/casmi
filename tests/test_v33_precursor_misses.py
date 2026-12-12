import pytest

from casmi.chem import formula_mass, parse_adduct, parse_formula
from scripts.v33.precursor_misses import compatibility, half_grid, source_atoms


def test_grid_distinguishes_rounding_from_residual_error():
    assert [half_grid(x) for x in (300, 300.3, 300.02, 300.1234)] == [0.5, 0.05, 0.005, 0]
    ad = "[M+H]+"
    observed = 320.12
    atoms = parse_formula("C20H12O4")

    def flags(error):
        return compatibility(observed, ad, atoms, parse_adduct(ad).neutral_mass(observed + error))

    assert {"decimal", "decimal_plus_noise"} <= flags(0.004)
    assert "decimal" not in flags(0.008)
    assert "decimal_plus_noise" in flags(0.008)
    assert not flags(0.03)


@pytest.mark.parametrize(
    ("name", "mechanism"), [("[M+2H]2+", "charge"), ("[2M+H]+", "multimer"), ("[M]+", "radical")]
)
def test_distinct_charged_carrier_mechanisms(name, mechanism):
    atoms = parse_formula("C25H30O4")
    mass = formula_mass(atoms)
    mz = parse_adduct(name).ion_mz(mass)
    assert mechanism in compatibility(mz, "[M+H]+", atoms, mass)
    # The separation between differently signed radicals is only twice the electron mass.
    assert (mechanism in compatibility(mz, "[M-H]-", atoms, mass)) == (mechanism == "radical")


def test_loss_requires_source_atoms_and_unparseable_is_not_a_disagreement():
    mass = formula_mass(parse_formula("C20H28O3"))
    mz = parse_adduct("[M+H]+").ion_mz(mass) - formula_mass(parse_formula("H2O"))
    assert "loss_H2O" in compatibility(mz, "[M+H]+", parse_formula("C20H28O3"), mass)
    assert "loss_H2O" not in compatibility(mz, "[M+H]+", parse_formula("C20H28"), mass)
    assert source_atoms(None) is source_atoms("bad") is None


def test_transfer_trigger_keeps_units_and_recorded_mode():
    from scripts.v33.precursor_transfer import HCL, variants

    def lookup(mass, guard=0.0):
        return ((mass, mass + guard),)

    mz = 491.12
    ad = parse_adduct("[M+H]+")
    center = ad.neutral_mass(mz)
    proposals = variants(ad.name, mz, "negative", 0.5, [491.119, 491.16], lookup)
    assert proposals["mode"][0][0] == parse_adduct("[M-H]-").neutral_mass(mz)
    assert proposals["grid"] == lookup(center, 0.005)
    assert proposals["HCl"] == lookup(center - HCL)
    assert proposals["mirror_HCl"] == lookup(center + HCL)
    # Production window spans always have positive length.
    accepted = variants(ad.name, mz, "positive", 0, [491.119, 491.16], lambda x, guard=0: ((x, x + 1e-7),))
    assert not accepted["mode"] and len(accepted["observed"]) == 1


def test_transfer_interval_matches_production_with_exclusions():
    from types import SimpleNamespace

    import numpy as np

    from casmi.retrieval.precursor_hypotheses import PrecursorHypothesis
    from scripts.v33.precursor_support import db_spans
    from scripts.v33.precursor_transfer import interval

    store = SimpleNamespace(
        group_mass=np.array([499.9, 499.99, 500, 500.01, 500.2]), group_off=np.arange(6) * 2
    )
    blocked = np.array([1, 2, 4, 7, 8])
    declared = PrecursorHypothesis("declared", False, 500, "[M+H]+", 0, None, 0, 0)
    assert interval(store, blocked, 500) == db_spans(store, blocked, declared)
    assert interval(store, blocked, 500, 0.5) == ((0, 1), (3, 4), (5, 7), (9, 10))


def test_mode_control_ignores_same_owner_nearest_and_never_reuses():
    import polars as pl

    from scripts.v33.precursor_polarity import matched

    scans = pl.DataFrame(
        dict(
            scan_id=[1, 2, 3, 4, 5, 6],
            mol_id=[1, 1, 2, 3, 4, 5],
            adduct=["[M+H]+"] * 6,
            domain=["q", "q", "t", "q", "q", "q"],
            precursor_mz=[1, 1, 1, 2, 3, 2],
            mode=["negative", "positive", "positive", "positive", "positive", "negative"],
        )
    )
    assert matched(scans) == (2, {1: 4, 6: 2})
