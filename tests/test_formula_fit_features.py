import numpy as np
import polars as pl

from casmi.chem import formula_mass, formula_vector, parse_formula
from casmi.generate.formula_score import _root_products, _root_ratio, ion_channels
from scripts.editsearch.c3_formula_fit_features import _formula_menu, _scan_residuals


def test_native_window_is_label_blind_and_leaves_empty_queries_out_of_rows():
    queries = pl.DataFrame({"qid": [7, 8], "pool": ["fit", "z_other"], "query_mass": [100., None],
                            "formula": ["impossible", "ignored"]})
    menu, dense, groups = _formula_menu(queries, np.array([99.997, 99.999, 100., 100.001, 100.004]), str)
    assert groups.tolist() == [1, 2, 3]
    assert menu["qid"].to_list() == [7, 7, 7]
    np.testing.assert_allclose(menu["signed_ppm"], [-10., 0., 10.], atol=1e-8)
    scans = pl.DataFrame({"qid": [7, 7], "neutral_mass": [99.999, 100.001]})
    residuals = _scan_residuals(scans, queries, dense, np.array([99.999, 100., 100.001]))
    np.testing.assert_allclose(residuals[[0, 2], 0], 0.)
    assert residuals[0, 1] < 0 < residuals[2, 1]


def test_root_loss_uses_the_precursor_delta_and_available_elements():
    def vec(formula):
        return formula_vector(parse_formula(formula)).astype(np.int64)

    charge, precursor, carriers = ion_channels("[M-H2O+H]+")
    q = vec("C6H12O6")
    products = _root_products(q, precursor, carriers[0], charge)
    water = formula_mass(parse_formula("H2O"))
    assert _root_ratio(products[0], products) > 0
    shifted = _root_products(q, ion_channels("[M+H]+")[1], carriers[0], charge)
    assert np.any(np.abs(shifted - (products[0] + water)) < 1e-8)
    assert _root_products(vec("C6H12"), precursor, carriers[0], charge).size == 0
