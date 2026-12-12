from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from casmi import chem
from casmi.inverse import observed_search as s
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_features as features
from scripts.discovery import observed_search_issue as issuer
from scripts.discovery import observed_search_training as training


def source():
    formula = chem.formula_vector(chem.parse_formula("C7H12O3"))
    m = formula @ chem.ELEMENT_MASSES
    grid = s.Inventory(
        np.array([m - 0.001, m]), np.stack([formula + 1, formula]), np.array([0, 1, 4]), np.array([1, 3])
    )
    rows = []
    for i, (name, adduct) in enumerate(
        (("a", "[M+H]+"), ("a", "[2M+H]+"), ("b", "[M+H]+"), ("d", "[2M+Na]+"), ("e", "[M+2H]2+"))
    ):
        rows.append(
            dict(
                molecule_id=name,
                spectrum_id=f"z{i}",
                precursor_mz=chem.parse_adduct(adduct).ion_mz(m),
                adduct=adduct,
                collision_energy_ev=[10.0, 40.0],
                ms2_mzs=[23.0, 14.0, 55.0],
                ms2_normalized_intensities=[0.2, 0.3, 0.4],
            )
        )
    return pl.DataFrame(rows), grid


@pytest.mark.slow(reason="Cold compilation of the periodic index and split isotope kernel")
def test_issuer_physical_projection():
    table, grid = source()
    ids = np.array(["a", "b", "d", "e"])
    parent = values = None
    counts = np.zeros(len(ids), np.int32)
    for vocab in arms.vocabularies(table).values():
        batch = arms.acquisitions(table, ids, vocab)
        number, prec = arms.metadata(table, ids, vocab)
        routes = arms.on_full_axis(batch, np.flatnonzero(number), len(ids), grid, np.array([], np.int64))
        panel = arms.Evidence(ids, number, prec, np.array([2, 1, 1, 1]), routes)
        change, _ = features.incremental(panel, batch, grid, counts)
        values = features.merge(values, panel, change, parent)
        assert np.array_equal(values.context[:, 0], number)
        assert np.array_equal(values.context[:, 1], prec)
        local = np.searchsorted(np.flatnonzero(number), routes.owner)
        reference, _ = features.project(batch, grid, local, routes.group)
        assert np.array_equal(values.values, reference.values)
        assert np.array_equal(values.context[number > 0], reference.context)
        if parent is not None:
            wrong = replace(panel, ids=ids[::-1])
            with pytest.raises(ValueError):
                features.merge(values, wrong, change, parent)
        parent, counts = panel, number


@pytest.mark.slow(reason="Cold compilation of the FIT projection signature")
def test_fit_and_serving_support():
    table, grid = source()
    ids = np.array(["a", "b", "d", "e"])
    batch = arms.acquisitions(table, ids, arms.vocabularies(table)["all"])
    labels = np.broadcast_to(grid.formula[1], (4, 16))
    x, _ = issuer._fit((batch, labels), grid)
    routes = s.enumerate_routes(batch, grid, np.empty(0, np.int64))
    assert np.array_equal(x["group"], routes.group[routes.declared])
    assert np.allclose(x["evidence"], routes.evidence[routes.declared], atol=1e-6)
    assert np.array_equal(x["target"], np.ones(4))
    chosen = np.array([0, 2])
    subset = training.take(batch, chosen)
    x2, _ = issuer._fit((subset, labels[chosen]), grid)
    assert np.array_equal(x2["values"], x["values"].reshape(4, 2, -1)[chosen].reshape(4, -1))
