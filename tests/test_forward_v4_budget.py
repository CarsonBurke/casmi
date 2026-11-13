"""CPU geometry/certificate tests; no neural model execution."""
from types import SimpleNamespace

import numpy as np

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward import v4_budget
from casmi.forward.v4_data import grid_distribution
from casmi.spectra import AdductVocab


def test_cell_bound_covers_truncated_gaussians_at_all_grid_phases():
    center = np.array([.001, 1.0, 1.003, 1.009999, 1.999])
    for sigma in (.0005, .005, .02):
        grid = grid_distribution(center, np.ones(len(center), bool), np.array([1.]), np.array([1.]),
                                 2., 0., 0., sigma)
        actual = np.bincount(grid["item"], minlength=len(center))
        assert np.all(actual <= v4_budget.gaussian_cell_bound(np.full(len(center), sigma)))


def test_correlated_acquisition_bound_and_loose_refinement_use_valid_minimum(tmp_path, monkeypatch):
    # Large precursor occurs under narrow calibration, and vice versa. Combining
    # the separate maxima in refinement is deliberately looser than the first bound.
    formula = np.zeros((1, len(ELEMENTS)), np.int16)
    formula[0, ELEMENT_INDEX["H"]] = 10
    formula[0, ELEMENT_INDEX["O"]] = 2
    store = SimpleNamespace(formula_off=np.array([0, 1]),
                            formula_table=lambda _: (formula, np.array([900.])))
    spectra = SimpleNamespace(precursor_mz=np.array([1000., 100., 1000.]),
                               domain_id=np.array([0, 1, 1]), adduct_id=np.zeros(3, int),
                               adducts=AdductVocab(["[M+H]+"]))
    data = SimpleNamespace(store=store, spectra=spectra, owners=np.array([10, 11]),
                            molecules=np.zeros((2, 4), int), acquisitions=[[0, 1], [2]],
                            manifest={"measurement_reference": {"log_sigma_ppm": np.log([1., 10.]),
                                                                  "log_sigma_abs": np.log(.0001)}})
    monkeypatch.setattr(v4_budget, "TrainingData", lambda *args, **kwargs: data)
    monkeypatch.setattr(v4_budget, "verify_inventory_origin", lambda *args: data.manifest)
    manifest, out = tmp_path / "manifest.json", tmp_path / "inventory.json"
    manifest.write_text("{}")
    report = v4_budget.inventory_atomic_cap(manifest, out, candidate_cap=100, seconds=60.)
    assert report["owners"] == 2 and report["refinement_complete"]
    first = next(row for row in report["worst"] if row["owner"] == 10)
    assert first["refined"] and first["upper"] == first["coarse"]
    assert not report["candidate_cap_certified"]
    resumed = v4_budget.inventory_atomic_cap(manifest, out, candidate_cap=10_000, seconds=60.)
    assert resumed["candidate_cap_certified"]
