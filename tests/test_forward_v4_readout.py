"""Sparse readout collation contracts; no neural inference."""
from types import SimpleNamespace

import numpy as np
import torch

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.forward.data import ITEMS, BatchShape, Collator
from casmi.forward.v4_readout import GridReadoutCollator, grid_shape
from casmi.spectra import AdductVocab


def test_arbitrary_candidates_preserve_item_spec_offsets_and_mass(monkeypatch):
    base = BatchShape(rows=1, row_len=8, mols=3, chunks=1, chunk_len=8, bonds=4,
                      formulas=8, spectra=5, item_rows=6, pairs=8, peaks=8, edges=32)
    shape = grid_shape(base)
    spectra = SimpleNamespace(adducts=AdductVocab(["[M+H]+"]), adduct_id=np.zeros(3, int),
                              precursor_mz=np.array([100., 120., 150.]), domain_id=np.zeros(3, int),
                              peak_off=np.arange(4) * 2,
                              peaks=lambda spec: (np.array([33., 54.]), np.array([1., 4.])))
    def table(index):
        n = 2 if index == 0 else 1
        formula = np.zeros((n, len(ELEMENTS)), np.int16)
        formula[:, ELEMENT_INDEX["C"]] = np.arange(1, n+1)
        formula[:, ELEMENT_INDEX["H"]] = np.arange(4, 4+2*n, 2)
        return formula, np.array([16.0313, 30.0469])[:n]
    store = SimpleNamespace(formula_table=table)
    items = [(SimpleNamespace(store=store, index=0), [0, 1]),
             (SimpleNamespace(store=store, index=1), [2])]
    def base_batch(self, actual):
        assert actual is items
        buffer = np.zeros(self.shape.layout()[1], np.uint8)
        view = self.shape.views(buffer)
        view["row_spec"][:] = [0, 0, 1, 1, 2, 4]
        view["spec_valid"][:3] = True
        view["log_range"][:3] = np.log(spectra.precursor_mz + 2)
        return {"buf": torch.from_numpy(buffer), "n_spectra": 3}
    monkeypatch.setattr(Collator, "__call__", base_batch)
    reference = {"offset_ppm": np.zeros((1, 2)), "log_sigma_ppm": np.log([4.]),
                 "log_sigma_abs": np.log(.0005)}
    output = GridReadoutCollator(spectra, shape, reference)(items)
    view = shape.views(output["buf"].numpy())
    active = view["v4_g_valid"]
    item, dest = view["v4_g_item"][active], view["v4_g_bin"][active]
    np.testing.assert_array_equal(view["row_spec"][item // ITEMS], view["v4_bin_spec"][dest])
    sums = np.bincount(item, weights=view["v4_g_prob"][active], minlength=shape.item_rows*ITEMS)
    np.testing.assert_allclose(sums[sums > 0], 1., atol=1e-7)
    for spec in range(3):
        bins = view["v4_bin_valid"] & (view["v4_bin_spec"] == spec)
        np.testing.assert_allclose(view["v4_bin_weight"][bins].sum(), 1.)
        uniform = view["v4_bin_width"][bins].sum() / (spectra.precursor_mz[spec]+2)
        np.testing.assert_allclose(uniform+view["v4_missing_uniform"][spec], 1., atol=1e-7)
    assert view["v4_support_valid"][:3].all()
    assert view["readout_uncapped"][:3].all()
    np.testing.assert_array_equal(view["readout_stored_count"][:3], [2, 2, 2])
    np.testing.assert_array_equal(view["readout_raw_count"][:3], [2, 2, 2])
