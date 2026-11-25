import numpy as np
import polars as pl
import pytest

from casmi.chem import MONOISOTOPIC
from scripts.iso_rag import topology_wide_peaks as wide


def _input(tmp_path):
    class Source:
        parent = {"width": 25}

        def store(self, role, field):
            return tmp_path / role / field

        def array(self, field):
            return {"scan_keys": np.array([[7, 0], [7, 1]]), "scan_sizes": np.array([4, 4])}[field]

    source = Source()
    precursor = np.array([102., 120.])
    for role in ("packed", "query_store", "reference_store"):
        (tmp_path / role).mkdir()

    packed = {
        "mz": np.array([10., 24., 30., 102., 10., 24., 30., 120.]),
        "w": np.ones(8, np.float32), "off": np.array([0, 4, 8]),
        "kept": np.array([True, True]), "adduct_id": np.array([1, 0]),
        "precursor_mz": precursor, "charge": np.ones(2, np.int64), "carrier_mass": np.full(2, np.nan),
    }
    for field, value in packed.items():
        np.save(source.store("packed", f"{field}.npy"), value)
    source.store("query_store", "adducts.txt").write_text("[M+H]+\n[M-H2O+H]+")
    source.store("reference_store", "adducts.txt").write_text("[M+H]+\n[M+Na]+")
    for field, value in {
        "mz": np.array([10., 16., 30., 10., 16., 30.]),
        "intensity": np.ones(6, np.float32), "peak_off": np.array([0, 3, 6]),
    }.items():
        np.save(source.store("reference_store", f"{field}.npy"), value)
    sodium_difference = MONOISOTOPIC["Na"] - MONOISOTOPIC["H"]
    reference = pl.DataFrame({"adduct_id": [0, 1], "precursor_mz": [106., 106. + sodium_difference]})
    bags = pl.DataFrame({"bag_id": [7], "spectra": [[1, 0]]})
    slots = pl.DataFrame({"bag_id": [7, 7, 7], "rank": [24, 0, 0], "lib_row": [1, 0, 0]})
    return source, slots, bags, reference


def test_wide_peaks_use_native_positions_and_certify_proton_sodium_shift(tmp_path):
    source, slots, bags, reference = _input(tmp_path)
    keys, values = wide.pack_wide_peaks(source, slots, bags, reference)
    np.testing.assert_array_equal(keys, [
        [7, 0, 0, 0], [7, 0, 0, 24], [7, 0, 2, 0], [7, 0, 2, 24],
        [7, 1, 0, 0], [7, 1, 0, 24], [7, 1, 1, 0], [7, 1, 1, 24],
    ])
    # The first scan has different adduct water-loss counts and only direct
    # evidence. The second has a supported +14 Da shift and an ambiguous ion 2.
    np.testing.assert_allclose(values[:6], np.tile([1 / 3, 0., 0.], (6, 1)), rtol=1e-6)
    np.testing.assert_allclose(values[6:], [[0., 1 / 3, 14.], [0., 1 / 3, 14.]], rtol=1e-6)
    assert keys.dtype == np.dtype("int64") and values.dtype == np.dtype("float32")


def test_wide_peaks_refuse_ambiguous_slots_foreign_scans_and_unbounded_work(tmp_path, monkeypatch):
    source, slots, bags, reference = _input(tmp_path)
    bad_slot = pl.concat([slots, pl.DataFrame({"bag_id": [7], "rank": [24], "lib_row": [0]})])
    with pytest.raises(ValueError, match="one physical admitted reference"):
        wide.pack_wide_peaks(source, bad_slot, bags, reference)
    with pytest.raises(ValueError, match="unique signed query scans"):
        wide.pack_wide_peaks(source, slots, pl.DataFrame({"bag_id": [7], "spectra": [[0, 0]]}), reference)
    with pytest.raises(ValueError, match="outside the packed store"):
        wide.pack_wide_peaks(source, slots, pl.DataFrame({"bag_id": [7], "spectra": [[2]]}), reference)
    monkeypatch.setattr(wide, "MAX_SCAN_PAIRS", 3)
    with pytest.raises(ValueError, match="scan-pair budget"):
        wide.pack_wide_peaks(source, slots, bags, reference)
