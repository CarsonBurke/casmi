import numpy as np
import polars as pl
import pytest

from casmi.e2s.kpack import PackedSpectra
from casmi.forward.data import N_PEAK_FEATURES
from casmi.spectra import SpectrumStore
from scripts.forward_v3.peak_features import PeakFeatureSidecar, build, scan_features


def test_native_peak_sidecar_selects_and_binds_physical_scans(tmp_path):
    raw_path, packed_path, out = (tmp_path / x for x in ("raw", "pack", "sidecar"))
    raw_path.mkdir()
    (raw_path / "adducts.txt").write_text("[M+H]+")
    for key, values in {
        "mz": np.array([32., 33.00335483507, 48., 52., 58., 74., 81., 82.00335483507, 94., 99.]),
        "intensity": np.array([3, 1, 3, 2, 4, 3, 1, 3, 1, 2], np.float32),
        "peak_off": np.array([0, 5, 6, 10], np.int64),
        "ce": np.full((3, 6), np.nan, np.float32),
    }.items():
        np.save(raw_path / f"{key}.npy", values)
    pl.DataFrame({"mol_id": [0, 1, 2], "precursor_mz": [100., 110., 120.], "adduct_id": [0, 0, 0],
                  "lib_id": [0, 0, 0], "domain_id": [0, 0, 0], "high_res": [True, True, True]}).write_parquet(
        raw_path / "meta.parquet",
    )
    raw = SpectrumStore(raw_path)
    pack = PackedSpectra.build(raw, max_peaks=4, features=True)
    pack.save(packed_path)
    assert np.array_equal(scan_features(raw, pack, 0), pack.feat[:4])

    build(raw_path, packed_path, np.array([2, 0]), {}, out)
    sidecar = PeakFeatureSidecar.open(out, packed_path)
    buffer = np.full((9, N_PEAK_FEATURES), -1, np.float32)
    sidecar.copy(buffer, np.array([0, 2]), counts=np.array([4, 4]))
    assert np.array_equal(buffer[:8], pack.feat[np.r_[0:4, 5:9]])
    assert (buffer[8:] == -1).all()
    with pytest.raises(ValueError, match="counts disagree"):
        sidecar.copy(buffer, np.array([1]))
    with pytest.raises(ValueError, match="ascending distinct"):
        sidecar.copy(buffer, np.array([2, 0]))

    np.save(packed_path / "w.npy", np.zeros_like(pack.w))
    with pytest.raises(ValueError, match="outside the sealed"):
        PeakFeatureSidecar.open(out, packed_path)
