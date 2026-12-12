from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.discovery import reference_mounted as program


def clean(off, mz, power, pmz):
    return off, mz, power.astype(np.float32)


def test_fully_screened_scans_and_sparse_train(tmp_path, monkeypatch):
    path = tmp_path / "train.parquet"
    raw = dict(
        ms2_mzs=[[5.0, 6.0], [7.0], [8.0]],
        ms2_normalized_intensities=[[1.0, 0.2], [1.0], [1.0]],
        precursor_mz=[104.0, 102.0, 101.0],
    )
    pq.write_table(pa.table(raw), path)
    index = SimpleNamespace(off=np.array([0, 1, 2, 3, 5]), pmz=np.arange(101.0, 105.0))
    sidecar = SimpleNamespace(
        ordinal=np.array([2, 1, -1, 0]),
        off=np.array([0, 1]),
        mz=np.array([9.0]),
        power=np.array([1.0], np.float32),
    )
    sidecar.digest = program.signatures(
        index.off, np.array([8.0, 7.0, 9.0, 5.0, 6.0]), np.array([1.0, 1.0, 1.0, 1.0, 0.2], np.float32)
    )
    monkeypatch.setattr(program, "WIDTH", 1)
    hydrated = program.hydrate(index, [0, 2, 3], sidecar, path, clean)
    np.testing.assert_array_equal(hydrated.off, [0, 1, 1, 2, 4])
    np.testing.assert_array_equal(hydrated.mz, [8.0, 9.0, 5.0, 6.0])
    np.testing.assert_array_equal(program.hydrate(index, [], sidecar, path, clean).off, np.zeros(5))
    raw["ms2_mzs"][2][0] = 8.01
    pq.write_table(pa.table(raw), path)
    with pytest.raises(ValueError, match="changed mounted measurements"):
        program.hydrate(index, [0, 2, 3], sidecar, path, clean)
    raw["precursor_mz"][2] = 101.01
    pq.write_table(pa.table(raw), path)
    with pytest.raises(ValueError, match="changed mounted precursor"):
        program.hydrate(index, [0], sidecar, path, clean)
