from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import external_prior_inputs as reader
from scripts.discovery import refit_spectra


def test_reject_crossed_formula_and_scan_roles():
    def fixture(owner, scan):
        columns = dict(
            owners=[owner, 300001],
            owner_offsets=[0, 2, 3],
            scan=[scan, 2200000, 2300000],
            indptr=[0, 1, 2],
            indices=[100, 300],
            values=[1.0, 1.0],
        )
        sparse = refit_spectra.Spectra(
            *(np.asarray(columns[k], dtype=v).tobytes() for k, v in refit_spectra.TYPES.items()), "fixture"
        )
        return reader.Supplement(
            sparse,
            np.ones((2, 1152), np.uint8),
            np.ones((2, 96, 16), np.float32),
            np.ones((2, 16), np.int16),
            np.zeros(2, np.int64),
            np.zeros(2, np.int32),
            "fixture",
        )

    x = fixture(300000, 2199999)
    assert reader.validate(x) is x
    with pytest.raises(ValueError):
        reader.validate(fixture(1, 2199999))
    with pytest.raises(ValueError):
        reader.validate(fixture(300000, 2100000))
    with pytest.raises(ValueError):
        reader.validate(replace(x, groups=np.array([0, 1])))
    with pytest.raises(ValueError):
        reader.validate(fixture(300000, 2200000))
