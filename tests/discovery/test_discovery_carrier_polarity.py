import numpy as np
import polars as pl
import pytest

from casmi import chem
from scripts.discovery import carrier_polarity as sign


def test_conflicting_report_preserves_carrier_observation_and_ambiguous_alternatives():
    mode = pl.Series(["positive", "negative", "negative", "positive"])
    carrier = pl.Series(["[M-H]-", "[M+H]+", "[M-H]-", "[M]-"])
    assert sign.mismatch(mode, carrier).tolist() == [True, True, False, True]
    neutral = np.array([150.0, 150.0, 250.0, 400.0])
    measured = np.array([chem.parse_adduct(k).ion_mz(m) for k, m in zip(carrier, neutral, strict=True)])
    measured[1] = measured[0]
    measured[2] += 3.0
    opts = {"[M+H]+", "[M-H]-", "[M]+", "[M]-"}
    direct, other = sign.support(neutral, mode.to_numpy(), measured, carrier.to_numpy(), opts)
    assert direct.tolist() == [True, False, False, True]
    assert other.tolist() == [False, True, False, True]


def test_unregistered_mode_fails_closed():
    with pytest.raises(ValueError, match="unresolved polarity"):
        sign.mismatch(pl.Series(["other"]), pl.Series(["[M+H]+"]))
