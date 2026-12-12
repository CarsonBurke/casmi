import numpy as np
import pytest

from scripts.discovery import deployment_recordings as recordings


def fixture():
    a = np.arange(8.0) + 95.025
    b = a.copy()
    b[1] = b[0] + 0.0005
    d = a + 0.0008
    # Only b contained in a. Last alphabetic donor links through the owner axis.
    masses = [a, b, np.r_[a, 157.0], d, a[0:2], a[0:2], a[0:2], a[0:2], a[0:2]]
    pmz = np.array([202.0, 202.0, 202.0, 202.0, 258.0, 259.5, 261.5, 258.0, 258.0])
    mode = np.array([1] * 8 + [-1], np.int8)
    mol = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], np.uint32)
    offsets = np.r_[np.int64(0), np.cumsum(list(map(len, masses)), dtype=np.int64)]
    mz = np.concatenate(masses)
    y = np.ones(len(mz), np.float32)
    y[offsets[7]] = 10
    return mol, pmz, mode, (offsets, mz, y)


@pytest.mark.slow(reason="Native occupancy and exact containment compilation")
def test_directed_polarity_rounding_short_and_long():
    owners, pmz, mode, spans = fixture()
    recordings.verify(spans, owners, 9, np.diff(spans[0]), pmz, mode)
    result, _ = recordings.close(owners, pmz, mode, spans, 9)
    assert result.tolist() == [0, 0, 0, 0, 4, 4, 6, 7, 8]
    mode[8] = 1
    owners[8] = 0
    result, _ = recordings.close(owners, pmz, mode, spans, 9)
    assert result.tolist() == [0, 0, 0, 0, 0, 0, 6, 7, 8]


def test_reject_non_native_axes():
    owners, pmz, mode, spans = fixture()
    lengths = np.diff(spans[0])
    with pytest.raises(ValueError):
        recordings.verify(spans, owners, 8, lengths, pmz, mode)
    spans[2][0] = np.nan
    with pytest.raises(ValueError):
        recordings.verify(spans, owners, 9, lengths, pmz, mode)
