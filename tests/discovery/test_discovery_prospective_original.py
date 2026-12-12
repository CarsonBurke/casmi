import numpy as np
import pyarrow as pa
import pytest

from scripts.discovery import prospective_b4_original as guard


def spectra(rows):
    owners, mass, mode, mz = zip(*rows, strict=True)
    flat = np.concatenate(mz).astype(np.float64)
    peaks = guard.obs.Peaks(
        np.array(mass, float),
        np.array(mode, np.int8),
        np.r_[0, np.cumsum(list(map(len, mz)))],
        flat,
        np.ones(len(flat), np.float32),
    )
    return guard.source(peaks, np.array(owners, np.int64))


@pytest.mark.slow(reason="CPU Numba bidirectional verification")
def test_complete_directions_and_ambiguous_new_edges():
    a = np.arange(8) + 20
    b = np.arange(9) + 20
    known = spectra([(0, 300, 1, a), (1, 250, -1, b), (2, 200, 1, a), (3, 500, 1, [77]), (4, 250, 1, a)])
    extra = spectra(
        [
            (5, 300.01, 1, b),  # longer original
            (6, 250.01, -1, a),  # shorter original
            (2, 200.01, 1, b),  # self
            (7, 501.5, 1, [77]),  # short equal
            (8, 550, 1, b),
            (9, 550.01, 1, a),  # two originals
            (10, 600, -1, b),
            (12, 600.01, -1, a),  # shorter unindexed
            (11, 650, 1, a),
            (12, 650.01, 1, b),  # longer unindexed
        ]
    )
    mask = np.zeros(12, bool)
    mask[0] = True
    veto, _ = guard.screen(known, extra, mask, validate_all=True)
    assert set(np.flatnonzero(veto | mask)) == {0, 1, 3, 5, 6, 7, 8, 9, 10, 11}


def test_projection_does_not_lose_previously_suppressed_ion():
    x = pa.array([[12.0, 13.0, 501.0], [70.0, 71.0], [10.0, 12.0, 801.0], [20.0, 21.0]])
    y = pa.array([[1.0, 1.0, 5.0], [1.0, -1.0], [1.0, 2.0, 3.0], [1.0, 2.0]])
    batch = pa.record_batch([x, y], names=["x", "y"])
    views = list(
        guard.projections(
            batch, np.array([0, 1, -1, 2]), np.array([2, 1, 2]), np.ones(4) * 300, np.array([1, 1, -1, -1])
        )
    )
    assert len(views) == 3
    assert views[0][1].tolist() == [0]
    assert views[0][2].mz.tolist() == [12.0, 13.0, 501.0]
    assert views[1][2].mz.tolist() == [10.0, 12.0]
    assert views[2][2].mz.tolist() == [10.0, 12.0, 801.0]
