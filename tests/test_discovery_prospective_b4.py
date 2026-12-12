import numpy as np
import pytest

from scripts.discovery import prospective_b4_guard as guard
from scripts.discovery import prospective_physical_guard as obs


def test_union_requires_recursive_contact_across_sources():
    chem = np.array([1, 1, 2, 3, 3, 5, 6])
    recording = np.array([0, 1, 1, 1, 4, 4, 6])
    ids = guard.combined(chem, recording)
    assert np.array_equal(ids == ids[0], [True] * 6 + [False])


def pack(rows):
    pmz, pol, mz, power = zip(*rows, strict=True)
    return obs.verify(
        obs.Peaks(
            np.array(pmz, float),
            np.array(pol, np.int8),
            np.r_[0, np.cumsum(list(map(len, mz)))],
            np.concatenate(mz).astype(float),
            np.concatenate(power).astype(np.float32),
        )
    )


@pytest.mark.slow(reason="Numba compiles the independent two-store recording contact kernel")
def test_unbiased_all_hits_and_exact_rare_subset():
    a = np.arange(10) + 100.0
    w = np.arange(10) + 1.0
    short = np.arange(1, 9)
    common = (301, 1, a, w)
    q = pack([common, (401, 1, [10], [1]), (600, 0, [22, 23], [1, 1])])
    donor = pack(
        [
            common,
            (301.02, 1, a[short], np.ones(8)),
            (301.1, 1, a[short], np.ones(8)),
            (301, -1, a, w),
            (301 + obs.shifts(1)[1], 1, a, w),
            (402.5, 1, [10], [1]),
            (402.51, 1, [10], [1]),
            (601, -1, [22, 23], [1, 1]),
        ]
    )
    out = np.zeros(len(donor.pmz), np.uint8)
    proof = guard.probe(q, donor, guard.make_index(donor, None), out)
    assert proof["hits"] >= 5
    assert (out & 1).tolist() == [1, 1, 0, 0, 0, 1, 0, 1]
    assert out[4] == 2


@pytest.mark.slow(reason="Numba parity at bitmap word and tile boundaries")
def test_cross_tile():
    q = pack([(120, 1, [15, 16], [1, 1])])
    r = pack([(120, 1, [15, 16] if i % 64 == 0 else [17, 18], [1, 1]) for i in range(4101)])
    out = np.zeros(len(r.pmz), np.uint8)
    guard.probe(q, r, guard.make_index(r, None), out)
    assert np.array_equal(out != 0, np.arange(len(out)) % 64 == 0)


def test_both_native_and_clipped_views():
    import pyarrow as pa

    mz = pa.array([[10.0, 19.0, 700.0], [13.0, 14.0]])
    y = pa.array([[1.0, 2.0, 5.0], [1.0, 1.0]])
    peaks = pa.record_batch([mz, y], names=["a", "b"])
    pmz = np.array([100.0, 175.0])
    mode = np.array([-1, 1], np.int8)
    (flag, clean), (additional, raw) = guard.raw_views(peaks, pmz, mode)
    assert not flag and additional and np.allclose(clean.mz, [10, 19, 13, 14])
    assert np.allclose(raw.mz, [10, 19, 700]) and raw.mode.tolist() == [-1]
