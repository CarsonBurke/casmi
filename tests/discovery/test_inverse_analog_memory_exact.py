from types import SimpleNamespace

import numpy as np
import pytest

from casmi.inverse import analog_memory_exact as exact
from scripts.discovery.analog_memory_exact import credits, issued


def prepared():
    scans = np.array(
        [
            [41.0, 63.0, 71.0, 205.0],
            [50.0, 63.0, 72.0, 205.0],
            [41.0, 63.0, 71.0, 227.0],
            [41.0, 63.0, 71.0, 205.0],
            [50.0, 65.0, 72.0, 205.0],
        ]
    )
    raw = SimpleNamespace(
        scans=np.arange(5),
        offsets=np.arange(6) * 4,
        mz=scans.ravel(),
        power=np.tile([4.0, 3.0, 4.0, 2.0], 5).astype(np.float32),
        pmz=scans[:, -1],
    )
    return exact.prepare(raw, np.ones(5, bool))


def test_merged_copy_and_source_mask():
    p = prepared()
    # Reference 2 mirrors query 0 only on fragment peaks. It must disappear for both scans.
    src = np.array([0, 0, 1, 0, 1])
    adduct = np.array([0, 0, 1, 0, 0])
    negative = np.zeros(5, bool)
    starts = np.array([0, 2, 5])
    a = exact.compare_source(p, src, adduct, negative, starts, 0, 0, 1)
    assert a[0] == 1 and a[5] == 1 and a[6] == 3
    assert 0 < a[1] < 0.95
    assert a[4] == a[1]
    assert a[3] <= a[1]
    negative[4] = True
    b = exact.compare_source(p, src, adduct, negative, starts, 0, 0, 1)
    assert not b[:5].any()


def test_exact_guard_matches_reference_entropy():
    q = prepared()
    assert exact.compare(q, 0, q, 0) == pytest.approx((1.0, 1.0, 4))
    assert exact.compare(q, 0, q, 2)[1] == pytest.approx(1.0)


def test_reject_unprepared_reference():
    q = prepared()
    q[1][3] = -1
    with pytest.raises(ValueError, match="unprepared"):
        exact.compare(q, 0, q, 3)


def test_same_source_policy_and_conditional_credit():
    qs, held, offsets, _, refs = issued(
        np.array([1, 1, 0]), np.array([0, 2, 3, 5]), np.array([0, 1, 2, 1, 2])
    )
    assert list(qs) == [0, 2] and list(held) == [0, 1] and list(refs) == [0, 1, 2]
    v = np.array([[1.0, 0.8, 0.8, 0.8, 0.8], [1.0, 0.7, 0.7, 0.7, 0.7], [0.0, 0.0, 0.0, 0.0, 0.0]])
    present, count, r = credits(qs, offsets, refs, v)
    assert list(present) == [True, False] and list(count) == [2, 0]
    assert np.all(r[0, 0] == 1.0) and not r[1].any()
    assert r[0, -1].tolist() == [0.75, 0.5]
