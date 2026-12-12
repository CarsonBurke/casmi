from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import regate_supplement as job


def test_raw_overlay_distinct_physical_pairs():
    def virtual(drawing, position, active):
        return SimpleNamespace(
            source=SimpleNamespace(index=np.array(drawing, np.int32)),
            position=np.array(position, np.int32),
            index=np.array(active, np.int32),
        )

    old = virtual(
        [[7, 5, 1], [8, 4, 0]], [[0, 2, -1], [1, -1, -1], [3, 4, -1]], [[7, 1, 0], [5, 0, 0], [8, 4, 0]]
    )
    full = virtual([[9, 6, 2], [8, 7, 0]], [[0, 1, 2], [3, 4, -1]], [[9, 6, 2], [8, 7, 0]])
    take = np.array([[False, True, True], [False, True, False]])
    layout, rows, selected, source, pos, idx = job.join_positions(old, full, take)
    np.testing.assert_array_equal(layout, [[7, 5, 1, 0, 6, 2], [8, 4, 0, 0, 7, 0]])
    np.testing.assert_array_equal(pos[:3], [[0, 2, -1], [1, -1, -1], [6, 7, -1]])
    np.testing.assert_array_equal(source, [1, 2, 4])
    np.testing.assert_array_equal(idx[3:], [[0, 6, 2], [0, 7, 0]])
    assert rows.all()
    first = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2], np.int32)
    second = np.array([0, 1, 2, 3, 4, 6, 6], np.int32)
    hits = (first, np.array([20, 10]), np.array([1, 0]))
    extra = (second, np.arange(6), np.arange(12, 18))
    off, h, z = job.append_hits(hits, extra, selected, source)
    np.testing.assert_array_equal(off[10:], [2, 3, 4, 4, 6, 6])
    np.testing.assert_array_equal(h, [20, 10, 1, 2, 4, 5])
    np.testing.assert_array_equal(z, [1, 0, 13, 14, 16, 17])
    take[1, 0] = True
    with pytest.raises(ValueError, match="duplicate"):
        job.join_positions(old, full, take)


def test_old_full_requests_union():
    lookup = {
        "mixed": {"products": np.array([[1, -7, -4], [-4, 0, -1]])},
        "balanced": {"products": np.array([[-7, 1, -5], [9, -3, -6]])},
    }
    np.testing.assert_array_equal(job.additional(lookup), [[True, False, True], [False, True, False]])
    lookup["mixed"]["products"][0, 0] = -8
    with pytest.raises(ValueError):
        job.additional(lookup)


def test_recompute_original_calibration_without_reusing_old_response():
    from scripts.discovery import regate_supplement_prices as pricing

    groups = np.array([[1, 2, 2, 1, -1], [1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]])
    native = np.where(groups >= 0, np.arange(15, dtype=np.float32).reshape(3, 5), 0)
    menu = SimpleNamespace(
        groups=groups, valid=groups >= 0, native=native, scores=native.astype(float) * 0.31
    )
    m = pricing.prior.menu(menu)
    values = {"scalar": native * 0.11, "dual": native * (-0.2)}
    ref = [0.54, 0.38, 0.0]
    out, proof = pricing.compare(m, values, {"scalar": ref, "dual": [0.5, 0.5, 0]}, ref)
    np.testing.assert_array_equal(out["supplement"], out["supplement_fit"])
    assert not np.array_equal(out["dual"], out["dual_fit"])
    for label, key in zip(pricing.NEW, job.MODELS, strict=True):
        np.testing.assert_array_equal(out[label + "_off"], m.scores + values[key])
        assert not out[label][~m.valid].any()
    assert all(z["formula_error"] < 1e-10 for z in proof["checks"].values())
    assert pricing.PRIMARY in {" - ".join(pair) for pair in pricing.families()}
