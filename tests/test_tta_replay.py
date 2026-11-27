import numpy as np
import polars as pl
import pytest

from scripts.tta_cal.replay import NULL_OBSERVATION, Patch, adjusted_weights, native_parity


def patch_values():
    scan = np.array([2, 4], dtype=np.int64)
    original = np.array([[22., np.nan], [np.nan, np.nan]], dtype=np.float32)
    ce = original.copy()
    ce[1, 0] = 35.
    constant_ce = ce.copy()
    constant_ce[1, 0] = 29.
    return original, dict(scan=scan, ce=ce, constant_ce=constant_ce,
                          knobs=np.tile(NULL_OBSERVATION, (len(scan), 1)))


def test_patch_preserves_known_ce_and_repeats_physical_scan_slots(tmp_path):
    original, values = patch_values()
    path = tmp_path / "patch.npz"
    np.savez(path, **values)
    patch = Patch.load(path, values["scan"], original)
    np.testing.assert_array_equal(patch.local_index(np.array([4, 2, 4])), [1, 0, 1])
    with pytest.raises(ValueError, match="different physical scan"):
        patch.local_index(np.array([5]))
    with pytest.raises(ValueError, match="exact active physical scan"):
        Patch.load(path, np.array([2, 5]), original)


def test_patch_checks_constant_control_uses_identical_missing_row_support(tmp_path):
    original, values = patch_values()
    path = tmp_path / "patch.npz"
    values["constant_ce"][1, 0] = np.nan
    np.savez(path, **values)
    with pytest.raises(ValueError, match="known metadata or changes"):
        Patch.load(path, values["scan"], original)
    values["constant_ce"][1, 0] = 33.
    values["ce"][0, 0] = 30.
    np.savez(path, **values)
    with pytest.raises(ValueError, match="known metadata or changes"):
        Patch.load(path, values["scan"], original)


def test_gamma_preserves_identity_and_normalizes_only_selected_scans():
    native = np.array([.25, .75, 1., .4, .6], dtype=np.float32)
    off = np.array([0, 2, 3, 5], dtype=np.int64)
    offsets, weights = adjusted_weights(off, native, np.array([0, 2]), np.array([1., 2.]))
    np.testing.assert_array_equal(offsets, [0, 2, 4])
    np.testing.assert_array_equal(weights[:2], native[:2])
    np.testing.assert_allclose(weights[2:], [.16 / .52, .36 / .52])


def test_archive_native_parity_rejects_candidate_and_scan_drift(tmp_path):
    native = pl.DataFrame({
        "panel": ["p", "p"], "bag_id": [1, 1], "qid": [2, 2], "row": [3, 7],
        "ik14": ["a", "b"], "scan_count": [2, 2],
        "forward_v3_ll": [-5., -6.], "mean_explained": [.2, .3],
    })
    path = tmp_path / "native.parquet"
    native.write_parquet(path)
    matching = {"monoisotopic_edges": 14, "edge_overflow": 0}
    control = {"matching": matching}
    assert native_parity(native.reverse(), path, matching, control)["bitwise_equal"]
    with pytest.raises(ValueError, match="candidate, acquisition, or edge"):
        native_parity(native.with_columns(scan_count=pl.lit(3)), path, matching, control)
    with pytest.raises(ValueError, match="archive baseline parity failed"):
        native_parity(native.with_columns(pl.col("forward_v3_ll") + .05), path, matching, control)
