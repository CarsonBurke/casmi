"""Preserve the Forward attribution order through the sparse packer."""

import numpy as np

from casmi.forward.serve_scorer import POST_ATTR_CHANNELS
from casmi.v33 import ATTRIB_CHANNEL_NAMES, ATTRIB_DIM, ScanPeaks, build_bilateral_peak_grid


def test_packer_attribution_contract():
    assert ATTRIB_DIM == 6
    assert (
        ATTRIB_CHANNEL_NAMES
        == POST_ATTR_CHANNELS
        == ("p_ll_norm", "p_int_resid", "p_post_h2o", "p_post_nl64", "p_post_cuts", "p_post_ent")
    )
    # Distinct sentinels make an accidental reordering at either boundary visible.
    observed = np.array([[[0.1, -2, 0.3, 0.4, 0.5, 0.6]], [[0.8, -7, 0.6, 0.5, 0.4, 0.3]]], dtype=np.float32)
    sparse = np.array([[[0, 0, 1, 0, 0.3, 0]], [[0, 0, 0, 1, 0.7, 0]]], dtype=np.float32)
    x = np.ones((2, 1), dtype=np.float32)
    scan = ScanPeaks(
        mz=np.array([80.0]),
        intensity=np.ones(1),
        precursor_mz=300,
        obs_peak_ll=x,
        obs_peak_explained=x,
        obs_peak_llr=x,
        obs_peak_matched=x,
        obs_p_pred=x,
        obs_attrib=observed,
        pred_bin_mz=np.array([120.0]),
        pred_p_pred=np.array([[0.025], [0.20]]),
        pred_attrib=sparse,
    )
    grid = build_bilateral_peak_grid([scan], ll_fwd=np.zeros(2))
    np.testing.assert_allclose(grid["attrib"][:, ~grid["peak_is_absent"]], observed)
    np.testing.assert_allclose(grid["attrib"][:, grid["peak_is_absent"]], sparse)
