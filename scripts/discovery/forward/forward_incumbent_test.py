"""Small overlap and margin fixtures for the retrospective comparisons."""

import numpy as np
import polars as pl

from scripts.discovery.forward_incumbent import FWD, blend
from scripts.discovery.forward_incumbent_vote import COLS, challenge


def test_blend_keeps_nonoverlap_and_singletons():
    x = pl.DataFrame(
        {
            "owner": [1, 1, 1, 2, 2, 3, 3],
            FWD: [1.0, 3.0, 5.0, None, 4.0, 1.0, 5.0],
            "engine": [3.0, 0.0, None, 6.0, 7.0, 1.0, 1.0],
        }
    )
    actual = blend(x, ["owner"], "engine")[FWD].to_numpy()
    np.testing.assert_allclose(actual, [1.7, 2.3, 5.0, np.nan, 4.0, 1.0, 5.0])


def test_vote_declines_missing_and_disagreeing_heads():
    owner = np.repeat(np.arange(3), 3)
    group = owner.copy()
    key = np.arange(9).astype("S14")
    score = np.tile([3.0, 2.0, 1.0], 3)
    support = np.tile([0.0, 1.2, 2.3], 3)
    evidence = {k: support.copy() for k in (*COLS, FWD, "iso")}
    evidence[COLS[1]][3] = np.nan
    evidence[COLS[2]][7:] *= -1
    evidence["iso"][2] *= -1
    out, counts = challenge(owner, key, key, score, group, np.ones(9, bool), evidence)
    np.testing.assert_array_equal(out["triple"], [1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    np.testing.assert_array_equal(out["confirmed"], [2.0, 3.0, 1.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    assert counts["native"]["first"] == 2
