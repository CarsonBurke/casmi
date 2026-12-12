"""Uniform measurement and authoritative assembly retain every requested position."""

import numpy as np
import pytest

from scripts.v35 import provenance as source
from scripts.v35 import provenance_export as export


def test_interleaved_binary_and_multiway_queries_use_one_source_each():
    d = dict(
        start=np.array([0, 4, 6, 10]),
        candidate=np.array([0, 1, 2, 3, 0, 1, 0, 1, 2, 3]),
        scans=np.array([77, 99, 22]),
        rows=np.array([9, 3, 7, 1]),
        original=np.array([1, 2, 0]),
        owner=np.repeat(np.arange(3), [4, 2, 4]),
        off=np.array([0, 2, 3, 4]),
        ion_off=np.r_[0, np.cumsum([1] * 6 + [2] * 4)],
    )
    pos, req = export.plan(d)
    np.testing.assert_array_equal(pos, [9, 3, 7, 1, 8, 2, 6, 0])
    assert np.array_equal(req["rows"], np.repeat([1, 3, 7, 9], 2))
    old_g = np.arange(24).reshape(3, 2, 4)
    old_obs = np.arange(128).reshape(4, 2, 16)
    g = np.full((10, 4), -1)
    obs = np.full((14, 16), -1)
    fresh = {
        "global": np.tile(pos[:, None], (1, 4)),
        "off": req["off"],
        "obs": np.tile(np.repeat(pos, np.diff(req["off"]))[:, None], (1, 16)),
    }
    export.scatter(d, {"global": old_g, "obs": old_obs}, pos, fresh, {"global": g, "obs": obs})
    np.testing.assert_array_equal(g[4:6], old_g[2])
    np.testing.assert_array_equal(obs[4:6], old_obs[3])
    np.testing.assert_array_equal(g[pos, 0], pos)
    np.testing.assert_array_equal(obs[6:, 0], np.repeat([6, 7, 8, 9], 2))


def test_no_cross_role_or_arbitrary_pins():
    for role, sha in (("fit", source.HELD), ("held", source.FIT), ("other", "bad")):
        with pytest.raises(ValueError, match="role"):
            source.load(role, sha)


def test_changes_are_matched_by_role_and_preserve_binary_bytes():
    from scripts.v35.provenance_check import observe

    old = dict(
        start=np.array([0, 4, 8, 12, 16, 18, 20]),
        candidate=np.r_[np.tile(np.arange(4), 4), 4, 5, 4, 5],
        ion_off=np.arange(21),
        obs=np.zeros((20, 16), np.float32),
    )
    old["global"] = np.zeros((20, 4), np.float32)
    old["obs"][:, 0] = 1
    old["obs"][:, 4] = old["obs"][:, 7] = 0.25
    old["obs"][:, 5] = np.log(0.25)
    new = {key: a.copy() for key, a in old.items()}
    new["global"][2, 0] = 0.01
    new["obs"][3, [0, 1, 4, 5, 6]] = [0, 0.5, 0, 0, 1]
    new["obs"][1, 4] = 1e-9
    new["obs"][1, 5] = np.log(1e-9)
    new["obs"][1, 9] = 10.0
    report = observe(old, new)
    assert report["top_sets_changed"] == 1
    assert report["supplemental"]["counts"]["matched_flips"] == 1
    assert report["supplemental"]["counts"]["missing_flips"] == 1
    assert report["supplemental"]["counts"]["posterior_half_flips"] == 1
    assert report["paired"]["counts"]["near_zero_flips"] == 1
    assert report["paired"]["obs"]["shared_weight_residual_change"]["max_abs"] == 0
    assert report["supplemental"]["global"]["ll_fwd"]["changed"] == 1
    new["obs"][-1, 9] = -0.0
    with pytest.raises(ValueError, match="binary ions"):
        observe(old, new)
