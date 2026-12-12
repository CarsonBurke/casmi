from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v33 import physical_correction as pc
from scripts.v33 import response_coverage as cov
from scripts.v33 import response_coverage_fit as cf


def test_rank_and_presence_selectors_with_duplicate_ties_and_empty_scan():
    sp = SimpleNamespace(
        off=np.array([0, 53, 53, 54]),
        mz=np.r_[1.0, np.full(51, 20.0), 98.5, 10.0],
        w=np.r_[1.0, np.ones(50), 0.0, 2.0, 0.8],
        precursor_mz=np.full(3, 100.0),
    )
    ids, off, slots = np.array([2, 1, 0]), np.array([0, 1, 1, 49]), np.r_[0, np.arange(1, 49)]
    full, local, code, _, w = cov.partition(sp, ids, off, slots)
    np.testing.assert_array_equal(full, [0, 1, 1, 54])
    np.testing.assert_array_equal(local, np.r_[0, np.arange(53)])
    np.testing.assert_array_equal(code, np.r_[0, 2, np.zeros(48), 1, 1, 2, 2])
    report = cov.describe(full, code, w, np.array([1, 2]))
    assert report["fraction"] == 0.5
    assert report["missing_weight"] == 2 / 50
    slots[1] = 0
    with pytest.raises(ValueError, match="selected"):
        cov.partition(sp, ids, off, slots)


def fixture():
    full = np.array([0, 4, 4, 6, 7, 9])
    code = np.array([1, 0, 2, 0, 2, 1, 0, 0, 1], np.uint8)
    off = np.r_[0, np.cumsum(code == 0)][full]
    g = np.arange(40, dtype=np.float32).reshape(5, 2, 4)
    obs = np.zeros((9, 2, 16), np.float32)
    obs[:, :, 0] = 1
    obs[:, :, 1] = 0.9
    obs[:, :, 2] = 3
    obs[:, :, 4] = 0.01
    obs[:, :, 7] = np.arange(1, 10)[:, None] / 10
    obs[:, :, 9] = np.arange(18).reshape(9, 2) / 10
    obs[0, 1, :7] = 0
    obs[0, 1, 6] = 1
    obs[:, :, 14:] = np.repeat(g[:, :, 1::-1], np.diff(full), axis=0)
    return cf.Projection(obs[code == 0], g, off, obs[code != 0, :, :14], full, code), obs


def test_interleaved_reconstruction_in_arbitrary_scan_order():
    data, obs = fixture()
    data.check()
    ids = np.array([2, 1, 0, 3, 3])
    restored, g, bounds, code = data.take(ids)
    selection = np.array([4, 5, 0, 1, 2, 3, 6, 6])
    np.testing.assert_array_equal(restored, obs[selection])
    np.testing.assert_array_equal(g, data.g[ids])
    np.testing.assert_array_equal(bounds, [0, 2, 2, 6, 7, 8])
    np.testing.assert_array_equal(code, data.code[selection])
    data.code[[0, 6]] = data.code[[6, 0]]
    with pytest.raises(ValueError, match="shifted"):
        data.check()


def test_held_poison_and_signed_nested_features():
    data, obs = fixture()
    ids = np.array([0, 1, 2, 3])
    data.baseline[-1] = data.extra[-1, 0, 0] = np.nan
    arms, counts, _ = cf.extract(data, ids, block=1)
    assert counts["tail"]["positive"][0].tolist() == [1, 0]
    assert counts["outside"]["selected"][:, 0].sum() == 2
    expected = pc.features(obs[:7], data.g[ids], data.full[:5])[1]
    np.testing.assert_array_equal(arms["packed"][1], expected)
    assert np.array_equal(arms["eligible"][1][-1], arms["base"][1][-1])
    names, nested = arms["nested"]
    assert nested.shape[1] == len(names) and len(set(names)) == len(names)
    assert not nested[-1, len(arms["base"][0]) :].any()
    flipped = replace(data, g=data.g[:, ::-1], baseline=data.baseline[:, ::-1], extra=data.extra[:, ::-1])
    reversed_arms = cf.extract(flipped, ids, block=4)[0]
    for name, (_, x) in arms.items():
        np.testing.assert_array_equal(x, -reversed_arms[name][1])
    with pytest.raises(ValueError, match="nonfinite"):
        cf.extract(data, np.array([4]))


def test_replay_must_agree_on_existing_ions_and_global_channels():
    data, obs = fixture()
    assert cov.validate(obs, data.g, data.code, data.baseline, data.g)["obs_drift"] == [0, 0.0]
    with pytest.raises(ValueError, match="Forward"):
        cov.validate(obs, data.g + 1, data.code, data.baseline, data.g)
    obs[1, 0, 0] = 0
    with pytest.raises(ValueError, match="support"):
        cov.validate(obs, data.g, data.code, data.baseline, data.g)


def test_grader_counts_tie_rescue_damage_and_components():
    from scripts.v33.response_coverage_judge import grade

    base = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, 0.0]])
    new = np.array([[1.0, -1.0], [1.0, 1.0], [1.0, -1.0]])
    report = grade(dict(base=base, eligible=new), np.array([0, 0, 0]), np.ones(3, bool))
    delta = report["minus_48"]["eligible"]
    assert delta["rescue"] == 2.5
    assert delta["damage"] == 1
    assert report["components"] == 1
    np.testing.assert_allclose(delta["single"], [0.25] * 3)
    assert delta["transitions"]["transitions"][1][0] == 1


def test_shared_intensity_decomposition_preserves_clipped_margin():
    from scripts.v33 import response_coverage_attribution as attr
    from scripts.v33 import response_coverage_normalization as norm

    data, _ = fixture()
    obs, g, bounds, code = data.take(np.array([0, 1, 2, 3]))
    selectors = cf.subsets(obs, g, bounds, code)
    names, old, _ = pc.features(*next(selectors)[1])
    _, args = next(selectors)
    expanded = pc.features(*args)[1]
    model = pc.train(names, old, np.array([1.0, -1.0, 1.0, -1.0]), np.ones(4))
    model["scale"] = [x / 10 for x in model["scale"]]
    parts = norm.split(model, *args, code[code <= 1])
    np.testing.assert_allclose(parts[[1, 3]], 0.0, atol=1e-12)
    changed = attr.terms(model, names, expanded) - attr.terms(model, names, old)
    cols = np.asarray(names)[pc.arm_indices(names, "conditional")]
    shared = [attr.category(k) == "shared.uniform.conditional" for k in cols]
    np.testing.assert_allclose(parts.sum(1), changed[:, shared].sum(1), atol=1e-12)
