import numpy as np
import polars as pl
import pytest

from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as fit


def example():
    g = np.zeros((5, 2, 4))
    g[:, 0, 0] = [1, -1, 0, 0.1, -0.2]
    off = np.array([0, 2, 4, 4, 5, 7])
    obs = np.zeros((7, 2, 16))
    obs[:, :, 0] = 1
    obs[:, :, 1] = 0.9
    obs[:, :, 2] = 3
    obs[:, :, 4] = 0.001
    obs[:, :, 7] = 0.1
    obs[:, :, 9] = np.log(100.0)
    obs[:, :, 14:] = np.repeat(g[:, :, 1::-1], np.diff(off), axis=0)
    # One true-only weak vote and one rival-only weak vote in scans 0 and 1.
    obs[:3, 1, :7] = 0
    obs[:3, 1, 6] = 1
    obs[:3, 1, 9] = 0
    obs[1, :, 7] = 0
    obs[3, :, 4] = [0.01, 0.03]
    obs[3, :, 9] = np.log(0.1 / obs[3, :, 4])
    obs[4, 0, :7] = 0
    obs[4, 0, 6] = 1
    obs[4, 0, 9] = 0
    return obs, g, off


def test_signed_and_local_even_with_empty_scan():
    a, g, off = example()
    names, x, _ = pc.features(a, g, off)
    assert np.array_equal(x, -pc.features(a[:, ::-1], g[:, ::-1], off)[1])
    assert not x[2].any()
    assert np.array_equal(x[0:1], pc.features(a[:2], g[:1], off[:2])[1])
    assert np.array_equal(x[[0, 2, 3]], fit.extract(a, g, off, np.array([0, 2, 3]), block=1)[1])
    model = pc.train(names, x, np.array([1, -1, 1, 1, -1]), np.ones(5))
    score = pc.score(model, a, g, off)
    np.testing.assert_allclose(score, -pc.score(model, a[:, ::-1], g[:, ::-1], off))
    np.testing.assert_allclose(score[0:1], pc.score(model, a[:2], g[:1], off[:2]))
    assert score[2] == 0


def test_unsupported_and_shared_intensity_never_exchange_roles():
    a, g, off = example()
    names, x, counts = pc.features(a, g, off)
    assert x[0, names.index("conditional.unique.res")] > 0
    assert x[0, names.index("conditional.shared.res")] == 0
    assert x[1, names.index("conditional.shared.res")] > 0
    assert not pc.arm_indices(names, "evidence")[names.index("pooled.res")]
    subset = {k: v[:4] for k, v in counts.items()}
    rate = fit.incidence(subset, np.array([True, False]))
    assert rate["used"] == 3
    assert rate["weak"] == dict(exposed=2, true=1, rival=1, true_share=0.5)
    assert rate["shared"] == 1 and rate["literal"]["true_share"] is None


def test_malformed_axes_and_stale_weights_are_rejected():
    a, g, off = example()
    with pytest.raises(ValueError, match="boundaries"):
        pc.features(a, g, off - 1)
    with pytest.raises(ValueError, match="misaligned"):
        pc.features(a, g[::-1], off)
    with pytest.raises(ValueError, match="support"):
        pc.features(a * 0, g, off)
    a[1, 0, 1] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        pc.features(a, g, off)


def test_no_held_features_in_fit_slice():
    a, g, off = example()
    pairs = pl.DataFrame({"fold": [1, 0]})
    kept, ids = fit.split(pairs, False)
    assert kept["fold"].to_list() == [1] and ids.tolist() == [0, 1]
    a[4:] = np.nan
    assert np.isfinite(fit.extract(a, g, off, ids)[1]).all()
    assert fit.split(pairs, True)[1].tolist() == [2, 3]


def test_half_ties_orientation_and_component_bootstrap():
    from scripts.v33.physical_correction_judge import grade, intervals, measures

    result = measures([1, -1, 0, 1, 1, 0, -1, 1])
    np.testing.assert_allclose(result["single"], [1, 0.25, 0.75, 0])
    np.testing.assert_array_equal(result["both"], [1, 0, 0, 0])
    # Joint cluster recovers the same mean on every resample.
    np.testing.assert_allclose(intervals(np.array([[1.0], [-1.0]]), np.zeros(2), draws=3), [[0, 0]])
    scores = {"conditional": np.array([1.0, 0.0, 0.0, -1.0]), "raw": np.array([-1.0, 0.0, 1.0, 1.0])}
    counts = {"selected": np.ones((4, 2))}
    changes = grade(scores, counts, np.array([0, 0]), np.ones(2, bool))["conditional_minus"]["raw"]
    assert changes["rescue"] == 2 and changes["damage"] == 0.5
    np.testing.assert_allclose(changes["single"], [0.375] * 3)


def test_scale_invariant_decomposition_and_exchange_flips():
    from scripts.v33.physical_correction_response import decompose

    raw = np.array([[2.0, 1.0], [-1.0, 2.0], [0.0, 0.0], [2.0, -1.0]])
    new = np.array([[1.0, -1.0], [1.0, -2.0], [0.0, 0.0], [2.0, 1.0]])
    out = decompose(raw, new)
    assert out["transitions"] == [[0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
    assert out["exchange"] == [[1, 1], [0, 2]]
    assert out["net_directions"] == [[0.0, 2.0], [0.0, 0.0]]
    assert out == decompose(raw * 3, new * 8)
