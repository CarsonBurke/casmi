import numpy as np
import pytest
from scipy.special import expit

from scripts.discovery import common_choice
from scripts.discovery import rank_objective as obj


def independent(scores, t):
    odds = expit(np.delete(scores, t) - scores[t])
    p = np.array([1.0])
    for win in odds:
        p = np.convolve(p, [1.0 - win, win])
    return np.sum(p[:25] / np.arange(1, min(len(p), 25) + 1))


def test_gradient_cutoff_and_offsets():
    z = np.linspace(-3, 4, 51)
    cut = np.array([0, 1, 10, 51])
    y = np.array([0, 5, 25])
    val, grad = obj._discount(z, cut, y)
    expected = sum(independent(z[i:j], t - i) for i, j, t in zip(cut[:-1], cut[1:], y, strict=True))
    np.testing.assert_allclose(val, expected, rtol=1.0e-12)
    for a, b in zip(cut[:-1], cut[1:], strict=True):
        np.testing.assert_allclose(grad[a:b].sum(), 0.0, atol=1e-13)
    for i in range(len(z)):
        h = np.zeros_like(z)
        h[i] = 1.0e-5
        numeric = (obj._discount(z + h, cut, y)[0] - obj._discount(z - h, cut, y)[0]) / (2.0e-5)
        np.testing.assert_allclose(numeric, grad[i], atol=4.0e-10)


def test_discount_limit_and_two_way_scale():
    z = np.zeros(2)
    value, g = obj._discount(z, np.array([0, 2]), np.array([1]))
    assert value == 0.75
    np.testing.assert_array_equal(4 * g, [-0.5, 0.5])
    # Rank 25 is priced. Rank 26 is outside the paid list.
    for n in (25, 26):
        z = np.full(n, 1000.0)
        z[0] = -1000
        value, g = obj._discount(z, np.array([0, n]), np.array([0]))
        assert value == (1 / 25 if n == 25 else 0.0)
        assert not g.any()


def fixture():
    owner = np.repeat(np.arange(9), 4)
    start = np.arange(0, len(owner), 4)
    rng = np.random.default_rng(252)
    vals = rng.normal(size=(len(owner), 16))
    vals[:, 2] = np.tile([0.0, 0.0, 1.0, 0.0], 9)
    vals[:, 4] = np.tile([1.0, 0.0, 0.0, 0.0], 9)
    vals[:, 0:2] = np.minimum(vals[:, 0:2], 0.0)
    out = rng.normal(size=(9, 3))
    out[:, 0] = 1
    fallback = np.full(len(owner), np.nan)
    fallback[-4:] = np.arange(4)
    variants = {
        "direct": vals,
        "canonical/native": np.column_stack((vals, np.zeros(len(owner)), rng.normal(size=(len(owner), 2)))),
    }
    menu = common_choice.choice_model.Menu(owner, start, variants, {"direct": out}, fallback)
    tape = {
        "native": rng.normal(size=len(owner)),
        "free": rng.normal(size=len(owner)),
        "length": np.full(len(owner), 8),
        "formula": np.ones((len(owner), 16), dtype=np.int16),
    }
    anchor = rng.normal(size=len(owner))
    r = rng.normal(size=len(owner))
    e = {"ll_fwd": anchor, "log_L_E": anchor + r, "delta_ll_E": r}
    neutral = {"ll_fwd": anchor, "log_L_E": anchor, "delta_ll_E": np.zeros_like(r)}
    ions = rng.normal(size=(len(owner), 2))
    return menu, tape, e, neutral, ions, ("wide", "narrow")


def test_reference_and_paired_ablations():
    args = fixture()
    data = obj.build(*args)
    train = np.arange(9) < 7
    y = np.zeros(36, dtype=bool)
    y[[1, 7, 8, 14, 19, 26]] = True
    z, info = obj.fit_partition(data, train, y)
    old = common_choice.design(*args[:3])
    prior, weights = common_choice.fit_partition(old, train, y)
    assert len({*obj.PAIRS}) == 20
    assert set(z) == set(obj.ARMS)
    np.testing.assert_array_equal(z["conditional"], prior["conditional"])
    assert info["conditional"] == weights["conditional"]
    for name, v in z.items():
        assert np.isfinite(v).all()
        np.testing.assert_array_equal(v[-4:], np.arange(4))
        if name.endswith(("rr", "retained")):
            assert data.x[name] is data.x["full" if name.startswith("full") else "conditional"]
    assert not data.x["unpriced"][:, [2, 4]].any()
    assert not data.x["unranked"][:, [0, 1, 3, 5]].any()
    assert data.x["full"][:, [2, 4]].any()
    y[-1] = True
    with pytest.raises(ValueError, match="outcome"):
        obj.fit_partition(data, train, y)


def test_unrepresented_answers_do_not_affect_retained_or_utility_fit():
    args = fixture()
    data = obj.build(*args)
    y = np.zeros(36, dtype=bool)
    y[[1, 7, 8, 14, 19]] = True
    a, _ = obj.fit_partition(data, np.arange(9) < 5, y)
    b, _ = obj.fit_partition(data, np.arange(9) < 8, y)
    for k in ("retained", "rr", "full_retained", "full_rr"):
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.allclose(a["conditional"], b["conditional"])
