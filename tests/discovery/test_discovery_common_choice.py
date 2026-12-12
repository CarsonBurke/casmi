import numpy as np
import pytest

from scripts.discovery import choice_model as choice
from scripts.discovery import common_choice as policy


def sample():
    rng = np.random.default_rng(18)
    sizes = np.array([4, 3, 5, 7, 1, 2, 3, 3, 6, 4, 5, 6])
    owner = np.repeat(np.arange(len(sizes)), sizes)
    start = sizes.cumsum() - sizes
    n = len(owner)
    d = rng.normal(size=(n, 16))
    route = rng.integers(0, 3, size=n)
    d[:, 2], d[:, 4] = route == 1, route == 2
    d[-6:, [2, 4]] = 0
    seq_len = rng.integers(2, 120, size=n)
    seq_len[4:7] = seq_len[10] = 0
    tape = {"length": seq_len, "formula": np.zeros((n, 16), dtype=np.int16)}
    tape["formula"][:, 0] = rng.integers(1, 3, size=n)
    tape["formula"][4:7] = 0
    for k in ("native", "free"):
        v = -10 * rng.random(n)
        v[seq_len == 0] = np.nan
        tape[k] = v
    x = {"direct": d, "canonical/native": np.column_stack((d, 0.5 * (seq_len == 0), rng.normal(size=(n, 2))))}
    outside = dict.fromkeys(x, np.column_stack((np.ones(len(start)), rng.normal(size=(len(start), 2)))))
    fallback = np.full(n, np.nan)
    fallback[-6:] = rng.normal(size=6)
    menu = choice.Menu(owner, start, x, outside, fallback)
    fwd = rng.normal(size=n)
    r = rng.normal(size=n)
    return menu, tape, {"ll_fwd": fwd, "delta_ll_E": r, "log_L_E": fwd + r}


def test_contests_reward_support_and_abstain_on_missing():
    h = np.array([[2.0, 3.0, 1.0], [1.0, 2.0, -3.0]])
    measured = np.ones_like(h, dtype=bool)
    same = np.ones((2, 2), dtype=bool)
    b = policy._battles(h, measured, same)
    np.testing.assert_allclose(b[0], -b[1])
    assert np.isclose(b[0, 1], np.tanh(1.0)) and b[0, 0] > b[0, 1]
    h[0, 1] = -4
    assert policy._battles(h, measured, same)[0, 1] == 0
    measured[1, 1] = False
    np.testing.assert_allclose(policy._battles(h, measured, same)[:, 1], b[:, 1])
    assert not policy._battles(h, measured, ~same)[:, 2:].any()


def test_ragged_permutation_invariance_and_holdout():
    m, t, e = sample()
    data = policy.design(m, t, e)
    perm = np.concatenate(
        [np.arange(a, b)[::-1] for a, b in zip(m.start, np.r_[m.start[1:], len(m.owner)], strict=True)]
    )

    def flip(q):
        return {k: v[perm] for k, v in q.items()}

    flipped = policy.design(
        choice.Menu(m.owner, m.start, flip(m.x), m.outside, m.fallback[perm]), flip(t), flip(e)
    )
    for arm in policy.ARMS:
        np.testing.assert_allclose(flipped.x[arm], data.x[arm][perm], atol=1e-12)
    train = np.arange(len(m.start)) < 9
    truth = np.zeros(len(m.owner), bool)
    truth[m.start[:7]] = True
    z, fit = policy.fit_partition(data, train, truth)
    for arm, logits in z.items():
        assert np.isfinite(logits).all() and len(fit[arm]["slopes"]) == data.x[arm].shape[1]
        np.testing.assert_array_equal(logits[-6:], m.fallback[-6:])
    truth[-1] = True
    with pytest.raises(ValueError, match="outside"):
        policy.fit_partition(data, train, truth)


def test_mechanistic_controls_isolate_inputs():
    m, t, e = sample()
    data = policy.design(m, t, e)
    e["delta_ll_E"][1] += 100.0
    e["log_L_E"][1] += 100.0
    alt = policy.design(m, t, e)
    for a in ("anchor", "no_physics"):
        np.testing.assert_array_equal(data.x[a], alt.x[a])
    assert not np.array_equal(data.x["conditional"], alt.x["conditional"])
    np.testing.assert_array_equal(data.x["conditional"][4:], alt.x["conditional"][4:])
    for v in m.x.values():
        v[:, :6] *= 0
    swapped = policy.design(m, t, e)
    for a in ("neutral", "physical"):
        np.testing.assert_array_equal(alt.x[a], swapped.x[a])
    e["ll_fwd"][9] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        policy.design(m, t, e)
