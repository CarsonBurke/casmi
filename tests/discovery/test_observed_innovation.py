from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from casmi.inverse import conditional_innovation as training
from scripts.discovery import observed_innovation_prices as x


def sample():
    rng = np.random.default_rng(108)
    g = np.array([[3, 2, 3, -1, 3, 2], [3, 2, 7, -1, 3, -1], [-1] * 6], dtype=np.int32)
    ok = g >= 0
    m = SimpleNamespace(
        groups=g, valid=ok, scores=ok * rng.normal(size=g.shape), weighted=ok * rng.normal(size=g.shape)
    )
    vals = {arm: (rng.normal(size=g.shape) * ok).astype(np.float32) for arm in x.ARMS}
    vals["conditional"][0, 2] = vals["conditional"][0, 0]
    calibration = {
        "angular": x.ZERO,
        "half": x.HALF,
        "scalar": (0.6, 0.2, 0.0),
        "conditional": (0.7, 0.3, 1.0),
    }
    doc = dict(reports={arm: dict(calibration=list(b)) for arm, b in calibration.items()})
    return m, vals, doc


def analytic(m, d, t):
    a, b, s = t
    answer = np.zeros_like(d, dtype=float)
    for owner in range(len(m.valid)):
        for group in np.unique(m.groups[owner, m.valid[owner]]):
            positions = np.flatnonzero(m.groups[owner] == group)
            native = m.weighted[owner, positions]
            prior = m.scores[owner, positions]
            observed = d[owner, positions].astype(float)
            local = prior + observed
            if s:
                for j in range(len(local)):
                    window = -0.5 * ((observed[j] - observed) / s) ** 2
                    local[j] -= a * (logsumexp(prior + window) - logsumexp(prior - native + window))
            else:
                local -= a * native
            answer[owner, positions] = local - logsumexp(local) + logsumexp(prior + observed - b * native)
    return answer


def test_post_restore_only_and_training_equivalence():
    m, vals, doc = sample()
    c = x.constants(doc)
    out, audit = x.decide(m, vals, c)
    for arm in x.ARMS:
        expected = analytic(m, vals[arm], c[arm])
        np.testing.assert_allclose(out[arm], expected, rtol=0, atol=1e-12)
        raw = torch.as_tensor(m.scores)
        args = (
            raw,
            torch.as_tensor(m.weighted),
            torch.as_tensor(vals[arm], dtype=torch.double),
            torch.as_tensor(m.groups),
        )
        a, b, s = c[arm]
        fit = training.adjust(*args, a, b, s or None)
        np.testing.assert_allclose(out[arm][m.valid], fit.numpy()[m.valid], rtol=0, atol=1e-12)
        assert not out[arm][~m.valid].any()
        assert audit[arm]["formula_error"] < 1e-13
    np.testing.assert_array_equal(out["angular"], m.scores + vals["angular"])
    np.testing.assert_allclose(
        out["conditional_scalar"], analytic(m, vals["conditional"], (0.7, 0.3, 0.0)), atol=1e-12
    )
    assert out["conditional"][0, 0] - out["conditional"][0, 2] == pytest.approx(
        m.scores[0, 0] - m.scores[0, 2]
    )
    assert len(x.COMPARISONS) == len({frozenset(k) for k in x.COMPARISONS}) == 2 * len(x.PAIRS) + 2


def test_padding_wrong_geometry_and_missing_scalar_rejected():
    m, vals, doc = sample()
    c = x.constants(doc)
    bad = vals.copy()
    bad["half"] = vals["half"].copy()
    bad["half"][~m.valid] = 1
    with pytest.raises(ValueError):
        x.decide(m, bad, c)
    with pytest.raises(ValueError):
        x.decide(m, {**vals, "like": vals["like"][:, :-1]}, c)
    doc["reports"]["conditional"]["calibration"][-1] = 0.0
    with pytest.raises(ValueError):
        x.constants(doc)
    with pytest.raises(ValueError):
        x.menus("test", {})


def test_dispersion_must_not_explain_physical_ties():
    m, vals, doc = sample()
    c = x.constants(doc)
    out, _ = x.decide(m, vals, c)
    with pytest.raises(ValueError):
        x.audit(m, vals["conditional"].astype(float), out["conditional_scalar"], c["conditional"])
    # Even a small unadvertised formula shift must close the issue.
    out["angular"][1, 0] += 1e-7
    with pytest.raises(ValueError):
        x.audit(m, vals["angular"].astype(float), out["angular"], c["angular"])
