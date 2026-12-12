"""Closed-form conditional predictions for two identical drawings and one rival."""

import hashlib
import json
from math import fsum, sqrt, tanh

import numpy as np
import pytest

from scripts.v33 import issue_physical as issue
from scripts.v34 import slate_model as model


@pytest.fixture
def issuer(monkeypatch):
    # Select only coordinates with a hand-computable expectation below.
    names = ["raw", *reversed(model._LAYOUT[1:])]
    beta = {
        "conditional.shared.res": 0.5,
        "conditional.shared.res_w": -0.25,
        "conditional.shared.centered_abs_w": 1.5,
        "conditional.shared.cos": 2.0,
        "conditional.unique.robust": 3.0,
    }
    package = json.dumps(
        dict(
            schema=issue.SCHEMA,
            forward=issue.FORWARD,
            columns=names,
            scale=[1.0] * len(names),
            beta=[beta.get(name, 0.0) for name in names],
        )
    ).encode()
    monkeypatch.setattr(issue, "PACKAGE", hashlib.sha256(package).hexdigest())
    return issue.PhysicalIssuer(package)


def drawings(weight):
    # Four shared peaks, one unique to A, one zero-weight distractor.
    a = np.zeros((2, 6, 16), np.float32)
    a[:, :, 0] = 1
    a[:, :, 1] = 0.5
    a[:, :, 4] = [[0.5, 0.25, 0.125, 0.125, 0.25, 1], [0.25, 0.5, 0.125, 0.125, 0, 1]]
    a[1, 4, 6] = 1
    a[:, :, 7] = weight * np.array([4, 1, 1, 1, 1, 0])
    a[:, :, 9] = [[80, -80, 14, 0.25, 2, 100], [-80, 80, 10, -0.5, -90, -100]]
    g = np.zeros((2, 4), np.float32)
    g[:, 0] = [0.25, -0.5]
    a[:, :, 15] = g[:, :1]
    return a, g


def reference(weight):
    """A minus B. The opposed ±160 terms cancel only in the uniform sum."""
    # Common posterior is 1/2. Peak means are 0, 0, 12 (clamped to 5), -1/8.
    common = 0.5 * sqrt(weight)
    shift = common * (5 - 0.125) / (0.25 + 5 * common)
    # Opposed absolute errors contribute -2 * shift and +2 * shift at weights 4 and 1.
    norm = max(1e-8, sqrt(20) * weight)
    centered = fsum((-6 * shift, 4, abs(0.25 - shift), -abs(-0.5 - shift))) * weight / norm
    residual = fsum((160, -160, 4, 0.75)) / sqrt(5)
    weighted = min(8, (3 * 160 + 4.75) * weight / norm)
    # Equal shared prediction norms. The observation norm includes the unique peak.
    cosine = 0.75 * weight / max(1e-9, sqrt(20 * (0.5**2 + 0.25**2 + 2 * 0.125**2)) * weight)
    shared = fsum((0.75, 0.5 * residual, -0.25 * weighted, 1.5 * centered, 2 * cosine))
    return dict(raw=0.75, shared=shared, conditional=shared + 3 * tanh(1) / sqrt(5))


@pytest.mark.parametrize("weight", [0.125, 2.0**-40])
@pytest.mark.parametrize("peaks", [np.arange(6), [5, 1, 3, 4, 2, 0]])
def test_opposed_intensities_and_repeated_acquisitions(issuer, weight, peaks):
    a, g = drawings(weight)
    expected = reference(weight)
    # Both orientations and an exact tie, with the same ion permutation on both sides.
    pairs = np.array([[0, 1], [1, 0], [0, 0]])
    obs = a[:, peaks][pairs].transpose(0, 2, 1, 3).reshape(-1, 2, 16)
    scores = issuer.score(obs, g[pairs], np.arange(4) * 6)
    for arm, margin in expected.items():
        np.testing.assert_allclose(scores[arm], [margin, -margin, 0], atol=1e-13, rtol=0)
        assert scores[arm][2] == 0

    # Scans alternate AAB and BBA. Interleave rows and put the rival between
    # the twins in sorted graph order, changing which endpoint gets subtracted.
    drawing = np.array([[0, 0, 1], [1, 1, 0]] * 2).T.ravel()
    ids = np.tile([9, 3, 7, 5], 3)
    rows = np.repeat([12, 4, 8], 4)
    values = model.potentials(
        issuer, ids, rows, np.arange(13) * 6, a[drawing][:, peaks].reshape(-1, 16), g[drawing]
    )
    for arm, margin in expected.items():
        # AAB has edges (0, d, d), so its centered solution is (d, d, -2d)/3.
        nodes = margin * np.array([1, 1, -2]) / 3
        v = values[arm]
        np.testing.assert_allclose(v.reshape(3, 4), np.outer(nodes, [1, -1, 1, -1]), atol=1e-13, rtol=0)
        np.testing.assert_array_equal(v[:4], v[4:8])
        for scans, factor in (([2, 0], 1), ([0, 1], 0), ([3, 0, 2, 1], 0), ([2, 0, 1], 1 / 3)):
            instance = np.arange(12).reshape(3, 4)[:, scans].ravel()
            pooled = model.aggregate(v, np.arange(4) * len(scans), instance)
            np.testing.assert_allclose(pooled, factor * nodes, atol=1e-13, rtol=0)
