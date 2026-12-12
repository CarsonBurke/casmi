"""Unit checks of the restricted scoring axis and physical posterior controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import deployment_repeat_inputs as inputs
from scripts.discovery import deployment_repeat_issue as issue


def fixture():
    groups = np.array([[3, 8, 3, -1], [2, 1, -1, -1], [-1, -1, -1, -1]], np.int32)
    scores = np.array([[1.0, 4.0, 2.0, 0.0], [-1.0, 1.0, 0.0, 0.0], [0.0] * 4])
    return SimpleNamespace(sid=groups, groups=groups, valid=groups >= 0, scores=scores)


def test_role_boundaries_apply_before_any_files_are_opened():
    assert inputs.ROLES == {"history": 845, "prospective": 1438}
    for role in ("test", "fit", "receiver", "prospective_b4"):
        with pytest.raises(ValueError, match="role"):
            inputs.menu(role)
        with pytest.raises(ValueError, match="population"):
            inputs.virtual(role, {}, None)


def test_precursor_branch_uses_owner_and_visible_group_counts():
    m = fixture()
    routes = SimpleNamespace(
        check=lambda n: n == 3,
        owner=np.array([0, 0, 1, 1]),
        group=np.array([3, 8, 1, 2]),
        offsets=np.array([0, 2, 4, 4]),
        visible=np.array([4, 2, 1, 3]),
        active=np.ones(4, bool),
        probability=np.array([0.2, 0.8, 0.1, 0.9]),
    )
    baseline = inputs.precursor(m, routes)
    np.testing.assert_allclose(baseline[m.valid], np.log([0.05, 0.4, 0.05, 0.3, 0.1]))
    changed = inputs.precursor(m, routes, np.array([0.1, 0.2, 0.3, 0.4]))
    np.testing.assert_allclose((changed - baseline)[m.valid], [0.1, 0.2, 0.1, 0.4, 0.3])
    assert not changed[~m.valid].any()
    routes.visible[0] = 1
    with pytest.raises(ValueError, match="excess drawings"):
        inputs.precursor(m, routes)


def test_every_view_has_correct_native_and_marginal_weight_and_controls():
    m = fixture()
    base = dict(
        joint=m.scores, transfer=m.scores * 2, chemical=m.scores * 0.5, physical=np.zeros_like(m.scores)
    )
    rng = np.random.default_rng(12)
    responses = rng.normal(size=(len(issue.READERS), 2, *m.sid.shape)).astype(np.float32)
    responses[:, :, ~m.valid] = 0
    out = dict(issue.prices(m, base, responses))
    assert len(out) == 4 * 2 * len(issue.READERS) + 3
    assert len(issue.signature(m, base, responses)["prices"]) == len(out)
    for prefix, anchor in base.items():
        for name, (native, mixed) in zip(issue.READERS, responses, strict=True):
            raw = out[f"{prefix}.{name}.native"]
            calibrated = out[f"{prefix}.{name}.integrated"]
            np.testing.assert_array_equal(raw, anchor + native)
            np.testing.assert_allclose(calibrated[0, 0] - calibrated[0, 2], raw[0, 0] - raw[0, 2])
            assert not calibrated[~m.valid].any()
            for i in [0, 1]:
                expected = np.exp((raw + mixed)[i, m.valid[i]])
                actual = np.exp(calibrated[i, m.valid[i]])
                np.testing.assert_allclose(actual[1] / actual.sum(), expected[1] / expected.sum())
    responses[0, 0, -1, -1] = 1.0
    with pytest.raises(ValueError, match="reader positions"):
        issue.signature(m, base, responses)
