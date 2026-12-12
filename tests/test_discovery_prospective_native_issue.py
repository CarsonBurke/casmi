import numpy as np
import pytest

from scripts.discovery import prospective_native_issue as issue


def test_fixed_composition_can_change_leaders_but_not_total_mass():
    p = np.array([[0.0, 11, -2, 9, 0], [-3, -5, 0, 0, 0]])
    g = np.array([[8, 3, 8, 3, -1], [3, 8, -1, -1, -1]])
    feature = np.array([[8.0, -5, 0, 2, 0], [-12, 55, 0, 0, 0]])
    changed = dict(issue.variants(g, p, dict.fromkeys(issue.SOURCES, feature)))
    assert len(changed) == 16
    for key, new in changed.items():
        if key == "native.cross":
            assert np.array_equal(new, p - feature / 2)
            continue
        assert np.array_equal(new[1], p[1])
        for j in [3, 8]:
            here = g[0] == j
            assert np.isclose(np.exp(new[0, here]).sum(), np.exp(p[0, here]).sum())
    assert changed["native.zero"][0, 0] < changed["native.zero"][0, 2]


def test_invalid_occupancy_is_never_written():
    p = np.array([[0.0, 1, -2]])
    g = np.array([[8, 3, -1]])
    with pytest.raises(ValueError, match="malformed"):
        issue.FixedGroups(g, p)
    with pytest.raises(ValueError, match="invalid component"):
        list(issue.variants(g, p * 0, dict.fromkeys(issue.SOURCES, p)))
