from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_sites_wide as wide
from scripts.discovery import rel_sites_wide_grade as grade


def drawings():
    x = np.zeros((3, 48, 8), np.uint8)
    x[:, :, 0] = 1
    x[1, 1, 2] = 128
    x[1, 2, 2] = 192
    x[2, 0, 2] = 64
    y = np.zeros((1, 63, 8), np.uint8)
    y[0, :56, 0] = 1
    return x, y


def test_expand_replaces_merged_only():
    x, y = drawings()
    z = wide.expand(x, np.array([1]), y)
    np.testing.assert_array_equal(z[[0, 2], :48], x[[0, 2]])
    assert not z[[0, 2], 48:].any()
    np.testing.assert_array_equal(z[1], y[0])
    np.testing.assert_array_equal(wide._merged(x), [False, True, False])


@pytest.mark.parametrize("rows", [np.array([2]), np.array([0]), np.array([1.0]), np.array([1, 1])])
def test_reject_foreign_or_repeated_rows(rows):
    x, y = drawings()
    with pytest.raises(ValueError, match="misaligned"):
        wide.expand(x, rows, y)


def test_short_replacement_detected():
    x, y = drawings()
    y[0, 48] = 0
    with pytest.raises(ValueError, match="misaligned"):
        wide.expand(x, np.array([1]), y)


def fixture():
    x, _ = drawings()
    history = SimpleNamespace(
        owner=np.repeat([0, 1], 25),
        keys=np.tile(np.array([chr(65 + i) * 14 for i in range(25)]), 2),
        values=np.zeros(2),
        sites=x[np.r_[1, np.zeros(49, int)]],
    )
    scores = dict(joint=np.zeros(50), wide=np.zeros(50))
    scores["wide"][24] = 1
    return history, scores, dict(joint=np.zeros(2), wide=np.zeros(2))


def test_lexical_ties_and_menu_controls():
    state = fixture()
    stats = grade.diagnostics(*state)
    assert stats["controls"] == stats["touched"] == 1
    assert stats["changed_first"] == stats["changed_order"] == 1
    assert stats["changed_membership"] == stats["displaced"] == 0


@pytest.mark.parametrize("key", [1, 2])
def test_change_in_unaffected_owner_rejected(key):
    state = fixture()
    state[key]["wide"][-1] += 0.1
    with pytest.raises(ValueError, match="unmodified menus"):
        grade.diagnostics(*state)
