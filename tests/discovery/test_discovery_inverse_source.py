import numpy as np
import pytest

from scripts.discovery import choice_model, inverse_source


def fixture():
    raw = np.array([[3.0, 0.5, 4.0, 0.2], [1.0, -0.5, 4.0, 0.2], [2.5, 0.0, 5.0, 0.2]])
    raw = np.column_stack((raw, np.ones((3, 3))))
    origin = np.zeros((3, 6))
    origin[1, 2] = origin[2, 4] = 1
    x = np.column_stack((origin, choice_model.direct(raw, np.ones((3, 3)), origin)))
    menu = choice_model.Menu(
        np.zeros(3, int), np.array([0]), {"direct": x}, {"direct": np.ones((1, 3))}, np.full(3, np.nan)
    )
    return menu, raw


def test_source_interactions_preserve_roles_and_drop_every_hidden_cosine():
    menu, raw = fixture()
    out = inverse_source.variants(menu, raw, 2.0, 0.5)
    x = out.x["direct"]
    assert out.x["replace"][0, 6] == out.x["replace"][1, 6] < 0
    assert x[0, 6] != x[1, 6]
    np.testing.assert_array_equal(out.x["replace"][:, [6, 13, 14]], out.x["bits_scalar"][:, -3:])
    np.testing.assert_array_equal(out.x["sources"][1, -4:-2], x[1, 7:9])
    np.testing.assert_array_equal(out.x["sources"][2, -2:], x[2, 7:9])
    np.testing.assert_array_equal(out.x["sources"][0, -4:], np.zeros(4))
    original = out.x["no_cosine"].copy()
    raw[:, 1] *= -1
    raw[:, 0] = raw[:, 1] * 2.0 + raw[:, 2] * 0.5
    x[:, 6:] = choice_model.direct(raw, np.ones((3, 3)), x[:, :6])
    changed = inverse_source.variants(menu, raw, 2.0, 0.5)
    np.testing.assert_array_equal(original, changed.x["no_cosine"])
    assert not np.array_equal(out.x["sources"], changed.x["sources"])


def test_fail_closed_on_wrong_decomposition_or_overlapping_sources():
    menu, raw = fixture()
    with pytest.raises(ValueError, match="unmatched"):
        inverse_source.variants(menu, raw, 1.0, 0.5)
    menu.x["direct"][1, 4] = 1
    with pytest.raises(ValueError, match="provenance"):
        inverse_source.variants(menu, raw, 2.0, 0.5)
