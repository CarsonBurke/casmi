"""Address and physical unit checks on the untrained fitting table."""

import numpy as np
import pytest

from scripts.discovery import rel_completion_branch_raw as raw


def example(code):
    def a(v):
        return np.asarray(v, np.int32)

    return raw.route(
        a([0, 1, 3, 4, 5]),
        a([0, 1, 2, 4]),
        a(code),
        a([0, 1, 3, 4, 4, 5]),
        a([-1, 0, 1, -1, -1]),
        a([0, 2, 4]),
        a([0, 1, 2]),
        2,
        3,
        a([0]),
        a([2]),
    )


def test_identical_singleton_and_competing_graph_reuses_existing_competing_observation():
    base, extra = example([1, 0, 1, 2, 3])
    np.testing.assert_array_equal(base, [0, 1])
    np.testing.assert_array_equal(extra, [-1, 2, 3])
    with pytest.raises(ValueError, match="cross-roster"):
        example([7, 0, 1, 2, 3])


def test_feature_scale():
    x = np.arange(50, dtype=np.float32)[None]
    output = raw.transform(x)
    assert len(raw.NAMES) == 50
    np.testing.assert_allclose(output[:, 24:26], np.log1p(x[:, -2:]))
    np.testing.assert_array_equal(output[:, 26:], x[:, 24:-2])
