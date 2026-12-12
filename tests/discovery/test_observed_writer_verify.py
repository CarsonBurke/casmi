"""Price tolerance cannot hide membership, support or rank drift."""

import numpy as np
import pytest

from scripts.discovery.observed_writer_verify import contrast


@pytest.mark.parametrize("part,field", [("c", "before"), ("decision", "price")])
def test_entropy_tolerance(part, field):
    src = np.array([-np.inf, 1.0, 2.0])
    dst = np.array([-np.inf, 1.0, 2.0 + 7.1e-15])
    result = contrast(part, field, src, dst)
    assert result["accepted"] and not result["exact"] and result["count"] == 1
    assert not contrast(part, field, src, dst[:2])["accepted"]
    for value in (np.inf, np.nan, -np.inf, 2.0 + 1e-8):
        dst[-1] = value
        assert not contrast(part, field, src, dst)["accepted"]


def test_unrelated_channel_is_strict():
    src = np.array([1.0])
    assert contrast("w", "before", src, src)["exact"]
    assert not contrast("w", "before", src, np.nextafter(src, 2.0))["accepted"]
    assert not contrast("decision", "order", np.array([1]), np.array([0]))["accepted"]
