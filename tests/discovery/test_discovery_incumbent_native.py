"""No historical labels, candidate identities or recipes are needed by the probability rule."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery.incumbent_native import evidence, intervention, provenance


def test_agreement_requires_the_same_key_on_both_routes():
    search = np.log([0.7, 0.2, 0.1])
    h = np.array([True, True, False])
    match = evidence(search, np.array([1.0, 0.0, 0.5]), h)
    swapped = evidence(search, np.array([0.0, 1.0, 0.5]), h)
    assert match["agreement"] == pytest.approx(0.825)
    assert swapped["agreement"] == pytest.approx(0.575)
    assert match["permuted"] == pytest.approx((0.825 + 0.575) / 2)
    assert match["permuted"] == swapped["permuted"]
    assert match["writer_mass"] == swapped["writer_mass"]
    assert match["search_mass"] == pytest.approx(0.9)


def test_no_shared_keys_is_neutral_and_one_channel_freezes():
    keys = np.array(["z", "a", "b"])
    scores = np.array([0.1, 0.1, 0.2])
    search = np.array([1.0, 0.0, np.nan])
    writer = np.array([0.0, 0.0, 1.0])
    h = np.array([False, False, True])
    stats = evidence(search, writer, h)
    assert stats["agreement"] == stats["permuted"] == 0.5
    assert stats["writer_mass"] == 1 and stats["search_mass"] == 0
    orders = intervention(keys, scores, search, writer, h)
    assert orders["agreement"] == orders["equal"]
    assert all(order.index("a") < order.index("z") for order in orders.values())
    frozen = intervention(keys, scores, search, writer, ~np.zeros(3, dtype=bool))
    assert all(order == ["b", "a", "z"] for order in frozen.values())


def test_coalesced_alias_in_both_channels_is_catalogue_and_order_invariant():
    frame = pl.DataFrame({"uid": ["u"] * 4, "mk": ["x", "x", "y", "z"], "is_c3": [1, 0, 1, 0]})
    assert provenance(frame) == provenance(frame.reverse()) == {"u": ({"x", "z"}, {"x"})}
    with pytest.raises(ValueError, match="route"):
        provenance(frame.with_columns(is_c3=pl.lit(None)))


def test_reject_invalid_or_unsorted_support():
    h = np.array([True, False])
    with pytest.raises(ValueError, match="search order"):
        evidence(np.array([0.1, 1.0]), np.ones(2), h)
    with pytest.raises(ValueError, match="malformed"):
        evidence(np.array([0.1, np.nan]), np.zeros(2), h)
