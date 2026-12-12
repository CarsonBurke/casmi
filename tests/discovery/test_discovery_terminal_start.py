import numpy as np
import pytest

from casmi.inverse.terminal_start import POLICIES, propose
from scripts.discovery.terminal_start import ends
from scripts.discovery.writer_closure import arm


def test_votes_and_coverage():
    menus = [(b"a", b"x", b"a"), (b"a", b"b"), (b"c", b"b"), (b"d", b"e")]
    actual = propose(menus, np.array([0.9, 0.8, 0.7, 0.5]))
    assert actual["support"][:2] == (b"a", b"b")
    assert actual["coverage"][:3] == (b"a", b"b", b"d")
    assert actual["first"][:2] == (b"a", b"x")
    assert actual == propose([sorted(set(x)) for x in menus], np.array([0.9, 0.8, 0.7, 0.5]) + 12.0)
    assert all(len(set(x)) == len(x) == 6 for x in actual.values())


def test_empty_and_invalid_inputs():
    assert propose([], np.array([])) == dict.fromkeys(POLICIES, ())
    for drawings, prices in [([()], [3]), ([(b"x",)], [np.nan]), ([(b"x",)], [])]:
        with pytest.raises(ValueError):
            propose(drawings, prices)


def test_encoder_includes_site():
    edges = [(i * 6 + i + 1) * 8 + 1 for i in range(5)]
    product = np.array([6, 6, 7, 8, 9, 7, 6, *edges, 12], dtype="<i4")
    keys = ends(product)
    assert len(keys) == 2
    assert all(np.array_equal(x, arm(x)[0]) for x in keys)
    assert {arm(x)[1] for x in keys} == {8, 9}
