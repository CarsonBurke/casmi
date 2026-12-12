"""Count replicated paths only when evidence is new and scans differ."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import path_alias_direction as direction


def fixture():
    # First direction (truth=0) peaks 0 and 1 denote one route repeated
    # in two scans. Peak 2 is ambiguous. Peak 3 has an opposing K1 mark.
    # The reciprocal direction (truth=3) has a singleton on its rival.
    slots = np.array([[[0, 1], [3, 2]]])
    values = np.zeros((2, 96, 16), np.float32)
    values[:, 1, 5] = 1
    bridge = SimpleNamespace(
        index=np.array([[1, 2], [2, 1]]),
        values=values,
        hit_off=np.array([0, 0, 1, 1, 1]),
        hits=np.array([[3]], np.uint8),
    )
    marks = np.array(
        [[0, 4, 1, 3], [1, 4, 1, 3], [1, 8, 3, 4], [2, 4, 0, 1], [3, 4, 0, 1], [2, 33, 4, 5], [1, 4, 1, 3]],
        np.uint8,
    )
    two = SimpleNamespace(hits=marks, off=np.array([0, 5, 6, 7, 7]))
    return slots, bridge, two


def test_reciprocal_distinct_offers_repeated_only_across_scans():
    x = direction.exclusive(*fixture())
    assert x.tolist() == [[[[2, 0], [0, 0]], [[0, 0], [0, 1]]]]


@pytest.mark.parametrize("case", ["ce", "scan", "adduct", "polarity", "path", "charge"])
def test_agreement_requires_path_and_acquisition_identity(case):
    slots, bridge, two = fixture()
    if case == "path":
        two.hits[1, 3] = 4
    elif case == "charge":
        two.hits[1, 1] += 16
    elif case == "scan":
        bridge.values[0, 1, 5] = 0
    else:
        bridge.values[0, 1, {"adduct": 6, "polarity": 7, "ce": 10}[case]] = 1
    x = direction.exclusive(slots, bridge, two)
    assert x[0, 0, 0].tolist() == ([2, 0] if case == "ce" else [0, 2])


def test_cross_owner_rejected():
    slots, bridge, two = fixture()
    slots[0, 0, 1] = 3
    with pytest.raises(ValueError, match="crossed pair"):
        direction.exclusive(slots, bridge, two)


def test_all_supported_by_primary():
    slots, bridge, two = fixture()
    bridge.hit_off = np.array([0, 4, 4, 4, 8])
    bridge.hits = np.tile(np.arange(4, dtype=np.uint8), 2)[:, None]
    assert not direction.exclusive(slots, bridge, two).any()
