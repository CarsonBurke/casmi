"""Exact K2 inventory identities survive aliases of composition, route and peak."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import yield_counts as projection


def test_freeze_two_rivals_absence_and_ties():
    z = np.array([[4, 3, 3], [4, 3, -np.inf], [2, -np.inf, -np.inf]], dtype=np.float32)
    y = z.copy()
    y[0, 2] = 7
    target = np.array([0, 3, 0])
    same = np.zeros_like(z, bool)
    same[0, 1] = True
    tape = SimpleNamespace(arms=("independent", "independent_joint"), logits=np.stack((z, y)))
    valid = np.isfinite(z)
    slots, kinds = projection.roster(target, valid, same, tape)
    assert slots.tolist() == [0, 1, 2, 6]
    assert kinds.tolist() == [1, 10, 4, 1]
    all_slots, masks = projection.roster(target, valid, same, tape, all_slots=True)
    assert all_slots.tolist() == [0, 1, 2, 3, 4, 6]
    assert masks.tolist() == [1, 10, 4, 0, 0, 1]
    same[1, 1] = True
    with pytest.raises(ValueError, match="wrong answer"):
        projection.roster(target, valid, same, tape)


def coordinates(carbon):
    v = np.zeros((len(carbon), 24), np.uint8)
    v[:, 8] = carbon
    v[:, 9] = np.array(carbon) * 2
    v[:, 19] = carbon
    return v


def fixture():
    # C6. K1 sizes 1,2,1. Three K2 sizes 1,4,3. Ring prefixes
    # 0,2,4 supply two distinct additional compositions 2,4.
    bridge = SimpleNamespace(
        index=np.array([[1], [1]], np.int32),
        whole=coordinates([0, 6]),
        cuts=coordinates([1, 2, 1]),
        cut_off=np.array([0, 0, 3], np.int32),
        mask=np.array([[0, 1], [0, 3], [1, 0]], np.uint64),
        hit_off=np.array([0, 1, 1], np.int32),
        hits=np.array([[2, 0, 1]], np.uint8),
    )
    two = SimpleNamespace(
        ring=coordinates([0, 2, 4]),
        ring_off=np.array([0, 0, 3], np.int32),
        group=np.ones(3, np.uint8),
        exposure=np.array([[0, 0], [3, 6]], np.int32),
        off=np.array([0, 6, 7], np.int32),
        hits=np.array(
            [
                [0, 4, 1, 0],
                [1, 6, 1, 0],
                [1, 32, 2, 0],
                [2, 64, 1, 0],
                [3, 64, 2, 1],
                [3, 96, 2, 1],
                [95, 32, 2, 1],
            ],
            np.uint8,
        ),
    )
    for x in (bridge, two):
        for array in vars(x).values():
            array.flags.writeable = False
    return bridge, two


def test_physical_formula_deduplication_for_reused_drawing():
    slots = np.array([1, 0], np.int32)
    x, _ = projection.count(slots, *fixture())
    assert x[0].tolist() == [12, 3, 3, 6, 9, 4, 3, 1, 1, 1, 1]
    assert x[1].tolist() == [12, 3, 3, 6, 9, 4, 3, 5, 3, 4, 3]


@pytest.mark.parametrize("error", ["atoms", "chain", "ring", "path"])
def test_invalid_physical_support_fails_closed(error):
    bridge, two = fixture()
    if error == "atoms":
        two.hits.flags.writeable = True
        two.hits[0, 2:4] = [0, 1]
    if error in ("chain", "ring"):
        two.exposure.flags.writeable = True
        two.exposure[1, int(error == "ring")] += 1
    if error == "path":
        two.hits.flags.writeable = True
        two.hits[0, 2] = 9
    with pytest.raises(ValueError):
        projection.count(np.array([0], np.int32), bridge, two)
