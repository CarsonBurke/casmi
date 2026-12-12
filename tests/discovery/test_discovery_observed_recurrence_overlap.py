from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import observed_recurrence_overlap as overlap


def fixture():
    # Owner zero's answer occupies a later virtual slot. Two assignments
    # support the same measured observation and one matches a displacement.
    # Owner one lacks a measured answer component despite the same local id.
    position = np.array([[1, -1], [0, -1], [3, 2]], np.int32)
    events = np.zeros((7, 12), np.uint8)
    events[:, [0, 5, 10]] = [[0, 0, 2], [1, 1, 1], [0, 0, 2], [1, 0, 1], [0, 0, 2], [1, 2, 1], [0, 0, 1]]
    events[:, 5] += 32
    x = SimpleNamespace(
        events=events,
        owner=np.array([0, 0, 1]),
        off=np.array([0, 2, 2, 6, 6, 7, 7]),
        axis=np.array([0, 2, 3]),
        support=np.array([[2, 0, 0], [1, 1, 1], [1, 0, 0]]),
    )
    span = np.array([[0, 0], [2, 2], [2, 2], [4, 5], [4, 5], [5, 6], [5, 6]])
    local = np.array([0, 1, 0, 1, 0, 2, 0]) << 16
    slots = np.array([[0, 1, 1], [0, 1, 1]])
    return x, position, span, local, np.arange(2), slots


def test_shared_marks_distinct_windows_and_duplicate_rivals():
    p = overlap.profiles(*fixture())
    assert p.unique[0].tolist() == [[2, 0, 1], [1, 1, 0], [1, 1, 0]]
    assert p.paths[0, 0].tolist() == [3, 0, 1]
    assert p.shared[0, 1].tolist() == [1, 0, 0]
    assert p.shared[1, 1].tolist() == [0, 0, 0]
    assert p.weighted[0, 0].tolist() == [1.5, 0.0, 1.0]
    assert overlap.contrast(p.unique, 1).tolist() == [1.0, -1.0]
    assert overlap.contrast(p.paths, 1).tolist() == [2.0, -1.0]


def test_address_and_bucket_mutations_are_not_silent():
    args = fixture()
    args[1][2, 1] = 0
    with pytest.raises(ValueError, match="addresses"):
        overlap.profiles(*args)
    args = fixture()
    args[3][4] = 1 << 16
    with pytest.raises(ValueError, match="bucket"):
        overlap.profiles(*args)
    args = fixture()
    args[0].events[2, 10] = 0
    with pytest.raises(ValueError, match="bucket"):
        overlap.profiles(*args)
    with pytest.raises(ValueError, match="protected"):
        overlap.assess("test")


def test_empty_trajectory_means_no_directional_information():
    x, pos, span, local, owner, slots = fixture()
    x.events = x.events[:0]
    x.off[:] = 0
    p = overlap.profiles(x, pos, span * 0, local[:0], owner, slots)
    base = np.zeros((2, 2))
    prices = dict.fromkeys(("quality", "conditional", "erased", "location", "common_penalty"), base)
    report = overlap.describe(p, owner, slots, prices, base, owner, 1, draws=64)
    assert list(report) == ["all"]
    assert report["all"]["signals"]["counts"]["simultaneous95"] == [0.5, 0.5]
    prices.update(conditional=np.eye(2), location=np.eye(2))
    with pytest.raises(ValueError, match="unsupported"):
        overlap.describe(p, owner, slots, prices, base, owner, 1, draws=64)


def test_preference_sign_and_failure_to_overcome_prior():
    args = fixture()
    owner, slots = args[-2:]
    p = overlap.profiles(*args)
    base = np.array([[-4.0, 0.0], [0.0, 2.0]])
    old = np.array([[-2.0, 0.0], [0.5, 0.0]])
    location = np.array([[1.0, 0.0], [-1.0, 0.0]])
    penalty = np.array([[-0.2, 0.0], [0.0, -0.1]])
    prices = dict(
        quality=old,
        erased=old,
        location=old + location,
        common_penalty=old + penalty,
        conditional=old + location + penalty,
    )
    report = overlap.describe(p, owner, slots, prices, base, owner, 1, draws=64)
    w = report["measured_different"]
    assert w["n"] == 2
    assert w["sign_agreement"]["counts vs location"] == {"defined": 2, "agreed": 2}
    assert w["prior_erases"] == 2
    assert w["posterior"] == dict(wrong=1, improved=1, still_wrong=1, recovered=0, lost=1)


def test_strongest_rival_uses_normalized_posterior_and_same_owner_formula():
    groups = np.array([[7, 8, 7, 7], [7, 7, -1, -1], [7, 8, -1, -1], [-1] * 4])
    base = np.array([[0, 91, 9, 5], [0, 1, 0, 0], [0, 1, 0, 0], [0] * 4], float)
    menu = SimpleNamespace(sid=groups, groups=groups, scores=base)
    old = base.copy()
    new = base.copy()
    old[0] = [99, 40, 100, 10]
    new[0] = [0, 42, 0, 10]
    values = dict(quality=old, conditional=new)
    target = np.array([0, 1, 1, 4])
    owner, slots = overlap.choose(menu, values, target)
    assert owner.tolist() == [0, 1]
    # Raw max of 100 goes to col 2. Col 3 dominates its own normalized posterior.
    assert slots.tolist() == [[0, 3, 2, 2], [1, 0, 0, 0]]
