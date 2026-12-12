from types import SimpleNamespace

import numpy as np
import pytest

from casmi.models.inverse import analog_memory_counterfactual as evidence


def change(op, u, v):
    return np.array([np.flatnonzero(evidence.law.RULES[:, 0] == op)[0], u, v, 0], np.int16)


def test_bridge_crossing_splits_reduction_creates_insertion_and_removes_closure():
    mask = np.array([1, 1], np.uint64)
    cut = np.zeros(24, np.uint8)
    cut[2:4] = [0, 2]

    def branch(op, u, v):
        return evidence.branch(mask, cut, change(op, u, v))

    assert branch(evidence.law.ADD, 64, -1) == 1
    assert branch(evidence.law.REPLACE, 2, -1) == 0
    assert branch(evidence.law.INSERT, 0, 2) == 3
    assert branch(evidence.law.REDUCE, 0, 2) == 2
    assert branch(evidence.law.OXIDIZE, 0, 2) == 2
    assert branch(evidence.law.CLOSE, 0, 2) == -1
    assert branch(evidence.law.DROP, 0, 2) == -1
    assert branch(evidence.law.CONTRACT, 64, 0) == 1
    assert branch(evidence.law.OPEN, 64, 0) == 1
    assert evidence.addresses(-1, 0) == (False, False)
    assert evidence.addresses(2, 2) == (True, True)
    assert evidence.addresses(1, 1) == (True, False)
    assert evidence.addresses(1, 0) == (False, True)
    assert evidence.addresses(3, 0) == evidence.addresses(3, 1) == (True, True)


def test_reduction_split_mass_and_negative_or_empty_side_filter():
    parent = SimpleNamespace(
        whole=np.zeros((2, 24), np.uint8),
        cuts=np.zeros((1, 24), np.uint8),
        cut_off=np.array([0, 0, 1], np.int32),
    )
    parent.whole[1, 8:10] = [2, 4]
    parent.cuts[0, 8:10] = [1, 2]
    parent.cuts[0, 4] = 2
    formula = np.zeros((2, 16), np.int16)
    formula[:, :2] = [[2, 6], [1, 2]]
    out = evidence.sides(np.array([1, 1], np.int32), formula, parent)
    assert out.cut_off.tolist() == [0, 0, 1, 2, 3, 3, 3, 3]
    assert out.cuts[:, 9].tolist() == [2, 4, 3]
    assert out.cuts[:, 4].tolist() == [2, 2, 1]
    with pytest.raises(ValueError):
        evidence.sides(np.array([1, 0], np.int32), formula, parent)


def test_peak_has_one_vote_reversible_side_and_symmetric_aliases():
    query = np.zeros((1, 96, 16), np.float32)
    query[0, 0, :4] = [70.0, 30.0, 100.0, 1.0]
    active = np.ones((1, 96), np.uint8)
    hit = np.zeros((2, 8), np.uint8)
    idx = np.array([[1, 2]], np.int32)
    cut = np.zeros((1, 24), np.uint8)
    tables = evidence.Tables(cut, np.array([0, 0, 1, 1], np.int32), cut, np.array([0]), np.array([0, 0, 1]))
    moves = np.stack([change(evidence.law.ADD, u, -1) for u in (0, 0, 1)])
    out = np.zeros((2, evidence.F), np.float32)

    def project():
        out.fill(0)
        evidence._project.py_func(
            idx,
            2,
            query,
            active,
            np.array([0, 1]),
            np.array([0, 2, 2]),
            hit,
            tables,
            cut,
            np.array([[1, 0]], np.uint64),
            moves,
            np.array([0, 2, 3]),
            np.arange(2),
            out,
        )

    project()
    assert out[:, 0].tolist() == [0.0, 1.0]
    assert out[:, 2].tolist() == [-0.5, 0.5]
    assert out[:, 4].tolist() == [0.5, -0.5]
    assert out[:, 5].tolist() == [0.0, 0.5]
    active.fill(0)
    project()
    assert not out.any()
