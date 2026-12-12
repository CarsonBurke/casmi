"""Tiny, answer-free adversarial pair and selection fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import opponent_contrast as contrast
from scripts.discovery import opponent_pairs as pairs


def test_symmetry_matches_directed_reference_with_coincident_events():
    atoms = np.array([64802, 70245, 74030, 64802, 70245, 74032], np.int32)
    starts = np.array([0, 0, 3, 6], np.int32)
    off = np.array([0, 0, 2, 4], np.int32)
    mass = np.array([[15, 30], [15, 30], [15, 30], [23, 22]], np.float32)
    u = np.array([0, 1, 0, 1], np.uint8)
    v = u + 1
    graph = starts, atoms, off, mass, u, v
    mz = np.array([15, 15, 20, 23, 30, 31.00782503])
    x = SimpleNamespace(
        owner_offsets=np.array([0, 1]),
        peak_off=np.array([0, len(mz)]),
        mz=mz + 1.00727647,
        intensity=np.array([1, 0.3, 1, 2, 1, 0.15]),
        charge=np.ones(1),
    )
    scans = pairs.one.spectrum(x, 0)
    ids = np.array([1, 2], np.int32)
    left = pairs.project(ids, *scans, *graph)
    right = pairs.project(ids[::-1].copy(), *scans, *graph)
    np.testing.assert_allclose(left[1], right[1], atol=1e-7)
    pairs.check(x, 0, ids, graph, left)
    assert left[1, 1] == pytest.approx(0.5)
    assert left[1, 10] == 1


def test_nominations_do_not_jump_formula_or_use_head_self_pair():
    x = SimpleNamespace(
        same=np.array([[True, False, True, True], [True, False, False, False]]),
        valid=np.ones((2, 4), bool),
        pair=np.ones((2, 4, 11)),
    )
    x.pair[:, 2:] *= 0.4
    x.pair[:, 3] *= 2
    q, j = contrast.select(x, 4)
    np.testing.assert_array_equal(q, [0])
    np.testing.assert_array_equal(j, [2])
    assert len(contrast.select(x, 2)[0]) == 0
    for name, selected in contrast.nominate(x, q).items():
        assert int(selected[0]) in (2, 3), name


def test_matching_and_folds():
    x = np.arange(20 * 7, dtype=float).reshape(20, 7)
    i, j, balance = contrast.match(x, x[::-1])
    np.testing.assert_array_equal(x[i], x[::-1][j])
    assert len(set(i)) == len(x)
    assert balance["distance"] == 0
    np.testing.assert_array_equal(contrast.folds(len(i)), contrast.folds(len(j)))
