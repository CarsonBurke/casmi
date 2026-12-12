"""Byte-level and pairing controls for the exposed transition audit."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import internal_loss_grade as audit


def test_credible_repetitions_are_conservative_with_companding():
    def encoded(strength):
        return np.rint(255 * strength / (strength + 0.25))

    x = np.zeros((6, 2, 32), np.uint8)
    x[0, 0, [3, 28]] = encoded(0.3)
    x[1, 0, [3, 7, 28]] = encoded(0.1)
    x[2, 0, 3] = encoded(0.8)
    x[2, 0, 28] = encoded(0.4)
    x[3, 0, 3] = encoded(0.30001)
    x[3, 0, 28] = encoded(0.3)
    x[4, 0, [3, 28]] = 255
    repeated = audit.multiple(x)
    assert repeated[:, 0].tolist() == [False, True, True, False, False, False]
    assert not repeated[:, 1].any()


def test_oriented_pair_records_ignore_storage_side_but_keep_attachment_and_repeats():
    x = np.zeros((7, 2, 32), np.uint8)
    x[0, 0, 31] = 1
    x[0, 1, 2] = 2
    x[1] = x[0, ::-1]
    x[3, 0, 31] = 1
    x[4, 0, 2] = 2
    x[5:] = x[0]
    keys = audit.undirected(x)
    assert keys[0] == keys[1]
    assert keys[2] == 0
    assert keys[3] != keys[4]
    row = np.array([0, 1, 1, 2, 2, 3, 3])
    left = np.zeros(3, dtype=int)
    right = np.arange(1, 4)
    assert audit.equal_records(row, keys, 4, left, right).tolist() == [True, False, False]
    restricted = audit.undirected(x[:, :, audit.INTERNAL])
    assert audit.equal_records(row, restricted, 4, left, right).tolist() == [True, True, False]


def test_occupancy_requires_live_local_cut():
    slots = np.array([0, 2])
    starts = np.array([0, 2, 4])
    off = np.array([0, 2, 2, 3])
    hits = np.array([[0, 1, 0], [2, 1, 1], [4, 0, 1]], np.uint8)
    assert audit.absolute_cuts(slots, starts, off, hits).tolist() == [False, True, True, False]
    hits[0, 1] = 2
    with pytest.raises(ValueError, match="invalid bridge address"):
        audit.absolute_cuts(slots, starts, off, hits)


def test_owner_mean_and_counterfactual_firsts():
    z = np.array([[[2, 1, 4], [1, 2, 0]], [[1, 2, 0], [3, 1, 0]], [[0, 0, 0], [0, 0, 0]]], float)
    tape = SimpleNamespace(arms=("complete", "repeat", "erased"), logits=z)
    p = SimpleNamespace(
        native=z[0],
        target=np.zeros(2, int),
        metrics=SimpleNamespace(first=z.argmax(2).T),
    )
    w = SimpleNamespace(
        left=np.array([0, 0, 3]),
        right=np.array([1, 2, 4]),
        rows=np.array([0, 0, 1]),
        groups=dict(same=np.ones(3, bool)),
    )
    result = audit.diagnostics(p, tape, w, SimpleNamespace(transfer=z[2]))["same"]
    assert result["owners"] == 2 and result["pairs"] == 3
    assert result["first"] == [0, 1]
    assert result["auc"] == [0.25, 0.75, 0.5]
    assert result["increment_auc"] == 0.25
