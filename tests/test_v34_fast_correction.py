"""Exactness of nomination-conditioned outputs under the complete physical graph."""

import numpy as np
import pytest
from test_v34_slate_model import issuer as issuer
from test_v34_slate_model import sample

from scripts.v34 import fast_correction as fast
from scripts.v34 import slate_model as model


@pytest.mark.slow(reason="First Numba specialization of tiled and reference arithmetic")
def test_selected_nodes_equal_full_under_duplicates_empty_scans_and_sparse_requests(issuer):
    keys = sample()
    vals = model.potentials(issuer, *keys)
    # Empty slot, duplicate aliases of a single drawing, one multi-scan slot.
    slot_instance = np.r_[3, 3, 10, np.arange(len(keys[0]))]
    slot_off = np.r_[0, 0, 1, 2, np.arange(4, len(slot_instance) + 1)]
    expected = {k: model.aggregate(v, slot_off, slot_instance) for k, v in vals.items()}
    owner = np.arange(len(slot_off) - 1) // 3
    for step in (1, 2, 4, 9):
        mask = np.arange(len(owner)) % step == 0
        actual, audit = fast.score(issuer, *keys, slot_off, slot_instance, mask)
        for name in vals:
            keep = np.ones_like(mask) if name == "raw" else mask
            np.testing.assert_array_equal(actual[name][keep], expected[name][keep])
            assert np.isnan(actual[name][~keep]).all()
        chosen = set(slot_instance[np.repeat(mask, np.diff(slot_off))])
        edges = [(i, j) for i, s in enumerate(keys[0]) for j in range(i) if keys[0][j] == s]
        assert audit["possible"] == len(edges)
        assert audit["edges"] == sum(i in chosen or j in chosen for i, j in edges)
    result, report = fast.score(
        issuer, *keys, slot_off, slot_instance, lambda v: fast.select_top(v, owner, 0)
    )
    assert report["edges"] == 0
    np.testing.assert_array_equal(result["raw"], expected["raw"])
    assert np.isnan(result["conditional"]).all()


def test_omitted_rivals_still_affect_the_returned_score(issuer):
    ids, rows, off, obs, g = sample()
    n = len(ids)
    args = np.arange(n + 1), np.arange(n), np.arange(n) == 3
    a, stats = fast.score(issuer, ids, rows, off, obs, g, *args)
    assert stats["edges"] == 6
    g[8, 0] += 100
    obs[off[8] : off[9], 15] = g[8, 0]
    b, _ = fast.score(issuer, ids, rows, off, obs, g, *args)
    assert a["conditional"][3] != b["conditional"][3]
    assert b["conditional"][3] == model.potentials(issuer, ids, rows, off, obs, g)["conditional"][3]


def test_nomination_ties_missing_scans_and_repeated_owner_labels():
    raw = np.array([np.nan, 1.0, 4.0, 1.0, -1.0, 3.0, np.nan])
    owner = np.array([1, 2, 1, 2, 3, 1, 9])
    np.testing.assert_array_equal(fast.select_top(raw, owner, 1), [0, 1, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(fast.select_top(raw, owner, 2), [0, 1, 1, 1, 1, 1, 0])
    with pytest.raises(ValueError, match="nomination"):
        fast.select_top(raw, owner[:-1], 1)


def test_invalid_request_or_missing_evidence_rejected(issuer):
    ids, rows, off, obs, g = sample()
    n = len(ids)
    args = issuer, ids, rows, off, obs, g, np.arange(n + 1), np.arange(n)
    with pytest.raises(ValueError, match="boolean"):
        fast.score(*args, np.arange(n))
    obs[0, 14] += 1
    with pytest.raises(ValueError, match="physical"):
        fast.score(*args, np.arange(n) == 4)
