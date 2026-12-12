"""Adversarial identities cross the boundaries between curated, isomer and reference stores."""

import numpy as np
import polars as pl
import pytest

from scripts.v33 import masked_policy as policy


def test_transitive_tautomer_and_conflicting_dictionary_paths_cross_chunks(monkeypatch):
    monkeypatch.setattr(policy, "STEP", 2)
    a, b, c, d, e, f = (x.encode() * 14 for x in "ABCDEF")
    t1 = (policy.as_keys([b, e, c, a, b]), policy.as_keys([a, f, d, None, a]))
    t2 = (policy.as_keys([b, f, b]), policy.as_keys([c, None, c]))
    bad = policy.closure({a}, [t1, t2])
    assert bad == {a, b, c, d}
    assert policy.matched_rows(t1, bad).tolist() == [0, 2, 3, 4]
    assert policy.hits(t2[0], bad).tolist() == [0, 2]
    with pytest.raises(ValueError, match="invalid source key length"):
        policy.as_keys([a + b"X"])
    with pytest.raises(ValueError, match="invalid blocked identity"):
        policy.hits(t1[0], {b""})


def test_preselection_cannot_confuse_an_unrelated_skeleton(monkeypatch):
    monkeypatch.setattr(policy, "STEP", 3)
    index = np.array([1, 2, 3, 2**20 + 1, 4, 1, 2**62 + 2], dtype=np.uint64)
    selected = policy.skeleton_candidates(index, index[[0, 1]])
    assert selected.tolist() == [0, 1, 5]
    with pytest.raises(ValueError, match="unresolved"):
        policy.skeleton_candidates(index, np.array([0], dtype=np.uint64))


def test_key_identity_is_external_to_query_ids():
    key = "D" * 14
    aliases = policy.alias_keys(pl.DataFrame({"truth_key": [key], "key": [key], "truth_ik14": ["E" * 14]}))
    assert aliases == {b"D" * 14, b"E" * 14}
    assert len({policy.opaque(u) for u in ("w1:1", "w1:10", "1")}) == 3


def test_sparse_alias_closure_is_bidirectional():
    ident = np.array([0, 1, 1, 3])
    sparse = np.array([1, 2])
    policy.verify_representatives(ident, sparse, sparse)
    with pytest.raises(ValueError, match="unmasked alias"):
        policy.verify_representatives(ident, sparse, sparse[:1])
    with pytest.raises(ValueError, match="incomplete identity"):
        policy.verify_representatives(ident, sparse, sparse[1:])
