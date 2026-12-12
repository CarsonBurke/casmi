"""Synthetic checks for direct key identity, exact class accounting, and rank envelopes."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import density_collisions as collision


def grouped():
    return dict(
        slot_owner=np.array([1, 1, 1, 0, 0]),
        length=np.array([3, 0, 3, 3, 3]),
        owner=np.array([0, 0, 1]),
        formula=np.eye(3, 16, dtype=np.int16),
        index=np.array([2, -1, 2, 1, 0]),
    )


def sample():
    # A and B share a spelling, but B has a different formula. A and C share
    # both fields. A uses a second spelling on another owner.
    tokens = np.array(
        [[1, 3, 2, 0], [1, 3, 2, 0], [1, 3, 2, 0], [0] * 4, [1, 4, 2, 0], [0] * 4, [0] * 4],
        np.uint8,
    )
    return dict(
        slot_owner=np.array([1, 1, 1, 1, 0, 0, 0]),
        tokens=tokens,
        keys=np.array([s * 14 for s in "ABCDADE"]),
        channel=np.array([0, 1, 2, 2, 0, 1, 0]),
        formula=np.array([[1, 2], [1, 3], [1, 2], [0, 0], [1, 2], [0, 0], [0, 0]], np.int16),
        length=np.array([3, 3, 3, 0, 3, 0, 0]),
    )


def test_missing_indices_are_not_negative_lookups():
    d = grouped()
    out = collision.restore(**d)
    assert out.dtype == np.int16 and out.shape == (5, 16)
    np.testing.assert_array_equal(out[[0, 2, 3, 4]], d["formula"][[2, 2, 1, 0]])
    assert not out[1].any()


@pytest.mark.parametrize("issue", ["unused", "repeated", "wrong_owner", "sentinel", "bad_live"])
def test_bad_grouping_is_rejected(issue):
    d = grouped()
    if issue == "unused":
        d["index"][4] = 1
    elif issue == "repeated":
        d["formula"][1] = d["formula"][0]
    elif issue == "wrong_owner":
        d["index"][[2, 3]] = d["index"][[3, 2]]
    elif issue == "sentinel":
        d["index"][1] = 2
    else:
        d["index"][0] = -1
    with pytest.raises(ValueError, match="grouping"):
        collision.restore(**d)


def test_exact_key_classes_within_each_owner_exclude_missing_sentinels():
    report = collision.audit(**sample())
    assert report["supported_pairs"] == 3 and report["pairs"] == 9
    counts = report["supported_classes"]
    assert counts["tokens"] == dict(owners_tied=1, slots_tied=3, pairs=3, class_count=2, sizes={1: 1, 3: 1})
    assert counts["joint"]["pairs"] == 1 and counts["joint"]["slots_tied"] == 2
    assert report["across_owners"]["key_to_token"]["multiple"] == 1
    assert report["across_owners"]["token_to_key"]["maximum"] == 3
    assert report["across_owners"]["joint_to_key"]["maximum"] == 2
    assert report["missing"]["classes"]["sizes"] == {1: 1, 2: 1}
    assert report["missing"]["by_ordinal"] == {2: 1, 3: 1, 4: 1}
    assert report["missing"]["by_channel"] == [1, 1, 1]
    assert report["all_indicator_classes"]["pairs"] == 2


def test_token_order_and_bos_inclusive_prefix_are_preserved():
    d = sample()
    tokens = np.zeros((7, 24), np.uint8)
    tokens[:, :4] = d["tokens"]
    for i in (0, 2):
        tokens[i, 1:19] = 3
        tokens[i, 19] = 2
    tokens[0, 16] = 4
    tokens[2, 17] = 4
    d["tokens"] = tokens
    d["length"][[0, 2]] = 20
    report = collision.audit(**d)
    assert report["supported_classes"]["joint"]["pairs"] == 0
    assert report["prefix"][16]["pairs"] == 1
    assert report["prefix"][16]["rr25_loss"]["uniform"] > report["loss"]["abstain"]["rr25"]["uniform"]


@pytest.mark.parametrize("field", ["keys", "slot_owner", "length", "formula", "channel", "tokens"])
def test_invalid_layout_is_rejected(field):
    d = sample()
    if field == "keys":
        d["keys"][0] = d["keys"][1]
    elif field == "slot_owner":
        d["slot_owner"][1] = 0
    elif field == "length":
        d["length"][1] = 4
    elif field == "formula":
        d["formula"][3, 0] = 1
    elif field == "channel":
        d["channel"][4] = -1
    else:
        d["tokens"][2] = [1, 0, 3, 2]
    with pytest.raises(ValueError):
        collision.audit(**d)


@pytest.mark.parametrize("above,size", [(0, 1), (0, 24), (0, 42), (23, 5), (24, 2), (25, 1), (30, 3)])
def test_rr25_tie_bounds_match_exhaustive_placements(above, size):
    result = collision.rewards(np.array([above]), np.array([size]))
    ranks = np.arange(above + 1, above + size + 1)
    rr = np.where(ranks <= 25, 1 / ranks, 0)
    assert result["rr25"][0] == pytest.approx(rr.mean())
    assert result["rr25_optimistic"][0] == pytest.approx(rr.max())
    assert result["rr25_pessimistic"][0] == pytest.approx(rr.min())
    assert result["hit25"][0] == pytest.approx((ranks <= 25).mean())
    assert result["first"][0] == pytest.approx((ranks == 1).mean())


def test_macro_owner_weight_and_missing_policy():
    owner = np.array([1, 1, 1, 1, 0, 0])
    width = np.array([1, 2, 2, 1, 2, 2])
    live = np.array([True, False, False, True, True, True])
    abstain = collision.losses(owner, width, live, "abstain")
    assert abstain["rr25"] == dict(low=0.125, uniform=0.375, high=0.625)
    indicator = collision.losses(owner, width, live, "indicator")
    assert indicator["rr25"] == dict(low=0.125, uniform=0.1875, high=0.25)
    append = collision.losses(owner, width, live, "append")
    assert append["rr25"]["uniform"] == pytest.approx((0.25 + (1 - (1 / 3 + 1 / 4) / 2) / 2) / 2)


def test_missing_only_source_has_zero_standalone_rr():
    d = sample()
    for field in ("tokens", "length", "formula"):
        d[field][:] = 0
    report = collision.audit(**d)
    assert report["supported_classes"]["joint"]["class_count"] == 0
    assert report["loss"]["abstain"]["rr25"] == dict(low=1.0, uniform=1.0, high=1.0)
    assert report["missing"]["classes"]["pairs"] == report["pairs"] == 9


def test_prepared_reader_authenticates_every_consumed_file(tmp_path, monkeypatch):
    from casmi.receipt import file_digest

    d = grouped()
    d["tokens"] = np.array([[1, 4, 2], [0] * 3, [1, 4, 2], [1, 5, 2], [1, 6, 2]], np.uint8)
    for k, v in d.items():
        np.save(tmp_path / k, v)
    files = {p.name: file_digest(p) for p in tmp_path.glob("*.npy")}
    raw = json.dumps(dict(files=files)).encode()
    (tmp_path / "prep.json").write_bytes(raw)
    monkeypatch.setattr(collision, "PREP", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(collision, "ROOT", tmp_path)
    owner, tokens, length, formula = collision.prepared()
    assert np.array_equal(owner, d["slot_owner"]) and np.array_equal(length, d["length"])
    assert np.array_equal(tokens, d["tokens"]) and not formula[1].any()
    (tmp_path / "formula.npy").write_bytes(b"broken")
    with pytest.raises(ValueError, match="changed tape"):
        collision.prepared()


def test_wrong_in_memory_scope_fails_before_candidate_reads():
    with pytest.raises(ValueError, match="wrong in-memory"):
        collision.load(SimpleNamespace(slot_sha="different", uid_hash="bad"))
