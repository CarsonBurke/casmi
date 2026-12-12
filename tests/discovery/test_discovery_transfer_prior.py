"""Fail closed on label/location fields, bad masks or a swapped release."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest

from scripts.discovery import transfer_prior as source
from scripts.discovery import transfer_prior_history as history
from scripts.discovery import transfer_prior_issue as issue
from scripts.discovery import transfer_prior_lookup as lookup


def keys(*seq):
    return np.asarray([s * 14 for s in seq], dtype="S14")


def curated():
    return pl.DataFrame(
        dict(
            ik14=["A" * 14, "A" * 14, "B" * 14],
            **{field: [i == 3, i == 2, i == 5] for i, field in enumerate(lookup.MEMBERS)},
        )
    )


def public(deleted=(), blocked=()):
    db = lookup.PublicIndex.__new__(lookup.PublicIndex)
    db.keys = keys("A", "B", "C")
    db.flags = np.array([2, 4, 249], np.uint8)
    db.counts = np.array([[1, 2, 3, 17, 255, 0], [0, 0, 0, 0, 0, 0], [0, 5, 1, 3, 7, 2]], np.uint8)
    db.blocked = np.asarray(blocked, dtype=np.int64)
    db.ht, db.bits = lookup.pack_members(curated(), np.asarray(deleted, dtype=np.int64))
    return db


def test_quantization_channels_and_independent_membership():
    assert lookup.NAMES == (
        "pc_literature",
        "pc_synonyms",
        "pc_patents",
        "pc_n_cids",
        "coconut_organisms",
        "lotus_organisms",
        "in_coconut",
        "in_lotus",
        "in_chebi",
        "in_hmdb",
        "in_lipidmaps",
        "in_npatlas",
    )
    db = public()
    slots = np.array([[0, 1, 2, -1]], np.int32)
    got = lookup.decode(db.packed(slots))
    assert got.dtype == np.float32 and got.shape == (1, 4, 12)
    np.testing.assert_allclose(got[0, :3, :6], db.counts / 17)
    np.testing.assert_array_equal(got[0, :, 6:], [[1, 0, 1, 1, 0, 0], [0, 1, 0, 0, 0, 1], [0] * 6, [0] * 6])
    assert not got[0, -1].any()


def test_masked_evidence_never_survives_an_alias_or_copy(monkeypatch):
    db = public(deleted=[0], blocked=[1])
    sids = np.array([[0, 2, -1, 1], [1, 0, 1, 1]], np.int32)
    full = db.packed(sids)
    assert full[0, 0, 6] == 5
    assert not full[sids == 1].any() and not full[sids < 0].any()
    monkeypatch.setattr(lookup, "BLOCK", 2)
    np.testing.assert_array_equal(db.packed(sids[:, ::-1]), full[:, ::-1])
    np.testing.assert_array_equal(db.packed(np.stack([sids, sids])), np.stack([full, full]))


@pytest.mark.parametrize("bad", [[-2], [3], [0.0], [True]])
def test_require_signed_valid_rows(bad):
    with pytest.raises(ValueError, match="representative"):
        public().packed(bad)


@pytest.mark.parametrize("name", ["pc_sids", "label", "rank", "writer", "uid"])
def test_reject_source_and_answer_columns(name):
    with pytest.raises(ValueError, match="malformed curated"):
        lookup.pack_members(curated().with_columns(pl.lit(True).alias(name)), np.array([], int))


def test_curated_order_and_missing_values_are_not_interchangeable():
    table = curated()
    for bad in (
        table.select("ik14", *reversed(lookup.MEMBERS)),
        table.with_columns(in_lotus=pl.lit(None)),
        table.with_columns(in_lotus=pl.lit(1)),
        table.with_columns(ik14=pl.lit("x" * 14)),
    ):
        with pytest.raises(ValueError):
            lookup.pack_members(bad, np.array([], int))
    with pytest.raises(ValueError):
        lookup.pack_members(table, np.array([-1]))


def test_canonical_class_closure_and_conservative_unknown(monkeypatch):
    monkeypatch.setattr(lookup, "EXCEPTIONS", ((3, 4),))
    words = keys("A", "A", "B", "C", "D", "D", "E", "F")
    literal = np.array([-1, 1, -1, -1, 3, 4, 6, 20])
    sparse = np.array([0, 1, 2, 5, 6])
    known = keys("A", "A", "B", "E", "E")
    ident = np.array([0, 0, 2, 3, 4, 5, 6])
    take, counts = history.resolve(words, literal, sparse, known, ident, np.array([2]))
    np.testing.assert_array_equal(take, [0, 0, -1, -1, 3, 3, -1, -1])
    assert counts["ambiguous"] == 1 and counts["censored"] == 1 and counts["unknown"] == 2
    reverse, _ = history.resolve(words[::-1], literal[::-1], sparse, known, ident, np.array([2]))
    np.testing.assert_array_equal(reverse[::-1], take)


def test_historical_input_rejects_inexact_keys():
    with pytest.raises(ValueError, match="bad physical"):
        history.resolve(np.asarray(["bad"], "S14"), np.array([1]), [1], keys("A"), np.array([0, 1]), [])


def tiny(monkeypatch, tmp_path):
    proof = dict(menu="sample", role="fit", shape=[1, 2, 7])
    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(source, "binding", lambda _: proof)
    frame = public().packed(np.array([[1, -1]]))
    return proof, frame, np.array([[True, False]])


def test_pinned_immutable_reader_checks_role_and_bytes(monkeypatch, tmp_path):
    proof, frame, valid = tiny(monkeypatch, tmp_path)
    issue.publish(proof, frame, valid)
    root = tmp_path / "fit"
    pin = hashlib.sha256((root / "receipt.json").read_bytes()).hexdigest()
    monkeypatch.setattr(source.transfer_prior_release, "FIT", pin)
    loaded = source.load("fit")
    assert loaded.menu == "sample" and loaded.sha256 == pin and not loaded.values.flags.writeable
    np.testing.assert_array_equal(loaded.values, lookup.decode(frame))
    with pytest.raises(ValueError, match="changed public role"):
        source._read(root, pin, dict(proof, role="receiver"))
    with pytest.raises(ValueError, match="existing"):
        issue.publish(proof, frame, valid)
    wrong = frame.copy()
    wrong[0, 0, 0] ^= 1
    wrong.tofile(root / "values")
    with pytest.raises(ValueError, match="changed public evidence"):
        source.load("fit")
    content = json.loads((root / "receipt.json").read_bytes())
    (root / "receipt.json").write_text(json.dumps(content))
    with pytest.raises(ValueError, match="changed public receipt"):
        source.load("fit")


def test_unexpected_flags_and_padding_rejected_before_release(monkeypatch, tmp_path):
    proof, frame, valid = tiny(monkeypatch, tmp_path)
    for position, column, value in [(0, 6, 64), (1, 0, 2)]:
        bad = frame.copy()
        bad[0, position, column] = value
        with pytest.raises(ValueError, match="invalid public columns"):
            issue.publish(proof, bad, valid)


def test_counts_handle_tied_truth_padding_and_complete_derangement():
    from scripts.discovery import transfer_prior_audit as audit

    values = np.zeros((3, 4, 12), np.float32)
    values[:, :3, 1] = [[2, 2, 0], [2, 1, 1], [3, 1, 0]]
    valid = np.tile([True, True, True, False], (3, 1))
    target = np.array([0, 2, 4])
    donor = np.tile([1, 2, 0, -1], (3, 1))
    got = audit.stats(values, valid, target, donor)
    np.testing.assert_array_equal(got[:2, 1, 0], [0.75, 0.25])
    np.testing.assert_array_equal(got[:2, 1, 1], [0.75, 1.0])
    np.testing.assert_allclose(got[:, 1, 2], [0.75, 5 / 12, 0])
    summary = audit.summarize(got, target < 4, target < 4)
    assert summary["fields"]["pc_synonyms"]["auc"] == 0.5
    assert summary["fields"]["pc_synonyms"]["rr25"] == pytest.approx((0.75 + 5 / 12) / 3)
    donor[0, 1] = 1
    with pytest.raises(ValueError, match="positions"):
        audit.stats(values, valid, target, donor)


def test_measured_pairs_keep_each_key_fixed_and_require_both_directions():
    from scripts.discovery import transfer_prior_audit as audit

    sid = np.array([[101, 102, 103], [102, 101, -1], [103, -1, -1]])
    slots = np.zeros(3, int)
    scores = np.tile([5.0, 4.0, 3.0], (3, 1))
    x = np.repeat(np.clip(sid, 0, None)[..., None], 12, axis=2).astype(np.float32)
    result = audit.reciprocal(sid, slots, x, scores)
    assert result["reciprocal"] == 1 and result["directed"] == 3
    assert result["fields"]["pc_synonyms"]["assigned"] == 0.5
    assert result["fields"]["pc_synonyms"]["directed"] == pytest.approx(1 / 3)
    assert result["control"]["assigned"] == 1.0
    x[0, 1] += 1
    with pytest.raises(ValueError, match="spectrum"):
        audit.reciprocal(sid, slots, x, scores)
