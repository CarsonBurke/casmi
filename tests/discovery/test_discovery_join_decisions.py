"""Single-model competition checks using tiny independent lists."""

import json

import numpy as np
import pytest

from scripts.discovery import join_decisions as trial


def credit(db, answer, candidates, hits, duplicates):
    ranks, audit, evidence = trial.decide(
        np.array(db, np.float32),
        answer,
        np.array(candidates, np.float32),
        np.array(hits, bool),
        np.array(duplicates, bool),
    )
    return trial.grade.credit(np.array(ranks)), audit, evidence


def test_duplicate_truth_cannot_reprice_database_or_dilute_conditional():
    values, audit, scores = credit([0, 0], 0, [999, 100, 0], [1, 0, 0], [1, 1, 0])
    np.testing.assert_allclose(values[:, 0], [0.75, 1, 11 / 18, 0.75, 0.75])
    assert audit == (3, 2, 1, 1, False)
    assert scores[1] == 0 and scores[3] == 999
    assert scores[5] == pytest.approx(1 / 3)


def test_empty_or_absent_stay_in_denominator():
    no_draw, _, _ = credit([0], 0, [], [], [])
    assert no_draw[:, 0].tolist() == [1, 0, 1, 1, 1]
    no_witness, _, _ = credit([0], -1, [100], [0], [0])
    assert no_witness.sum() == 0
    with pytest.raises(ValueError, match="absent witness"):
        credit([1], -1, [0], [1], [1])


def test_tied_rank25_and_disjoint_source_priors():
    ranked, _, _ = credit([10] * 24 + [0], -1, [0], [1], [0])
    assert ranked[:, 0].tolist() == pytest.approx([0, 1, 0.02, 0.04, 1])
    split, _, _ = credit([0] * 10, -1, [100], [1], [0])
    assert split[:, 0].tolist() == pytest.approx([0, 1, 1, 1 / 11, 1])


def test_cached_exact_address_needs_same_formula_and_bytes():
    prior = dict(off=np.array([0, 2, 3]), exact=np.array([[8], [12], [8]]))
    current = dict(off=np.array([0, 2, 2]), exact=np.array([[8], [19]]), prior=np.array([0, -1]))
    repeated = np.array([True, False, False])
    known, status = trial.reuse(current, 0, "prior", prior, repeated)
    assert known.tolist() == [True, False] and status.tolist() == [True]
    for bad in (1, 2, -2):
        current["prior"][0] = bad
        with pytest.raises(ValueError, match="foreign cached graph"):
            trial.reuse(current, 0, "prior", prior, repeated)


def test_equality_requires_more_than_8192_shared_bits():
    target = np.zeros((3, 1152), np.uint8)
    target[1, -1] = 1
    target[2, 1023] = 1
    out = trial.bit_contacts(target, target[:1])
    np.testing.assert_array_equal(out, [[1, 1], [1, 0], [0, 0]])


def test_prior_matches_shape_and_precision():
    good = np.array([1.0, 0.0], np.float32)
    axis = np.array([1, 2])
    trial.check_prices(good, axis)
    for bad in (good[:1], good.astype(float), good * np.nan):
        with pytest.raises(ValueError, match="invalid prices"):
            trial.check_prices(bad, axis)


def test_paired_endpoint_preserves_displacement_and_reach(monkeypatch):
    monkeypatch.setattr(trial.grade, "DRAWS", 64)
    # All families span both strata. The model loses some indexed quality
    # itself, so attributing every raw gain to fewer false positives is wrong.
    n = 12
    missing = np.arange(n) >= n // 2
    family = np.arange(n) % 6
    counts = np.full((n, 6, 5, 2), [25, 0], np.int32)
    audit = np.zeros((n, 6, 5), np.int32)
    for i in range(n // 2):
        counts[i, :, 0, 0] = [0, 1, 25][i % 3]
        counts[i, 3, 0, 0] = counts[i, 5, 0, 0] = [1, 2, 25, 0, 1, 25][i]
        counts[i, 4, 2, 0] = 25
        counts[i, 5, 2, 0] = counts[i, 5, 0, 0]
    counts[6:8, 4, 2, 0] = 0
    counts[7:9, 5, 2, 0] = 1
    audit[6:8, 4, 2] = 1
    audit[7:9, 5, 2] = 1
    truth = trial.grade.credit(counts[:, :4, 0])
    rows = dict(
        missing=missing,
        family=family,
        counts=counts,
        audit=audit,
        scores=np.zeros((n, 6, 6)),
        outside=np.zeros((n, 4), bool),
        rotation_epochs=np.zeros(n),
        counterjoin_contact=np.zeros((n, 2), bool),
    )
    result = trial.describe(rows, truth, missing)
    json.dumps(result, allow_nan=False)
    effect = result["rr25"]["primary"]["delta"]
    raw = truth[:6, 3, 0].mean()
    p = 446 / 18038
    assert effect == pytest.approx([0.5, -1 / 6, (1 - p) * raw - p / 6, 0.85 * raw - 0.15 / 6])
    change = result["support"]["live_both - live_structure"]
    assert [change[k]["n"] for k in ("added", "lost", "shared")] == [1, 1, 1]
    assert sum(x["delta"][0] for x in change.values()) == pytest.approx(-1 / 6)
