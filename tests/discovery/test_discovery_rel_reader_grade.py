"""Physical menu, calibrated miss, rank tie and simultaneous uncertainty contracts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_reader_grade as judge


def fixture():
    scores = np.array([[-1, -3, 0], [1, 0, -1], [3, 2, 1], [7, 0, 0]], np.float32)
    sid = np.array([[34, 35, -1], [71, 72, 73], [80, 81, 82], [10, -1, -1]], np.int32)
    menu = SimpleNamespace(role="receiver", scores=scores, sid=sid, valid=sid >= 0, sha256="m")
    labels = SimpleNamespace(
        target=np.array([1, 3, 3, 0]),
        indexed=np.array([True, False, True, True]),
        family=np.array([4, 4, 8, 7]),
    )
    z = np.tile(np.where(menu.valid, scores, -np.inf), (5, 1, 1))
    z[-1, 0, 1] = 1
    tape = SimpleNamespace(
        menu="m",
        sha256="a",
        arms=tuple(reversed(judge.READERS)),
        logits=z,
        miss=np.zeros(z.shape[:2], np.float32),
    )
    return menu, labels, tape


def test_arm_reorder_preserves_probabilities_and_native_zero_for_two_kinds_of_miss():
    menu, labels, tape = fixture()
    judge.verify_tape(tape, "a", menu)
    rank, costs, prob, _ = judge.evaluate(menu, labels, tape)
    assert rank.shape == (4, 6, 3)
    assert rank[:, -1, 0].tolist() == [0.5, 0, 0, 1]
    assert rank[:, 0, 0].tolist() == [1, 0, 0, 1]
    assert np.all(rank[[1, 2]] == 0)
    expected = np.c_[tape.logits[-1], tape.miss[-1]].astype(float)
    expected = np.exp(expected) / np.exp(expected).sum(1, keepdims=True)
    np.testing.assert_allclose(prob[:, 0], expected[:, -1])
    np.testing.assert_allclose(costs[:, 0, 0], -np.log(expected[np.arange(4), labels.target]))
    np.testing.assert_allclose(costs[:, 0, 2], (prob[:, 0] - (labels.target == 3)) ** 2)
    assert np.array_equal(costs[[1, 2], :, 0], costs[[1, 2], :, 1])


@pytest.mark.parametrize(
    "error", ["menu", "arm", "shape", "dtype", "infinite", "padding", "nan", "miss", "role", "pin"]
)
def test_rejects_ambiguous_support_before_label_attachment(error):
    menu, _, tape = fixture()
    if error == "menu":
        tape.menu = "z"
    if error == "arm":
        tape.arms = ("ce", *tape.arms[1:])
    if error == "shape":
        tape.logits = tape.logits[:, :-1]
    if error == "dtype":
        tape.logits = tape.logits.astype(float)
    if error == "infinite":
        tape.logits[0, 0, 1] = -np.inf
    if error == "padding":
        tape.logits[0, 0, 2] = 0
    if error == "nan":
        tape.logits[0, 0, 2] = np.nan
    if error == "miss":
        tape.miss[0, 0] = np.inf
    if error == "role":
        menu.role = "fit"
    if error == "pin":
        tape.sha256 = "z"
    with pytest.raises(ValueError):
        judge.verify_tape(tape, "a", menu)


@pytest.mark.parametrize("bad", [-1, 2, 4])
def test_invalid_target_or_truncated_candidate_rejected(bad):
    menu, labels, tape = fixture()
    labels.target[0] = bad
    with pytest.raises(ValueError):
        judge.evaluate(menu, labels, tape)


def test_tied_first_and_cutoff_match_expected_reciprocal_credits():
    z = np.full((4, 28), -np.inf, dtype=np.float32)
    z[0, :2] = [-13.00009, -13.0001]
    z[1, :24], z[1, 24:27] = 120, [100.0007, 100, 99.9995]
    z[2] = 3
    z[3, :2] = [0.000011, 0]
    earned, tied = judge.positions(z, np.array([1, 25, 26, 1]))
    assert tied.tolist() == [1, 2, 27, 0]
    np.testing.assert_allclose(earned[0], [0.75, 0.5, 1])
    np.testing.assert_allclose(earned[1], [1 / 75, 0, 1 / 3])
    np.testing.assert_allclose(earned[2], [sum(1 / i for i in range(1, 26)) / 28, 1 / 28, 25 / 28])
    np.testing.assert_allclose(earned[3], [0.5, 0, 1])


def test_molecular_ranks_exclude_dominant_null_and_loss_is_finite_for_extreme_logits():
    z = np.array([[1e30, 1e30], [1e30, -1e30], [-1e30, -np.inf], [1e30, -np.inf]], dtype=np.float32)
    miss = np.array([1e30, 1e30, 1e30, -1e30], dtype=np.float32)
    target = np.array([0, 0, 0, 2])
    cost, p = judge.posterior(z, miss, target)
    assert np.isfinite(cost).all()
    np.testing.assert_allclose(cost[:2, 0], np.log([3, 2]))
    np.testing.assert_allclose(p, [1 / 3, 1 / 2, 1, 0])
    np.testing.assert_allclose(cost[2:, 0], 2e30)
    assert judge.positions(z, target)[0][:, 0].tolist() == [0.75, 1, 1, 0]
    bins = judge.calibration(p, target == 2)
    assert bins[9]["frequency"] == 0 and bins[0]["frequency"] == 1


def test_family_draws_resample_whole_clusters_and_detect_concentration():
    # Repeated owners in one family receive the same resampling weight.
    family = np.array([101, 101, 101, 200])
    rank = np.zeros((4, 6, 3))
    rank[:3, 0, 0] = 1
    costs = np.zeros((4, 5, 3))
    costs[3, 2, 0] = 2
    row = judge.summarize(family, np.zeros(4, bool), rank, costs, np.zeros((4, 5)), draws=512)
    assert row["families"] == 2 and row["largest_family_share"] == 0.75
    assert row["effective_families"] == pytest.approx(1.6)
    contrasts = row["matched"]
    assert len(contrasts) == 15
    assert sum("nll" in v for v in contrasts.values()) == 10
    assert "nll" not in row["scores"]["structure"]
    assert contrasts["joint - structure"]["rr25"]["delta"] == 0.75
    assert contrasts["joint - structure"]["rr25"]["bootstrap95"] == [0, 1]
    assert contrasts["joint - prior"]["nll"]["delta"] == -0.5
    assert contrasts["joint - prior"]["nll"]["bootstrap95"] == [-2, 0]
    assert contrasts["ce - structure"]["rr25"]["simultaneous95"] == [0, 0]
    assert json.dumps(row, allow_nan=False)


def test_no_fabricated_key_loss_or_intervals_for_one_cluster_of_misses():
    menu, labels, tape = fixture()
    rank, costs, prob, _ = judge.evaluate(menu, labels, tape)
    m = labels.target == 3
    row = judge.summarize(np.array([1, 1]), m[m], rank[m], costs[m], prob[m])
    assert row["matched"] == {}
    assert row["scores"]["joint"]["nll_given_hit"] is None
    assert row["miss_frequency"] == 1.0
    assert json.dumps(row, allow_nan=False)


def test_binary_membership_does_not_treat_padding_as_contact():
    source = np.array([-1, -1, 2, 7, 7, 9])
    assert judge.contacts(np.array([9, -1, 7, 6, 2, 10]), source).tolist() == [1, 0, 2, 0, 1, 0]


def test_turnover_preserves_denominator_and_decomposes_rr():
    menu, labels, tape = fixture()
    rank, _, _, _ = judge.evaluate(menu, labels, tape)
    values = judge.turnover(rank)
    assert values["joint"] == dict(wins=1, losses=0, gains=0.125, cost=0, first_preserved=1)
    for i, name in enumerate(judge.READERS):
        assert values[name]["gains"] - values[name]["cost"] == pytest.approx(
            (rank[:, i, 0] - rank[:, -1, 0]).mean()
        )


@pytest.mark.parametrize("key", ["logits", "miss"])
def test_scan_disruption_is_an_identity_for_single_scan_groups(key):
    _, _, tape = fixture()
    singleton = np.array([False, True, True, True])
    judge.verify_singletons(tape, singleton)
    getattr(tape, key)[tape.arms.index("scans"), 1] += 0.01
    with pytest.raises(ValueError, match="one-scan"):
        judge.verify_singletons(tape, singleton)


def test_reader_score_support_is_verified_before_judge_can_read_labels(monkeypatch):
    from scripts.discovery import rel_reader_issue

    menu, _, tape = fixture()
    tape.logits[0, 0, 2] = -12.0
    monkeypatch.setattr(rel_reader_issue, "load", lambda *_: tape)
    monkeypatch.setattr(judge.rel_issue, "load_receiver", lambda: menu)
    monkeypatch.setattr(judge.rel_issue_grade, "attach", lambda *_: pytest.fail("labels opened too early"))
    with pytest.raises(ValueError, match="padding"):
        judge.run("a", "fit")


def test_shared_support_requires_same_composition_native_band_and_reached_target():
    group = np.array([2, 2, 2, 3, 3, 3, 3, 3, 3])
    positions = np.array([0, 0, 1, 24, 25, 1, 127, 128, 128])
    exposed = np.array([True, False, True, True, False, False, False, True, False])
    contact, never = judge.shared_support(group, positions, exposed, 128)
    assert np.flatnonzero(contact).tolist() == [0, 3]
    assert np.flatnonzero(never).tolist() == [1, 5]


def test_removing_one_family_uses_all_its_owners():
    group = np.array([8, 8, 8, 2, 3])
    rank = np.zeros((5, 6, 3))
    rank[:3, 0, 0] = 1
    rank[3, -1, 0] = 1
    stats = judge.omit_family(group, rank)["joint"]
    assert stats == dict(low=-0.5, high=0.75, equal_family_mean=0)


def test_fit_contact_oracle_distinguishes_censored_positives_and_misses():
    from scripts.discovery import rel_reader_contact

    z = np.array([[4, 2, 2], [3, 2, 1], [1, -np.inf, -np.inf]], np.float32)
    target = np.array([1, 2, 3])
    seen = np.array([[True, False, False], [False, False, False], [True, False, False]])
    all_fit = seen.copy()
    all_fit[1, :2] = True
    counts, _, gain = rel_reader_contact.audit(z, target, seen, all_fit, np.ones(3, bool))
    assert counts == dict(wrong=2, wrong_fit=1, lost_first=2, lost_first_fit=1)
    np.testing.assert_allclose(gain, [[1 / 3, 0, 1 / 3], [0, 2 / 3, 2 / 3], [0, 0, 0]])
    all_fit[0, 1] = True
    with pytest.raises(ValueError, match="target"):
        rel_reader_contact.audit(z, target, seen, all_fit, np.ones(3, bool))
