"""Selection, cluster pairing, release completeness and alias failure cases."""

import json

import numpy as np
import polars as pl
import pytest

from casmi.eval.replay import Judge
from casmi.metric import grouped_rr
from scripts.posterior import leaderboard as lb


@pytest.fixture
def panel():
    family = np.repeat(np.arange(18), 4)
    idx = np.arange(len(family)) % 4
    cells = {
        "v13_C1": idx == 0,
        "v13_C2": (idx == 1) | ((idx == 2) & (family % 2 == 1)),
        "np250": idx == 1,
    }
    cells["v13_C1C2"] = cells["v13_C1"] | cells["v13_C2"]
    cells["c3"] = ~cells["v13_C1C2"]
    return family, cells


def test_joint_bands_match_resampling_full_family_rows_through_every_comparison(panel):
    family, cells = panel
    rng = np.random.default_rng(12)
    names = [lb.CONTROL, "fit/rival", "fit/alternative"]
    x = rng.random((len(family), 7))
    menu = {name: (x[:, j], x[:, j + 3]) for j, name in enumerate(names)}
    report = lb.compare(family, cells, menu, {n: n for n in names}, x[:, -1], draws=155)
    counts = np.random.default_rng(20261211).multinomial(18, np.full(18, 1 / 18), size=155)
    draws = []
    for c in np.vstack([np.ones(18, dtype=int), counts]):
        row = {k: np.repeat(x[m], c[family[m]], axis=0).mean(0) for k, m in cells.items()}
        row["exact"] = 0.85 * row["v13_C1C2"] + 0.15 * row["c3"]
        draws.append(row)
    maxima = np.zeros(155)
    headline = np.zeros(155)
    for k in draws[0]:
        vals = np.array([d[k] for d in draws])
        for mode, offset in (("full", 0), ("cleared", 3)):
            for j, name in enumerate(names):
                for ref, col in (("v32", 6), ("source_open", offset)):
                    change = vals[:, j + offset] - vals[:, col]
                    rec = report["candidates"][name][mode][k][ref]
                    assert rec["delta"] == pytest.approx(change[0])
                    se = change[1:].std(ddof=1)
                    assert rec["se"] == pytest.approx(se)
                    if se > 0:
                        z = abs(change[1:] - change[0]) / se
                        maxima = np.maximum(maxima, z)
                        if k == "exact" and mode == "full":
                            headline = np.maximum(headline, z)
    assert report["headline_critical95"] == pytest.approx(np.quantile(headline, 0.95))
    assert report["joint_critical95"] == pytest.approx(np.quantile(maxima, 0.95))
    lo, hi = report["joint_critical_rank_sensitivity"]
    assert lo <= report["joint_critical95"] <= hi
    rec = report["candidates"]["fit/rival"]["full"]["exact"]["source_open"]
    assert rec["joint95"][0] == pytest.approx(rec["delta"] - np.quantile(maxima, 0.95) * rec["se"])


def test_no_relabelling_a_cleared_loss_or_a_recompiled_control(panel):
    family, cells = panel
    c = np.full(len(family), 0.4)
    menu = {lb.CONTROL: (c, c), "signed/source_open": (c - 0.1, c), "signed/rival": (c + 0.4, c - 0.2)}
    result = lb.compare(family, cells, menu, {n: n for n in menu}, c + 0.1, draws=64)
    win = "signed/rival"
    assert result["summary"]["exact"]["positive_lower_bounds"] == [win]
    assert result["summary"]["broad"]["positive_points"] == []
    assert result["summary"]["reversed_vs_source_open"] == [win]
    assert result["candidates"][win]["full"]["exact"]["signed_control"]["delta"] == pytest.approx(0.5)
    assert result["candidates"][win]["full"]["exact"]["source_open"]["delta"] == pytest.approx(0.4)
    assert result["summary"]["exact"]["best_minimum_lower_point_upper"] == pytest.approx([0.3] * 3)
    assert result["summary"]["broad"]["best_minimum_lower_point_upper"][2] < 0


def test_unmatched_archive_is_a_separate_stress_and_sensitivity_retains_denominator(panel):
    family, cells = panel
    clean = cells["c3"] & (family != 1)
    cells["masked_unexposed"] = clean
    c = np.full(len(family), 0.3)
    x = np.where(cells["c3"] & (family == 1), 0.0, 0.8)
    choices = {lb.CONTROL: (c, c - 0.1), "fit/g": (x, c)}
    out = lb.compare(family, cells, choices, {n: n for n in choices}, c + 0.2, draws=64)
    assert out["summary"]["broad"]["positive_points"] == ["fit/g"]
    assert out["summary"]["broad_with_unmatched_v32_stress"]["positive_points"] == []
    point = out["candidates"]["fit/g"]["full"]
    assert point["exact_unexposed"]["score"] == pytest.approx(0.8)
    assert point["exact"]["score"] < 0.8


def test_compact_slots_recover_truth_alias_and_dedupe_rivals():
    panel = pl.DataFrame(dict(uid=["a", "b"], truth_key=["T", "U"]))
    ledger = pl.DataFrame(
        dict(
            uid=["a"] * 4 + ["b"], metric_key=list("12345"), mk=list("RRTTV"), representative=[1, 1, 2, 2, 4]
        )
    )
    judge = Judge.build(panel, ledger)
    slots = np.array([1, 2, 4])
    starts, truth = lb._layout(ledger, judge, slots, judge.starts)
    compact = np.nan_to_num(grouped_rr(starts, truth, np.array([2, 2, 1])), nan=0)
    np.testing.assert_array_equal(compact, judge.rr(np.array([2, 2, 2, 2, 1])))
    np.testing.assert_array_equal(compact, [0.75, 0.0])
    wrong = ledger.with_columns(representative=pl.Series([2, 1, 2, 2, 4]))
    with pytest.raises(ValueError, match="unrelated"):
        lb._layout(wrong, judge, slots, judge.starts)


def test_exact_fingerprint_includes_cleared_probabilities_and_score_bytes():
    slots = np.arange(4)
    questions = np.array([0])
    tape = {k: slots.astype(np.float32) for k in ("a", "a_clear", "a_evidence")}
    tape.update(a_miss=np.array([0.2]), a_clear_miss=np.array([0.8]))

    def fingerprint():
        return lb._arm(tape, "a", True, slots, questions)[1]

    first = fingerprint()
    assert first == fingerprint()
    tape["a_clear_miss"][0] += 1e-8
    assert fingerprint() != first
    tape["a_clear_miss"][0] = 0.8
    tape["a"][0] = -0.0
    assert fingerprint() != first
    tape["a"][1] = np.nan
    with pytest.raises(ValueError, match="malformed"):
        fingerprint()


def test_unknown_missing_and_newly_sealed_runs_cannot_be_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(lb, "RUNS", {"fit": ("factorial", "sha")})
    monkeypatch.setattr(lb, "PENDING", ("later",))
    with pytest.raises(ValueError, match="missing registered"):
        lb._census(tmp_path)
    (tmp_path / "fit").mkdir()
    (tmp_path / "fit/train.json").touch()
    assert lb._census(tmp_path) == {"later": "pending"}
    (tmp_path / "later").mkdir()
    (tmp_path / "later/scores.npz").touch()
    assert lb._census(tmp_path) == {"later": "unsealed"}
    (tmp_path / "later/train.json").touch()
    with pytest.raises(ValueError, match="pin sealed"):
        lb._census(tmp_path)
    (tmp_path / "other").mkdir()
    (tmp_path / "other/scores.npz").touch()
    with pytest.raises(ValueError, match="unregistered"):
        lb._census(tmp_path)


def test_correctly_linked_external_grade_is_still_checked_against_scores(tmp_path):
    path = tmp_path / "report.json"
    meta = {"artifacts": {"scores.npz": "sha"}}
    assert lb._readback(path, meta, "fit", {}) is None
    data = dict(
        fit_sha256="fit",
        receipt=lb.selection.PREP,
        allow_promotion=False,
        scores={"exact": {"a": 0.8}},
        **meta,
    )
    path.write_text(json.dumps(data))
    assert lb._readback(path, meta, "fit", {"a": 0.8})
    with pytest.raises(ValueError, match="disagree"):
        lb._readback(path, meta, "fit", {"a": 0.7})
    with pytest.raises(ValueError, match="unbound"):
        lb._readback(path, meta, "other", {"a": 0.8})


def test_cumulative_report_refuses_replacement_of_an_earlier_fit(tmp_path):
    path = tmp_path / "board.json"
    lb.write_report(path, {"runs": {"fit": {"train_sha256": "original"}}})
    original = path.read_bytes()
    for replacements in ({}, {"fit": {"train_sha256": "different"}}):
        with pytest.raises(ValueError, match="drop previous"):
            lb.write_report(path, {"runs": replacements})
        assert path.read_bytes() == original
