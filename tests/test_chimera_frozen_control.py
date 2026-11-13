import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_frozen_control as frozen
from casmi.studies import poe


def fixture():
    rng = np.random.default_rng(2)
    qid = np.repeat(np.arange(10), 3)
    truth = np.arange(len(qid)) % 3 == 0
    truth[qid == 9] = False
    control = pl.DataFrame({"qid": qid, "ik14": [f"c{i}" for i in range(len(qid))], "is_true": truth,
                            "x": rng.normal(size=len(qid)), "flag": rng.random(len(qid)) > .5})
    q = pl.DataFrame({"qid": np.arange(10), "fold": np.arange(10) % 5,
                      "wh": [0., *range(1, 10)], "cls": ["C2", "C3"] * 5})
    new = pl.DataFrame({"qid": [1, 3, 5, 7, 9], "ik14": [f"new{i}" for i in range(5)],
                        "is_true": [False] * 4 + [True], "x": [1e9] * 5, "flag": [True] * 5})
    treatment = pl.concat([control, new]).sort("qid", "ik14")
    def clear(table):
        return table.with_columns(pl.when(pl.col("is_true")).then(False).otherwise(pl.col("flag")).alias("flag"))

    theta = [rng.normal(size=poe.KNOTS + 1) for _ in range(5)]
    return control, clear(control), treatment, clear(treatment), q, theta


def original_oracle(control, clear, target, target_clear, q, theta):
    """Independent full-table encoding using only original control training rows."""
    qids = q["qid"].to_numpy()
    cid, tid = control["qid"].to_numpy(), target["qid"].to_numpy()
    s, sc, saved_stats = np.empty(target.height), np.empty(target.height), []
    for k in range(5):
        trainq = q.filter((pl.col("fold") != k) & (pl.col("wh") > 0))["qid"].to_numpy()
        x = control["x"].filter(np.isin(cid, trainq)).cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
        stats = {"x": (float(x.mean()), float(x.std()) or 1.)}
        a, c = poe.Design(target, ["x"], ["flag"], stats), poe.Design(target_clear, ["x"], ["flag"], stats)
        heldq = q.filter(pl.col("fold") == k)["qid"].to_numpy()
        lists = poe.Lists(tid, target["is_true"].to_numpy(), heldq)
        values = poe.score_rows(theta[k], a.idx, a.frac, a.flags, lists.rows, a.flag_off)
        cleared = values.copy()
        cleared[lists.true_flat] = poe.score_rows(theta[k], c.idx, c.frac, c.flags, lists.true_rows, c.flag_off)
        s[lists.rows], sc[lists.rows] = values, cleared
        saved_stats.append(stats)
    return frozen.candidate_rr(tid, target["is_true"].to_numpy(), qids, s, sc), saved_stats


def test_expanded_training_outliers_never_enter_control_statistics_or_fitting(monkeypatch):
    control, clear, treatment, treatment_clear, q, theta = fixture()
    frozen.prove_non_c3_rows(control, treatment, q)
    expected_control, stats = original_oracle(control, clear, control, clear, q, theta)
    expected_treatment, _ = original_oracle(control, clear, treatment, treatment_clear, q, theta)
    original_stats = frozen.train_stats
    seen = []

    def checked_stats(frame, cont, rows):
        assert frame.equals(control)
        seen.append(frame.height)
        return original_stats(frame, cont, rows)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("counterfactual must never optimize")

    monkeypatch.setattr(frozen, "train_stats", checked_stats)
    monkeypatch.setattr(poe.Combiner, "fit", forbidden_fit)
    got_control, got_treatment, got_stats = frozen.frozen_replay(control, clear, treatment, treatment_clear, q,
                                                               ["x"], ["flag"], lambda k: theta[k], expected_control)
    np.testing.assert_array_equal(got_control, expected_control)
    np.testing.assert_array_equal(got_treatment, expected_treatment)
    assert len(seen) == 5
    assert [row["stats"] for row in got_stats] == stats
    assert abs(treatment["x"].mean() - control["x"].mean()) > 1e8
    non_c3 = (q["cls"] != "C3").to_numpy()
    np.testing.assert_array_equal(got_control[non_c3], got_treatment[non_c3])


def test_control_rr_parity_failure_happens_before_any_treatment_scoring(monkeypatch):
    control, clear, treatment, treatment_clear, q, theta = fixture()
    original = frozen.fold_scores
    calls = []

    def checked(*args):
        assert args[0].height == control.height
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(frozen, "fold_scores", checked)
    with pytest.raises(ValueError, match="OOF RR replay mismatch"):
        frozen.frozen_replay(control, clear, treatment, treatment_clear, q, ["x"], ["flag"], lambda k: theta[k],
                             np.full(q.height, -1.))
    assert len(calls) == 5


@pytest.mark.parametrize("defect", ["changed", "added", "removed", "truth_changed"])
def test_old_non_c3_row_proof_rejects_even_rank_preserving_changes(defect):
    control, _, treatment, _, q, _ = fixture()
    if defect == "changed":
        treatment = treatment.with_columns(pl.when(pl.col("qid") == 0).then(pl.col("x") + 1e-8).otherwise(pl.col("x")).alias("x"))
    elif defect == "truth_changed":
        treatment = treatment.with_columns(pl.when(pl.col("qid") == 0).then(False).otherwise(pl.col("is_true")).alias("is_true"))
    elif defect == "added":
        treatment = pl.concat([treatment, control.head(1).with_columns(pl.lit("new_non_C3").alias("ik14"))])
    else:
        treatment = treatment.filter(pl.col("ik14") != "c0")
    with pytest.raises(ValueError):
        frozen.prove_non_c3_rows(control, treatment, q)
