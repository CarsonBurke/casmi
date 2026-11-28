"""Signed role, target, and wrong-spectrum checks for the confidence runner."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from scripts.specworld.train_judge import (
    PERM,
    ConfidenceRoles,
    Split,
    _confidence_calibration,
    _verify_perm_generated,
    _verify_rollouts,
    _verify_wrong_scans,
)


def _write(frame, path):
    frame.write_parquet(path)
    return path


def _roles():
    return pl.DataFrame({
        "qid": [3, 3, 5],
        "slot": [0, 1, 0],
        "ik14": ["alternate", "sampled", "reference"],
        "key": ["a", "b", "c"],
        "is_true": [False, True, True],
        "from_db": [True, False, True],
    })


def test_exact_confidence_addresses_signed_order_without_morgan_targets(tmp_path):
    rows = _roles()
    split = Split(
        _write(pl.DataFrame({"qid": [3, 5], "truth_key": ["b", "c"]}), tmp_path / "queries.parquet"),
        _write(rows, tmp_path / "roles.parquet"),
    )
    targets = ConfidenceRoles.open("fit", split)
    batch = SimpleNamespace(
        mol=SimpleNamespace(cand_valid=torch.tensor([[True, False], [True, True]])),
        slot_rows=np.array([[2, -1], [0, 1]]),
        correct=torch.tensor([[True, False], [False, True]]),
    )
    posed = np.array([5, 3])
    packed, db, gen = targets.pack(posed, batch)
    assert (db, gen) == (2, 1)
    torch.testing.assert_close(packed[0], batch.mol.cand_valid)
    torch.testing.assert_close(packed[1], batch.correct)
    torch.testing.assert_close(packed[2], torch.tensor([[True, False], [True, False]]))

    batch.slot_rows[1] = [1, 0]
    with pytest.raises(ValueError, match="candidate order"):
        targets.pack(posed, batch)
    with pytest.raises(ValueError, match="unregistered query"):
        targets.pack(np.array([3, 100]), batch)

    _write(rows.with_columns(pl.lit(False).alias("is_true")), split.candidates)
    with pytest.raises(ValueError, match="differ from the registered metric key"):
        ConfidenceRoles.open("fit", split)


def test_rollouts_bind_checkpoint_and_issued_roles(tmp_path):
    from scripts.specworld.judge_rollouts import ROLLOUT_FORMAT
    from scripts.specworld.train_judge import PANELS, TRAIN_SPLITS

    rows = _roles()
    roles = pl.DataFrame({
        "qid": [3], "owner": [7], "scans": [[15]], "formula": ["CH4"], "truth_key": ["b"],
    })
    splits = {}
    for name in (*TRAIN_SPLITS, *PANELS):
        include_draw = name in ("fit", "w1-disjoint", "np500-table", PERM)
        scope = rows.filter(pl.col("qid") == 3)
        if not include_draw:
            scope = scope.filter("from_db")
        queries = roles.with_columns(generator_scans=pl.col("scans"), wrong_scans=pl.lit([88])) if name == "fit" else roles
        splits[name] = Split(
            _write(queries, tmp_path / f"{name}-query.parquet"),
            _write(scope, tmp_path / f"{name}.parquet"),
        )
    rows_in_tape = ("fit", "source-calibration", "w1", "np500")
    draws = pl.DataFrame({
        "split": [name for name in rows_in_tape for _ in range(3)],
        "qid": [3] * 12,
        "draw": [0, 1, 2] * 4,
        "ik14": ["sampled", "alias", None] * 4,
        "key": ["b", "b", None] * 4,
        "valid": [True, True, False] * 4,
        "issued": [True, False, False] + [False] * 3 + [True, False, False] * 2,
        "smiles": ["[CH4]", "C", None] * 4,
        "formula": ["CH4"] * 12,
    })
    query_path = _write(
        pl.concat([roles.with_columns(pl.lit(name).alias("split")) for name in TRAIN_SPLITS]).rename({"truth_key": "key"}),
        tmp_path / "training-queries.parquet",
    )
    checkpoint = tmp_path / "generator.pt"
    checkpoint.write_bytes(b"generator")
    proof = tmp_path / "receipt.json"
    tape = tmp_path / "rollout.parquet"
    upstream = {
        "generator_checkpoint": checkpoint, "generator_rollout_receipt": proof,
        "generator_rollouts": tape, "generator_training_queries": query_path,
    }

    def bind_draws(frame):
        _write(frame, tape)
        checks = {name: {"digest": receipt.file_digest(path)} for name, path in upstream.items() if path.exists()}
        proof.write_text(json.dumps({
            "inputs": {"generator_checkpoint": checks["generator_checkpoint"]["digest"]},
            "outputs": {
                "generator_rollouts": checks["generator_rollouts"]["digest"],
                "training_queries": checks["generator_training_queries"]["digest"],
            },
            "config": {"format": ROLLOUT_FORMAT, "draws": 3, "issue_cap": 2, "fit_queries": 1, "calibration_queries": 1},
        }))
        return checks

    bindings = bind_draws(draws)
    _verify_rollouts(splits, upstream, bindings)
    proof.write_text("{}")
    with pytest.raises(ValueError, match="does not bind"):
        _verify_rollouts(splits, upstream, bindings)

    bad = bind_draws(draws.with_columns((pl.col("draw") == 2).alias("issued")))
    with pytest.raises(ValueError, match="valid attempt ordinal"):
        _verify_rollouts(splits, upstream, bad)
    wrong_scope = (pl.col("split") == "fit") & (pl.col("draw") != 2)
    bad = bind_draws(draws.with_columns(
        pl.when(wrong_scope).then(pl.col("draw") == 1).otherwise(pl.col("issued")).alias("issued"),
    ))
    with pytest.raises(ValueError, match="issued sampled"):
        _verify_rollouts(splits, upstream, bad)


def test_confidence_guard_rejects_missing_or_same_owner_wrong_scan():
    members = pl.LazyFrame({"owner": [1, 2], "measured": [[10, 11], [20]]})
    owner_keys = pl.LazyFrame({"owner": [1, 2], "measured_key": ["a", "b"]})
    queries = pl.LazyFrame({"owner": [1], "truth_key": ["a"], "scans": [[10]], "wrong_scans": [[20]]})
    _verify_wrong_scans(queries, members, owner_keys)
    _verify_wrong_scans(queries.with_columns(wrong_keys=pl.lit(["b"])), members, owner_keys)
    with pytest.raises(ValueError, match="differ from measured donor keys"):
        _verify_wrong_scans(queries.with_columns(wrong_keys=pl.lit(["c"])), members, owner_keys)

    for wrong in ([], [10], [None], None):
        bad = queries.with_columns(pl.lit(wrong, dtype=pl.List(pl.Int64)).alias("wrong_scans"))
        with pytest.raises(ValueError, match="nonempty wrong scans disjoint"):
            _verify_wrong_scans(bad, members, owner_keys)
    bad = queries.with_columns(pl.lit([11]).alias("wrong_scans"))
    with pytest.raises(ValueError, match="different measured owners"):
        _verify_wrong_scans(bad, members, owner_keys)
    alias_keys = owner_keys.with_columns(pl.lit("a").alias("measured_key"))
    with pytest.raises(ValueError, match="metric keys"):
        _verify_wrong_scans(queries, members, alias_keys)


def test_confidence_swapguard_matches_generated_drawing_set_and_reports_sources(tmp_path):
    right = _roles()
    wrong = right.with_columns(pl.when(pl.col("from_db")).then(pl.lit("other")).otherwise(pl.col("ik14")).alias("ik14"))
    splits = {
        "np500-table": Split(tmp_path, _write(right, tmp_path / "right.parquet")),
        PERM: Split(tmp_path, _write(wrong.reverse(), tmp_path / "perm.parquet")),
    }
    _verify_perm_generated(splits)
    _write(wrong.filter("from_db"), splits[PERM].candidates)
    with pytest.raises(ValueError, match="same nonempty generated drawings"):
        _verify_perm_generated(splits)

    policy = right.with_columns(
        pred_exact_match=pl.Series([0., .5, 1.]),
    )
    calibration = _confidence_calibration(policy)
    assert calibration["generated"]["exact_brier"] == pytest.approx(.25)
    assert calibration["db"]["exact_brier"] == 0.
    wrong_report = _confidence_calibration(policy, wrong_spectra=True)
    assert wrong_report["generated"] == {
        "n": 1, "mean_pred_exact": .5, "exact_brier_null": .25,
    }


def test_held_predictions_keep_residual_out_of_the_locked_fusion(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from scripts.specworld import train_judge

    rows = _roles().with_columns(pl.lit(0.).alias("baseline"))
    queries = pl.DataFrame({"qid": [3, 5], "family": ["a", "b"], "truth_key": ["b", "c"], "heavy": [False, False]})
    split = Split(_write(queries, tmp_path / "queries.parquet"), _write(rows, tmp_path / "roles.parquet"))
    targets = ConfidenceRoles.open("held", split)
    plan = train_judge.Plan("stub", {"held": split}, {}, {}, {}, {"held": targets})
    batch = SimpleNamespace(
        mol=SimpleNamespace(cand_valid=torch.tensor([[True, True], [True, False]])),
        slot_rows=np.array([[0, 1], [2, -1]]),
        correct=torch.tensor([[False, True], [True, False]]),
        from_db=torch.tensor([[True, False], [True, False]]),
        spec=None,
        physics=None,
        source_feat=None,
    )
    backend = SimpleNamespace(batches=lambda *_: iter([(np.array([3, 5]), batch)]))
    exact_logits = torch.tensor([[.2, .1], [.3, -torch.inf]])
    out = SimpleNamespace(
        spec_logits=exact_logits,
        total_logits=exact_logits + .25,
        pred_tanimoto_residual=torch.tensor([[.7, -.2], [.3, 0.]]),
        pred_exact_match=torch.tensor([[0., .4], [.5, 0.]]),
        p_absent=torch.tensor([.1, .2]),
        diff_indices=torch.tensor([[0, 1], [0, 1]]),
        diff_valid=torch.tensor([[[False, True], [True, False]], [[False, False], [False, False]]]),
    )
    monkeypatch.setattr(torch, "autocast", lambda *_, **__: nullcontext())
    monkeypatch.setattr(train_judge, "static_candidate_bag", lambda _: None)
    stage_a = torch.tensor([[.3, 0.], [.3, -torch.inf]])
    scored, scored_queries = train_judge._scores(
        lambda *_: (out, stage_a), backend, "held", plan, tmp_path, with_stage_a=True,
    )
    np.testing.assert_allclose(scored["confidence_logits"].to_numpy(), [.2, .5, .8])
    np.testing.assert_allclose(scored["pred_exact_match"].to_numpy(), [0., .4, .5])
    assert not {"pred_tanimoto", "pred_tanimoto_residual"}.intersection(scored.columns)
    assert scored_queries["truth_has_isodiff_rival"].to_list() == [True, False]
    np.testing.assert_allclose(scored_queries["max_isodiff_delta"].to_numpy(), [.1, 0.])

    panels = ("np500-table", PERM)
    report_plan = train_judge.Plan(
        "stub", {}, {}, {}, {name: pl.Series("qid", [99]) for name in panels},
        {name: targets for name in panels},
    )
    judge = SimpleNamespace(eval=lambda: None, with_stage_a=lambda: None)
    monkeypatch.setattr(train_judge, "PANELS", panels)
    monkeypatch.setattr(torch, "compile", lambda fn, **_: fn)
    monkeypatch.setattr(train_judge, "_scores", lambda *_, **__: (scored, scored_queries))
    report = train_judge.evaluate(judge, backend, report_plan, tmp_path)
    gate = report["swapguard"]["pred_exact_match"]
    assert gate["median_rho"] == pytest.approx(1.) and gate["rho_cap"] == .12
    assert gate["perm_mrr"] == 1. and gate["passed"] is False
