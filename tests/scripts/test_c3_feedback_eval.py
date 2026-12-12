import hashlib

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch import c3_feedback_eval as feedback

A, B, C, D = [letter * 14 for letter in "ABCD"]


def _case(tmp_path, monkeypatch, z_other=False, *, strata=(0, 0, 1, 0)):
    monkeypatch.setattr(feedback, "SIZES", {"z_np": 3, "z_other": 1})
    inputs, draws, scores = (tmp_path / name for name in ("inputs", "draws", "scores"))
    for root in (inputs, draws, scores):
        root.mkdir()
    queries = pl.DataFrame({"panel": ["clean_z"] * 4, "qid": [1, 2, 3, 4], "pool": ["z_np"] * 3 + ["z_other"],
                            "formula": ["C2H6"] * 4, "stratum": pl.Series(strata, dtype=pl.Int64)})
    q = inputs / "queries.parquet"
    queries.write_parquet(q)
    truth = inputs / "truths.parquet"
    queries.with_columns(mkey=pl.lit(A)).write_parquet(truth)
    seal = inputs / "panels.json"
    receipt.write(seal, {"outputs": {p.name: {"path": str(p), **receipt.file_digest(p)} for p in (q, truth)}})
    receipt.write(inputs / "manifest.json", {"inputs": {str(seal): receipt.file_digest(seal)}})
    keys = {"round1": [B, C, None], "empty": [D, D, None], "writer": [B, A, None], "verifier": [A, None, None]}
    attempts = []
    for lane in feedback.LANES:
        for draw in range(3):
            for qid in ((1, 2, 4) if z_other else (1, 2)):
                k = keys[lane][draw] if qid == 1 else None
                spelling = ("a-verifier" if lane == "verifier" and k == A else k) if k is not None else None
                ik14 = hashlib.blake2b(spelling.encode(), digest_size=16).hexdigest() if spelling is not None else None
                attempts.append(("clean_z", qid, k, spelling, "C2H6" if k is not None else None, ik14, lane, draw))
    actual = pl.DataFrame(attempts, schema=[*feedback.CANDIDATE, "lane", "draw"], orient="row")
    attempt_path = draws / "attempts.parquet"
    actual.write_parquet(attempt_path)
    inactive = draws / "inactive.parquet"
    pl.DataFrame({"panel": ["clean_z"], "qid": [3], "reason": ["no readable acquisitions"]}).write_parquet(inactive)
    parents = draws / "parents.parquet"
    pl.DataFrame({"panel": ["clean_z"] * 2, "qid": [1, 1], "lane": ["writer", "verifier"], "mkey": [B, C],
                  "smiles": [B, C], "n_measured": [0, 0]}).write_parquet(parents)
    roster = scores / "candidates.parquet"
    actual.filter(pl.col("mkey").is_not_null()).select(feedback.CANDIDATE).unique().write_parquet(roster)
    draw_manifest = draws / "draws.json"
    receipt.write(draw_manifest, {"inputs": {"queries": receipt.file_digest(q),
                                              "c3": receipt.file_digest(inputs / "manifest.json")},
                                  "outputs": {p.name: receipt.file_digest(p) for p in (attempt_path, inactive, parents, roster)},
                                  "config": {"round1_draws": 3, "round2_draws": 3,
                                             "pools": list(feedback.POOLS if z_other else ("z_np",))}})
    score_values = scores / "scores.parquet"
    (pl.read_parquet(roster).select(feedback.DRAW).filter(pl.col("smiles") != A)
     .with_columns(spectral=pl.when(pl.col("smiles") == "a-verifier").then(2.).otherwise(0.),
                   explained=pl.lit(.4)).write_parquet(score_values))
    receipt.write(scores / "scores.json", {"inputs": {"draws": receipt.file_digest(draw_manifest)},
                                            "outputs": {p.name: receipt.file_digest(p) for p in (roster, score_values)},
                                            "config": {"independent": True}})
    return inputs, draws, scores


@pytest.mark.parametrize("strata", [(0, 0, 1, 0), (None, None, None, None)])
def test_label_free_stage_preserves_denominator_malformed_and_unscored(tmp_path, monkeypatch, strata):
    inputs, draws, scores = _case(tmp_path, monkeypatch, strata=strata)
    original = inputs / "truths.parquet"
    outside = tmp_path / "labels.parquet"
    original.rename(outside)
    staged, out = (tmp_path / name for name in ("stage", "out"))
    staged.mkdir()
    out.mkdir()
    metadata = feedback.stage(inputs, draws, scores, staged)
    assert metadata["counts"] == {"queries": 3, "inactive": 1, "draws": 24, "valid_draws": 7,
                                  "distinct_drawings": 5, "finite_spectral": 4, "finite_explained": 4,
                                  "scored_drawings": 4}
    receipt.write(staged / "stage.json", metadata)
    assert {"truth_key", "is_true"}.isdisjoint(pl.read_parquet(staged / "members.parquet").columns)
    outside.rename(original)
    report = feedback.evaluate(inputs, staged, out, False, 20)
    ranks = pl.read_parquet(out / "per_query.parquet")
    by_arm = {r["arm"]: r for r in report["arms"]}
    assert set(by_arm) == set(feedback.LANES)
    assert len(ranks) == 12
    assert by_arm["writer"]["raw_support"] == 1 and by_arm["writer"]["scored_truths"] == 0
    assert by_arm["verifier"]["mrr25"] == pytest.approx(1 / 3)
    assert by_arm["empty"]["queries_unscored"] == 2 and by_arm["empty"]["queries_without_draws"] == 1
    assert by_arm["writer"]["parent_reemissions"] == 1
    paired = [c for c in report["contrasts"] if (c["treatment"], c["reference"], c["scope"])
              == ("verifier", "writer", "changed_parent_round1_misses")][0]
    assert paired["queries"] == 1 and paired["issued25_rescues"] == 1 and paired["support_net_new"] == 0
    assert set(ranks.filter(pl.col("qid") == 2)["total_draws"]) == {3, 6}
    with pytest.raises(ValueError, match="requested complete C3 pools"):
        feedback.evaluate(inputs, staged, out, True, 20)


def test_reject_partially_annotated_strata(tmp_path, monkeypatch):
    inputs, _, _ = _case(tmp_path, monkeypatch, strata=(None, 0, 1, 0))
    with pytest.raises(ValueError, match="query denominator"):
        feedback._panels(inputs, ("z_np",))


def test_reject_equal_nominal_budgets_with_missing_raw_draw(tmp_path, monkeypatch):
    inputs, draws, scores = _case(tmp_path, monkeypatch)
    attempts = pl.read_parquet(draws / "attempts.parquet")
    queries, _, _ = feedback._panels(inputs, ("z_np",))
    inactive = pl.read_parquet(draws / "inactive.parquet")
    budgets = dict.fromkeys(feedback.LANES, 3)
    with pytest.raises(ValueError, match="raw draws"):
        feedback.validate_attempts(queries, attempts.head(-1), budgets, inactive)
    shifted = attempts.with_columns(draw=pl.when((pl.col("lane") == "writer") & (pl.col("draw") == 2))
                                    .then(3).otherwise(pl.col("draw")))
    with pytest.raises(ValueError, match="ordinals"):
        feedback.validate_attempts(queries, shifted, budgets, inactive)
    with pytest.raises(ValueError, match="raw draws"):
        feedback.validate_attempts(queries, attempts, budgets, inactive.head(0))


def test_exact_drawing_and_no_signal_ties(tmp_path, monkeypatch):
    _, draws, scores = _case(tmp_path, monkeypatch)
    attempts = pl.read_parquet(draws / "attempts.parquet").filter(pl.col("mkey").is_not_null())
    roster = pl.read_parquet(scores / "candidates.parquet")
    values = pl.read_parquet(scores / "scores.parquet")
    with pytest.raises(ValueError, match="exact drawing identities"):
        feedback.frozen_scores(attempts, roster, values.with_columns(smiles=pl.lit("bad alias")))
    with pytest.raises(ValueError, match="exactly the distinct drawn"):
        feedback.frozen_scores(attempts, roster.with_columns(ik14=pl.lit(A)), values)
    neutral = feedback.frozen_scores(attempts, roster, values.with_columns(spectral=pl.lit(5.)))
    assert neutral["score"].drop_nulls().to_list() == [.5] * 4
    assert neutral["score"].null_count() == 1


def test_expected_tie_at_cutoff_and_metric_key_dedup():
    import string

    # 24 keys above the score of the truth, one tied key and two physical truth drawings.
    keys = [c * 14 for c in string.ascii_uppercase[:-2]] + ["Y" * 14, "Y" * 14, "Z" * 14]
    rows = pl.DataFrame({"panel": ["clean_z"] * len(keys), "qid": [1] * len(keys), "lane": ["round1"] * len(keys),
                         "mkey": keys, "score": [1.] * 24 + [.5] * 3, "spectral": [1.] * 24 + [.5] * 3})
    q = pl.DataFrame({"panel": ["clean_z"], "qid": [1], "truth_key": ["Y" * 14]})
    scored = feedback.rank_arm(q, rows, "round1").row(0, named=True)
    assert scored["raw_support"] and scored["issued25"] and scored["n_candidates"] == 26
    assert scored["reach25"] == .5 and np.isclose(scored["mrr25"], .5 / 25)


def test_optional_z_other_preserves_scope(tmp_path, monkeypatch):
    inputs, draws, scores = _case(tmp_path, monkeypatch, z_other=True)
    staged, out = (tmp_path / name for name in ("stage", "out"))
    staged.mkdir()
    out.mkdir()
    receipt.write(staged / "stage.json", feedback.stage(inputs, draws, scores, staged))
    with_other = feedback.evaluate(inputs, staged, out, True, 20)
    assert {item["pool"] for item in with_other["arms"]} == {"z_np", "z_other"}
    assert all(item["mrr25"] == 0. for item in with_other["arms"] if item["pool"] == "z_other")
    primary = feedback.evaluate(inputs, staged, out, False, 20)
    assert {item["pool"] for item in primary["arms"]} == {"z_np"}


def test_stage_rejects_changed_guard_or_candidate_seal(tmp_path, monkeypatch):
    import json

    inputs, draws, scores = _case(tmp_path, monkeypatch)
    staged = tmp_path / "stage"
    staged.mkdir()
    path = scores / "scores.json"
    original = json.loads(path.read_text())
    receipt.write(path, original | {"outputs": original["outputs"] | {"candidates.parquet": {"sha256": "different"}}})
    with pytest.raises(ValueError, match="different signed candidate"):
        feedback.stage(inputs, draws, scores, staged)
    receipt.write(path, original)
    manifest = inputs / "manifest.json"
    receipt.write(manifest, json.loads(manifest.read_text()) | {"guards": "changed"})
    with pytest.raises(ValueError, match="do not bind"):
        feedback.stage(inputs, draws, scores, staged)
