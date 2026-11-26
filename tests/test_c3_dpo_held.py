import numpy as np
import polars as pl
import pytest

from scripts.editsearch import c3_dpo_held, c3_feedback_eval


def test_matched_fit_difference_is_only_reward():
    dpo = {"objective": "dpo", "steps": 400, "reward": "signed verifier", "beta": .1}
    shuffle = dpo | {"reward": "within-query permutation, PCG64 seed 0"}
    c3_dpo_held.compare_fits(dpo, shuffle)
    with pytest.raises(ValueError, match="reward assignment"):
        c3_dpo_held.compare_fits(dpo, shuffle | {"beta": .2})


def test_tape_binds_complete_ids_and_dtypes():
    n, m = 2, c3_dpo_held.DRAWS
    packed = {"qids": np.arange(n), "ids": np.zeros((n, m, 4), dtype=np.uint8),
              "score_cond": np.zeros((n, m), dtype=np.float32), "done": np.zeros((n, m), dtype=bool)}
    c3_dpo_held.validate_tape(packed, 4)
    with pytest.raises(ValueError, match="packed geometry"):
        c3_dpo_held.validate_tape(packed | {"ids": packed["ids"].astype(np.int64)}, 4)


def test_preference_arm_does_not_receive_untouched_base_draws():
    members = pl.DataFrame({"panel": ["clean_z", "clean_z"], "qid": [1, 1], "mkey": ["A", "B"],
                            "lane": ["round1", "dpo"], "score": [.9, .4], "spectral": [.9, .4]})
    q = pl.DataFrame({"panel": ["clean_z"], "qid": [1], "truth_key": ["A"]})
    base = c3_feedback_eval.rank_arm(q, members, "round1", continuation=False)
    fitted = c3_feedback_eval.rank_arm(q, members, "dpo", continuation=False)
    assert base["issued25"][0] and base["n_candidates"][0] == 1
    assert not fitted["raw_support"][0] and fitted["n_candidates"][0] == 1


def test_held_read_computes_each_control_contrast_on_the_signed_union(tmp_path, monkeypatch):
    from casmi import receipt
    from casmi.aligned.feedback_contract import read_json

    inputs, ledger, scores = (tmp_path / x for x in ("inputs", "ledger", "scores"))
    for loc in (inputs, ledger, scores):
        loc.mkdir()
    query_file = inputs / "queries.parquet"
    query = pl.DataFrame({"panel": ["clean_z"], "qid": [1], "pool": ["z_np"], "formula": ["CH4"], "stratum": [0]})
    query.write_parquet(query_file)
    c3 = inputs / "manifest.json"
    receipt.write(c3, {})
    truth = inputs / "truths.parquet"
    query.with_columns(mkey=pl.lit("A" * 14)).write_parquet(truth)
    panels = {"outputs": {truth.name: {"path": str(truth), **receipt.file_digest(truth)}}}
    monkeypatch.setattr(c3_dpo_held.judge, "_panels", lambda *_: (query, query_file, panels))
    monkeypatch.setattr(c3_dpo_held, "DRAWS", 1)

    table = pl.DataFrame([("clean_z", 1, letter * 14, text, "CH4", text, lane, 0)
                          for letter, text, lane in (("B", "b", "round1"), ("A", "a", "dpo"), ("B", "b", "dpo-shuffle"))],
                         schema=[*c3_feedback_eval.CANDIDATE, "lane", "draw"], orient="row")
    attempts = ledger / "attempts.parquet"
    table.write_parquet(attempts)
    candidates = table.select(c3_feedback_eval.CANDIDATE).unique()
    candidates.write_parquet(ledger / "candidates.parquet")
    candidates.write_parquet(scores / "candidates.parquet")
    query.select("panel", "qid", reason=pl.lit(None, pl.String)).head(0).write_parquet(ledger / "inactive.parquet")
    tape = ledger / "draws.json"
    receipt.write(tape, {"inputs": {"queries": receipt.file_digest(query_file), "c3": receipt.file_digest(c3)},
                         "config": {"format": c3_dpo_held.FORMAT, "draws": 1, "copy": []},
                         "outputs": {p.name: receipt.file_digest(p) for p in ledger.iterdir()}})
    (candidates.select(c3_feedback_eval.DRAW).with_columns(spectral=pl.lit(1.), explained=pl.lit(.5))
     .write_parquet(scores / "scores.parquet"))
    receipt.write(scores / "scores.json", {"inputs": {"draws": receipt.file_digest(tape)},
                                           "config": {"independent": True},
                                           "outputs": {p.name: receipt.file_digest(p) for p in scores.iterdir()}})

    result = tmp_path / "result"
    c3_dpo_held.read(inputs, ledger, scores, result)
    report = read_json(result / "read.json")["config"]
    assert {a["arm"]: a["top25_hits"] for a in report["summaries"]} == {"round1": 0, "dpo": 1, "dpo-shuffle": 0}
    assert all(c["delta"]["mrr25"] == 1. for c in report["comparisons"].values())
