"""`casmi.rank.main`: stage 1 over a pool with score tables, and stage 2 (`--rerank`) over its shortlist."""

import json
import sys

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from casmi import rank
from casmi.eval.report import true_ranks

N_Q, N_C, TOP, FOLDS = 120, 20, 8, 3


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """A pool sorted by (qid, ik14) with one truth per query, two score tables holding its candidates in its
    order (`inv_mean`: weakly informative; `fwd_ll`: strongly), and the queries. Some truths are COCONUT
    members, so their queries change when cleared (`rank_score_non_np`)."""
    monkeypatch.setitem(rank.PARAMS, "num_threads", FOLDS)  # one thread per concurrent fold
    rng = np.random.default_rng(0)
    qid = np.repeat(np.arange(N_Q, dtype=np.uint32), N_C)
    is_true = np.zeros(N_Q * N_C, bool)
    is_true[np.arange(N_Q) * N_C + rng.integers(N_C, size=N_Q)] = True
    member_q = rng.random(N_Q) < 0.5
    pool = pl.DataFrame({
        "qid": qid, "ik14": np.tile([f"K{c:03d}" for c in range(N_C)], N_Q),
        "smiles": "C", "formula": np.tile([f"C{10 + c % 3}H12O2" for c in range(N_C)], N_Q),
        "query_mass": 200.0, "mono": 200.0 + rng.normal(0, 1e-3, N_Q * N_C),
        "pc_literature": rng.poisson(3, N_Q * N_C), "pc_patents": 0, "pc_synonyms": 1, "pc_n_cids": 1,
        "in_pubchem": True, "in_coconut": is_true & member_q[qid], "in_lotus": False, "in_library": False,
        "is_true": is_true,
    })
    keys = pool.select("qid", "ik14")
    inv = keys.with_columns(inv_mean=pl.Series(rng.normal(size=N_Q * N_C) + 1.5 * is_true))
    fwd = keys.with_columns(fwd_ll=pl.Series(rng.normal(size=N_Q * N_C) + 4.0 * is_true))
    queries = pl.DataFrame({"qid": np.arange(N_Q, dtype=np.uint32), "pool": np.where(np.arange(N_Q) % 2, "np", "pub"),
                            "cls": rng.choice(["C1", "C2", "C3"], N_Q), "nn_lib": rng.uniform(0.3, 1.0, N_Q)})
    paths = {name: tmp_path / f"{name}.parquet" for name in ("pool", "inv", "fwd", "queries")}
    for name, df in (("pool", pool), ("inv", inv), ("fwd", fwd), ("queries", queries)):
        df.write_parquet(paths[name])
    return paths


def _run(monkeypatch, *args) -> None:
    monkeypatch.setattr(sys, "argv", ["casmi.rank", "--folds", str(FOLDS), "--rounds", "30", *map(str, args)])
    rank.main()


def _mrr(table: pl.DataFrame, score: str) -> float:
    return float(np.mean(1 / true_ranks(table, score)["rank"].to_numpy()))


def _stage1(paths, tmp_path, monkeypatch) -> pl.DataFrame:
    out, models = tmp_path / "ranked.parquet", tmp_path / "s1_model"
    _run(monkeypatch, "--pool", paths["pool"], "--queries", paths["queries"], "--scores", paths["inv"],
         "--out", out, "--model-out", models)
    assert sorted(p.name for p in models.glob("fold*.txt")) == [f"fold{f}.txt" for f in range(FOLDS)]
    assert (models / "manifest.json").is_file()
    return pl.read_parquet(out)


def test_stage1_scores_every_candidate(inputs, tmp_path, monkeypatch):
    s1 = _stage1(inputs, tmp_path, monkeypatch)
    pool = pl.read_parquet(inputs["pool"])
    assert s1.columns == ["qid", "ik14", "is_true", "rank_score", "rank_score_non_np", "fold"]
    assert s1.select("qid", "ik14", "is_true").equals(pool.select("qid", "ik14", "is_true"))
    # Each query's fold, as fit_oof split them, and a receipt of what the table was computed from.
    assert_frame_equal(rank.ranked_folds(tmp_path / "ranked.parquet", FOLDS), rank.fold_table(np.arange(N_Q, dtype=np.uint32), FOLDS))
    made = json.loads((tmp_path / "ranked.receipt.json").read_text())
    assert set(made["inputs"]) == {"pool", "queries", "scores"} and made["config"]["folds"] == FOLDS
    assert "casmi.rank" in made["source"] and "folds" in made["tables"]
    assert np.isfinite(s1["rank_score"].to_numpy()).all() and np.isfinite(s1["rank_score_non_np"].to_numpy()).all()
    # Learned from the informative score: well above chance (a random order's MRR over N_C candidates).
    assert _mrr(s1, "rank_score") > 2 * np.mean(1 / np.arange(1, N_C + 1))
    # Clearing the truths changes only the queries whose truth is a database member.
    member = pool.filter(pl.col("is_true") & pl.col("in_coconut"))["qid"].to_numpy()
    changed = np.unique(s1.filter(pl.col("rank_score") != pl.col("rank_score_non_np"))["qid"].to_numpy())
    assert len(changed) and set(changed) <= set(member)


def test_rerank_lifts_the_shortlist_above_the_rest(inputs, tmp_path, monkeypatch):
    s1 = _stage1(inputs, tmp_path, monkeypatch)
    s1.write_parquet(ranked := tmp_path / "ranked_s1.parquet")
    out, models = tmp_path / "ranked_s2.parquet", tmp_path / "s2_model"
    # The forward score under a model name (`named_scores`), as an ensemble's further model.
    _run(monkeypatch, "--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
         f"fwd={inputs['fwd']}", "--rerank", ranked, "--top", TOP, "--out", out, "--model-out", models)
    assert sorted(p.name for p in models.glob("fold*.txt")) == [f"fold{f}.txt" for f in range(FOLDS)]
    assert (models / "manifest.json").is_file()
    s2 = pl.read_parquet(out)
    assert s2.columns == s1.columns
    assert s2["fold"].equals(s1["fold"])
    assert s2.select("qid", "ik14", "is_true").equals(s1.select("qid", "ik14", "is_true"))

    both = s1.select("qid", "rank_score", "rank_score_non_np").with_columns(
        s2["rank_score"].alias("s2"), s2["rank_score_non_np"].alias("s2_non_np"))
    for s, s_new in (("rank_score", "s2"), ("rank_score_non_np", "s2_non_np")):
        assert np.isfinite(both[s_new].to_numpy()).all()
        # Each query's shortlist is TOP rows, all of them above every other row of the query ...
        lifted = both.with_columns(short=pl.col(s_new).rank("ordinal", descending=True).over("qid") <= TOP)
        per_q = lifted.group_by("qid").agg(
            short_min=pl.col(s_new).filter("short").min(), rest_max=pl.col(s_new).filter(~pl.col("short")).max(),
            # ... and it is stage 1's top TOP (by `rank_score`, for both columns).
            s1_short_min=pl.col("rank_score").filter("short").min(),
            s1_rest_max=pl.col("rank_score").filter(~pl.col("short")).max(),
        )
        assert (per_q["short_min"] > per_q["rest_max"]).all()
        assert (per_q["s1_short_min"] >= per_q["s1_rest_max"]).all()
        # The rest keep their stage-1 scores up to one shift, so their stage-1 order.
        rest = lifted.filter(~pl.col("short"))
        shift = (rest[s_new] - rest[s]).to_numpy()
        assert np.allclose(shift, shift[0])
    # Stage 2 adds the strong forward score, which stage 1 lacked.
    assert _mrr(s2, "rank_score") > _mrr(s1, "rank_score") + 0.05


def test_rerank_keeps_the_stage1_split(inputs, tmp_path, monkeypatch):
    """Stage 2 takes each query's fold from the stage-1 table by identity, not a fresh split of its shortlist."""
    s1 = _stage1(inputs, tmp_path, monkeypatch)
    carried = s1.with_columns(fold=((pl.col("qid") * 7) % FOLDS).cast(pl.Int8))
    assert not carried["fold"].equals(s1["fold"])
    carried.write_parquet(ranked := tmp_path / "carried.parquet")
    out = tmp_path / "ranked_s2.parquet"
    _run(monkeypatch, "--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
         f"fwd={inputs['fwd']}", "--rerank", ranked, "--top", TOP, "--out", out)
    assert pl.read_parquet(out)["fold"].equals(carried["fold"])
    assert "rerank" in json.loads((tmp_path / "ranked_s2.receipt.json").read_text())["inputs"]


def test_model_only_resumes_exact_folds_and_later_scores_without_refit(inputs, tmp_path, monkeypatch):
    """Inference export skips OOF/report work, and that retained fit can later supply identical OOF."""
    from casmi.ranker_artifact import load_boosters

    models, out = tmp_path / "model_only", tmp_path / "resumed.parquet"
    base = ["--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
            "--model-out", models]
    original_score = rank.score_oof

    def no_score(*args, **kwargs):
        pytest.fail("model-only export must not compute OOF scores")

    monkeypatch.setattr(rank, "score_oof", no_score)
    _run(monkeypatch, *base, "--model-only")
    retained = load_boosters(models, allow_legacy=False)
    pool = rank.aligned(rank.read_pool(inputs["pool"]), rank.load_scores(str(inputs["inv"])))
    split = rank.fold_table(pool["qid"].unique().sort().to_numpy(), FOLDS)
    expected, expected_non_np = original_score(pool, retained, fold_map=split)
    monkeypatch.setattr(rank, "score_oof", original_score)

    def no_train(*args, **kwargs):
        pytest.fail("completed folds must not train again")

    monkeypatch.setattr(rank.lgb, "train", no_train)
    _run(monkeypatch, *base, "--out", out, "--no-report")
    ranked = pl.read_parquet(out)
    assert ranked["rank_score"].to_numpy().tobytes() == expected.tobytes()
    assert ranked["rank_score_non_np"].to_numpy().tobytes() == expected_non_np.tobytes()
    assert out.with_suffix(".receipt.json").is_file()


def test_failed_oof_keeps_complete_inference_weights(inputs, tmp_path, monkeypatch):
    from casmi.ranker_artifact import load_boosters

    models, out = tmp_path / "saved_before_scoring", tmp_path / "never_written.parquet"

    def fail_scoring(*args, **kwargs):
        assert len(load_boosters(models, allow_legacy=False)) == FOLDS
        raise RuntimeError("optional OOF failed")

    monkeypatch.setattr(rank, "score_oof", fail_scoring)
    with pytest.raises(RuntimeError, match="optional OOF failed"):
        _run(monkeypatch, "--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
             "--out", out, "--model-out", models)
    assert not out.exists()
    assert len(load_boosters(models, allow_legacy=False)) == FOLDS


def test_report_failure_keeps_ranked_output_and_receipt(inputs, tmp_path, monkeypatch):
    out = tmp_path / "scores_before_report.parquet"

    def fail_report(*args, **kwargs):
        assert out.is_file() and out.with_suffix(".receipt.json").is_file()
        raise RuntimeError("optional report failed")

    monkeypatch.setattr(rank, "report", fail_report)
    with pytest.raises(RuntimeError, match="optional report failed"):
        _run(monkeypatch, "--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
             "--out", out)


def test_partial_fit_retry_trains_only_uncommitted_fold(inputs, tmp_path, monkeypatch):
    from casmi.ranker_artifact import RankerArtifact, load_boosters

    models = tmp_path / "partial"
    args = ["--pool", inputs["pool"], "--queries", inputs["queries"], "--scores", inputs["inv"],
            "--model-out", models, "--model-only"]
    real_save = RankerArtifact.save_fold

    def fail_one_fold(self, fold, booster):
        if fold == 1:
            raise OSError("interrupted fold publication")
        real_save(self, fold, booster)

    monkeypatch.setattr(RankerArtifact, "save_fold", fail_one_fold)
    with pytest.raises(OSError, match="interrupted fold publication"):
        _run(monkeypatch, *args)
    assert (models / "fold0.json").exists() and (models / "fold2.json").exists()
    assert not (models / "manifest.json").exists()
    retained = {f: (models / f"fold{f}.txt").read_bytes() for f in (0, 2)}
    real_train, calls = rank.lgb.train, []

    def counted_train(*args, **kwargs):
        calls.append(1)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(RankerArtifact, "save_fold", real_save)
    monkeypatch.setattr(rank.lgb, "train", counted_train)
    _run(monkeypatch, *args)
    assert len(calls) == 1
    assert all((models / f"fold{f}.txt").read_bytes() == retained[f] for f in retained)
    assert len(load_boosters(models, allow_legacy=False)) == FOLDS
