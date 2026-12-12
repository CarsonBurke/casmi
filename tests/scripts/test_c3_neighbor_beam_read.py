from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch import c3_neighbor_beam_read as beam
from scripts.editsearch.c3_feedback_eval import CANDIDATE, HEADS

TRUTH = "AAAAAAAAAAAAAA"
RIVAL = "BBBBBBBBBBBBBB"


def _tables():
    queries = pl.DataFrame({
        "panel": ["clean_z", "clean_z", "w1"], "qid": [1, 2, 1],
        "pool": ["z_np", "z_other", "w1_c3"], "stratum": ["z_np", "z_other", "pub"],
        "truth_key": [TRUTH, TRUTH, TRUTH],
        "formula": ["C2H6O", "C2H6O", "C2H4O"], "truth_formula": ["C2H6O"] * 3,
    })
    oracle = queries.select(
        *beam.BAG, oracle_edit=pl.col("qid") == 1, oracle_bridge=pl.col("qid") == 2, oracle_union=pl.lit(True),
    )
    candidates = pl.DataFrame([
        ("clean_z", 1, TRUTH, "CCO", "C2H6O", "a"),
        ("clean_z", 1, RIVAL, "COC", "C2H6O", "b"),
    ], schema=CANDIDATE, orient="row")
    arms = pl.DataFrame([
        ("clean_z", 1, "b", "first", 1),
        ("clean_z", 1, "a", "first", 26),
        ("clean_z", 1, "b", "proxy", 1),
        ("clean_z", 1, "a", "guided", 1),
        ("clean_z", 1, "b", "guided", 2),
    ], schema=beam.ARM_COLUMNS, orient="row")
    return queries, oracle, candidates, arms


def test_raw_rank_and_exact_common_score_have_distinct_cutoffs():
    queries, oracle, candidates, arms = _tables()
    heads = candidates.select("panel", "qid", "mkey", "smiles",
                              spectral=pl.lit(1.0), explained=pl.lit(0.0))
    rounded = beam.frozen_scores(candidates, candidates, heads)
    rows = arms.join(rounded, on=beam.KEY, validate="m:1")
    ranks = beam._rank(queries, rows, beam.ARMS, oracle, True)
    assert len(ranks) == 9
    first = ranks.filter(arm="first", pool="z_np").row(0, named=True)
    assert first["raw_reach_all"]
    assert not first["raw_reach25"]
    assert first["mrr25"] == pytest.approx(.75)
    assert first["reach25"] == pytest.approx(1.0)
    assert ranks.filter(pool="z_other")["mrr25"].sum() == 0
    out = beam._summary(ranks, beam.ARMS, True)
    z = next(row for row in out["guided_minus_proxy"] if row["pool"] == "z_np")
    assert z["delta"]["mrr25"] == pytest.approx(.75)
    assert z["raw_all_gains"] == 1


def test_nominated_but_unscored_truth_remains_a_scored_miss():
    queries, oracle, candidates, arms = _tables()
    scores = candidates.select("panel", "qid", "mkey", "smiles",
                               spectral=pl.when(pl.col("ik14") == "b").then(1.0), explained=pl.lit(0.0))
    qualified = beam._head_values(scores, {"explained": "constant zero for schema compatibility"})
    rounded = beam.frozen_scores(candidates, candidates, qualified)
    members = arms.filter(arm="first").join(rounded, on=beam.KEY)
    ranks = beam._rank(queries, members, beam.ARMS, oracle, True)
    assert ranks["mrr25"].sum() == 0
    assert ranks.filter(arm="first")["raw_reach_all"].sum() == 1
    assert ranks.filter(arm="guided")["n_candidates"].sum() == 0


def _write(root: Path, name: str, table: pl.DataFrame) -> dict:
    path = root / name
    table.write_parquet(path)
    return receipt.file_digest(path)


def test_auditor_checks_all_payload_seals_before_opening_labels(monkeypatch, tmp_path):
    queries, _, candidates, arms = _tables()
    inputs = tmp_path / beam.C3
    inputs.mkdir(parents=True)
    original = inputs / "manifest.json"
    receipt.write(original, {})
    slate, ledger, scores = [tmp_path / name for name in ("slate", "ledger", "scores")]
    for path in (slate, ledger, scores):
        path.mkdir()
    w1_binding = {"label_authority": "this value exists only in the slate"}
    queries = queries.drop("truth_key", "truth_formula").with_columns(subset=pl.col("stratum"))
    receipt.write(slate / "slates.json", {
        "config": {"format": "c3-neighbor-slates-v1", "cap": beam.CAP, "w1": w1_binding},
        "inputs": {"c3": receipt.file_digest(original)},
        "outputs": {
            "queries.parquet": _write(slate, "queries.parquet", queries),
            "seeds.parquet": _write(slate, "seeds.parquet", candidates.head(0)),
        },
    })
    # This is a valid first-arm ledger until its score payload is altered.
    full_first = arms.filter(arm="first").with_columns(rank=pl.Series([1, 2]))
    files = {"candidates.parquet": candidates, "arms.parquet": full_first, "frontier.parquet": candidates.head(0)}
    receipt.write(ledger / "draws.json", {
        "config": {"format": beam.FORMAT, "phase": "first"},
        "inputs": {"slates": receipt.file_digest(slate / "slates.json")},
        "outputs": {k: _write(ledger, k, table) for k, table in files.items()},
    })
    score_file = candidates.select(*beam.DRAW, *(pl.lit(0.0).alias(k) for k in HEADS))
    (scores / "candidates.parquet").write_bytes((ledger / "candidates.parquet").read_bytes())
    receipt.write(scores / "scores.json", {
        "config": {"scope": "neighbor", "independent": True},
        "inputs": {"draws": receipt.file_digest(ledger / "draws.json")},
        "outputs": {"candidates.parquet": receipt.file_digest(scores / "candidates.parquet"),
                    "scores.parquet": _write(scores, "scores.parquet", score_file)},
    })
    original_score = (scores / "scores.parquet").read_bytes()
    (scores / "scores.parquet").write_bytes(b"corrupted")

    def no_labels(*args, **kwargs):
        pytest.fail("invalid score payload reached the late label loader")

    monkeypatch.setattr(beam, "SIZES", {"z_np": 1, "z_other": 1, "w1_c3": 1})
    monkeypatch.setattr(beam, "_late_truth", no_labels)
    with pytest.raises(ValueError, match="differs from its receipt: .*scores.parquet"):
        beam.audit(tmp_path, slate, ledger, tmp_path / "read", scores=scores)

    (scores / "scores.parquet").write_bytes(original_score)
    distance = tmp_path / "distance"
    distance.mkdir()
    pairs = queries.select(*beam.BAG, rank=pl.lit(1), edit_distance=pl.lit(2))
    assemblies = queries.select(*beam.BAG, source=pl.lit("union"), witnessed=pl.lit(False))
    receipt.write(distance / "read.json", {
        "inputs": {"slates": receipt.file_digest(slate / "slates.json")},
        "outputs": {"pairs.parquet": _write(distance, "pairs.parquet", pairs),
                    "assemblies.parquet": _write(distance, "assemblies.parquet", assemblies)},
    })

    def fake_labels(_data, sealed, binding):
        assert binding == w1_binding
        return sealed.with_columns(truth_key=pl.lit(TRUTH), truth_formula=pl.lit("C2H6O")), original

    monkeypatch.setattr(beam, "_late_truth", fake_labels)
    report = beam.audit(tmp_path, slate, ledger, tmp_path / "read", scores=scores, distance=distance)
    w1 = next(row for row in report["config"]["arms"] if row["pool"] == "w1_c3")
    assert (w1["oracle_union"], w1["oracle_union_observed_formula"], w1["raw_truths_all"]) == (1, 0, 0)
