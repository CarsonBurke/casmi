import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import substructure_nominate_w1 as adapter
from scripts.specworld.substructure_nominate import first_formula
from scripts.specworld.substructure_nominate_w1 import (
    CATALOGUE,
    GENERATION,
    c3_mask,
    guard_legacy,
    pool_provenance,
    proposal_reports,
    validate_v7,
)


@pytest.fixture
def sealed_scope(tmp_path):
    queries = pl.DataFrame({
        "panel": ["w1"] * 4, "qid": [1, 2, 3, 4], "bag_id": [11, 12, 13, 14],
        "cls": ["C1", "C2", "C3", "C2"], "pool": ["np", "np", "pub", "pub"],
        "family": [1, 2, 3, 4], "truth_key": ["A" * 14, "B" * 14, "C" * 14, "D" * 14],
    })
    rows = queries.head(3).select("panel", "qid", "bag_id").with_columns(
        ik14=pl.Series(["U" * 14, "V" * 14, "W" * 14]),
        metric_key=pl.Series(["A" * 14, "X" * 14, "C" * 14]),
        formula=pl.Series(["CH4", "C2H6", "C3H8"]),
        archive_source=pl.Series(["w1", "w1-fix", "w1-rest"]),
        rank=pl.lit(0), ok=pl.lit(True),
    )
    pool = rows.select("qid", "ik14").with_columns(
        is_true=pl.Series([True, False, True]),
        **{column: pl.lit(False) for column in CATALOGUE[1:]},
        **{CATALOGUE[0]: pl.Series([True, True, False])},
        **{GENERATION[0]: pl.lit(False), GENERATION[1]: pl.Series([False, False, True])},
    )
    path = tmp_path / "pool.parquet"
    pool.write_parquet(path, row_group_size=1)
    return queries, rows, pool, path


def test_physical_provenance_preserves_generated_hits_and_empty_formula_role(sealed_scope):
    queries, rows, _, path = sealed_scope
    provenance = pool_provenance(path, rows)
    legacy, hits = guard_legacy(rows, provenance, c3_mask(queries))
    assert hits == 1
    assert legacy["archive_source"].to_list() == ["w1", "w1-fix", "w1-rest"]
    assert legacy["catalogue"].to_list() == [True, True, False]
    assert legacy["generated_offer"].to_list() == [False, False, True]
    assert first_formula(queries, legacy).sort("qid")["formula"].to_list() == ["CH4", "C2H6", "C3H8", None]


def test_catalogue_c3_hit_does_not_acquire_generator_provenance(sealed_scope):
    queries, rows, pool, path = sealed_scope
    pool.with_columns(pl.lit(True).alias(CATALOGUE[0])).write_parquet(path)
    with pytest.raises(ValueError, match="independently generated"):
        guard_legacy(rows, pool_provenance(path, rows), c3_mask(queries))
    pool.head(2).write_parquet(path)
    with pytest.raises(ValueError, match="provenance is missing"):
        pool_provenance(path, rows)


def test_recall_reads_both_catalogue_only_and_all_sources_without_dropping_empty_roles(sealed_scope):
    queries, rows, _, path = sealed_scope
    legacy, _ = guard_legacy(rows, pool_provenance(path, rows), c3_mask(queries))
    prepared = first_formula(queries, legacy).sort("qid")
    v7 = prepared.filter(qid=2).with_columns(metric_key=pl.lit("B" * 14), source_rank=pl.lit(1))
    validates = prepared.filter(qid=3).with_columns(metric_key=pl.lit("C" * 14), source_rank=pl.lit(1))
    mask = c3_mask(queries)
    validate_v7(v7, prepared, mask, 512)
    with pytest.raises(ValueError, match="masked C3"):
        validate_v7(pl.concat((v7, validates)), prepared, mask, 512)
    with pytest.raises(ValueError, match="contiguous"):
        validate_v7(v7.with_columns(source_rank=pl.lit(2)), prepared, mask, 512)
    wrong_formula = v7.with_columns(formula=pl.lit("CH4"))
    with pytest.raises(ValueError, match="physical query/formula"):
        validate_v7(wrong_formula, prepared, mask, 512)
    weights = queries.select("qid", "pool").with_columns(
        absent=pl.Series([False, True, True, False]), weight=pl.lit(.25),
    )
    writer = pl.DataFrame({"qid": [3, 4], "metric_key": ["C" * 14, "D" * 14], "source_rank": [1, 1]})
    report = proposal_reports(queries, legacy, v7, weights, draws=32, writer=writer)["512"]
    assert report["queries"] == 4
    assert report["plain"]["metrics"]["candidate_recall"]["estimate"] == .75
    assert report["plain"]["metrics"]["catalogue_union_recall"]["estimate"] == .50
    assert report["board_class_mix"]["metrics"]["candidate_recall"]["estimate"] == pytest.approx(.775)
    assert report["board_chemistry"]["metrics"]["candidate_recall"]["estimate"] == .75
    c3 = next(row for row in report["class_recall"] if row["cls"] == "C3")
    assert (c3["union_hits"], c3["catalogue_union_hits"], c3["legacy_generated_hits"]) == (1, 0, 1)
    overlay = report["writer_v5_archive_overlay"]
    assert overlay["covered_queries"] == 2 and overlay["incremental_truths"] == [{"cls": "C2", "len": 1}]
    assert overlay["plain"]["candidate_recall"]["estimate"] == 1.


def test_read_rebinds_archive_and_rejects_wrong_score_tally(tmp_path, monkeypatch, sealed_scope):
    queries, rows, _, pool_path = sealed_scope
    queries = queries.with_columns(truth_formula=pl.Series(["CH4", "C2H6", "C3H8", "C4H10"]))
    archive_path = tmp_path / "frozen-archive.parquet"
    rows.write_parquet(archive_path)
    chemistry = tmp_path / "weights.parquet"
    queries.select("qid", "pool").with_columns(absent=pl.Series([False, True, True, False]),
                                              weight=pl.lit(.25)).write_parquet(chemistry)

    def archive(inputs):
        return queries, pl.read_parquet(inputs.bind(archive_path))

    def prepare(_held, legacy, roster, _checkpoint, out):
        out.mkdir()
        prepared = first_formula(pl.read_parquet(roster), pl.read_parquet(legacy))
        prepared.write_parquet(out / "queries.parquet")
        receipt.write(out / "prep.json", {"outputs": {"queries.parquet": receipt.file_digest(out / "queries.parquet")}})
        return {"queries_encoded": prepared["formula"].len() - prepared["formula"].null_count()}

    monkeypatch.setattr(adapter, "archive", archive)
    monkeypatch.setattr(adapter, "prepare", prepare)
    monkeypatch.setattr(adapter, "POOL", pool_path)
    monkeypatch.setattr(adapter, "CHEMISTRY", chemistry)
    monkeypatch.setattr(adapter, "CHEMISTRY_SHA", receipt.file_digest(chemistry)["sha256"])
    monkeypatch.setattr(adapter, "EXPECTED_GENERATED_HITS", 1)
    report = adapter.proposal_reports
    monkeypatch.setattr(adapter, "proposal_reports", lambda *args, **kwargs: report(*args, draws=32, **kwargs))
    prep, score = tmp_path / "prep", tmp_path / "score"
    adapter.prepare_w1(prep)
    score.mkdir()
    bound = [prep / name for name in ("c3-mask.parquet", "prep/prep.json", "prep/queries.parquet")]
    v7 = pl.read_parquet(bound[2]).filter(qid=2).with_columns(metric_key=pl.lit("B" * 14), source_rank=pl.lit(1))
    v7.write_parquet(score / "nominations.parquet")
    seal = {
        "inputs": {str(path): receipt.file_digest(path) for path in bound}, "mask_queries": 1,
        "queries": 4, "limit": 512, "offers": 1, "missing_selected_formula": 1, "queries_with_offers": 1,
        "formula_absent_from_catalogue": 0, "nominations": receipt.file_digest(score / "nominations.parquet"),
    }
    receipt.write(score / "nomination.json", seal)
    result = adapter.read_w1(prep, score)
    assert (result["queries"], result["queries_without_v7_formula"], result["formula_matches"]) == (4, 1, 3)
    receipt.write(score / "nomination.json", {**seal, "queries_with_offers": 2})
    with pytest.raises(ValueError, match="offer tally"):
        adapter.read_w1(prep, score)
