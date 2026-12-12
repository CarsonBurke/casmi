"""`casmi.eval.pool.merge_guided` and the `--guided` path of the pool CLI."""

import sys

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.eval import pool as pool_mod
from casmi.eval.pool import merge_guided

# A built pool (`merge_generated`'s output): query 0 has A (true) and B (generated), query 1 has D.
POOL = pl.DataFrame({
    "qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["A", "B", "D"],
    "smiles": ["CCO", "OCC(C)", "CCCC"], "formula": ["C2H6O", "C3H8O", "C4H10"], "mono": [46.04, 60.06, 58.08],
    "query_mass": [46.04, 46.04, 58.08],
    "in_pubchem": [True, True, True], "in_coconut": [True, False, False], "in_lotus": [False, False, False],
    "in_library": [False, False, True], "is_true": [True, False, False], "generated": [False, True, False],
    "pc_n_cids": [3, 1, 2], "pc_literature": [5, 0, 7], "pc_patents": [1, 0, 0], "pc_synonyms": [4, 1, 2],
    "pc_sids": [9, 2, 5], "n_routes": pl.Series([0, 2, 0], dtype=pl.UInt32), "edit_kind": [None, "attach", None],
})
# Spectrum-guided products (`casmi.generate.guided`), as Int64 qids: A is already a candidate (under another
# SMILES and formula, so which side wins shows); C (dimethyl ether, the truth's isomer) and E are new.
GUIDED = pl.DataFrame({
    "qid": [0, 0, 1], "ik14": ["A", "C", "E"], "smiles": ["OCC", "COC", "CC(C)C"],
    "formula": ["XX", "C2H6O", "C4H10"], "mono": [-1.0, 46.04, 58.08],
    "edit_name": ["move:hydroxyl", "attach:methyl", "redox:reduce"], "seed_ik14": ["S1", "S2", "S3"],
    "seed_sim": [0.9, 0.4, 0.7], "seed_literature": [11, 3, 0], "n_routes": pl.Series([2, 1, 4], dtype=pl.UInt32),
})


def _truth(true_smiles: str = "COC") -> pl.DataFrame:
    return pl.DataFrame({"qid": pl.Series([0], dtype=pl.UInt32), "true_key": [metric_key(true_smiles)],
                         "true_formula": ["C2H6O"], "true_smiles": [true_smiles]})


def _row(df: pl.DataFrame, qid: int, ik14: str) -> dict:
    return df.filter((pl.col("qid") == qid) & (pl.col("ik14") == ik14)).row(0, named=True)


def test_merge_guided_adds_new_products_and_marks_existing():
    out = merge_guided(POOL, GUIDED, None, workers=1)

    # One row per (qid, ik14) of either side, sorted, with the pool's qid dtype and no helper columns.
    assert out.select("qid", "ik14").rows() == [(0, "A"), (0, "B"), (0, "C"), (1, "D"), (1, "E")]
    assert out.schema["qid"] == pl.UInt32
    assert set(out.columns) == set(POOL.columns) | {"guided", "guided_kind", "guided_sim", "guided_seed_literature",
                                                    "guided_routes"}
    assert out["guided"].to_list() == [True, False, True, False, True]
    assert out["guided"].null_count() == 0 and out["guided_routes"].null_count() == 0

    # An existing candidate keeps its own structure, annotations and labels, and gains the guided provenance.
    a = _row(out, 0, "A")
    assert {k: a[k] for k in POOL.columns} == POOL.row(0, named=True)
    assert (a["guided_kind"], a["guided_sim"], a["guided_seed_literature"], a["guided_routes"]) == \
        ("move", pytest.approx(0.9), 11, 2)

    # Untouched candidates are unchanged and carry no guided provenance.
    for qid, ik14, i in ((0, "B", 1), (1, "D", 2)):
        r = _row(out, qid, ik14)
        assert {k: r[k] for k in POOL.columns} == POOL.row(i, named=True)
        assert (r["guided_kind"], r["guided_sim"], r["guided_seed_literature"], r["guided_routes"]) == (None, None, None, 0)

    # New products: the guided structure, the query's mass, and absent database evidence (not NP-seeded `generated`).
    c = _row(out, 0, "C")
    assert (c["smiles"], c["formula"], c["mono"], c["query_mass"]) == ("COC", "C2H6O", 46.04, 46.04)
    assert _row(out, 1, "E")["query_mass"] == 58.08
    assert not any(c[k] for k in ("in_pubchem", "in_coconut", "in_lotus", "in_library", "is_true", "generated"))
    assert all(c[k] == 0 for k in ("pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "pc_sids", "n_routes"))
    assert (c["guided_kind"], c["guided_routes"], c["edit_kind"]) == ("attach", 1, None)
    assert c["guided_sim"] == pytest.approx(0.4)
    assert out.schema["guided_sim"] == pl.Float32 and out.schema["guided_routes"] == pl.UInt32


def test_merge_guided_labels_only_new_rows_with_the_truth():
    out = merge_guided(POOL, GUIDED, _truth(), workers=1)
    # C is the truth's structure; A keeps the pool's label; E (another query) and D, B stay false.
    assert out.select("ik14", "is_true").rows() == [("A", True), ("B", False), ("C", True), ("D", False), ("E", False)]
    # Without a hit among the new rows, no labels change.
    miss = merge_guided(POOL, GUIDED.filter(pl.col("ik14") != "C"), _truth(), workers=1)
    assert miss.select("ik14", "is_true").rows() == [("A", True), ("B", False), ("D", False), ("E", False)]


def test_merge_guided_without_pc_sids():
    out = merge_guided(POOL.drop("pc_sids"), GUIDED, None, workers=1)
    assert "pc_sids" not in out.columns and out.height == 5


def test_cli_guided_writes_the_merge_and_its_new_rows(tmp_path, monkeypatch):
    POOL.write_parquet(base := tmp_path / "pool.parquet")
    GUIDED.write_parquet(guided := tmp_path / "guided.parquet")
    # Queries with truths (`key`): the CLI labels the new rows from them.
    pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "key": [metric_key("COC"), metric_key("CCCCC")],
                  "formula": ["C2H6O", "C5H12"], "smiles": ["COC", "CCCCC"], "pool": ["np", "pub"], "cls": ["C2", "C3"]},
                 ).write_parquet(queries := tmp_path / "queries.parquet")
    out, new = tmp_path / "out.parquet", tmp_path / "new.parquet"
    monkeypatch.setattr(sys, "argv", ["pool", "--candidates", str(base), "--guided", str(guided), "--queries", str(queries),
                                      "--out", str(out), "--new-rows", str(new), "--workers", "1"])
    pool_mod.main()

    truth = pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "true_key": [metric_key("COC"), metric_key("CCCCC")],
                          "true_formula": ["C2H6O", "C5H12"], "true_smiles": ["COC", "CCCCC"]})
    expect = merge_guided(POOL, GUIDED, truth, workers=1)
    written = pl.read_parquet(out)
    assert written.equals(expect)
    assert written.filter(pl.col("ik14") == "C")["is_true"].item()
    # The new rows: the merged pool's rows absent from the base, in pool order.
    assert pl.read_parquet(new).equals(expect.filter(pl.col("ik14").is_in(["C", "E"])))


def test_merge_guided_refuses_a_second_merge_and_unknown_queries():
    merged = merge_guided(POOL, GUIDED, None, workers=1)
    with pytest.raises(AssertionError, match="already merged"):
        merge_guided(merged, GUIDED, None, workers=1)
    stray = GUIDED.head(1).with_columns(pl.lit(999, dtype=pl.Int64).alias("qid"))
    with pytest.raises(AssertionError, match="absent from the pool"):
        merge_guided(POOL, pl.concat([GUIDED, stray]), None, workers=1)
