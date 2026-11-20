"""Native end points, signed identity reduction and search evidence stay bound to physical rows."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.hardneg import retrieval


@pytest.fixture
def archive(tmp_path):
    root = tmp_path / "aligned/contests"
    run = tmp_path / "runs/c5"
    run.mkdir(parents=True)
    (run / "best.pt").write_text("checkpoint")
    # First owner has three physical rows, second has two. Indexing only the selected rows would
    # incorrectly associate row 3's likelihood with row 2's different drawing.
    mol = [11, 11, 11, 7, 7]
    target = ["A" * 14, "B" * 14]
    true = [True, False, False, True, False]
    canon = [-3.0, -2.0, -5.0, -6.0, -7.0]
    native = pl.DataFrame(
        {
            "mol": mol,
            "mol_id": [21, 21, 21, 15, 15],
            "e180": [True, True, True, False, False],
            "is_true": true,
            "canon": canon,
            "prior": [-10.0] * 5,
            "contest": [0, 0, 0, 1, 1],
            "ik14": ["t:" + target[0], "r:192", "r:193", "t:" + target[1], "r:194"],
            "order": [-1, 2, 3, -1, 4],
        }
    ).with_columns(pl.col("mol").cast(pl.UInt32))
    (root / "own").mkdir(parents=True)
    native.filter("is_true").write_parquet(root / "own/table.parquet")
    (root / "own/meta.json").write_text(json.dumps({"step": 3000}))
    sequences = [[1, 3, 4, 2], [1, 4, 3, 2], [1, 4, 4, 2], [1, 3, 3, 2], [1, 4, 2]]
    for source in retrieval.SOURCES:
        store = root / source
        store.mkdir()
        (store / "meta.json").write_text(json.dumps({"run": str(run), "source": source, "step": 3000}))
        table = native.with_columns(
            ik14=pl.when(pl.col("is_true") | pl.lit(source == "reach"))
            .then("ik14")
            .otherwise(pl.lit("p:") + pl.col("order").cast(pl.String))
        )
        table.write_parquet(store / "table.parquet")
        np.save(store / "tok.npy", np.concatenate(sequences).astype(np.uint8))
        np.save(store / "off.npy", np.cumsum([0] + list(map(len, sequences))))
        np.save(store / "first.npy", np.array([0, 3, 5]))
        draw = root / (source + "_rows")
        draw.mkdir()
        (draw / "vocab.json").write_text(json.dumps({"tokens": ["<pad>", "<bos>", "<eos>", "C", "O"]}))
        (draw / "build.json").write_text("{}")
    return root


def test_physical_spelling_after_native_rank_cut(archive):
    rows = retrieval.project(archive.parent.parent, limit=1, full_count=0)
    for source, _ in retrieval.SOURCES.values():
        actual = (
            rows.filter(pl.col("source") == source)
            .sort("native_row")
            .select("native_row", "native_rank", "smiles", "canon")
            .rows()
        )
        assert actual == [(0, 0, "CO", -3.0), (1, 1, "OC", -2.0), (3, 0, "CC", -6.0), (4, 1, "O", -7.0)]
    path = archive / "reach/table.parquet"
    pl.read_parquet(path).with_columns(
        canon=pl.when("is_true").then(pl.col("canon") + 1).otherwise("canon")
    ).write_parquet(path)
    with pytest.raises(ValueError, match="positive controls"):
        retrieval.project(archive.parent.parent, limit=1, full_count=0)


def test_signed_pool_joins_excludes_aliases_and_retains_formula_evidence(archive, tmp_path):
    args = SimpleNamespace(
        data=tmp_path,
        out=tmp_path,
        bags=tmp_path / "bags.parquet",
        excluded_keys=tmp_path / "held.parquet",
        keys="known",
        limit=16,
        full_bags=2,
    )
    truth, duplicate, protected = "A" * 14, "C" * 14, "D" * 14
    pl.DataFrame(
        [{"mol": 11, "mol_id": 21, "truth_key": truth, "bag_id": "training-bag", "formula": "C5H12"}]
    ).write_parquet(args.bags)
    pl.DataFrame({"metric_key": [protected]}).write_parquet(args.excluded_keys)
    scored = [(truth, -3), (duplicate, -2), (truth, -4), (duplicate, -5), (protected, -7), (None, -9)]
    rows = [
        dict(
            mol=11,
            mol_id=21,
            source="search_pool",
            producer="native",
            is_true=i == 0,
            truth=truth,
            metric_key=key,
            smiles=f"s{i}",
            full_pool=True,
            canon=score,
            prior=score / 2,
            native_row=i,
            native_rank=i,
            order=i,
            candidate_formula=None,
        )
        for i, (key, score) in enumerate(scored)
    ]
    pl.DataFrame(rows).write_parquet(tmp_path / "projected.parquet")
    report = retrieval.finish(args)
    obs = pl.read_parquet(tmp_path / "observations.parquet")
    pool = pl.read_parquet(tmp_path / "pool.parquet")
    assert obs.select(
        "metric_key", "score_margin", "rank", "candidate_formula", "native_hypothesis_formula"
    ).rows() == [(duplicate, 1.0, 1, None, "C5H12")]
    assert pool["metric_key"].to_list() == [truth, duplicate] and not pool["full_pool"].any()
    assert (
        report["heldout_candidate_rows"]
        == report["native_negative_truth_alias_rows"]
        == report["full_pool_missing_key_rows"]
        == 1
    )
    assert report["outputs"]["bags"] == retrieval.file_digest(args.bags)
    pl.read_parquet(args.bags).with_columns(truth_key=pl.lit("Z" * 14)).write_parquet(args.bags)
    with pytest.raises(ValueError, match="bind admitted bag"):
        retrieval.finish(args)
