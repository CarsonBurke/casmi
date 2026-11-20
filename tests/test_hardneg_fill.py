import numpy as np
import polars as pl

from scripts.hardneg.fill_read import per_bag


def test_missing_rivals_share_truth_rank_and_unhit_remains_in_denominator():
    owners = pl.DataFrame({"bag_id": ["a", "b", "c"], "fold": [0, 1, 2], "e180": [False, True, True]})
    rows = pl.DataFrame(
        {
            "bag_id": ["a", "a", "a", "a", "b", "c", "c"],
            "is_true": [True, False, False, False, False, True, False],
            "score": [0.0, 1.0, None, float("nan"), 5.0, None, 3.0],
        }
    )
    base = per_bag(rows, owners)
    assert base["unread"].to_list() == [2, 0, 0]
    np.testing.assert_allclose(base["rr25"], [(1 / 2 + 1 / 3 + 1 / 4) / 3, 0.0, 0.0])
    filled = per_bag(rows.with_columns(pl.col("score").fill_nan(-1.0).fill_null(-1.0)), owners)
    np.testing.assert_allclose(filled["rr25"], [0.5, 0.0, 0.5])


def test_native_fill_preserves_original_drawing_and_checks_the_reader(tmp_path):
    import json

    from casmi.receipt import file_digest
    from scripts.hardneg import judge
    from scripts.hardneg.fill_read import layout

    side, fill = tmp_path / "first", tmp_path / "fill"
    blind, supplemental = side / "blind", fill / "native"
    blind.mkdir(parents=True)
    supplemental.mkdir(parents=True)
    g = pl.DataFrame(
        {
            "bag_id": ["one"] * 3,
            "metric_key": ["T", "A", "B"],
            "smiles": ["N", "CC", "[SH]C"],
            "hypothesis": ["H"] * 3,
            "is_true": [True, False, False],
            "graph_sid": [4, 5, 6],
            "feature_row": [0, 1, None],
        }
    )
    g.write_parquet(blind / "graph_pairs.parquet")
    graph = file_digest(blind / "graph_pairs.parquet")
    (side / "side.json").write_text(json.dumps({"files": {"blind/graph_pairs.parquet": graph}}))
    g.head(2).write_parquet(blind / "pairs.parquet")
    alt = (
        g.tail(1)
        .select("bag_id", "metric_key", "smiles", "graph_sid", "hypothesis")
        .with_columns(scored_smiles=pl.lit("SC"), policy=pl.lit("original_native_traversal"))
    )
    alt.write_parquet(fill / "encodings.parquet")
    (fill / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": {"source": graph},
                "files": {"encodings.parquet": file_digest(fill / "encodings.parquet")},
            }
        )
    )
    alt.rename({"smiles": "issued_smiles", "scored_smiles": "smiles"}).write_parquet(
        supplemental / "pairs.parquet"
    )
    for p, values in [(blind, [1, 2]), (supplemental, [3])]:
        (p / "cands").mkdir()
        for name in judge.SIDE_INPUTS:
            if not (p / name).exists():
                (p / name).write_bytes(b"fixture")
        read = p / "read"
        read.mkdir()
        np.save(read / "tok.npy", np.column_stack((values, values)).astype(np.float16))
        np.save(read / "tok_off.npy", np.arange(len(values) + 1, dtype=np.int64))
        bound = {
            "runtime": {"score": "s"},
            "device": "cuda",
            "checkpoint_sha256": "c",
            "inputs": {f: judge._digest(p / f) for f in judge.SIDE_INPUTS},
            "outputs": {f: judge._digest(read / f) for f in judge.SIDE_OUTPUTS},
        }
        (read / "read.json").write_text(json.dumps(bound))
    rows = layout(side, fill)
    assert rows["feature_row"].to_list() == [0, 1, 2]
    assert rows["smiles"].to_list() == ["N", "CC", "[SH]C"] and rows["scored_smiles"].to_list() == [
        "N",
        "CC",
        "SC",
    ]
    assert rows["score"].to_list() == [-1, -2, -3]
    bound["runtime"] = {"score": "new"}
    (supplemental / "read/read.json").write_text(json.dumps(bound))
    import pytest

    with pytest.raises(ValueError, match="different runtime"):
        layout(side, fill)
