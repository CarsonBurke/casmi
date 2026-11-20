from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

from casmi import hardneg


def bags():
    frame = pl.DataFrame(
        {
            "mol_id": [4, 5],
            "truth_key": ["A", "B"],
            "truth_smiles": ["AA", "BB"],
            "formula": ["C2H6O", "C2H6O"],
            "lib": ["lab", "lab"],
            "spectra": [[6, 9], [8, 11]],
        }
    )
    return hardneg.with_bag_ids(frame)


def discovery(bag, key, smiles, source="own_write", rank=1, margin=None, producer="c5/3000"):
    return {
        "bag_id": bag,
        "metric_key": key,
        "smiles": smiles,
        "source": source,
        "producer": producer,
        "rank": rank,
        "score_margin": margin,
    }


def publish(path, iteration, b, rows, **kwargs):
    opts = {
        "inputs": {"checkpoint_sha256": "fixture-v1"},
        "excluded_keys": ["HELD"],
        "excluded_spectra": [256],
    }
    opts.update(kwargs)
    return hardneg.publish_round(path, iteration, b, pl.DataFrame(rows), **opts)


def test_train_round_aliases_refresh_and_history(tmp_path):
    b = bags()
    a, other = b["bag_id"]
    repeat = discovery(a, "C", "CC", rank=2)
    first = [
        repeat,
        repeat,
        discovery(a, "A", "A-alias"),
        discovery(a, "HELD", "X"),
        discovery(other, "C", "C-alias", source="formula_isomer"),
    ]
    receipt = publish(tmp_path, 0, b, first)
    assert (receipt["target_aliases"], receipt["heldout_candidates"], receipt["observations"]) == (1, 1, 2)
    seen_first = hardneg.training_pairs(tmp_path)
    second = [
        discovery(a, "C", "CCC", source="judge_search", rank=3, margin=0.84, producer="judge/8")
        | {"native_hypothesis_formula": "C2H6O"}
    ]
    publish(tmp_path, 1, b.head(1), second)
    assert hardneg.training_exclusions(tmp_path) == (["HELD"], [256])
    assert len(list(tmp_path.rglob("exclusions.json"))) == 1
    # A reader opened before round 1 stays bound to the same training corpus.
    assert len(seen_first.collect()) == 4
    assert seen_first.filter(~pl.col("is_true") & (pl.col("bag_id") == a)).collect()["smiles"][0] == "CC"
    rows = hardneg.training_pairs(tmp_path, bag_ids=[a]).collect()
    assert rows.select("is_true", "metric_key").rows() == [(True, "A"), (False, "C")]
    rival = rows.filter(~pl.col("is_true")).row(0, named=True)
    assert rival["smiles"] == "CCC"
    assert rival["native_hypothesis_formula"] == "C2H6O"
    assert rival["candidate_formula"] is None
    assert (rival["rank"], rival["score_margin"], rival["producer"], rival["last_iteration"]) == (
        3,
        0.84,
        "judge/8",
        1,
    )
    assert rival["sources"] == ["judge_search", "own_write"]
    assert rival["producers"] == ["c5/3000", "judge/8"]
    assert hardneg.observations(tmp_path, bag_ids=[a]).select("smiles").collect().sort("smiles").rows() == [
        ("CC",),
        ("CCC",),
    ]
    assert len(hardneg.training_bags(tmp_path).collect()) == 2
    assert len(hardneg.training_bags(tmp_path, iterations=[1]).collect()) == 1


def test_idempotent_concurrent_publish_and_integrity(tmp_path):
    b = bags()
    rows = [discovery(b["bag_id"][0], "X", "XX"), discovery(b["bag_id"][1], "Y", "YY")]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda data: publish(tmp_path, 0, b, data), [rows, rows[::-1]]))
    assert results[0] == results[1] == hardneg.verify_round(tmp_path, 0)
    assert [p.name for p in (tmp_path / "rounds").iterdir() if p.is_dir()] == ["00000000"]
    with pytest.raises(ValueError, match="conflicting retry"):
        publish(tmp_path, 0, b, rows[:1])
    table = tmp_path / "rounds/00000000/negatives.parquet"
    with table.open("ab") as f:
        f.write(b"unexpected")
    with pytest.raises(ValueError, match="checksum"):
        hardneg.verify_round(tmp_path, 0)


def test_invalid_round_never_becomes_visible(tmp_path):
    b = bags()
    a = b["bag_id"][0]
    rows = [discovery(a, "X", "XX")]
    with pytest.raises(ValueError, match="next hard-negative round"):
        publish(tmp_path, 4, b, rows)
    with pytest.raises(ValueError, match="held-out"):
        publish(tmp_path, 0, b, rows, excluded_spectra=[9])
    with pytest.raises(ValueError, match="held-out"):
        publish(tmp_path, 0, b, rows, excluded_keys=["B"])
    with pytest.raises(ValueError, match="unregistered training bag"):
        publish(tmp_path, 0, b, [discovery("unknown", "X", "XX")])
    with pytest.raises(ValueError, match="unknown source"):
        publish(tmp_path, 0, b, [discovery(a, "X", "XX", source="unbound")])
    with pytest.raises(ValueError, match="bag_id"):
        publish(tmp_path, 0, b.with_columns(pl.col("spectra").list.reverse()), rows)
    with pytest.raises(ValueError, match="contradictory metric keys"):
        publish(tmp_path, 0, b, [discovery(a, "X", "AA")])
    assert hardneg.training_pairs(tmp_path).collect().is_empty()
    publish(tmp_path, 0, b, rows)
    with pytest.raises(ValueError, match="split exclusions changed"):
        publish(tmp_path, 1, b, rows, excluded_keys=[])
    with pytest.raises(ValueError, match="previously published metric key"):
        publish(tmp_path, 1, b, [discovery(a, "Z", "XX")])
    with pytest.raises(ValueError, match="conflicts with a published"):
        publish(tmp_path, 1, b.with_columns(lib=pl.lit("changed")), rows)
    overlap = hardneg.with_bag_ids(b.tail(1).drop("bag_id").with_columns(spectra=pl.Series([[9, 103]])))
    with pytest.raises(ValueError, match="more than one training truth"):
        publish(tmp_path, 1, overlap, [discovery(overlap["bag_id"][0], "X", "XX")])
    assert hardneg.observations(tmp_path).select("iteration").collect().rows() == [(0,)]


def test_true_only_bag_and_order_binding(tmp_path):
    b = bags().head(1)
    # Rows in the registry use corpus order; reordering views is a different writer input.
    reverse = hardneg.with_bag_ids(b.drop("bag_id").with_columns(pl.col("spectra").list.reverse()))
    assert reverse["bag_id"][0] != b["bag_id"][0]
    empty = pl.DataFrame(schema=hardneg.NEGATIVE_SCHEMA)
    hardneg.publish_round(
        tmp_path, 0, b, empty, excluded_keys=[], excluded_spectra=[], inputs={"truths": "v1"}
    )
    assert hardneg.training_pairs(tmp_path).select("metric_key", "is_true").collect().rows() == [("A", True)]
