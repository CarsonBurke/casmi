"""Physics bags use actual sample ordinals, measured chemistry, and per-source complete records."""

import polars as pl

from scripts.hardneg import physics


def test_raw_prefix_preserves_native_first_draw_and_last_path_score():
    raw = []
    for draw, smiles, key, path, score in [
        (1, "A", "first", b"a", -8.0),
        (2, "B", "second", b"b", -7.0),
        (129, "C", "late", b"c", 0.0),
        (130, "A", "first", b"a", -2.0),
    ]:
        raw.append(
            dict(
                qid=0,
                bag_id="x",
                draw=draw,
                chem_status="valid",
                token_path=path,
                sampled_logp=score,
                smiles=smiles,
                ik14=key,
                metric_key=key,
                candidate_formula="CO2",
                native_hypothesis_formula="CO2",
            )
        )
    short = physics.prefix_draws(pl.DataFrame(raw), 128).select("metric_key", "first_draw", "rank").rows()
    long = physics.prefix_draws(pl.DataFrame(raw), 512).select("metric_key", "first_draw", "rank").rows()
    assert short == [("second", 2, 1), ("first", 1, 2)]
    assert long == [("late", 129, 1), ("first", 1, 2), ("second", 2, 3)]


def test_quota_rejects_truth_alias_missing_fragment_and_incomplete_acquisition():
    rows = [
        ("truth", "truth", "t", 0),
        ("c2_own", "truth", "t", 1),
        ("c2_own", "u", "u", 2),
        ("c2_own", "v", "v", 3),
        ("blind_catalogue", "u", "u", 1),
        ("blind_catalogue", "w", "w", 2),
        ("c5_own", "x", "x", 1),
    ]
    prop = pl.DataFrame(
        [(a, b, c, d, "bag", "truth") for a, b, c, d in rows],
        schema=["channel", "metric_key", "smiles", "rank", "bag_id", "truth_key"],
        orient="row",
    )
    views = pl.DataFrame({"bag_id": ["bag", "bag"], "physical_view": [True, True]})
    physical = prop.select("smiles").unique().with_columns(graph_ok=pl.lit(True), fragment_status=pl.lit(0))
    result = physics.choose(prop, physical, views)
    assert result.select("channel", "metric_key").rows() == [
        ("truth", "truth"),
        ("c2_own", "u"),
        ("c2_own", "v"),
        ("blind_catalogue", "w"),
        ("c5_own", "x"),
    ]
    failed = physical.with_columns(fragment_status=(pl.col("smiles") == "v").cast(pl.Int32))
    assert not len(physics.choose(prop, failed, views))
    assert not len(physics.choose(prop, physical, views.with_columns(physical_view=pl.Series([True, False]))))


def test_registered_suffix_uses_absolute_native_qids_and_rejects_reshuffling(tmp_path):
    import json
    from types import SimpleNamespace

    import pytest

    bags = [f"bag{i}" for i in range(130)]
    attempts = pl.DataFrame(
        {
            "qid": list(range(130)),
            "bag_id": bags,
            "spectra": [[i] for i in range(130)],
            "formula": ["CH4"] * 130,
        }
    )
    attempts.write_parquet(tmp_path / "attempted.parquet")
    selected = attempts.tail(2).with_columns(
        truth_key=pl.lit("A" * 14),
        truth_smiles=pl.lit("C"),
        mol_id=pl.col("qid"),
        lib=pl.lit("public"),
        role=pl.lit("fit"),
        external_split=pl.lit("TRAIN"),
    )
    role = tmp_path / "block.parquet"
    selected.write_parquet(role)
    full = {"sha256": "full-signed-cohort", "bytes": 11}

    def save_split():
        (tmp_path / "split.json").write_text(
            json.dumps({"outputs": {"full": full, "block": physics.file_digest(role)}})
        )

    save_split()
    (tmp_path / "prepare.json").write_text(
        json.dumps(
            {
                "cohort_role": "full",
                "cohort": full,
                "checkpoint": {"sha256": physics.CHECKPOINT},
                "draws": 512,
                "attempted": physics.file_digest(tmp_path / "attempted.parquet"),
            }
        )
    )
    args = SimpleNamespace(selection=role, split=tmp_path / "split.json", native=tmp_path, block=1)
    acquired, _ = physics.acquire(args)
    assert acquired["qid"].to_list() == [128, 129] and acquired["role"].to_list() == ["fit", "fit"]
    selected.reverse().write_parquet(role)
    save_split()
    with pytest.raises(ValueError, match="physical order"):
        physics.acquire(args)
