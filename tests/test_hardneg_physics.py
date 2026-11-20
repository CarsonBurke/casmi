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
    args.native_span = [1, 2]
    assert physics.acquire(args)[0]["qid"].to_list() == [129]
    args.native_span = [1, 3]
    with pytest.raises(ValueError, match="registered block"):
        physics.acquire(args)
    args.native_span = None
    selected.reverse().write_parquet(role)
    save_split()
    with pytest.raises(ValueError, match="physical order"):
        physics.acquire(args)


def test_combining_acquisitions_reindexes_local_drawings_and_keeps_zero_owner_qid():
    from scripts.hardneg.physics_tier import reindex

    attempts = pl.DataFrame({"bag_id": ["a", "zero", "b"], "qid": [0, 1, 2]})
    rows = pl.DataFrame(
        {
            "bag_id": ["a", "b", "b"],
            "smiles": ["C", "C", "O"],
            "metric_key": ["A", "A", "B"],
            "row": [15, 15, 20],
            "graph_sid": [42, 42, 12],
        }
    )
    roster, drawings = reindex(rows, attempts)
    assert roster.select("qid", "drawing_id", "row").rows() == [(0, 0, 15), (2, 0, 15), (2, 1, 20)]
    assert drawings.height == 2


def test_joint_decode_budget_uses_whole_lease_and_verifies_parent(tmp_path):
    import json

    import pytest

    raw = {"native_decode_s": 2.0, "status": ["decoded"] * 10}
    archive = tmp_path / "native.json"
    archive.write_text(json.dumps(raw))
    cohort = {
        "joint_decode_s": 2.0,
        "status": ["decoded"] * 2,
        "joint": {"archive": str(tmp_path), "shared_native": physics.file_digest(archive)},
    }
    assert physics.decode_budget(cohort) == {"seconds": 2.0, "owners": 10, "whole_joint": True}
    archive.write_text(json.dumps(dict(raw, native_decode_s=3.0)))
    with pytest.raises(ValueError, match="changed signed input"):
        physics.decode_budget(cohort)


def test_adaptive_prefix_keeps_original_order_and_zero_owners_after_unordered_source_joins():
    from scripts.hardneg.physics_tier import attempt_policy

    rows = pl.DataFrame({"native_qid": [2, 0, 1], "c2_128": [1, 4, 0], "c2_512": [2, 8, 0]})
    assert attempt_policy(rows).select("native_qid", "prefix_used", "usable").rows() == [
        (0, 128, True),
        (1, 512, False),
        (2, 512, True),
    ]
