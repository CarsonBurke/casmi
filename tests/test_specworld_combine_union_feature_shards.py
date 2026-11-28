import json
from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import combine_union_feature_shards as shards
from scripts.specworld import pack_union_ranker as packer


def _ref(path: Path):
    return {"path": str(path), **receipt.file_digest(path)}


@pytest.fixture
def signed_world(tmp_path, monkeypatch):
    monkeypatch.setattr(packer, "V4_OWNERS", 5)
    monkeypatch.setattr(packer, "SELECTION_OWNERS", 1)
    roster = pl.DataFrame({
        "qid": [1, 2, 3, 4, 5, 7], "truth_key": [letter * 14 for letter in "ABCDEF"],
        "group": [f"group{i}" for i in range(6)], "family": [f"family{i}" for i in range(6)],
        "fold": [0, 1, 4, 0, 1, 0],
    })
    v4, selection, catalogue = (tmp_path / role / "manifest.json" for role in ("v4", "selection", "catalogue"))
    for path in (v4, selection, catalogue):
        path.parent.mkdir()
    fit = roster.filter(pl.col("fold") != 4).rename({"truth_key": "metric_key"})
    fit.write_parquet(v4.with_name("keys.parquet"))
    fit.select("qid").write_parquet(v4.with_name("routes.parquet"))
    receipt.write(v4, {
        "format": packer.V4_FOLD_FORMAT, "counts": {"owners": 5, "metric_keys": 5},
        "overlap": {}, "inherited_v4_overlap": {},
        "inputs": {"copy_manifest": {"sha256": packer.COPY_RECEIPT_SHA256},
                   "scaffolds": {"sha256": packer.SCAFFOLD_SHA256}},
        "outputs": {name: receipt.file_digest(v4.with_name(name)) for name in ("keys.parquet", "routes.parquet")},
    })
    roster.filter(fold=4).rename({"truth_key": "metric_key"}).write_parquet(selection.with_name("keys.parquet"))
    receipt.write(selection, {
        "format": packer.SELECTION_FORMAT, "fold": 4, "counts": {"owners": 1},
        "inputs": {"selection_manifest": {"sha256": packer.SELECTION_SHA}, "family_routes": receipt.file_digest(v4)},
        "outputs": {"keys.parquet": receipt.file_digest(selection.with_name("keys.parquet"))},
    })
    roster.write_parquet(catalogue.with_name("roster.parquet"))
    roster.select("qid", metric_key="truth_key").with_columns(
        exclude_catalogue=pl.lit(False),
    ).write_parquet(catalogue.with_name("exclusions.parquet"))
    receipt.write(catalogue, {
        "format": shards.CATALOGUE_FORMAT,
        "inputs": {str(path): receipt.file_digest(path) for path in (v4, selection)},
        "outputs": {name: receipt.file_digest(catalogue.with_name(name))
                    for name in ("roster.parquet", "exclusions.parquet")},
    })

    def feature_part(fold, part, qids):
        root = tmp_path / f"fold{fold}-part{part}"
        root.mkdir()
        keys = roster.filter(pl.col("qid").is_in(qids) & (pl.col("qid") != 4)).select("qid", metric_key="truth_key")
        slate = pl.concat([keys, keys.with_columns(metric_key=pl.lit("Z" * 14))]).sort("qid", "metric_key")
        slate = slate.with_row_index("isomer_row").with_columns(
            substructure_rank=pl.col("metric_key").cum_count().over("qid"),
        )
        slate.write_parquet(root / "slate.parquet")
        swaps = {1: 7, 7: 1}
        for name in shards.PRODUCERS:
            roles = packer.FEATURE_ROLES[name]
            scores = slate.select(*shards.DRAWING)
            scores = scores.with_columns(
                pl.col("qid").replace_strict(
                    swaps, default=None, return_dtype=pl.Int64,
                ).is_not_null().alias("paired"),
                pl.Series("rank", slate["substructure_rank"]),
            ).with_columns(
                *(pl.col("rank").alias(f"right_{feature}") if feature in shards.RANKS
                  else (pl.col("qid") + .125).alias(f"right_{feature}") for feature in roles),
                *(pl.when("paired").then(pl.col("rank") if feature in shards.RANKS else pl.col("qid") - .875)
                  .otherwise(None).alias(f"wrong_{feature}") for feature in roles),
            ).drop("paired", "rank")
            scores.write_parquet(root / f"{name}.parquet")
            issued = pl.DataFrame({"qid": qids}).with_columns(
                checkpoint=pl.lit(f"endpoint-{fold}"),
                swap_qid=pl.col("qid").replace_strict(swaps, default=None, return_dtype=pl.Int64),
            )
            if name == "formula-picker":
                issued = issued.with_columns(used_peers=pl.col("swap_qid").is_not_null().cast(pl.UInt32))
            issued.write_parquet(root / f"{name}-issued.parquet")
        manifest = root / "manifest.json"
        mode = {"checkpoint_scope": "stock_plateau"} if fold == 4 else {"training_sampling": shards.TRAINING_SAMPLING}
        receipt.write(manifest, {
            "format": shards.SHARD_FORMAT, "fold": fold, "part": part, "rows": len(slate), **mode,
            "outputs": {file.name: receipt.file_digest(file) for file in root.glob("*.parquet")},
        })
        return manifest

    fit0_a = feature_part(0, 0, [1, 4])
    fit0_b = feature_part(0, 1, [7])
    fit1 = feature_part(1, 0, [2, 5])
    reserve = feature_part(4, 0, [3])

    def plan(fit_folds, name, training):
        exposures = tmp_path / f"{name}-ancestry.parquet"
        pl.DataFrame({
            "checkpoint": [f"endpoint-{fold}" for fold in [*fit_folds, 4]],
            "group": ["upstream-group"] * (len(fit_folds) + 1),
            "family": ["upstream-family"] * (len(fit_folds) + 1),
        }).write_parquet(exposures)
        target = tmp_path / f"{name}.json"
        receipt.write(target, {
            "format": shards.PLAN_FORMAT, "fit_folds": fit_folds,
            "v4_fold_receipt": _ref(v4), "selection_receipt": _ref(selection), "catalogue_roles": _ref(catalogue),
            "training_shards": [_ref(path) for path in training], "plateau_shard": _ref(reserve),
            "ancestry": {name: _ref(exposures) for name in shards.PRODUCERS},
        })
        return target

    return plan, fit0_a, fit0_b, fit1


def test_merge_interleaved_folds_and_pack(signed_world, tmp_path):
    plan, fold0_a, fold0_b, fold1 = signed_world
    first = shards.combine(plan([0], "single", [fold0_b, fold0_a]), tmp_path / "single", batch_size=1)
    out = tmp_path / "full"
    result = shards.combine(plan([0, 1], "full", [fold1, fold0_b, fold0_a]), out, batch_size=2)
    assert first["fit_fold_bindings"]["0"] == result["fit_fold_bindings"]["0"]
    assert result["fit_folds"] == [0, 1]
    assert pl.read_parquet(out / "roster.parquet")["qid"].to_list() == [1, 2, 3, 4, 5, 7]
    assert pl.read_parquet(out / "exclusions.parquet")["qid"].to_list() == [1, 2, 3, 4, 5, 7]
    slate = pl.read_parquet(out / "slate.parquet")
    assert slate["qid"].to_list() == [qid for qid in (1, 2, 3, 5, 7) for _ in range(2)]
    for producer in shards.PRODUCERS:
        proof = pl.read_parquet(out / f"{producer}.parquet")
        assert proof.select(*shards.DRAWING).equals(slate.select(*shards.DRAWING))
        issued = pl.read_parquet(out / f"{producer}-issued.parquet")
        assert issued["swap_qid"].to_list() == [7, None, None, None, None, 1]

    packed = packer.pack(out / "manifest.json", tmp_path / "packed", batch_size=3)
    assert packed["count_queries"] == 6
    assert packed["count_candidates"] == 10
    assert packed["fit_fold_bindings"] == result["fit_fold_bindings"]


def test_rejects_missing_fold_part_and_wrong_drawing(signed_world, tmp_path):
    plan, fold0_a, fold0_b, _ = signed_world
    out = tmp_path / "missing"
    with pytest.raises(ValueError, match="complete selected folds"):
        shards.combine(plan([0], "missing", [fold0_a]), out)
    assert not out.exists()

    physics = fold0_b.with_name("physics-v5.parquet")
    pl.read_parquet(physics).with_columns(isomer_row=pl.col("isomer_row") + 1).write_parquet(physics)
    manifest = json.loads(fold0_b.read_text())
    manifest["outputs"][physics.name] = receipt.file_digest(physics)
    receipt.write(fold0_b, manifest)
    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="changed a fixed candidate key or physical drawing"):
        shards.combine(plan([0], "changed", [fold0_a, fold0_b]), out)
    assert not out.exists()


def test_exact_top5_combines_and_packs_without_forward(signed_world, tmp_path):
    plan, fold0_a, fold0_b, fold1 = signed_world
    plan_path = plan([0, 1], "top5", [fold0_a, fold0_b, fold1])
    spec = json.loads(plan_path.read_text())
    spec["candidate_law"] = packer.TOP5_K128
    spec["ancestry"].pop("forward-v4.0")
    selection = Path(spec["plateau_shard"]["path"])
    for path in (fold0_a, fold0_b, fold1, selection):
        manifest = json.loads(path.read_text())
        manifest.pop("training_sampling", None)
        manifest["candidate_law"] = packer.TOP5_K128
        manifest["cap"] = packer.TOP5_K128["cap"]
        for name in ("forward-v4.0.parquet", "forward-v4.0-issued.parquet"):
            manifest["outputs"].pop(name)
            (path.parent / name).unlink()
        receipt.write(path, manifest)
    spec["training_shards"] = [_ref(path) for path in (fold0_a, fold0_b, fold1)]
    spec["plateau_shard"] = _ref(selection)
    receipt.write(plan_path, spec)
    out = tmp_path / "features-top5"
    combined = shards.combine(plan_path, out, batch_size=2)
    assert combined["candidate_law"] == packer.TOP5_K128
    assert "training_sampling" not in combined
    assert set(combined["producers"]) == packer.FORMULA_PICKER_PRODUCERS
    packed = packer.pack(out / "manifest.json", tmp_path / "packed-top5", batch_size=3)
    assert packed["candidate_law"] == packer.TOP5_K128
    assert packed["count_queries"] == 6
    assert packed["count_candidates"] == 10
    assert packed["feature_names"] == [
        "formula_rank", "formula_logp", "substructure_rank", "substructure_ll", "physics_v5", "substructure_rank_present",
    ]

    wrong = json.loads(fold0_a.read_text())
    wrong["candidate_law"] = {"policy": "top3-exact-k128-v1", "formula_limit": 3, "cap": 128}
    receipt.write(fold0_a, wrong)
    spec["training_shards"][0] = _ref(fold0_a)
    receipt.write(plan_path, spec)
    with pytest.raises(ValueError, match="signed exact Top5 K128 law"):
        shards.combine(plan_path, tmp_path / "wrong-law")
