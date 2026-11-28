import json

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import pack_union_ranker
from scripts.specworld.pack_union_ranker import FORMAT, INPUT_FORMAT, pack


def _ref(path, root):
    return {"path": str(path.relative_to(root)), **receipt.file_digest(path)}


@pytest.fixture
def signed_fold(tmp_path):
    keys = {name: name * 14 for name in "ABCDEFGH"}
    roster = pl.DataFrame({
        "qid": [4, 1, 2, 3, 5, 6, 7, 8], "truth_key": [keys[name] for name in "DBACEFGH"],
        "group": [4, 1, 2, 3, 5, 6, 7, 8], "family": [4, 1, 2, 3, 5, 6, 7, 8],
        "fold": [1, 0, 0, 1, 2, 2, 3, 3],
    })
    scores = pl.DataFrame({
        "qid": [1, 1, 3, 4], "metric_key": [keys[name] for name in "ABED"],
        "right_engine_rank": [1, 2, None, 4], "wrong_engine_rank": [None, 1, 4, 3],
        "right_physics": [10., None, 30., 40.], "wrong_physics": [6., 7., 8., 9.],
    })
    issued = pl.DataFrame({
        "qid": range(1, 9), "checkpoint": ["without_zero"] * 2 + ["fit_zero"] * 6,
        "swap_qid": [2, 1, 4, 3, 6, 5, 8, 7],
    })
    ancestry = pl.DataFrame({"checkpoint": ["without_zero", "fit_zero"], "group": [7, 1], "family": [7, 1]})
    refs = {}
    for name, data in (("roster", roster), ("scores", scores), ("issued", issued), ("ancestry", ancestry)):
        path = tmp_path / f"{name}.parquet"
        data.write_parquet(path, row_group_size=3)
        refs[name] = _ref(path, tmp_path)
    spec = {
        "format": INPUT_FORMAT, "held_fold": 1, "roster": refs["roster"], "scores": refs["scores"],
        "feature_names": ["engine_rank", "physics"], "rank_features": ["engine_rank"],
        "membership_ranks": ["engine_rank"],
        "producers": {"engine": {name: refs[name] for name in ("issued", "ancestry")}},
    }
    return spec, scores


def _pack(spec, tmp_path):
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(spec))
    return pack(manifest, tmp_path / "fold", require_v4=False, required=frozenset({"engine"}), batch_size=2)


def test_fold_packing_binds_rows_targets_and_feature_views(signed_fold, tmp_path):
    spec, scores = signed_fold
    report = _pack(spec, tmp_path)
    fold = tmp_path / "fold"
    assert report == json.loads((fold / "manifest.json").read_text())
    assert report["format"] == FORMAT
    assert report["held_fold"] == 1
    assert report["feature_names"] == ["engine_rank", "physics", "engine_rank_present"]
    assert report["files"]["features.npy"] == receipt.file_digest(fold / "features.npy")
    assert pl.read_parquet(fold / "candidates.parquet").equals(scores.select("qid", "metric_key"))
    assert pl.read_parquet(fold / "queries.parquet")["qid"].to_list() == list(range(1, 9))
    np.testing.assert_array_equal(np.load(fold / "offsets.npy"), [0, 2, 2, 3, 4, 4, 4, 4, 4])
    np.testing.assert_array_equal(np.load(fold / "target.npy"), [1, -1, -1, 0, -1, -1, -1, -1])
    np.testing.assert_array_equal(np.load(fold / "fold.npy"), [0, 0, 1, 1, 2, 2, 3, 3])
    features = np.load(fold / "features.npy")
    assert features.dtype == np.float16
    assert features.shape == (4, 2, 3)
    np.testing.assert_array_equal(features[:, :, 2], [[1, 0], [1, 1], [0, 1], [1, 1]])
    np.testing.assert_array_equal(features[0], [[np.float16(np.log(2.)), 10., 1.], [np.nan, 6., 0.]])


def test_packer_rejects_stale_score_digest(signed_fold, tmp_path):
    spec, scores = signed_fold
    scores.reverse().write_parquet(tmp_path / "scores.parquet")
    with pytest.raises(ValueError, match="receipt mismatch"):
        _pack(spec, tmp_path)
    assert not (tmp_path / "fold").exists()


def test_packer_rejects_duplicate_keys_across_batch_boundaries(signed_fold, tmp_path):
    spec, scores = signed_fold
    path = tmp_path / "scores.parquet"
    pl.concat([scores.head(2), scores.slice(1)]).write_parquet(path)
    spec["scores"] = _ref(path, tmp_path)
    with pytest.raises(ValueError, match="sorted and unique"):
        _pack(spec, tmp_path)
    assert not (tmp_path / "fold").exists()
    assert not [path for path in tmp_path.glob(".fold-*") if path.is_dir()]


def test_packer_rejects_sid_feature_even_in_signed_manifest(signed_fold, tmp_path):
    spec, _ = signed_fold
    spec["feature_names"].append("pc_sids")
    with pytest.raises(ValueError, match="without SID"):
        _pack(spec, tmp_path)


@pytest.mark.parametrize("change", ("missing_forward", "old_writer", "nested"))
def test_matched_formula_pack_requires_its_crossfit_producer_roles(signed_fold, tmp_path, change):
    spec, _ = signed_fold
    producers = {name: {} for name in pack_union_ranker.MATCHED_FORMULA_PRODUCERS}
    spec.update(recipe="matched-formula", held_fold=None, producers=producers)
    if change == "missing_forward":
        producers.pop("forward-v4.0")
    elif change == "old_writer":
        producers["c3-engines"] = {}
    else:
        spec["held_fold"] = 1
    with pytest.raises(ValueError, match="four registered producers"):
        _pack(spec, tmp_path)


@pytest.mark.parametrize("change", ("drawing", "right", "wrong"))
def test_matched_formula_pack_requires_native_drawings_and_paired_evidence(tmp_path, change):
    roster = pl.DataFrame({"qid": [21], "truth_key": ["A" * 14], "fold": pl.Series([0], dtype=pl.Int32)})
    slate = tmp_path / "slate.parquet"
    offers = pl.DataFrame({"qid": [21], "metric_key": ["A" * 14], "isomer_row": [44], "substructure_rank": [1]})
    offers.write_parquet(slate)
    scored = tmp_path / "scores.parquet"
    offers.select("qid", "metric_key").with_columns(
        isomer_row=pl.lit(58 if change == "drawing" else 44),
        right_substructure_rank=pl.lit(float("nan") if change == "right" else 1.0),
        wrong_substructure_rank=pl.lit(float("nan") if change == "wrong" else 1.0),
    ).write_parquet(scored)
    roles = ("substructure_rank",)
    proof = pack_union_ranker._Proofs({"substructure-v7": (scored, roles)}, slate,
                                      np.array([False]), fixed_drawings=True)
    message = {"drawing": "different physical", "right": "missing a required score",
               "wrong": "wrong-spectrum score coverage"}[change]
    with pytest.raises(ValueError, match=message):
        pack_union_ranker.pack_rows(roster, None, tmp_path, roles, frozenset(roles), (),
                                    has_swap=np.array([True]), proofs=proof)


def test_matched_formula_pack_checks_signed_picker_specific_nulls(tmp_path):
    roster = pl.DataFrame({"qid": [21], "truth_key": ["A" * 14], "fold": pl.Series([0], dtype=pl.Int32)})
    offers = pl.DataFrame({"qid": [21], "metric_key": ["A" * 14], "isomer_row": [44], "substructure_rank": [1]})
    slate, v7, formula = (tmp_path / f"{name}.parquet" for name in ("slate", "v7", "formula"))
    offers.write_parquet(slate)
    keys = offers.select("qid", "metric_key", "isomer_row")
    keys.with_columns(right_substructure_rank=pl.lit(1.), wrong_substructure_rank=pl.lit(1.)).write_parquet(v7)
    formula_rows = keys.with_columns(right_formula_rank=pl.lit(1.), wrong_formula_rank=pl.lit(float("nan")))
    formula_rows.write_parquet(formula)
    names = ("substructure_rank", "formula_rank")
    proofs = pack_union_ranker._Proofs({"v7": (v7, names[:1]), "formula": (formula, names[1:])}, slate,
                                       np.array([False]), fixed_drawings=True, wrong_formula_available=np.array([False]))
    kwargs = {"has_swap": np.array([True]), "proofs": proofs}
    assert pack_union_ranker.pack_rows(roster, None, tmp_path, names, frozenset(names), (), **kwargs) == 1
    formula_rows.with_columns(wrong_formula_rank=pl.lit(1.)).write_parquet(formula)
    with pytest.raises(ValueError, match="wrong-spectrum score coverage"):
        pack_union_ranker.pack_rows(roster, None, tmp_path, names, frozenset(names), (), **kwargs)


def test_production_packer_checks_bound_roles_and_exclusions(signed_fold, tmp_path, monkeypatch):
    spec, scores = signed_fold
    roster = pl.read_parquet(tmp_path / "roster.parquet")
    monkeypatch.setattr(pack_union_ranker, "V4_OWNERS", roster.height)
    route = tmp_path / "v4"
    route.mkdir()
    keys = roster.rename({"truth_key": "metric_key"})
    keys.write_parquet(route / "keys.parquet")
    keys.select("qid", "fold").write_parquet(route / "routes.parquet")
    stamp = route / "manifest.json"
    receipt.write(stamp, {
        "format": pack_union_ranker.V4_FOLD_FORMAT,
        "counts": {"owners": roster.height, "metric_keys": roster.height},
        "overlap": {"family_fold_splits": 0},
        "inherited_v4_overlap": {"blocked_copy_scans": 0},
        "inputs": {
            "copy_manifest": {"sha256": pack_union_ranker.COPY_RECEIPT_SHA256},
            "scaffolds": {"sha256": pack_union_ranker.SCAFFOLD_SHA256},
        },
        "outputs": {name: receipt.file_digest(route / name) for name in ("keys.parquet", "routes.parquet")},
    })
    spec["v4_fold_receipt"] = _ref(stamp, tmp_path)
    slate = scores.select("qid", "metric_key").with_columns(
        pl.when(pl.col("qid") == 3).then(pl.lit("C" * 14)).otherwise(pl.col("metric_key")).alias("metric_key"),
        legacy_rank=pl.Series([1, 2, None, 1]),
        legacy_generated_rank=pl.Series([None, None, 1, None]),
        c3_v5_rank=pl.Series([None, None, None, 1]),
        c3_v4_rank=pl.lit(None, dtype=pl.Int64),
        c3_core_rank=pl.lit(None, dtype=pl.Int64),
    )
    sources = ("legacy-stage1", "c3-engines")
    roles = {name: pack_union_ranker.FEATURE_ROLES[name] for name in sources}
    features = [name for cols in roles.values() for name in cols]
    paired = slate.select(
        "qid", "metric_key", *(pl.col(name).alias(f"{view}_{name}") for view in ("right", "wrong") for name in features),
    )
    paired.write_parquet(tmp_path / "scores.parquet")
    spec["scores"] = _ref(tmp_path / "scores.parquet", tmp_path)
    spec["feature_names"] = spec["rank_features"] = spec["membership_ranks"] = features
    issuance = spec["producers"].pop("engine")
    for source, names in roles.items():
        path = tmp_path / f"{source}.parquet"
        (
            paired.select("qid", "metric_key", *(f"{view}_{name}" for view in ("right", "wrong") for name in names))
            .write_parquet(path, row_group_size=1)
        )
        spec["producers"][source] = issuance | {"feature_names": list(names), "scores": _ref(path, tmp_path)}
    slate_path = tmp_path / "slate.parquet"
    generated = ["legacy_generated_rank", *roles["c3-engines"]]
    offers = slate.with_columns(pl.col(name).is_not_null().alias(f"issued_{name}") for name in generated)
    offers.write_parquet(slate_path, row_group_size=3)
    spec["slate_proof"] = _ref(slate_path, tmp_path)
    exclusion_path = tmp_path / "exclude.parquet"
    exclusions = keys.select("qid", "metric_key", exclude_catalogue=pl.col("qid") == 3)
    exclusions.write_parquet(exclusion_path)
    spec["catalogue_exclusions"] = _ref(exclusion_path, tmp_path)
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(spec))
    required = frozenset(sources)
    explicit = pack(manifest, tmp_path / "valid", required=required, batch_size=2)
    assert explicit["count_queries"] == 8
    combined = spec.pop("scores")
    manifest.write_text(json.dumps(spec))
    direct = pack(manifest, tmp_path / "producer-streams", required=required, batch_size=2)
    assert direct["files"] == explicit["files"]
    offers.with_columns(issued_legacy_generated_rank=pl.lit(False)).write_parquet(slate_path)
    spec["slate_proof"] = _ref(slate_path, tmp_path)
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="generated offer lacks an exact issuance witness"):
        pack(manifest, tmp_path / "false-generation", required=required)
    offers.write_parquet(slate_path)
    spec["slate_proof"] = _ref(slate_path, tmp_path)
    spec["scores"] = combined
    scores_path = tmp_path / "scores.parquet"
    paired.with_columns(pl.col("wrong_legacy_rank") + 1).write_parquet(scores_path)
    spec["scores"] = _ref(scores_path, tmp_path)
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="differs from signed producer output"):
        pack(manifest, tmp_path / "wrong-view", required=required)
    paired.write_parquet(scores_path)
    spec["scores"] = _ref(scores_path, tmp_path)
    exclusions.with_columns(pl.col("qid").is_in([1, 3]).alias("exclude_catalogue")).write_parquet(exclusion_path)
    spec["catalogue_exclusions"] = _ref(exclusion_path, tmp_path)
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="retains catalogue provenance"):
        pack(manifest, tmp_path / "mask-leak", required=required)
    roster.with_columns(pl.col("family") + 10).write_parquet(tmp_path / "roster.parquet")
    spec["roster"] = _ref(tmp_path / "roster.parquet", tmp_path)
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="family or fold differs"):
        pack(manifest, tmp_path / "invalid", required=required)
