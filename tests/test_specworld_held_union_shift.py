import math

import polars as pl
import pytest

from casmi import receipt
from scripts.specworld import held_union_shift as shift

A, B, C, D = (letter * 14 for letter in "ABCD")


def nominees(rows):
    return pl.DataFrame(rows, schema=shift.NOMINEE, orient="row")


def test_h1_shift_preserves_drawing_and_full_menu_formula_provenance():
    owners = pl.DataFrame({"qid": [1, 2], "bag_id": [10, 20]})
    top5 = nominees([(1, A, 0, 10, "F1", 1, 7.), (1, B, 1, 10, "F2", 2, 3.)])
    legacy = nominees([(1, A, 2, 10, "F3", 1, 30.), (1, C, 3, 10, "F3", 2, 10.),
                       (2, D, 4, 20, "F4", 1, 5.)])
    posterior = pl.DataFrame({"qid": [1, 1, 1], "formula": ["F1", "F2", "F3"],
                              "formula_rank": [1, 2, 9], "posterior": [.4, .3, .05]})
    union, external = shift.slates(top5, legacy, posterior, owners)
    assert union.select("metric_key", "from_formula_top5", "from_legacy_first", "isomer_row",
                        "legacy_isomer_row", "substructure_rank").rows() == [
        (A, True, True, 0, 2, 1), (B, True, False, 1, None, 2),
        (C, False, True, 3, 3, 2), (D, False, True, 4, 4, 1),
    ]
    values = union.select("formula_rank", "formula_logp").rows()
    assert [rank for rank, _ in values] == [1, 2, 9, None]
    assert values[0][1] == pytest.approx(math.log(.4))
    assert values[2][1] == pytest.approx(math.log(.05))
    assert values[3][1] is None
    assert external.filter(pl.col("metric_key") == A)["isomer_row"].item() == 2

    with pytest.raises(ValueError, match="missing its full-menu hypothesis"):
        shift.slates(top5, legacy, posterior.filter(pl.col("formula") != "F1"), owners)
    with pytest.raises(ValueError, match="signed acquisition owners"):
        shift.slates(top5, legacy.with_columns(bag_id=pl.lit(999)), posterior, owners)


def test_h1_shift_read_requires_complete_pair_on_same_checkpoint(tmp_path, monkeypatch):
    root = tmp_path / shift.ROOT / "formula-picker-panels/truth"
    root.mkdir(parents=True)
    features = tmp_path / "features"
    features.mkdir()
    queries = pl.DataFrame({"qid": [1, 2], "bag_id": [10, 20], "spectra": [[7], [8]]})
    queries.write_parquet(features / "queries.parquet")
    truth = queries.select("qid", "bag_id").with_columns(
        pl.Series("truth_key", [B, C]), pl.Series("family", ["one", "two"]), panel=pl.lit(shift.PANEL),
    )
    truth.write_parquet(root / "queries.parquet")
    receipt.write(root / "manifest.json", {"outputs": {"queries.parquet": receipt.file_digest(root / "queries.parquet")}})
    monkeypatch.setattr(shift, "TRUTH", receipt.file_digest(root / "manifest.json")["sha256"])
    monkeypatch.setattr(shift, "OWNERS", 2)

    union = pl.DataFrame({"qid": [1, 1, 2], "metric_key": [A, B, C], "formula_logp": [-2., -.3, None],
                          "from_formula_top5": [True, True, False], "score": [1., 2., 1.]})
    union.write_parquet(features / "union.parquet")
    union.filter("from_formula_top5").write_parquet(features / "top5.parquet")
    union.filter(pl.col("metric_key") != B).select(*shift.KEY, source_rank=pl.lit(1)).write_parquet(
        features / "legacy-first.parquet",
    )
    receipt.write(features / "manifest.json", {
        "format": shift.FORMAT, "panel": shift.PANEL, "queries": 2, "scope": "fixture",
        "cap_per_source": shift.CAP, "union_cap": 2 * shift.CAP,
        "outputs": {f.name: receipt.file_digest(f) for f in features.iterdir()},
    })
    predictions = []
    for name in ("top5", "union"):
        slate = features / f"{name}.parquet"
        scores = tmp_path / f"{name}-scores.parquet"
        pl.read_parquet(slate).select(*shift.KEY, "score").write_parquet(scores)
        predictions.append(scores)
        receipt.write(scores.with_suffix(".json"), {"slate": receipt.file_digest(slate),
                                                     "checkpoint": "same", "output": receipt.file_digest(scores)})

    output = tmp_path / "report.json"
    report = shift.read(tmp_path, features, *predictions, output)
    metrics = report["comparison"]["plain"]["metrics"]
    assert metrics["training_style_delta_mrr25"]["estimate"] == .5
    assert metrics["training_style_proposal_delta_mrr25"]["estimate"] == .5
    assert metrics["training_style_ranking_delta_mrr25"]["estimate"] == 0
    assert report["channel_counts"]["added_truth_keys"] == 1
    assert report["channel_counts"]["added_candidates_without_full_menu_formula"] == 1
    witness = predictions[1].with_suffix(".json")
    receipt.write(witness, {"slate": receipt.file_digest(features / "union.parquet"), "checkpoint": "different",
                            "output": receipt.file_digest(predictions[1])})
    with pytest.raises(ValueError, match="same plateau-qualified checkpoint"):
        shift.read(tmp_path, features, *predictions, output)
