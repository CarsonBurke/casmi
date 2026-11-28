import json

import polars as pl
import pytest

from casmi import receipt
from scripts.specworld.evaluate_w1_near_repair import _final_fit, _paired, _scan_positions
from scripts.specworld.w1_c3_seed_roles import V5_BLIND
from scripts.specworld.w1_near_repair_gate import _near_roles


def test_near_repair_requires_no_exact_prefix_and_uses_witness_then_rank():
    cohort = pl.DataFrame({
        "qid": [11, 12, 13, 14], "family": [1, 2, 3, 4],
        "truth_key": ["true11", "true12", "true13", "true14"], "truth_formula": ["C2H6"] * 4,
        "c3_copy_exposed": [True, False, False, False],
    })
    pairs = pl.DataFrame({
        "qid": [11, 11, 11, 12, 12, 13, 14], "rank": [3, 2, 1, 1, 2, 1, 1],
        "key": ["tie-later", "winner", "farther", "near", "true12", "straddles", "far"],
        "smiles": ["CC"] * 7, "source": [V5_BLIND] * 7, "seed_graph": list(range(7)),
        "upper": [4, 4, 5, 4, 0, 8, 9], "lower": [4, 4, 4, 4, 0, 3, 7],
        "exact_key": [False, False, False, False, True, False, False],
        "atom_changes": [0] * 7, "bond_changes": [4, 4, 5, 4, 0, 8, 9], "node_changes": [0] * 7,
        "same_formula": [True] * 7,
    })
    owners = pl.DataFrame({
        "qid": [11, 12, 13, 14], "mode": ["nearest"] * 4, "source": [V5_BLIND] * 4, "upper": [4, 0, 8, 9],
        "status": ["certified_near", "certified_near", "unresolved", "certified_far"],
        "exact_key": [False, True, False, False],
    })
    prefix = pairs.select("qid", "rank", "key", "smiles").sort("qid", "rank")
    result = _near_roles(cohort, pairs, owners, prefix, expected_near=1)
    assert result.select("qid", "seed_key", "seed_rank", "upper", "c3_copy_exposed").rows() == [
        (11, "winner", 2, 4, True)
    ]
    with pytest.raises(ValueError, match="original ranked K16 archive"):
        _near_roles(cohort, pairs, owners, prefix.head(6), expected_near=1)
    bad = pairs.with_columns(pl.lit(False).alias("exact_key"))
    with pytest.raises(ValueError, match="distance bounds"):
        _near_roles(cohort, bad, owners, prefix, expected_near=1)
    with pytest.raises(ValueError, match="frozen near-case denominator"):
        _near_roles(cohort, pairs, owners.with_columns(pl.lit(5).alias("upper")), prefix, expected_near=1)


def test_w1_scan_positions_use_raw_row_and_owner(tmp_path):
    path = tmp_path / "meta.parquet"
    metadata = pl.DataFrame({"spec_id": [90, 11, 90], "mol_id": [2, 4, 7]})
    metadata.write_parquet(path)
    roles = pl.DataFrame({"scan_rows": [[2, 0, 90], [1]], "query_owner": [7, 4]})
    assert _scan_positions(path, roles) == {(2, 7), (1, 4)}


def test_paired_w1_report_keeps_unavailable_queries_and_strata():
    base = pl.DataFrame({
        "qid": [1, 2, 3], "truth_key": ["x", "y", "z"], "seed_key": ["a", "b", "c"],
        "same_seed_formula": [True, False, True], "unavailable": [None, None, "seed_labels"],
        "raw_exact": [False, False, False], "projected_exact": [False, True, False],
        "raw_ms": [10., 6., None], "projected_ms": [12., 8., None], "warm": [True, False, False],
        "raw_valid": [8, 7, 0], "projected_valid": [16, 15, 0],
        "kept_seed": [False, False, None], "c3_copy_exposed": [True, False, False],
    })
    new = base.with_columns(pl.col("qid").eq(1).alias("raw_exact"), pl.col("qid").eq(1).alias("projected_exact"))
    report = _paired(base, new)
    assert report["all"]["owners"] == 3
    assert report["all"]["unavailable"] == 1
    assert report["all"]["raw"]["combined"]["attempted"] == 32
    assert report["all"]["raw"]["gains"] == 1
    assert report["all"]["raw"]["delta"] == pytest.approx(1 / 3)
    assert report["all"]["projected"]["gains"] == report["all"]["projected"]["losses"] == 1
    assert report["same_seed_formula"]["raw"]["delta"] == .5


def test_w1_parent_comparison_also_requires_completed_combined_calibration(tmp_path):
    checkpoint = tmp_path / "repair.pt"
    calibration = tmp_path / "calibration.json"
    train = tmp_path / "train.json"
    checkpoint.write_bytes(b"checkpoint")
    calibration.write_bytes(b"calibration")
    outputs = {"generator_checkpoint": receipt.file_digest(checkpoint), "calibration": receipt.file_digest(calibration)}
    fit = {"format": "casmi-specworld-combined-repair-v1", "outputs": outputs, "plateau_reached": False}
    train.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="completed combined plateau"):
        _final_fit(checkpoint)
    train.write_text(json.dumps(fit | {"plateau_reached": True}))
    assert _final_fit(checkpoint) == outputs | {"generator_train_receipt": receipt.file_digest(train)}
    calibration.write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen forward input changed"):
        _final_fit(checkpoint)
