from types import SimpleNamespace

import polars as pl
import pytest

from scripts.specworld.evaluate_physics_v5 import TARGETS, gate_summary, verified_drawings


def drawings():
    rows = pl.DataFrame({
        "bag_id": [7, 7],
        "qid": [12, 12],
        "ik14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"],
        "row": [3, 5],
        "scan_count": pl.Series([2, 1], dtype=pl.UInt32),
        "forward_v4": [0.5, 1.5],
    })
    scores = rows.select("bag_id", "qid", "ik14", "row", "scan_count").reverse().with_columns(
        pl.lit("w1").alias("panel"), pl.Series("forward_v3_ll", [9., 4.]),
    )
    return SimpleNamespace(name="w1", rows=rows), scores


def test_v5_scores_rejoin_signed_drawings_in_canonical_order():
    panel, scores = drawings()
    joined = verified_drawings(panel, scores)
    assert joined["physics"].to_list() == [4., 9.]
    assert joined["exact_only"].equals(joined["physics"], check_names=False)
    assert joined["forward_v4"].equals(panel.rows["forward_v4"])


@pytest.mark.parametrize(("column", "replacement", "message"), [
    ("row", [3, 5], "physical row sets"),
    ("scan_count", [2, 1], "changed scan multiplicities"),
    ("forward_v3_ll", [float("inf"), 4.], "incomplete"),
    ("panel", ["w1", "np500-table"], "relabelled"),
])
def test_v5_rejects_changed_native_ledger(column, replacement, message):
    panel, scores = drawings()
    with pytest.raises(ValueError, match=message):
        verified_drawings(panel, scores.with_columns(pl.Series(column, replacement)))


def test_v5_forwards_all_replacement_targets_and_both_swap_guards():
    summaries = {panel: {"all": {"mrr_at_25": {"physics": target}}} for panel, target in TARGETS.items()}
    swap = {"physics": {"pass": True, "table_perm_pass": True, "joint_system_rho_pass": True}}
    assert gate_summary(summaries, swap)[1]
    swap["physics"].update({"pass": False, "joint_system_rho_pass": False})
    assert not gate_summary(summaries, swap)[1]
    swap["physics"].update({"pass": True, "joint_system_rho_pass": True})
    summaries["np500-k128"]["all"]["mrr_at_25"]["physics"] = .596
    gates, passed = gate_summary(summaries, swap)
    assert not passed and not gates["np500-k128"]["pass"]
