"""Synthetic reference-wiring controls; no models, packet data or posterior fitting."""

import copy

import polars as pl
import pytest

from casmi.studies.repair_selftest import PAIRS, PREDICTIONS, SUBSETS, TIES, analysis, validate


def outputs(mode):
    arms = pl.DataFrame({"qid": [0, 1, 2, 3], "A3": [0.2, 0.8, 0.6, 0.9],
                         "A3_clr": [0.7, 0.6, 0.5, 0.8]})
    arms = arms.with_columns(pl.col("A3").alias("R"), pl.col("A3_clr").alias("R_clr"))
    if mode == "same":
        arms = arms.with_columns(pl.col("A3").alias("A3p"), pl.col("A3_clr").alias("A3p_clr"))
    else:
        arms = arms.with_columns(A3p=pl.Series([0.1, 0.4, 0.3, 0.6]),
                                 A3p_clr=pl.Series([0.3, 0.2, 0.1, 0.4]))
    gates = pl.DataFrame({"qid": [0, 1, 2, 3], "open": [True, False, True, False],
                          "open_clr": [False, True, False, True]})
    arms = arms.with_columns(pl.when(gates["open"]).then("R").otherwise("A3p").alias("PC"),
                             pl.when(gates["open_clr"]).then("R_clr").otherwise("A3p_clr").alias("PC_clr"))
    deltas = dict.fromkeys(PAIRS, 0.0)
    if mode == "swap":
        deltas.update({"R-A3p": 0.05, "PC-A3p": 0.03, "PC-R": -0.02, "A3p-A3": -0.05})
    out = {"measures": {p: {s: {k: {"headline_delta": deltas[p]} for k in TIES} for s in SUBSETS} for p in PAIRS},
           "reference": "A3'", "stage_a": {"net_by_a3_draw": []}, "prediction_check": {"compares": "R-A3p"},
           "decision": "no adoption: synthetic control"}
    judge = {"reference": "A3p", "boot": 2000,
             "receipt": {"config": {"predict": list(PREDICTIONS), "reference": "A3p", "boot": 2000}},
             "paired": {"A3": {"mean": 0.0}, "R": {"mean": 0.0}, "PC": {"mean": 0.0},
                        "prior": {"mean": -0.3}, "historical": {"mean": 0.08}}}
    if mode == "swap":
        for arm in ("A3", "R", "PC"):
            judge["paired"][arm]["mean"] = 0.02
    return out, judge, arms, gates


def check(mode, out, judge, arms, gates):
    return validate(mode, out, judge, arms, gates, pl.Series("qid", [0, 1, 2, 3]))


@pytest.mark.parametrize("mode", ["same", "swap"])
def test_declared_controls_pass_with_nonzero_historical_references(mode):
    result = check(mode, *outputs(mode))
    assert result["passed"] and result["queries"] == 4
    assert result["historical_paired_arms_outside_control"] == ["historical", "prior"]


@pytest.mark.parametrize("arm", ["A3", "R", "PC"])
def test_required_arm_cannot_be_omitted(arm):
    out, judge, arms, gates = outputs("same")
    del judge["paired"][arm]
    with pytest.raises(ValueError, match="missing required paired arm"):
        check("same", out, judge, arms, gates)


@pytest.mark.parametrize("value", [0.01, float("nan"), float("inf"), None])
def test_nonzero_or_nonfinite_same_control_fails(value):
    out, judge, arms, gates = outputs("same")
    judge["paired"]["PC"]["mean"] = value
    with pytest.raises(ValueError, match="judge PC mean"):
        check("same", out, judge, arms, gates)


@pytest.mark.parametrize("mode", ["same", "swap"])
@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_every_offline_contrast_must_be_finite(mode, pair):
    out, judge, arms, gates = outputs(mode)
    out["measures"][pair]["without_leakage_exceptions"]["midrank"]["headline_delta"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        check(mode, out, judge, arms, gates)


@pytest.mark.parametrize("where", ["reference", "predict", "boot"])
def test_judge_must_use_declared_ra2_recipe(where):
    out, judge, arms, gates = outputs("same")
    if where == "reference":
        judge["reference"] = "A3"
    else:
        judge["receipt"]["config"][where] = [] if where == "predict" else 20
    with pytest.raises(ValueError, match="reference|recipe"):
        check("same", out, judge, arms, gates)


def test_same_mode_rejects_per_query_changes_even_if_aggregate_contrasts_are_zero():
    out, judge, arms, gates = outputs("same")
    arms = arms.with_columns(A3p=pl.Series([0.3, 0.7, 0.6, 0.9]))
    with pytest.raises(ValueError, match="wiring|differs"):
        check("same", out, judge, arms, gates)


@pytest.mark.parametrize("column", ["PC", "PC_clr", "R_clr"])
def test_swap_wiring_checks_plain_and_cleared_scores(column):
    out, judge, arms, gates = outputs("swap")
    arms = arms.with_columns(pl.col(column) + 0.01)
    with pytest.raises(ValueError, match="wiring|differs"):
        check("swap", out, judge, arms, gates)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "shifted", "null_gate", "null_arm", "nan_arm"])
def test_query_and_gate_integrity_is_not_lost_in_a_join(kind):
    out, judge, arms, gates = outputs("swap")
    if kind == "missing":
        arms, gates = arms.head(3), gates.head(3)
    elif kind == "duplicate":
        gates = pl.concat([gates, gates.head(1)])
    elif kind == "shifted":
        gates = gates.with_columns(pl.col("qid") + 1)
    elif kind == "null_gate":
        gates = gates.with_columns(pl.lit(None, pl.Boolean).alias("open_clr"))
    else:
        arms = arms.with_columns(pl.lit(None if kind == "null_arm" else float("nan"), pl.Float64).alias("R_clr"))
    with pytest.raises(ValueError, match="coverage|gate|nonfinite"):
        check("swap", out, judge, arms, gates)


def test_swap_identities_and_non_adoption_are_enforced():
    out, judge, arms, gates = outputs("swap")
    out["measures"]["A3p-A3"]["all"]["expected"]["headline_delta"] = 0.05
    with pytest.raises(ValueError, match="reference-swap identity"):
        check("swap", out, judge, arms, gates)
    out, judge, arms, gates = outputs("same")
    out["decision"] = "adopt R"
    with pytest.raises(ValueError, match="must not adopt"):
        check("same", out, judge, arms, gates)


def test_fresh_workspace_does_not_erase_old_evidence(tmp_path):
    existing = tmp_path / "failed-evidence"
    existing.mkdir()
    (existing / "marker").write_text("retained")
    with pytest.raises(FileExistsError):
        analysis(tmp_path / "packet", existing, "same", "pc")
    assert (existing / "marker").read_text() == "retained"


def test_final_cannot_adopt_an_old_workspace_with_matching_input_links(tmp_path):
    from casmi.studies.repair_selftest import LINKS

    packet, work = tmp_path / "packet", tmp_path / "old-work"
    packet.mkdir()
    work.mkdir()
    for relative in LINKS:
        target = work / relative
        target.parent.mkdir(exist_ok=True)
        target.symlink_to(packet / relative)
    final = work / "checks/final.json"
    final.write_text("old evidence")
    with pytest.raises(ValueError, match="workspace created by this runner"):
        analysis(packet, work, "same", "final")
    assert final.read_text() == "old evidence"


def test_swap_cannot_report_zero_judge_gain_for_the_distinct_reference():
    out, judge, arms, gates = outputs("swap")
    judge = copy.deepcopy(judge)
    judge["paired"]["R"]["mean"] = judge["paired"]["A3"]["mean"] = 0.0
    with pytest.raises(ValueError, match="did not distinguish"):
        check("swap", out, judge, arms, gates)
