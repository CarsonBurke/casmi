from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_formula_reach import (
    ARMS,
    DIRECT_POLICY,
    DRAW,
    FORMAT,
    FORMULA_ARMS,
    MSG,
    _arm_names,
    _beam,
    _direct_sensitivity,
    _endpoint,
    _issue,
    _plans,
    _replay_direct,
    _summary,
)


def _ranks(formulas):
    return pl.DataFrame([(1, arm, formula, rank, -float(rank)) for arm in FORMULA_ARMS[1:]
                         for rank, formula in enumerate(formulas, 1)],
                        schema={"qid": pl.Int64, "arm": pl.String, "formula": pl.String,
                                "rank": pl.UInt32, "score": pl.Float64}, orient="row")


def _reserved(formulas):
    return (_ranks(formulas).filter(pl.col("arm").is_in(["precursor", "right"]))
            .with_columns(pl.col("arm").replace({"right": "reserved"})))


def test_formula_plans_share_menu_under_fixed_query_budget():
    queries = pl.DataFrame({"qid": [1, 2], "formula": ["CH4", None]})
    ranks = _ranks(["C2H6", "C3H8", "C4H10", "C5H12", "C6H14"])
    plans = _plans(queries, ranks, 5)
    assert plans.filter(arm="guard").select("formula", "founder_cap", "draw_cap").row(0) == ("CH4", 20, 25)
    assert plans.filter(arm="right").select(pl.sum("founder_cap"), pl.sum("draw_cap")).row(0) == (20, 25)
    assert plans["qid"].unique().to_list() == [1]
    missing = ranks.filter(~((pl.col("arm") == "perm") & (pl.col("rank") == 5)))
    with pytest.raises(ValueError, match="identical formula menu"):
        _plans(queries, missing, 5)


def test_archived_control_reused_only_at_the_same_formula_and_budget(tmp_path: Path):
    queries = pl.DataFrame({"qid": [1, 2], "formula": ["CH4", None]})
    archive = pl.DataFrame({"qid": [1], "rank": pl.Series([1], dtype=pl.UInt8), "mkey": ["A" * 14],
                            "smiles": ["C"], "operation": ["identity"]})
    draws, scope = _beam(tmp_path, queries, pl.DataFrame(), _plans(queries, _ranks(["CH4"]), 1), archive, 1)
    assert draws.select("qid", "formula", "mkey").row(0) == (1, "CH4", "A" * 14)
    assert scope == {"distinct_requests": 1, "archival_requests": 1, "new_requests": 0}


def test_reserved_followup_uses_the_same_total_budget_when_menu_has_fewer_than_five_formulas():
    queries = pl.DataFrame({"qid": [1], "formula": ["CH4"]})
    ranks = _reserved(["CH4", "C2H6", "C3H8"])
    plans = _plans(queries, ranks, 5, ("guard", "reserved"))
    caps = plans.filter(arm="reserved").select("founder_cap", "draw_cap").rows()
    assert caps == [(7, 9), (7, 8), (6, 8)]
    with pytest.raises(ValueError, match="identical formula menu"):
        _plans(queries, ranks.filter(~((pl.col("arm") == "precursor") & (pl.col("rank") == 3))), 5, ("guard", "reserved"))


def test_replay_requires_the_same_physical_roster_and_origins(tmp_path: Path):
    roster = pl.DataFrame({"qid": [1], "pool": ["z_np"], "stratum": pl.Series([None], dtype=pl.Int64),
                           "query_mass": [16.]})
    directs = pl.DataFrame({"qid": [1], "source": ["msg"], "mkey": ["A" * 14]})
    roster.write_parquet(tmp_path / "queries.parquet")
    directs.write_parquet(tmp_path / "direct.parquet")
    source = tmp_path / MSG
    source.write_text("signed source fixture")
    receipt.write(tmp_path / "source.json", {"outputs": {MSG: receipt.file_digest(source)}})
    archive = tmp_path / "archive.json"
    archive.write_text("signed archive fixture")
    paths = {"msg_source": tmp_path / "source.json", "archive": archive, "ranking": tmp_path / "v2-rank.json"}
    inputs = {role: receipt.file_digest(p) for role, p in paths.items() if role != "ranking"}
    receipt.write(tmp_path / "nomination.json", {
        "config": {"format": FORMAT, "formula_cap": 1, "founder_cap": 20, "draw_cap": 25,
                   "direct_cap": 8, "direct_policy": DIRECT_POLICY},
        "inputs": inputs,
        "outputs": {name: receipt.file_digest(tmp_path / name) for name in ("queries.parquet", "direct.parquet")},
    })

    assert _replay_direct(tmp_path, roster, paths).equals(directs)
    with pytest.raises(ValueError, match="roster"):
        _replay_direct(tmp_path, roster.with_columns(query_mass=pl.lit(17.)), paths)
    archive.write_text("changed archive")
    with pytest.raises(ValueError, match="archive.json"):
        _replay_direct(tmp_path, roster, paths)


def test_direct_addition_preserves_generated_prefix_and_late_reach_distinction():
    queries = pl.DataFrame({"qid": [1, 2], "formula": ["CH4", None], "truth_formula": ["CH4", "C2H6"],
                            "truth_key": ["Z" * 14, "Y" * 14], "pool": ["z_np", "z_other"], "family": ["x", "y"]})
    plans = _plans(queries, _ranks(["CH4"]), 1)
    keys = [chr(ord("A") + i) * 14 for i in range(24)] + ["Z" * 14]
    beam = pl.DataFrame([(1, "CH4", 20, 25, i, k, k, "edit") for i, k in enumerate(keys, 1)],
                        schema=DRAW, orient="row")
    direct = pl.DataFrame({"qid": [1, 1, 2], "source": ["msg", "msg", "msg"], "formula": ["CH4", "CH4", "C2H6"],
                           "mkey": [keys[0], "Y" * 14, "Y" * 14], "smiles": ["seen", "new", "CC"],
                           "abs_ppm": [1., 2., 3.], "operation": ["10ppm_catalogue"] * 3})
    issued = _issue(plans, beam, direct)
    augmented = issued.filter(qid=1, arm="right_msg")
    assert augmented["mkey"].to_list() == keys[:17] + ["Y" * 14] + keys[17:24]
    result = _endpoint(queries, plans, beam, issued, direct)
    assert len(result) == len(ARMS) * 2
    assert result.filter(qid=1, arm="right_msg").select("beam_available", "beam_hit", "exact").row(0) == (True, False, False)
    assert result.filter(qid=1, arm="right").select("beam_hit", "exact", "c3_outside_direct").row(0) == (True, True, True)
    assert result.filter(qid=2, arm="right_msg").select("beam_hit", "msg_hit", "exact").row(0) == (False, True, True)
    compare = next(x for x in _summary(result)["paired"] if x["pool"] == "z_np" and x["right"] == "right_msg"
                   and x["left"] == "right" and x["metric"] == "exact")
    assert compare["ci95"] == [-1., -1.] and compare["families"] == 1


def test_direct_slot_sensitivity_can_fit_ninth_msg_under_same_25_candidate_cap():
    arms = ("guard", "reserved")
    queries = pl.DataFrame({"qid": [1], "formula": ["CH4"], "truth_formula": ["CH4"], "truth_key": ["Z" * 14],
                            "pool": ["z_np"], "family": ["x"]})
    ranks = _reserved(["CH4"])
    plans = _plans(queries, ranks, 5, arms)
    beam = pl.DataFrame([(1, "CH4", 20, 25, i, "X" * 12 + str(i).zfill(2), str(i), "edit")
                         for i in range(1, 26)], schema=DRAW, orient="row")
    key = [chr(ord("A") + i) * 14 for i in range(9)] + ["Z" * 14]
    direct = pl.DataFrame({"qid": [1] * 10, "source": ["variant"] + ["msg"] * 9, "formula": ["CH4"] * 10,
                           "mkey": key, "smiles": key, "abs_ppm": list(range(10)), "operation": ["10ppm_catalogue"] * 10})
    main = _issue(plans, beam, direct, arms)
    assert main.group_by("arm").len()["len"].max() == 25
    endpoint = _endpoint(queries, plans, beam, main, direct, _arm_names(arms))
    results = _direct_sensitivity(queries, plans, beam, direct, endpoint, _arm_names(arms))
    assert [(row["direct_cap"], row["exact_gains"], row["generated_slot_delta"], row["total_slot_delta"])
            for row in results if row["arm"] == "reserved_msg"] == [(9, 0, -1, 0), (10, 1, -2, 0)]
