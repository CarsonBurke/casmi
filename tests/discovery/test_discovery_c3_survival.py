import numpy as np
import polars as pl
import pytest

from scripts.discovery import c3_survival as ledger


def test_missing_and_score_ties_across_head_and_cutoff():
    scores = np.r_[1, 1.000001, np.arange(30, 6, -1), 6, 6, 0, 0, 0]
    # Group 1 has a tolerance tie at rank one. Group 2 ties for seats 25 and 26.
    truth = np.zeros(len(scores), bool)
    truth[[0, 26]] = True
    actual = ledger.ranks(np.array([0, 2, 28]), scores, truth)
    np.testing.assert_allclose(actual["rr"], [0.75, 1 / 50, 0])
    np.testing.assert_allclose(actual["one"], [0.5, 0, 0])
    np.testing.assert_allclose(actual["paid"], [1, 0.5, 0])


def test_duplicate_target_is_not_another_chance():
    with pytest.raises(ValueError, match="duplicate truth"):
        ledger.ranks(np.array([0]), np.array([1, 1]), np.array([True, True]))


def test_exclusive_rank_deduplicates_and_keeps_boundary_ties():
    # A low-ranked writer key and a shared leader cannot consume the exclusive budget.
    keys = [f"t{i}" for i in range(29)]
    search = pl.DataFrame(
        {"uid": ["x"] * 30, "mk": keys + ["t25"], "score": list(range(27, 2, -1)) + [1, 1, 0, -1, -2]}
    )
    writer = pl.DataFrame({"uid": ["x"] * 3, "mk": ["t0", "t28", "new"], "writer_rank": [1, 2, 3]})
    combined = ledger.combine(search, writer)
    assert combined.height == 30
    assert combined.filter(~pl.col("retain"))["mk"].to_list() == ["t27"]
    assert combined.filter(pl.col("exclusive") == 25).height == 2


def test_both_streams_and_only_first_loss():
    rank = np.array([0, 0, 0, 28, 2, 1])
    pre = np.array([False, True, True, False, True, False])
    search = np.array([False, False, True, False, True, False])
    writer = np.array([False, False, False, True, True, True])
    actual = ledger.first_loss(pre, search, writer, rank > 0, rank)
    np.testing.assert_array_equal(np.stack(list(actual.values())), np.eye(len(rank), dtype=bool))
    with pytest.raises(ValueError, match="inconsistent"):
        ledger.first_loss(pre, search, writer, np.zeros_like(pre), rank)


def test_off_menu_canonical_hit_and_missing_cases_are_preserved():
    hit = np.array([True, False])
    z = ~(hit | ~hit)
    d = dict(
        v32_pre=z,
        v32_post=z,
        writer_rank=hit.astype(int),
        retain=hit,
        hit=hit,
        formula_route=z,
        actual=hit.astype(int),
        rr=hit.astype(float),
        one=hit.astype(float),
        paid=hit.astype(float),
        width=hit.astype(int),
        rr_ship_raw=z.astype(float),
        post_ship_raw=z,
    )
    d.update(
        dict.fromkeys(
            (
                "same_formula_loss",
                "db_loss",
                "declared_formula",
                "final_formula",
                "final_db_formula",
                "base_primary",
                "p1_hit",
                "guided_blocked",
                "p2_full",
                "iso_full",
                "writer_formula_keys",
                "v32_formula_keys",
                "novel",
                "search",
                "shared",
                "kept",
            ),
            z,
        )
    )
    cell = ledger.census(d)
    assert cell["prompt"]["off_menu_key"] == 1
    assert cell["first_loss"]["never_proposed"]["n"] == 1
    assert cell["origins"]["v5_only"]["issued_1"] == 1
    assert cell["oracle_mrr"]["primary_union"] == 0.5
    assert sum(cell["rr_mass"].values()) == 2
