import numpy as np
import polars as pl
import pytest

from scripts.discovery.edit_transfer import LEGACY, groups, placed, proposals, read_rr, unfused
from scripts.discovery.edit_transfer_held import blocks, rotate


def test_fixed_positions_and_stable_sort():
    keys = np.array(["A", "B", "C", "D", "E"])
    changed = placed(keys, np.array([0, 2, 3]), np.array([0, 1, 1]))
    assert changed.tolist() == ["C", "B", "D", "A", "E"]
    assert keys.tolist() == ["A", "B", "C", "D", "E"]


def test_full_support_and_restricted_rr():
    hit, rr = read_rr([["a", "b"], [], list(range(26))], np.array(["b", "a", 25], dtype=object))
    assert hit.tolist() == [True, False, True]
    assert rr.tolist() == [0.5, 0.0, 0.0]


def test_unfused_replaces_both_inherited_signals_and_verifies_original_order():
    # The writer flips x and y. Cross-formula z is undefined for the singleton.
    rows = pl.DataFrame(
        dict(
            qid=[9, 9, 9, 1],
            formula=["A", "A", "B", "C"],
            ik14=["y", "x", "z", "x"],
            s=[12.0, 11.0, 9.0, 13.0],
            q=[8.0, 2.0, None, None],
            release=[-1.0, -2.0, -3.0, -1.0],
            held=[1.0, 2.0, -1.0, 3.0],
            recomputed=[2.0, 1.0, -1.0, 3.0],
        )
    )
    got = unfused(rows)
    assert got["ik14"].to_list() == ["x", "x", "y", "z"]
    np.testing.assert_allclose(got["base_rank"].to_numpy(), np.log([1.0, 1.0, 2.0, 3.0]))
    assert got["base_gap"].to_list() == [0.0, 0.0, -1.0, -3.0]
    with pytest.raises(ValueError, match="fusion parity"):
        unfused(rows.with_columns(recomputed=pl.col("held")))
    with pytest.raises(ValueError, match="missing s"):
        unfused(rows.with_columns(s=pl.lit(None, dtype=pl.Float64)))


def test_rotations_keep_each_donors_owner_and_all_group_columns():
    q = np.array([0, 0, 1, 2, 2, 2])
    assert rotate(q).tolist() == [1, 0, 2, 4, 5, 3]
    selected = blocks(["n_routes", "inv_mean_fgap", "lib_sim", "log_pc_literature", "fwd_ll", "guided_kind"])
    assert selected["physical"] == [1, 2, 4]
    assert selected["relative"] == [1]
    assert selected["edit"] == [0, 5]
    assert selected["prior"] == [3]


def test_only_permute_shared_generated_slots_within_each_eligibility_set():
    old = {
        "mk": np.array(["D", "A", "B", "E"]),
        "gen": np.array([1, 1, 0, 1], bool),
        "npgen": np.array([1, 0, 0, 1], bool),
        "guided": np.array([1, 1, 0, 0], bool),
        **{
            k: np.array([2.0, 0.0, 4.0, 8.0])
            for k in (
                "stage1",
                "held",
                "slot_full",
                "slot_pre",
                "slot_pre_gap",
                "slot_pre_rank",
                "abl_library_zero",
                "slot_f0",
                "slot_a",
                *LEGACY,
            )
        },
    }
    new = {
        "mk": np.array(["A", "B", "C", "D", "E", "F"]),
        "gen": np.array([1, 0, 1, 1, 1, 0], bool),
        "guided": np.array([1, 0, 1, 1, 0, 0], bool),
        "route": np.array(["guided", "db", "guided", "overlap", "other", "db"]),
        **{
            k: np.arange(6, dtype=float)
            for k in (
                "c3_n_support",
                "c3_seed_sim",
                "c3_op_prior",
                "s_ret",
                "log_L_E",
                "delta_ll_E",
            )
        },
    }
    parts, orders = proposals(old, new)
    assert list(parts["new_gen_common"]) == ["A", "D", "E"]
    assert list(parts["new_guide_common"]) == ["A", "D"]
    assert list(parts["new_guide_only"]) == ["A", "C"]
    assert orders["g_held"].tolist() == ["E", "B", "C", "D", "A", "F"]
    assert orders["d_held"].tolist() == ["D", "B", "C", "A", "E", "F"]
    for order in orders.values():
        assert sorted(order) == sorted(new["mk"])
        assert list(order[[1, 5]]) == ["B", "F"]
    empty = {k: v[:0] for k, v in old.items()}
    parts, orders = proposals(empty, new)
    assert not len(parts["old_all"])
    assert np.array_equal(orders["g_held"], new["mk"])


def test_misaligned_owners_are_rejected():
    rows = pl.DataFrame({"qid": [0, 1, 0], "mk": ["x", "y", "z"]})
    with pytest.raises(ValueError, match="non-contiguous owner"):
        groups(rows)
