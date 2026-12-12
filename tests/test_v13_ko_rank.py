import numpy as np
import polars as pl
import pytest

from scripts.discovery.v13_ko_rank import (
    possible_scalar,
    ruled_out,
    source_rr,
    strict_wins,
)
from scripts.discovery.v13_ko_rank_inputs import Judge, without_f5
from scripts.kaggle.v13_replay import support_signature


def test_ranked_keys_pay_alias_once_and_keep_cutoff_and_miss():
    table = pl.DataFrame(
        {
            "qid": [4] * 27 + [2],
            "ik14": [str(i).zfill(3) for i in range(28)],
        }
    )
    targets = pl.DataFrame({"qid": [4, 2], "truth_key": ["T", "absent"]})
    keys = ["A", "A", *[f"r{i}" for i in range(23)], "T", "x", "B"]
    judge = Judge(table, targets, keys)
    x = np.zeros(len(keys))
    first = judge.grade(x)
    assert first.head.tolist() == ["B", "A"]
    assert first.rr.tolist() == [0.0, 1 / 25]
    x[-2] += 1
    assert judge.grade(x).rr.tolist() == [0.0, 0.0]


def test_ko_rejects_combined_family_and_drops_all_f5_aliases():
    rows = pl.DataFrame({"fwd5_eff": [1], "fwd_v5_bilat": [1], "fwd6_ll": [1]})
    assert without_f5(rows).columns == ["fwd6_ll"]
    with pytest.raises(ValueError, match="premixed"):
        without_f5(rows.with_columns(fwd_v13_family=1))


def test_scalar_requires_one_joint_interval_including_possible_ties():
    b = np.array([0.0, 2.0, -1.0])
    r = np.array([0.0, -1.0, 1.0])
    # Rival one needs w >= 2 but rival two needs w <= 1.
    assert not possible_scalar(b, r)
    b[2] = -2.0
    assert possible_scalar(b, r)
    assert not possible_scalar(b, np.zeros(3))
    assert possible_scalar(-b[:2], r[:2])


def test_replacement_bound_includes_unobserved_rivals_and_degenerate_groups():
    b = np.array([0.0, 1.0])
    assert ruled_out(b, np.ones(2, bool), 2, 0.5)
    assert not ruled_out(b, np.ones(2, bool), 2, 1.0)
    assert ruled_out(b, np.array([False, True]), 2, 1.0)
    assert ruled_out(b, np.array([False, True]), 1, 1000.0)
    assert ruled_out(np.array([0.0, 9.0]), np.ones(2, bool), 1000, 1.0)


def test_engine_and_source_ties_missing_rows_and_duplicate_aliases():
    hits = np.array([True, True, False])
    measured, won = strict_wins(np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 1.0], [1.0, 1.0, np.nan]]), hits)
    assert measured.tolist() == [True, True, False]
    assert won.tolist() == [False, True, False]
    assert not strict_wins(np.empty((0, 2)), np.empty(0, bool))[1].any()
    assert source_rr(~hits, np.array(["A", "A", "T"])) == 0.5


def test_isolation_groups_keep_all_engines_tied_for_reference():
    finite = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]], bool)
    assert support_signature(np.array([0, 0, 1, 1, 2]), finite).tolist() == [1, 3, 2]


def test_unrelated_query_changes_partial_coverage_reference_only_with_alignment():
    from casmi.v8_unify.decision import PurePhysicsModel

    x = pl.DataFrame(
        {
            "qid": [0] * 4 + [1] * 2,
            "A": [-3.0, -2.0, -1.9, 20.0, None, None],
            "B": [-1.0, 1.0, None, None, 1.0, 2.0],
        }
    )

    def compare(align):
        model = PurePhysicsModel(engine_cols=("A", "B"), weights=(0.5, 0.5), align_partial_coverage=align)
        return model.score(x[:4]), model.score(x)[:4]

    alone, together = compare(True)
    assert alone[1] < alone[2] and together[1] > together[2]
    np.testing.assert_allclose(*compare(False), rtol=0, atol=1e-12)
