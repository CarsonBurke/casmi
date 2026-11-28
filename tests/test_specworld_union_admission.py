import polars as pl
import pytest

from casmi.specworld.union_admission import admit_union_fold


def roles():
    roster = pl.DataFrame({
        "qid": [0, 1, 2, 3, 4, 5, 6, 7],
        "fold": [0, 0, 1, 1, 2, 2, 3, 3],
        "group": [0, 1, 2, 3, 4, 5, 6, 7],
        "family": ["A", "B", "C", "D", "E", "F", "G", "H"],
    })
    offers = pl.DataFrame({
        "qid": [0, 1, 2, 3, 4, 5, 6, 7],
        "swap_qid": [1, 0, 3, 2, 5, 4, 7, 6],
        "checkpoint": ["x", "x", "x", "x", "y", "y", "z", "z"],
    })
    exposed = pl.DataFrame({
        "checkpoint": ["x", "y", "z"],
        "group": [4, 6, 5],
        "family": ["E", "G", "F"],
    })
    return roster, offers, exposed


def admit(roster, offers, exposed):
    return admit_union_fold(roster, {"test": offers}, {"test": exposed},
                            held_fold=0, required=frozenset({"test"}))


def test_admission_keeps_nested_outer_holdout():
    roster, offers, exposed = roles()
    admit(roster, offers, exposed)
    leak = pl.DataFrame({"checkpoint": ["y"], "group": [7], "family": ["A"]})
    with pytest.raises(ValueError, match="ancestry.*family"):
        admit(roster, offers, pl.concat((exposed, leak)))


def test_admission_checks_swapped_roles_and_copy_groups():
    roster, offers, exposed = roles()
    changed = offers.with_columns(swap_qid=pl.when(pl.col("qid") == 0).then(2).otherwise(pl.col("swap_qid")))
    with pytest.raises(ValueError, match="wrong-spectrum"):
        admit(roster, changed, exposed)
    changed = roster.with_columns(group=pl.when(pl.col("qid") == 2).then(0).otherwise(pl.col("group")))
    with pytest.raises(ValueError, match="group spans"):
        admit(changed, offers, exposed)


def test_crossfit_holds_selection_out_of_every_teacher():
    roster, offers, exposed = roles()
    roster = roster.with_columns(fold=pl.when(pl.col("fold") == 0).then(4).otherwise(pl.col("fold")))
    required = frozenset({"test"})

    admit_union_fold(roster, {"test": offers}, {"test": exposed},
                     held_fold=None, selection_fold=4, required=required)
    leak = pl.DataFrame({"checkpoint": ["y"], "group": [20], "family": ["A"]})
    with pytest.raises(ValueError, match="ancestry.*family"):
        admit_union_fold(roster, {"test": offers}, {"test": pl.concat((exposed, leak))},
                         held_fold=None, selection_fold=4, required=required)


def test_admission_retains_queries_without_a_physical_swap():
    roster, offers, exposed = roles()
    partial = offers.with_columns(swap_qid=pl.when(pl.col("qid") == 0).then(None).otherwise(pl.col("swap_qid")))
    admit(roster, partial, exposed)
    invalid = partial.with_columns(swap_qid=pl.when(pl.col("qid") == 0).then(100).otherwise(pl.col("swap_qid")))
    with pytest.raises(ValueError, match="wrong-spectrum"):
        admit(roster, invalid, exposed)
