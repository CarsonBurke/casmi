import polars as pl
import pytest

from scripts.ceiling_audit.proposals import delta_depths, interval, recall_expr


def test_cutoff_recall_counts_fractional_ties_and_catalogue_absence():
    rows = pl.DataFrame({"truth_formula": ["A", "B", "C"], "catalogue": [True, True, False],
                         "better": [47, 48, None], "tied": [3, 0, 0]})
    rows = rows.with_columns(recall=recall_expr("better", "tied", 48))
    assert rows["recall"].to_list() == [.25, 0., 0.]
    read = interval(rows, "recall", conditional=True)
    assert read["value"] == .125
    assert read["n"] == 2
    assert read["roster"] == 3


def test_mix_conditions_on_catalogue_after_weighting_joint_mass():
    rows = pl.DataFrame({"truth_formula": ["A", "B", "C", "D"], "cls": ["C1", "C2", "C3", "C3"],
                         "catalogue": [True, True, True, False], "reach": [True, False, True, False]})
    read = interval(rows, "reach", conditional=True, mixed=True)
    assert read["value"] == pytest.approx((.16 + .39 / 2) / (.16 + .45 + .39 / 2))


def test_elemental_upper_bound_is_cumulative_and_includes_atom_addition():
    assert delta_depths([
        ("C10H20", "C10H20"),  # formula-preserving moves
        ("C10H20", "C19H26O3"),  # a caffeoyl attachment
        ("C10H20", "C28H32O6"),
        ("C10H20", "C37H38O9"),
        ("C10H20", "C46H44O12"),
        ("C10H20", "C55H50O15"),
        ("C10H20", "C10H19F"),
        (None, "C10H20"),
    ]) == [1, 1, 2, 3, 4, None, None, None]
