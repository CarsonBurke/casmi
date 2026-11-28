import polars as pl
import pytest

from scripts.specworld import formula_picker_fit as picker


def _roles():
    return pl.DataFrame({
        "qid": list(range(1, 7)),
        "metric_key": [name * 14 for name in "ABCDEF"],
        "group": [f"g{n}" for n in range(1, 7)],
        "family": [f"f{n}" for n in range(1, 7)],
        "fold": [0, 1, 2, 0, 2, 3],
    })


def test_roles_filter_fit_and_calibration_before_admission():
    archive = pl.DataFrame({"qid": list(range(1, 7)), "pool": ["fit"] * 3 + ["select"] * 3})
    plateau = pl.DataFrame({
        "qid": [20, 21], "metric_key": ["H" * 14, "I" * 14],
        "group": ["g2", "r1"], "family": ["r2", "f5"], "fold": [4, 4],
    })
    admitted = picker.admitted_roles(archive, _roles(), plateau, 0)
    assert admitted.select("qid", "pool").rows() == [(3, "fit"), (6, "select")]


def test_roles_fail_closed_on_a_family_shared_with_recipient():
    archive = pl.DataFrame({"qid": list(range(1, 7)), "pool": ["fit"] * 3 + ["select"] * 3})
    route = _roles().with_columns(
        pl.when(pl.col("qid") == 3).then(pl.lit("f1")).otherwise(pl.col("family")).alias("family"),
    )
    with pytest.raises(ValueError, match="leaks family"):
        picker.admitted_roles(archive, route, route.head(0), 0)


def test_archived_view_reuses_only_admitted_labels_and_complete_formula_groups(tmp_path, monkeypatch):
    roster = pl.DataFrame({"pool": ["fit", "select"], "qid": [3, 6]})
    hypotheses = pl.DataFrame({
        "pool": ["fit"] * 4 + ["select"] * 4,
        "qid": [3, 3, 1, 1, 6, 6, 4, 4],
        "formula": ["C3", "C2", "C3", "C2", "C4", "C5", "C4", "C5"],
        "abs_ppm": [1., 2.] * 4,
    })
    truths = pl.DataFrame({"pool": ["fit", "fit", "select", "select"], "qid": [1, 3, 4, 6],
                           "formula": ["C2", "C2", "C4", "C5"]})
    right, truth = tmp_path / "right.parquet", tmp_path / "truth.parquet"
    hypotheses.write_parquet(right)
    truths.write_parquet(truth)
    monkeypatch.setattr(picker, "_feature_sets", lambda _: {"full": ("abs_ppm",)})
    views, columns = picker._training_views(right, truth, roster)
    assert columns == ("abs_ppm",)
    assert views["fit"].select("qid", "label").rows() == [(3, 0), (3, 1)]
    assert views["select"].select("qid", "label").rows() == [(6, 0), (6, 1)]
