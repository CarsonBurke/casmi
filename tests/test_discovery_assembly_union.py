"""A missing proposal cannot silently donate slots or remove an evaluation owner."""

import pytest

from scripts.discovery.assembly_union import DENOMINATOR, OUTPUTS, interleave, issue, merge, pad, votes


def test_consensus_respects_family_dependence_and_duplicates():
    result = merge([["a", "a", "p"], ["a", "p"], ["b", "p"], ["c", "p"]])
    # p scores 1/3 + 1/2 + 1 + 1. No other spelling gets more than 2.
    assert result["union"][0] == "p"
    assert votes(["a", "a"])["a"] == DENOMINATOR
    assert all(len(v) == 25 for v in result.values())
    assert result["parent"][:3] == ["a", "a", "p"]
    assert result["union"].count("a") == 1


def test_identical_site_reader_cannot_double_the_weight_of_measured():
    row = ["p", "q", "r"]
    result = merge([row, row, ["f", "q"], ["g", "t", "r"]])
    assert result["union"] == result["no_site"]


def test_null_budget_and_late_ranks():
    result = merge([[], [], [], []])
    assert tuple(result) == OUTPUTS and all(row == [None] * 25 for row in result.values())
    assert votes([None] * 24 + ["last"]) == {"last": DENOMINATOR // 25}
    slots = interleave([["one"], [], ["one", "two", "three"]])
    assert slots[:6] == ["one", None, "two", None, None, "three"]
    with pytest.raises(ValueError, match="over budget"):
        pad(["duplicate"] * 26)


def test_prohibited_files_and_adjusted_weights(tmp_path):
    (tmp_path / "targets.parquet").touch()
    with pytest.raises(ValueError, match="unexpected"):
        issue(tmp_path)
    with pytest.raises(ValueError, match="component count"):
        merge([[]] * 3)


def test_grade_charges_null_positions_and_aliases():
    from scripts.discovery.assembly_union_judge import paid

    rows = [pad([None, "first", "alias"]), pad([]), pad([None] * 24 + ["last"])]
    rr, n, empty = paid(rows, [{"first", "alias"}, set(), {"last"}])
    assert rr.tolist() == [0.5, 0, 0.04]
    assert n.tolist() == [2, 0, 1]
    assert empty.tolist() == [23, 25, 24]


def test_judge_refuses_unlocked_union(tmp_path):
    from scripts.discovery.assembly_union_judge import lock

    (tmp_path / "issue.json").write_text("{}")
    with pytest.raises(ValueError, match="unlocked"):
        lock(tmp_path)


def test_support_decomposition_conserves_all_query_rr():
    import numpy as np

    from scripts.discovery.assembly_union_attribution import measure

    q = {
        "parent": np.array([0.5, 0.0, 0.1, 0.0]),
        "site": np.zeros(4),
        "pure": np.array([0.0, 0.5, 0.0, 0.0]),
        "mixed": np.array([0.0, 0.0, 0.0, 0.5]),
        "union": np.array([0.25, 0.25, 0.0, 0.5]),
    }
    p = {k: np.zeros(4) for k in q}
    result = measure({"query": q, "placebo": p}, np.array([True, True, True, False]), np.ones(4, bool))
    relative = result["vs_parent"]
    assert [relative[k]["n"] for k in ("outside", "missed", "shared", "lost")] == [1] * 4
    assert sum(row["rr"] for row in relative.values()) == pytest.approx((q["union"] - q["parent"]).mean())
    assert sum(row["rr"] for row in result["intensity"].values()) == pytest.approx(q["union"].mean())
