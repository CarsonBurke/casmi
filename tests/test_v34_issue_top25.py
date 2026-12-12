"""Synthetic physical readout through literal issuance, without model assets."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.v34 import slate_inputs, slate_model
from scripts.v34.issue_top25 import issue_top25


def test_physical_readout_to_lists():
    a, b = "A" * 14, "B" * 14
    rows = pl.DataFrame(
        {
            "molecule_id": ["x", "empty", "x", "y", "x", "x"],
            "smiles": ["b", "none", "a1", "b", "a2", "b"],
            "mk": [b, a, a, b, a, b],
            "metric_key": [a, b, b, a, a, a],
        }
    )
    grid = slate_inputs.schedule([0, 1, 0, 2, 0, 0], [0, 1, 1, 0, 2, 0], [0, 2, 0], 3)
    raw = np.array([2.0, -1.0, -1.0, 0.0, 0.0, 1.0, -1.0])
    correction = np.array([-2.0, -1.0, 3.0, 0.0, 0.0, -1.0, 1.0])
    issuer = SimpleNamespace(beta=np.ones(1), shared=np.zeros(1))
    arms = slate_model.readout(issuer, raw, correction[:, None])
    scores = {k: slate_model.aggregate(v, grid["slot_off"], grid["slot_instance"]) for k, v in arms.items()}
    tape = (
        rows.select("molecule_id", "smiles")
        .with_row_index("slot")
        .hstack(pl.DataFrame(dict(n_scans=np.diff(grid["slot_off"]), **scores), nan_to_null=True))
    )
    result = issue_top25(rows, tape.reverse(), arm="conditional")
    assert result.to_dict(as_series=False) == {
        "molecule_id": ["empty", "x", "y"],
        "mk": [[], [a, b], [b]],
        "smiles": [[], ["a2", "b"], ["b"]],
        "score": [[], [1.0, 0.0], [0.0]],
    }
    assert issue_top25(rows, tape, arm="raw")["mk"].to_list() == [[], [b, a], [b]]
    assert result.equals(issue_top25(rows.drop("metric_key"), tape, arm="conditional"))


def test_exact_ties_and_duplicates_across_cutoff():
    keys = [c * 14 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    rows = pl.DataFrame(
        {
            "molecule_id": "q",
            "mk": [keys[-1]] * 30 + keys,
            "smiles": ["zz"] * 30 + list("abcdefghijklmnopqrstuvwxyz"),
        }
    ).with_columns(source="mk")

    def issue(frame):
        tape = frame.with_row_index("slot").with_columns(
            n_scans=pl.lit(1), shared=pl.when(pl.col("mk") == keys[-1]).then(1.000001).otherwise(1.0)
        )
        return issue_top25(frame, tape, arm="shared")

    result = issue(rows)
    assert result["mk"].to_list() == [[keys[-1], *keys[:24]]]
    assert result["smiles"][0][0] == "z"
    assert result.equals(issue(rows.reverse().with_columns(source=pl.lit("other"))))


@pytest.mark.parametrize(
    "change",
    [
        {"slot": 1},
        {"molecule_id": "other"},
        {"smiles": "other"},
        {"raw": float("inf")},
        {"raw": float("nan")},
        {"n_scans": 0},
    ],
)
def test_reject_misalignment_or_bad_support(change):
    rows = pl.DataFrame({"molecule_id": ["q"], "mk": ["A" * 14], "smiles": ["opaque"]})
    tape = pl.DataFrame(dict(rows.to_dict(as_series=False), slot=0, raw=1.0, n_scans=1) | change)
    with pytest.raises(ValueError):
        issue_top25(rows, tape, arm="raw")


def test_only_issued_keys_and_physical_arms():
    rows = pl.DataFrame({"molecule_id": [123], "mk": ["A" * 14], "smiles": ["opaque"]})
    tape = rows.with_row_index("slot").with_columns(
        n_scans=pl.lit(0), raw=pl.lit(float("nan")), source=pl.lit(9.0)
    )
    assert issue_top25(rows, tape, arm="raw")["mk"].to_list() == [[]]
    with pytest.raises(ValueError, match="physical arm"):
        issue_top25(rows, tape.with_columns(n_scans=pl.lit(1)), arm="source")
    with pytest.raises(ValueError, match="canonical roster"):
        issue_top25(rows.with_columns(mk=pl.lit("invalid")), tape, arm="raw")
