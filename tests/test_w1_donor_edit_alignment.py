import numpy as np
import polars as pl
import pytest

from scripts.w1_autopsy import donor_edit_alignment as audit


def test_schedule_uses_exact_formula_deltas_and_bags():
    donors = pl.DataFrame({
        "bag_id": [0, 1], "rank": [0, 0], "lib_row": [25, 26], "donor_key": ["a", "b"],
        "flash": [.6, .7], "smiles": ["CC", "CC"], "donor_formula": ["C2H6", "C2H6"],
    })
    candidates = pl.DataFrame({"bag_id": [0, 1], "formula": ["C3H8", "C4H10"]})
    result = audit.schedule(donors, candidates)
    assert result.select("bag_id", "donor_key", "formula", "edit").rows() == [(0, "a", "C3H8", "attach:methyl")]


def test_scores_distinct_owners_and_explicitly_masked_slot_weights():
    candidates = pl.DataFrame({"bag_id": [0, 0], "row": [0, 1], "smiles": ["CC", "CCC"]})
    data = audit.Inputs(pl.DataFrame(), candidates, pl.DataFrame(), np.array([[.8, .5], [.8, 0.]]),
                        np.array([[.4, .9], [.2, np.nan]]), 0, 0, {})
    hit = pl.DataFrame({
        "bag_id": [0, 0, 0], "row": [0, 0, 0], "rank": [0, 0, 5],
        "donor_key": ["a", "a", "b"], "flash": [.7, .7, .8],
    })
    scores = audit.scores(data, hit)
    assert scores.select("raw_route_rows", "edit_owner_count", "r4_owner_count").rows() == [(3, 2, 1), (0, 0, 0)]
    assert scores["morgan_flash"].to_list() == pytest.approx([.45, .16])
    assert scores["morgan_plus_edit"].to_list() == pytest.approx([.85, .16])
    assert scores["morgan_mean"].to_list() == pytest.approx([(.8**4 * .4 + .5**4 * .9) / (.8**4 + .5**4), .2])


def test_no_witness_preserves_zero_counts(monkeypatch):
    plan = pl.DataFrame({
        "bag_id": [0], "rank": [0], "lib_row": [25], "donor_key": ["a"], "flash": [.6],
        "edit": ["attach:methyl"], "formula": ["C3H8"], "task": ["0\tCC"],
    })
    candidates = pl.DataFrame({"bag_id": [0], "qid": [0], "row": [0], "full_row": [0], "formula": ["C3H8"],
                              "key": ["b"], "smiles": ["CCC"]})

    def values(root, keys, compute, schema, workers, *, chunk, key):
        values = [("0\tCC", ["CCC"])] if key == "task" else []
        return pl.DataFrame(values, schema={key: pl.String, **schema}, orient="row")

    monkeypatch.setattr(audit, "cached_values", values)
    monkeypatch.setattr(audit, "keys_sharing", lambda *args: np.array([b""], dtype="S14"))
    hit, counts = audit.witnesses(plan, candidates, 1)
    assert hit.is_empty()
    assert counts["unique_seed_edit_tasks"] == 1
