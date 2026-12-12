"""No keys computed on fixtures. Each funded position stays at its original rank."""

import polars as pl
import pytest

from scripts.discovery.system_reach_exact import histogram, unknown


class Store:
    def held(self, names):
        return pl.DataFrame({"smiles": ["known", "failed"], "key": [b"A" * 14, b""]})


def test_unresolved_slots_limited_before_any_write():
    rows = pl.DataFrame({"smiles": ["known", "failed", "unseen", "unseen"], "rank": [1, 2, 27, 51]})
    missing, count = unknown(rows, Store(), limit=1)
    assert missing.to_list() == ["unseen"] and count == 2
    with pytest.raises(ValueError, match="unapproved"):
        unknown(rows, Store(), limit=0)
    with pytest.raises(ValueError, match="published"):
        unknown(rows.with_columns(rank=pl.Series([1, 2, 25, 51])), Store(), limit=1)


def test_original_ranks_include_aliases_and_empty_owners():
    targets = pl.DataFrame(
        {
            "molecule_id": ["a", "b", "c", "d"],
            "truth_key": ["A", "B", "C", "D"],
            "masked_c3": [True, False, True, False],
            "retained": [True, False, False, False],
            "offered": [True, True, False, False],
        }
    )
    rows = pl.DataFrame(
        {
            "molecule_id": ["b", "b", "b", "a", "c"],
            "rank": [55, 41, 39, 31, 28],
            "mk": ["B", "B", "", "X", "C"],
        }
    )
    result = histogram(targets, rows)
    assert result["direct_miss"]["ranks"] == {28: 1, 41: 1}
    assert result["unproposed"]["empty"] == 1
    assert result["retained"]["hits"] == 0
    assert result["pruned"]["invalid"] == 1 and result["pruned"]["matching_slots"] == 2
    assert result["outside_retained"]["credit"] == pytest.approx(0.85 / 607 + 0.15 / 238)
