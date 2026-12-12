"""Synthetic assembly projection parity. No campaign inputs or real stores."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from scripts.discovery import assembly_cost as cost
from scripts.discovery import assembly_rank_graph as chemistry


@pytest.fixture
def stores(monkeypatch):
    # Cache order differs from request order. The second graph is refused.
    atoms = np.zeros((11, 9), np.int8)
    atoms[:, 0] = [0, 0, 3, 0, 2, 3, 0, 0, 0, 0, 2]
    atoms[:, 2] = [3, 2, 1, 3, 2, 1, 2, 3, 3, 2, 2]
    cols = {
        "atom_off": np.array([0, 3, 3, 5, 8, 11]),
        "atom": atoms,
        "bond_off": np.array([0, 2, 2, 3, 5, 7]),
        "bond": np.array([[0, 1], [1, 2], [0, 1], [0, 1], [1, 2], [0, 1], [1, 2]], np.uint8),
        "bond_feat": np.tile(np.array([1, 0, 0], np.int8), (7, 1)),
    }
    index = {"CCO": 0, "refuse": 1, "CN": 2, "OCC": 3, "CCN": 4}
    calls = []

    def rows(names, *, workers, commit_rows=None):
        calls.append((names.to_list(), workers, commit_rows))
        return np.array([index[name] for name in names], np.int64)

    drawn = SimpleNamespace(rows=rows, columns=lambda: cols)
    monkeypatch.setattr(chemistry, "graph_cache", lambda: drawn)
    stored = pl.DataFrame({"smiles": ["CN", "CCN"], "row": [8, 95]})
    cache = SimpleNamespace(found=lambda names: stored.filter(pl.col("smiles").is_in(names.implode())))
    monkeypatch.setattr(chemistry, "mol_cache", lambda: cache)

    def record(row):
        formula = np.zeros((2, len(chemistry.ELEMENT_MASSES)), np.int16)
        formula[0, 0] = 1
        formula[1, 2] = 1
        return SimpleNamespace(
            status=int(row == 95),
            frag_cuts=np.array([1, 1, 3]),
            frag_cut_bonds=np.array([[0, -1, -1], [0, -1, -1], [0, 1, 2]]),
            formulas=formula,
            frag_formula=np.array([1, 0, 100]),  # three-cut row must stay filtered
        )

    monkeypatch.setattr(chemistry, "MolStore", lambda cache: SimpleNamespace(record=record))
    return calls


@pytest.mark.parametrize("block", [1, 2, 5])
def test_exact_shards_in_request_order_with_one_graph_lookup(stores, block):
    names = pl.Series(["OCC", "CN", "refuse", "CCN", "CCO"])
    expected = [chemistry.project(names.slice(i, block)) for i in range(0, len(names), block)]
    assert len(stores) == len(expected)
    stores.clear()

    actual = list(cost.project_blocks(names, block))
    assert stores == [(names.to_list(), cost.grant(), block if block < len(names) else None)]
    for (old, old_n), (new, new_n) in zip(expected, actual, strict=True):
        assert_frame_equal(old, new)
        assert old_n == new_n
    frame = pl.concat([part for part, _ in actual])
    assert frame["code"][0] == frame["code"][-1] != b""
    assert frame.row(2) == ("refuse", b"", b"")
    assert sum(n for _, n in actual) == 2


@pytest.mark.parametrize("invalid", [["CCO", "CN", "CCO"], ["CN", None], ["CN", ""]])
def test_reject_bad_spelling_across_shards_before_cache_access(stores, invalid):
    with pytest.raises(ValueError, match="distinct"):
        list(cost.project_blocks(pl.Series(invalid), 1))
    assert not stores


def test_empty_and_invalid_block_no_lookup(stores):
    assert not list(cost.project_blocks(pl.Series([], dtype=pl.String)))
    with pytest.raises(ValueError, match="block"):
        list(cost.project_blocks(pl.Series(["CCO"]), 0))
    assert not stores


def test_missing_drawn_row_cannot_alias_last_cache_entry(stores, monkeypatch):
    monkeypatch.setattr(chemistry.graph_cache(), "rows", lambda *args, **kwargs: np.array([0, -1]))
    with pytest.raises(ValueError, match="incomplete"):
        list(cost.project_blocks(pl.Series(["CCO", "CN"]), 1))
