"""`casmi.e2s.ktrain.held_groups`: S2 is read as written, never drawn again from another list source's lists."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi.e2s.ksel import SelConfig, draw_held
from casmi.e2s.ktrain import held_groups


def _lists(d, groups) -> None:
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"group": np.repeat(np.asarray(groups, np.int64), 2)}).write_parquet(d / "cands.parquet")


def _s2(d, groups) -> None:
    d.mkdir(parents=True, exist_ok=True)
    g = np.asarray(groups, np.int64)
    pl.DataFrame({"mol_id": np.arange(2 * len(g)), "group": np.repeat(g, 2)}).write_parquet(d / "s2.parquet")


@pytest.fixture
def sources(tmp_path):
    """ksel's S2 drawn from a 20-group list source; a source listing every eligible group (those 20 and 30 more)."""
    old = np.arange(0, 100, 5)
    every = np.union1d(old, np.setdiff1d(np.arange(100), old)[:30])
    held = draw_held(np.random.default_rng(SelConfig().seed), old, 4)
    sel, kg, kg_all = tmp_path / "ksel", tmp_path / "kgroups", tmp_path / "kgroups_all"
    _s2(sel, held)
    _lists(kg, old)
    _lists(kg_all, every)
    return sel, kg, kg_all, held


def test_s2_is_ksels_for_any_list_source(sources):
    sel, kg, kg_all, held = sources
    np.testing.assert_array_equal(held_groups(sel, kg), held)
    np.testing.assert_array_equal(held_groups(sel, kg_all), held)
    # The replay the guard replaces would have drawn another S2 from the larger source.
    assert not np.array_equal(draw_held(np.random.default_rng(SelConfig().seed), np.unique(
        pl.read_parquet(kg_all / "cands.parquet")["group"].to_numpy()), 4), held)


def test_s2_pinned_beside_the_lists_stands_alone_and_must_agree(sources):
    sel, _, kg_all, held = sources
    _s2(kg_all, held)
    np.testing.assert_array_equal(held_groups(sel.parent / "no_ksel", kg_all), held)  # the copy alone suffices
    np.testing.assert_array_equal(held_groups(sel, kg_all), held)
    _s2(kg_all, held[:-1])
    with pytest.raises(ValueError, match="differ"):
        held_groups(sel, kg_all)


def test_no_s2_file_raises_instead_of_replaying(sources, tmp_path):
    _, kg, _, _ = sources
    with pytest.raises(FileNotFoundError, match="no S2 set"):
        held_groups(tmp_path / "nowhere", kg)


def test_an_unlisted_held_group_raises(sources, tmp_path):
    sel, _, _, held = sources
    _lists(tmp_path / "other", np.setdiff1d(np.arange(100), held[:1]))
    with pytest.raises(ValueError, match="no list"):
        held_groups(sel, tmp_path / "other")
