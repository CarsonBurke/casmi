"""Synthetic-only checks of deployment proposal construction."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.e2s.isomers import formula_keys
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import panel_spectra


def test_missing_group_or_hash_collision_does_not_fall_back_to_a_neighbor():
    table = np.zeros((2, len(chem.ELEMENTS)), dtype=np.int16)
    table[:, 0] = [4, 5]
    items = np.r_[table, table[:1] + 1]
    k = formula_keys(table)
    order = np.argsort(k)
    np.testing.assert_array_equal(source.identify(items, table, k[order], order), [0, 1, -1])
    # A structure outside the database could in principle share a table hash.
    np.testing.assert_array_equal(source.identify(table, table[::-1], k[order], order), [-1, -1])
    with pytest.raises(ValueError):
        source.identify(-table, table, k[order], order)


def geometry():
    return (
        np.array([0, -1, 0, 1, 3, 3], np.int32),
        SimpleNamespace(off=np.array([0, 8, 13, 27, 31], np.int64), reps=np.array([6, 3, 8, 4], np.int32)),
        np.array([2, 10, 28], np.int64),
    )


def test_physical_counts_distinguish_alias_slots_unknown_groups_and_block_union(monkeypatch):
    groups, grid, removed = geometry()
    r = source.routes(groups, grid, removed)
    np.testing.assert_array_equal(r.owner, [0, 2, 3, 4, 5])
    np.testing.assert_array_equal(r.visible, [5, 5, 2, 3, 3])
    monkeypatch.setattr(source.observed_bank, "TILE", 4)
    meta = SimpleNamespace(off=np.array([0, 1, 3, 6, 10, 15, 21]))
    check = source.costs(groups, grid, removed, meta)
    # The first inventory uses rows 0..5, the second 6..8, and the last 17..20.
    assert check["tile_bound"] == 5
    assert check["read_bytes_bound"] == 17
    assert check["queries_without_group"] == 1
    assert check["comparisons"] == check["prefixes"] == 18
    assert check["distinct"] == 10
    assert check["alias_slots"] == 5
    empty = source.costs(np.array([-1]), grid, removed, meta)
    assert empty["groups"] == empty["read_bytes_bound"] == empty["prefixes"] == 0
    with pytest.raises(ValueError):
        source.routes(groups, grid, removed[::-1])


def test_registered_adduct_axis_preserved_after_sparse_source_vocabularies():
    names = tuple(f"token{i}" for i in range(22))
    batch = panel_spectra.TrainingBatch(
        scan=np.arange(3),
        mol_id=np.array([3, 3, 4], np.uint32),
        precursor_mz=np.full(3, 100.0),
        adduct_id=np.array([1, 0, 1]),
        lib_id=np.zeros(3),
        domain_id=np.zeros(3),
        high_res=np.ones(3),
        owner_offsets=np.array([0, 2, 3]),
        ce=np.zeros((3, 6)),
        peak_off=np.arange(4),
        mz=np.ones(3),
        intensity=np.ones(3),
        _vocab=(names[6], names[2]),
    )
    mapped = source.canonical(batch, names)
    np.testing.assert_array_equal(mapped.adduct_id, [2, 6, 2])
    assert source.canonical(mapped, names) is mapped
    with pytest.raises(ValueError):
        source.canonical(replace(batch, _vocab=("other", names[2])), names)
    with pytest.raises(ValueError):
        source.canonical(replace(batch, adduct_id=np.array([-1, 1, 0])), names)


def test_measurement_axis_rejects_duplicate_owners_and_interior_padding():
    peaks = np.zeros((2, 96, 16), np.float32)
    peaks[:, 0, 0] = 5
    x = source.Measured(
        np.array([4, 5], np.uint32),
        np.array([2, -1], np.int32),
        np.arange(3),
        np.array([7, 8], np.int32),
        np.ones(2, np.float32),
        peaks,
        "",
    )
    x.check()
    with pytest.raises(ValueError):
        replace(x, owners=np.array([4, 4], np.uint32)).check()
    peaks[1, 2, 0] = 1
    with pytest.raises(ValueError):
        x.check()
