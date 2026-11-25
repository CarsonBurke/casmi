"""Preserve donor ownership and strict key roles when reusing a counted plan."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.omni import data as odata
from scripts.iso_rag.v4_counted_plan import corrected_roles, exclude_rival_units, remap_units, require_disjoint
from scripts.iso_rag.v4_fit_projection import slot_mask


@pytest.fixture
def unit_split():
    arrays = dict(
        row=np.array([9, 20, 42]),
        kind=np.array([odata.MINED, odata.TRUTH, odata.MINED]),
        owner=np.array([-1, 13, -1]),
        key=np.array([-1, 3, -1]),
        logw=np.zeros(3),
        near=np.array([-1, -1, 13]),
    )
    whole = odata.Lists(np.array([0, 1, 3]), **arrays)
    filtered = odata.Lists(np.array([0, 0, 2]), **{field: values[1:] for field, values in arrays.items()})
    unit = odata.UnitStream(
        group=np.array([1]), m_off=np.array([0, 1]), member=np.array([0]), truth=np.array([1]),
        deleted=np.array([True]), spec_off=np.array([0, 1]), spec=np.array([90]),
        c_off=np.array([0, 2]), col=np.array([2, 1]),
    )
    groups = SimpleNamespace(held=np.array([False]), group=np.array([1]), mol_id=np.array([13]), list_row=np.array([20]), row=np.array([21]))
    return unit, whole, filtered, groups


def test_remap_reuses_same_physical_pairs_and_target_position(unit_split):
    unit, whole, filtered, _ = unit_split
    remapped = remap_units(*unit_split)
    np.testing.assert_array_equal(remapped.col, [1, 0])
    np.testing.assert_array_equal(remapped.truth, unit.truth)
    np.testing.assert_array_equal(remapped.deleted, unit.deleted)
    np.testing.assert_array_equal(odata.unit_keys(remapped, filtered), odata.unit_keys(unit, whole))


def test_remap_fails_on_changed_column_or_held_member(unit_split):
    unit, whole, filtered, groups = unit_split
    with pytest.raises(ValueError, match="candidate row"):
        remap_units(unit, whole, replace(filtered, row=np.array([20, 43])), groups)
    with pytest.raises(ValueError, match="formula-group split"):
        remap_units(unit, whole, filtered, SimpleNamespace(**(vars(groups) | {"held": np.array([True])})))


def test_corrected_roles_includes_negative_missing_from_packed_key_vocabulary(unit_split):
    _, _, filtered, _ = unit_split
    remapped = remap_units(*unit_split)
    keys = pl.DataFrame({"mol_id": [13], "key": ["truth"]})
    mined = pl.DataFrame({"group": [1], "row": [42], "key": ["held"]})
    truth, rivals = corrected_roles(remapped, filtered, keys, mined)
    assert truth.to_list() == ["truth"]
    assert rivals["key"].to_list() == ["held"]
    require_disjoint(truth, rivals["key"], "positives")
    with pytest.raises(ValueError, match="negative"):
        require_disjoint(rivals["key"], pl.Series(["held"]), "negatives")
    with pytest.raises(ValueError, match="lacks a corrected metric key"):
        corrected_roles(remapped, filtered, keys, mined.clear())


def test_veto_keeps_unaffected_unit_and_its_exact_candidate_positions(unit_split):
    unit, *_ = unit_split
    other = replace(unit, col=np.array([7, 1]))
    stream = odata.UnitStream.concat([unit, other])
    retained = exclude_rival_units(stream, np.array([2]))
    np.testing.assert_array_equal(retained.col, other.col)
    np.testing.assert_array_equal(retained.truth, other.truth)
    np.testing.assert_array_equal(retained.spec, other.spec)


def test_donor_veto_requires_a_physical_slot():
    veto = slot_mask(np.array([100, 200]), 25, pl.DataFrame({"bag_id": [200, 100], "rank": [7, 3]}))
    np.testing.assert_array_equal(np.argwhere(veto), [[0, 3], [1, 7]])
    with pytest.raises(ValueError, match="missing physical slot"):
        slot_mask(np.array([100, 200]), 4, pl.DataFrame({"bag_id": [300], "rank": [3]}))
    with pytest.raises(ValueError, match="missing physical slot"):
        slot_mask(np.array([100, 200]), 4, pl.DataFrame({"bag_id": [100], "rank": [7]}))
