"""Tiny private stored graphs and isolated spectra only."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_molstore import _full_store

from casmi.forward.data import ELECTRON, M_C, M_H, M_H2O, M_O
from casmi.molstore import MolStore
from scripts.v33 import response_edit as edit
from scripts.v33 import response_edit_graph as graph
from scripts.v33.ion_teacher_features import Observations


def observations(*sequences):
    sizes = np.array(list(map(len, sequences)))
    m = np.asarray(np.concatenate(sequences), dtype=np.float64)
    w = np.repeat(1 / np.maximum(1, sizes), sizes).astype(np.float32)
    return Observations(np.r_[0, sizes.cumsum()], m, w, np.zeros((len(w), 8), np.float32))


def test_surplus_is_shared_by_all_symmetric_sites():
    keys = np.array([[0], [1], [0], [0], [1], [1]])
    ids, extra = graph._colors.py_func(keys, 3)
    assert ids.tolist() == [0, 1, 0, 0, 1, 1]
    assert extra.tolist() == [0.5, 0.0, 0.5, 0.0, 0.5, 0.5]


def test_neutral_loss_requires_the_group_on_the_parent_only():
    mz = np.array([80.0, 80.0 + M_H2O, 80.0 + 2 * M_H2O])
    available = np.zeros((4, 6))
    available[1, 0] = 1
    out = np.zeros((3, edit.WIDTH))
    edit._series.py_func(mz, np.full(3, 1 / 3), 200.0, available, out)
    np.testing.assert_allclose(out[:, 20], [1.0, 0, 0])
    np.testing.assert_allclose(out[:, 26], [0, 1.0, 0])
    assert np.count_nonzero(out) == 2


def test_high_mask_discriminates_lost_and_retained_transfer_sites():
    motifs = ([(3, 65, 0, 69, 1.0)], [(65, 0, 2, 1.0)], [(65, 1.0)], 1.0)
    args = np.array([[0, 65]]), np.array([0]), np.ones(66), np.ones(1), motifs
    row = np.empty(14)
    graph.summarize.py_func(row, np.uint64(1), np.uint64(0), *args)
    assert row[4] == 1 and row[5] == row[3] == row[11] == 0
    graph.summarize.py_func(row, np.uint64(0), np.uint64(2), *args)
    assert row[5] == row[3] == 1 and row[4] == row[11] == 0
    graph.summarize.py_func(row, np.uint64(1), np.uint64(34), args[0], np.empty(0, int), *args[2:])
    assert row[11] == row[6] == 1


@pytest.mark.slow(reason="First-use compilation of the paired molecular join")
def test_isomer_geometry_survives_swaps_empty_scans_and_atom_renumbering(tmp_path):
    drawings = ["Oc1ccccc1O", "Oc1cccc(O)c1", "c1cc(O)c(O)cc1", "CCO", "COC"]
    cache = _full_store(tmp_path / "m", drawings)
    ortho, meta, alt, ethanol, ether = cache.rows(pl.Series(drawings), workers=1)
    store = MolStore(cache)
    pmz = 6 * M_C + 7 * M_H + 2 * M_O - ELECTRON
    sp = SimpleNamespace(
        off=np.arange(3, dtype=np.int64),
        precursor_mz=np.full(2, pmz),
        charge=np.ones(2, np.int8),
        carrier_h=np.zeros(2, np.int8),
        carrier_mass=np.full(2, np.nan),
    )
    first = [pmz - 2 * M_H2O, pmz - M_H2O]
    second = [pmz - M_H2O]
    rows = np.array([[ortho, meta]])
    data = edit.descriptors(store, rows, sp, np.array([0, 1]), observations(first, second), scans_per_pair=2)
    assert data.shape == (3, 2, 32) and data.dtype == np.float32 and np.isfinite(data).all()
    assert data[1, 0, 18] > data[1, 1, 18] and data[1, 0, 19] < data[1, 1, 19]
    assert data[1, 0, 20] > data[1, 1, 20] > 0
    for i, seq in enumerate((first, second)):
        one = edit.descriptors(store, rows[:, ::-1], sp, np.array([i]), observations(seq))
        np.testing.assert_array_equal(data[2 * i : 2 * i + len(seq), ::-1], one)
    blank = edit.descriptors(store, rows, sp, np.array([0, 1]), observations(first, []), scans_per_pair=2)
    np.testing.assert_array_equal(blank, data[:2])
    renamed = edit.descriptors(store, np.array([[alt, meta]]), sp, np.array([0]), observations(first))
    np.testing.assert_array_equal(renamed, data[:2])
    same = edit.descriptors(store, np.array([[ortho, alt]]), sp, np.array([0]), observations(first))
    np.testing.assert_array_equal(same[:, 0], same[:, 1])
    assert not np.any(same[:, :, :20])

    # A second pair with the same formula but a methoxy instead of hydroxyl group.
    sp.precursor_mz[:] = 2 * M_C + 7 * M_H + M_O - ELECTRON
    seq = np.sort(sp.precursor_mz[0] - edit.LOSSES[[0, 5]])
    polar = edit.descriptors(store, np.array([[ethanol, ether]]), sp, np.array([1]), observations(seq))
    assert polar[0, 1, 25] > 0 and polar[0, 0, 25] == 0
    assert polar[1, 0, 20] > 0 and polar[1, 1, 20] == 0
