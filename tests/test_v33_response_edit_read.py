"""Small isolated controls for interpreting a frozen physical preference."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_molstore import _full_store

from casmi.forward.data import ELECTRON, M_C, M_H, M_O
from casmi.molstore import MolStore
from scripts.v33 import response_edit_read as read
from scripts.v33 import response_edit_read_sites as sites


def evidence():
    obs = np.zeros((3, 2, 16))
    edit = np.zeros((3, 2, 32))
    exact = np.zeros((3, 2, 5), bool)
    obs[:, :, 7] = np.array([0.5, 0.25, 0.2])[:, None]
    obs[:, :, 3] = [[0, 2], [3, 1], [2, 1]]
    obs[:, :, 0] = [[1, 1], [1, 0], [0, 0]]
    obs[:, :, 4] = obs[:, :, 0] * 0.01
    obs[:, :, 9] = [[0.1, -1], [2.5, 0], [0, 0]]
    edit[0, 1, 20] = 0.2
    edit[1, 0, 6] = 0.5
    edit[2, 0, 20] = 1
    exact[0, :, 0] = True
    return obs, edit, exact


def test_exclusive_predictions_never_use_the_missing_intensity_as_exact():
    obs, edit, exact = evidence()
    d, masks = read.ion_terms(obs, edit, exact)
    np.testing.assert_allclose(d, [-1, 0.5, 0.2])
    assert masks["shared_poorer_fit"].tolist() == [True, False, False]
    assert masks["exclusive_under8"].tolist() == [False, True, False]
    assert masks["neither"].tolist() == [False, False, True]
    assert masks["cut_ok"].tolist() == [False, True, False]
    assert masks["loss_ok"].tolist() == [True, False, False]
    edit[0, 0, 20] = 0.1
    assert not read.ion_terms(obs, edit, exact)[1]["loss_ok"].any()


def test_raw_margin_empty_scan_and_candidate_orientation():
    obs, edit, exact = evidence()
    scores = np.zeros((3, 2, 4))
    scores[:, 0, :2] = [[-3, -1.5], [1, 0.1], [2, 2]]
    off, duel, sign = np.array([0, 2, 2, 3]), np.array([0, 2, 3]), np.array([1, -1])
    a, channels, counts = read.score(obs, scores, edit, exact, off, duel, sign)
    b, reversed_channels, reversed_counts = read.score(
        obs[:, ::-1], scores[:, ::-1], edit[:, ::-1], exact[:, ::-1], off, duel, -sign
    )
    np.testing.assert_allclose(a["raw"], [-1, -2])
    np.testing.assert_allclose(a["edit_ok"], [-1, 0])
    np.testing.assert_allclose(channels["unselected"], [-0.45, -1.8])
    for left, right in ((a, b), (channels, reversed_channels), (counts, reversed_counts)):
        for key in left:
            np.testing.assert_allclose(left[key], right[key])


def test_fixed_deletion_changes_rr_in_both_directions():
    first = np.array([1, 0, 0, 1, 0], bool)
    second = np.array([0, 1, 0, 0, 1], bool)
    raw = np.array([-1, -1, 2, 1, 1.0])
    z = read.attribution(raw, raw * 2, first, second, np.array([-0.1, 0.3, 0, -0.2, 0.6]))
    assert z["correct_after_drop"] == z["broken_after_drop"] == 2
    assert z["rr_delta"] == pytest.approx(0.1 - 0.3 - 0.2 + 0.6)


def test_alternative_assignment_prevents_required_cut_including_high_mask():
    table = sites.path_types(
        np.array([1, 2, 2, 3]),
        np.array([[3, 0, 0], [8, 3, 0], [1, 2, 0], [9, 8, 3]]),
        np.array([0, 1, 1, 2]),
        np.zeros(4, np.uint64),
        np.array([4, 0, 0, 4], np.uint64),
        3,
        {(3, 66)},
    )
    assert table[:, 1:5].tolist() == [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    assert table[:, 6].tolist() == [0, 1, 0]


@pytest.mark.slow(reason="Compile canonical rooted certificates and the exact physical join")
def test_exact_movement_uses_all_symmetric_substituents(tmp_path):
    drawings = ["Oc1ccccc1O", "Oc1cccc(O)c1", "CC"]
    cache = _full_store(tmp_path / "private", drawings)
    a, b, c = cache.rows(pl.Series(drawings), workers=1)
    store = MolStore(cache)
    roots = [sites.marked(sites.source.stored_graph(store._mapped, row)) for row in [a, b, c]]
    tags = sites.common(*roots[:2])
    assert len(tags[0]) == len(tags[1]) == 2
    assert not sites.common(roots[0], roots[2])[0]
    mz = np.array([M_O + 2 * M_H - ELECTRON, 6 * M_C + 6 * M_H + M_O - ELECTRON])
    peaks = SimpleNamespace(mz=mz, off=np.array([0, 2]))
    sp = SimpleNamespace(charge=np.array([1]), carrier_mass=np.array([np.nan]), carrier_h=np.array([0]))
    data = dict(rows=np.array([[a, b]]), duel_off=np.array([0, 1]), scan_ids=np.array([0]))
    out, flags = sites.witnesses(store, data, sp, peaks, np.array([True]))
    assert flags["one_end"][0] and not flags["unambiguous"][0]
    assert out[0, :, 0].all() and out[1, :, 1].all()
    np.testing.assert_array_equal(out[:, 0, :2], out[:, 1, :2])
