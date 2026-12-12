from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import path_context_deploy as deploy
from scripts.discovery import path_context_deploy_issue as issue


def test_exact_zero_is_joint_across_orientation_and_transfer():
    rows = np.zeros((6, 2, 32), np.uint8)
    rows[1, 1, -1], rows[4, 0, 0], rows[5, 0, 24] = 1, 255, 7
    which = np.array([4, 1, 2, 3, 5, 0, 1, 4], np.int32)
    code, levels = issue._compact(which, rows)
    assert code.tolist() == [2, 1, 0, 0, 3, 0, 1, 2]
    bank = np.concatenate((np.zeros_like(rows[:1]), levels))
    np.testing.assert_array_equal(bank[code], rows[which])


def test_slice_localizes_both_ragged_levels_and_preserves_field_storage():
    b = SimpleNamespace(
        owner_offsets=np.array([0, 1, 3, 4]),
        peak_off=np.array([0, 3, 5, 8, 10]),
        mz=np.arange(10, dtype=np.float64),
        intensity=np.ones(10, np.float32),
        precursor_mz=np.arange(4, dtype=np.float32),
        adduct_id=np.array([0, 0, 1, 0], np.int32),
        ce=np.zeros((4, 6), np.float32),
        _vocab=("a", "b"),
    )
    view, scans, offset = issue._observations(b, 1, 3)
    assert offset == 3 and scans.tolist() == [0, 2, 3] and view.peak_off.tolist() == [0, 2, 5, 7]
    assert view.mz.tolist() == list(range(3, 10)) and view.adduct_id.tolist() == [0, 1, 0]
    assert np.shares_memory(view.mz, b.mz) and np.shares_memory(view.ce, b.ce)


def _i(a):
    return np.asarray(a, np.int32)


def _placement():
    x = SimpleNamespace(sid=_i([-1, 7, 12]), cut_off=_i([0, 0, 2, 3]), index=_i([[1, 0], [0, 2], [1, 2]]))
    y = SimpleNamespace(
        sid=_i([-1, 7, 34]), cut_off=_i([0, 0, 2, 4]), index=_i([[1, 2], [2, 1], [0, 0], [2, 0]])
    )
    slots = SimpleNamespace(
        draws=(_i([0, 1, 2]), _i([2])),
        picks=(_i([0, 1, 2]), _i([0, 3])),
        index=_i([[1, 0], [0, 2], [1, 2], [1, 3], [3, 0]]),
        cut_off=_i([0, 0, 2, 3, 5]),
        c_off=_i([0, 2, 2, 2, 3, 5, 6, 8, 10, 12, 12]),
    )
    return (x, y), slots


def test_shared_chemistry_must_have_identical_active_slots_and_lengths():
    sources, slots = _placement()
    deploy._check_interning(sources, slots)
    slots.index[3, 0] = 3
    with pytest.raises(ValueError, match="ordering"):
        deploy._check_interning(sources, slots)
    slots.index[3, 0] = 1
    slots.c_off[7] -= 1
    with pytest.raises(ValueError, match="ordering"):
        deploy._check_interning(sources, slots)


@pytest.mark.slow(reason="Compiles the ragged transfer kernels for CPU-only hosts")
def test_mixed_mount_preserves_duplicates_noncontiguous_rows_and_terminal():
    sources, slots = _placement()
    plan = SimpleNamespace(inputs=[SimpleNamespace(bridge=b) for b in sources], slots=slots)
    store = SimpleNamespace(
        device="cpu",
        width=2,
        cuts=range(5),
        cost=_i([[12]]),
        raw_off=torch.from_numpy(slots.cut_off),
        index=torch.from_numpy(np.vstack((slots.index, _i([0, 0])))),
        c_off=torch.from_numpy(np.r_[slots.c_off, _i([12, 12])]),
    )
    rows = np.arange(8 * 2 * 32, dtype=np.int32).reshape(8, 2, 32).astype(np.uint8)
    rows[3] = 0
    fields = dict(
        fit_scan=np.full((2, 96, 48), 3, np.uint16),
        features=np.broadcast_to(np.arange(10, 14, dtype=np.uint16)[:, None, None], (4, 96, 48)).copy(),
        fit_old=rows[:2],
        fit_new=rows[2:3],
        moments=rows[3:],
        fit_count=np.array([1, 2, 3], np.uint8),
        count=np.array([1, 2, 4, 5], np.uint8),
        fit_alias=_i([0, 1, 2, 0, 1, 2]),
        alias=_i([4, 3, 5, 6, 5, 6, 3, 4, 7, 3]),
    )
    fields["fit_scan"][1] = 4
    look, ladder, primary = deploy._mount(
        SimpleNamespace(store=store),
        plan,
        _i([0, 0, 1, 2, 3, 4]),
        fields,
        tuple(map(deploy._intervals, sources)),
    )
    assert look.values.dtype == torch.bfloat16
    ids = torch.tensor([4, 0, 1, 3, 5, 2, 3], dtype=torch.int32)
    assert look[ids].view(torch.uint16)[:, 0, 0].tolist() == [13, 3, 3, 10, 0, 4, 10]
    candidate = torch.tensor([0, 0, 2, 2, 5, 6, 6, 7, 7, 10, 10, 11, 12, 12, 13, 13, 0], dtype=torch.int32)
    b = SimpleNamespace(
        cut=torch.zeros((17, 24), dtype=torch.uint8), candidate=candidate, cut_live=torch.arange(17) < 16
    )
    lookup = [7, 3, 0, 1, 2, 4, 3, 5, 6, 0, 1, 2, 4, 3, 5, 6, 3]
    np.testing.assert_array_equal(ladder(ids, b).numpy(), rows[lookup])
    price = torch.tensor([4, 5, 1, 2, 3, 1, 2, 4, 5, 1, 2, 3, 1, 2, 4, 5, 1], dtype=torch.float32)
    torch.testing.assert_close(primary(ids, b), price.log().repeat_interleave(2))
