import dataclasses

import numpy as np
import pytest
import torch

from casmi.isoformer.data import PrecomputedBagCPU
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import LibrarySidecar

BIG = (1 << 60) + 7


def _sidecar():
    return LibrarySidecar(
        bag_ids=np.array([3, BIG]),
        donor=np.broadcast_to(np.array([1, 2], np.float16)[:, None, None], (2, 2, DONOR_FEATURES)),
        candidate_keys=np.array([[3, 99], [BIG, 11], [BIG, 99]]),
        pair=np.broadcast_to(np.array([5, 7, 9], np.float32)[:, None, None], (3, 2, PAIR_FEATURES)),
        same_key=np.array([[True, False], [False, False], [False, True]]),
        scan_keys=np.array([[3, 17], [BIG, 17], [BIG, 27]]),
        scan_sizes=np.array([3, 3, 3], dtype=np.int16),
        peak_keys=np.array([[3, 17, 2], [BIG, 17, 2], [BIG, 27, 0]]),
        peak=np.broadcast_to(np.array([21, 24, 31], np.float16)[:, None, None], (3, 2, PEAK_FEATURES)),
        peak_valid=np.array([[True, False], [True, True], [False, True]]),
        direct=np.array([[True, False], [True, True], [False, False]]),
    )


def _pre():
    valid = torch.tensor([[True, True, True], [True, False, False], [False, False, False]])
    z = torch.zeros_like(valid, dtype=torch.long)
    return PrecomputedBagCPU(
        bag_up=z.clone(), bag_valid=valid,
        bag_scan_idx=torch.tensor([[1, 0, 0], [0, 0, 0], [9, 9, 9]]),
        bag_local_pos=torch.tensor([[2, 0, 1], [2, 9, 9], [9, 9, 9]]),
        bag_rank_frac=z.float(), bag_log_rank=z.float(),
        scan_slot=torch.tensor([[2, 1], [0, 99], [99, 99]]),
        scan_valid=torch.tensor([[True, True], [True, False], [False, False]]),
        all_slot=torch.tensor([[1, 2], [0, 99], [99, 99]]),
        all_valid=torch.tensor([[True, True], [True, False], [False, False]]),
        n_scans_total=torch.tensor([2., 1., 0.]), n_inst=2, max_atoms=4,
    )


def _assemble(sidecar=None, pre=None, candidates=None):
    if sidecar is None:
        sidecar = _sidecar()
    if candidates is None:
        candidates = np.array([[99, 11], [99, -1], [-1, -1]])
    return sidecar.assemble(np.array([BIG, 3, -1]), candidates, np.array([17, 17, 27]),
                            _pre() if pre is None else pre)


def test_library_projection_uses_bag_physical_scan_and_native_peak_and_candidate_order():
    out = _assemble()
    # Different bags can have the same physical scan and candidate source row.
    assert out.peak[:, :, 0, 0].tolist() == [[24, 31, 0], [21, 0, 0], [0, 0, 0]]
    assert out.donor[:, 0, 0].tolist() == [2, 1, 0]
    assert out.pair[:, :, 0, 0].tolist() == [[9, 7], [5, 0], [0, 0]]
    assert out.same_key.tolist() == [
        [[False, True], [False, False]], [[True, False], [False, False]], [[False, False], [False, False]],
    ]
    assert out.peak_valid[0].tolist() == [[True, True], [False, True], [False, False]]
    assert out.direct[0].tolist() == [[True, True], [False, False], [False, False]]
    assert out.peak.dtype == torch.float16 and out.pair.dtype == torch.float32


def test_missing_sparse_rows_are_zero_but_wrong_physical_coordinates_raise():
    sidecar = _sidecar()
    empty = dataclasses.replace(sidecar, peak_keys=sidecar.peak_keys[:0], peak=sidecar.peak[:0],
                                peak_valid=sidecar.peak_valid[:0], direct=sidecar.direct[:0])
    out = _assemble(empty)
    assert out.peak.count_nonzero() == out.peak_valid.count_nonzero() == out.direct.count_nonzero() == 0

    pre = _pre()
    pre.all_slot[1, 1] = 2
    pre.all_valid[1, 1] = True
    with pytest.raises(ValueError, match=r"query scan missing.*\[3, 27\]"):
        _assemble(pre=pre)

    pre = _pre()
    pre.bag_local_pos[0, 0] = 3
    with pytest.raises(ValueError, match="outside"):
        _assemble(pre=pre)

    with pytest.raises(ValueError, match="candidate missing"):
        _assemble(candidates=np.array([[42, 11], [99, -1], [-1, -1]]))


def test_rejects_ambiguous_physical_key_or_nonphysical_direct_mask():
    sidecar = _sidecar()
    key = sidecar.candidate_keys.copy()
    key[2] = key[1]
    with pytest.raises(ValueError, match="unique"):
        dataclasses.replace(sidecar, candidate_keys=key)
    with pytest.raises(ValueError, match="valid measured"):
        dataclasses.replace(sidecar, direct=~sidecar.peak_valid)
