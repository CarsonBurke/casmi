"""Buffer contracts common to direct, prefetched and subset scoring."""

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.instance_packing import instance_indices, prepare_instance_buffer
from casmi.v33.joint_forward_pairformer import get_mol_group_size_cache


@pytest.mark.parametrize("rows, scans", [([], []), ([0, 1], [0]), ([[0]], [[0]])])
def test_malformed_instance_axes_rejected(rows, scans):
    with pytest.raises(ValueError, match="instance"):
        instance_indices(np.asarray(rows), np.asarray(scans))


def test_buffer_slot_order_and_padded_peaks_in_pinned_allocation(toy_world, monkeypatch):
    # Intercept the pinned request with poisoned CPU memory. Padded peak
    # features must see zeros even if the allocator recycled nonzero bytes.
    allocated = []

    def allocate(nbytes, *, dtype, pin_memory):
        assert dtype == torch.uint8 and pin_memory
        allocated.append(nbytes)
        return torch.full((nbytes,), 255, dtype=dtype)

    spectra = toy_world["packed"]
    a, b = toy_world["bags"][0].scan_ids
    mols, im, sids, isp = instance_indices(np.array([2, 2, 1, 2]), np.array([b, a, b, a]))
    assert mols.tolist() == [2, 1] and im.tolist() == [0, 0, 1, 0]
    assert sids.tolist() == [b, a] and isp.tolist() == [0, 1, 0, 1]
    sizes = get_mol_group_size_cache(toy_world["ms"]).lookup(mols)
    monkeypatch.setattr(torch, "empty", allocate)
    host, views = prepare_instance_buffer(spectra, mols, im, sids, isp, *sizes, edge_mult=24, pin_memory=True)
    assert allocated == [host.nbytes]
    # The caller fills these views exactly once when gathering its molecules.
    assert np.shares_memory(views["formulas"], host.buf_t.numpy())
    raw = host.shape.views(host.buf_t)
    assert tuple(raw["n"].tolist()) == (2, 4)
    assert raw["i_mol"][:4].tolist() == im.tolist()
    assert raw["i_spec"][:4].tolist() == isp.tolist()
    counts = spectra.off[sids + 1] - spectra.off[sids]
    total = int(counts.sum())
    assert 0 < total < host.shape.upeaks
    for name, column in (("p_mz", spectra.mz), ("p_w", spectra.w)):
        peaks = np.concatenate([column[spectra.off[s] : spectra.off[s + 1]] for s in sids])
        np.testing.assert_array_equal(raw[name][:total].numpy(), peaks)
        assert not raw[name][total:].any()
    np.testing.assert_array_equal(host.meta["inst_peak_counts"], counts[isp])
    np.testing.assert_array_equal(host.meta["inst_peak_starts"], np.cumsum(counts[isp]) - counts[isp])
