"""Deterministic signed-owner batch planning under fragment bucketing."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.specworld.physics_data import FitData


def _fit(counts):
    fit = FitData.__new__(FitData)
    fit.rows = np.arange(len(counts))
    fit.owners = fit.rows
    fit.groups = fit.rows
    fit.formulas = fit.rows
    fit.keys = np.array([f"key{x}" for x in fit.rows])
    fit.nearest = {}
    fit.candidates = {}
    fit.scan_counts = np.full(len(counts), 2)
    fit.scan_starts = fit.rows * 2
    fit.scans = np.arange(2 * len(counts))
    fit.spectra = SimpleNamespace(store=SimpleNamespace(peak_off=np.arange(len(fit.scans) + 1) * 16))
    fit.graph = SimpleNamespace(store=SimpleNamespace(
        atom_off=np.arange(len(counts) + 1) * 16,
        frag_off=np.r_[0, np.cumsum(counts)],
    ))
    fit._slates = fit._all_slates
    return fit


def test_subset_resume_skips_packing_and_preserves_scan_rotation():
    fit = _fit([16, 128, 32, 256, 64])
    calls = []

    def pack(owners, scans, rivals, caps, slates):
        calls.append((owners.tolist(), scans.tolist()))
        return calls[-1]

    fit._batch = pack
    owners = np.array([1, 3, 4])
    plan = list(fit.batches(2, 0, 4, owner_indices=owners, bucket_fragments=True))
    for left in (0, 2):
        found = [owner for batch, _ in plan[left:left + 2] for owner in batch]
        assert sorted(found) == owners.tolist()
    observed = {owner: scan for batch, scans in plan[:2] for owner, scan in zip(batch, scans, strict=True)}
    for batch, scans in plan[2:]:
        for owner, scan in zip(batch, scans, strict=True):
            assert scan == 2 * owner + (observed[owner] + 1) % 2

    calls.clear()
    resumed = list(fit.batches(2, 0, 2, owner_indices=owners, start_step=2, bucket_fragments=True))
    assert resumed == plan[2:] == calls
    with pytest.raises(ValueError, match="unique subset"):
        list(fit.batches(2, 0, 1, owner_indices=np.array([1, 1])))


def test_fragment_lanes_use_slates_and_reduce_padding():
    fit = _fit([16, 256] * 16)
    fit.candidates[(0, 0)] = [(1, fit.keys[1]), (1, fit.keys[1])]
    slates = fit._slates(1)
    assert slates.rows[0].tolist() == [0, 1]
    assert slates.valid[0].all() and slates.valid[1].tolist() == [True, False]
    widths = fit._slate_widths(slates)
    slate_fragments = 2 ** widths[1]
    assert slate_fragments[0] == slate_fragments[1] == 256

    def padded_slots(layout):
        return sum(len(owners) * slate_fragments[owners].max() for owners, _ in layout)

    before = list(fit._owner_batches(4, 8))
    after = list(fit._owner_batches(4, 8, widths=widths))
    assert padded_slots(after) < padded_slots(before)
    assert sorted(scan for _, scans in after for scan in scans) == sorted(scan for _, scans in before for scan in scans)
