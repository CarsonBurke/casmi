"""Synthetic projection fixtures only. No experiment products are read."""

import numpy as np
import pytest

from scripts.v35 import retrieved_projection as rp


def synthetic():
    scans = np.array([41, 17, 52, 9])
    packed = {k: scans.copy() * 2 for k in rp.FIELDS}
    packed.update(
        ce=np.column_stack([scans, np.full(4, np.nan)]).astype(np.float32),
        off=np.array([0, 2, 3, 6, 7]),
        mz=np.arange(7, dtype=float),
        w=np.arange(7, dtype=np.float32) / 10,
    )
    candidate = np.array([0, 1, 0, 1, 2, 3, 2, 3])
    raw = np.array([2, 2, 3.0001, 3.0003, 1, 4, -0.0, 0.5], np.float32)
    return "epoch", scans, packed, ["CO", "CC", "O", "N"], np.arange(5) * 2, candidate, raw


def look(scan, lengths, drawings, **kw):
    args = synthetic()
    opts = dict(fold=1, epoch_sha=args[0], certified=True, acquisitions=rp._take(args[2], scan))
    opts.update(kw)
    return rp.project(rp._index(*args), np.r_[0, np.cumsum(lengths)], args[1][scan], drawings, **opts)


def test_lookup_preserves_float_bits_reordering_signed_zero_and_both_tie_conventions():
    out = look(np.array([1, 3, 0, 2]), [2, 2, 2, 0], ["CC", "CO", "N", "O", "CC", "CO"])
    expected = synthetic()[-1][[3, 2, 7, 6, 1, 0]]
    assert out.complete_raw().tobytes() == expected.tobytes()
    assert out.complete.all()
    assert out.counts["competitive"] == 3
    assert out.counts["exact_top_ties"] == 1
    assert out.counts["millinat_top_ties"] == 2
    assert out.counts["empty"] == 1
    assert not out.raw.flags.writeable and not out.supported.flags.writeable


def test_missing_cases_never_borrow_a_spectrum_an_alias_or_a_different_cell():
    args = synthetic()
    out = rp.project(
        rp._index(*args),
        np.array([0, 4, 6, 7, 7]),
        np.array([41, 17, 72, 9]),
        ["CO", "CC", "OC", "O", "CC", "CO", "O"],
        fold=1,
        epoch_sha="epoch",
        certified=True,
        acquisitions=args[2],
    )
    np.testing.assert_array_equal(out.supported, [True, True, False, False, True, True, False])
    np.testing.assert_array_equal(out.complete, [False, True, False, True])
    assert np.isnan(out.raw[~out.supported]).all()
    assert out.counts == dict(
        scans=4,
        slots=7,
        empty=1,
        missing_scans=1,
        missing_scan_slots=1,
        missing_drawing_slots=1,
        missing_pair_slots=1,
        recovered=4,
        complete=2,
        partial=1,
        competitive=1,
        exact_top_ties=0,
        millinat_top_ties=1,
    )
    with pytest.raises(ValueError, match="incomplete"):
        out.complete_raw()


def test_unavailable_or_empty_roster_has_no_tie_or_leader():
    out = look(np.array([2, 3]), [1, 0], ["OC"])
    assert out.counts["recovered"] == out.counts["competitive"] == 0
    out = look(np.array([2, 3]), [0, 0], [])
    assert out.complete_raw().size == 0
    assert out.counts["empty"] == 2


@pytest.mark.parametrize("name", [*rp.FIELDS, "mz", "w"])
def test_single_bit_acquisition_change_rejected(name):
    packed = synthetic()[2]
    packed[name].view(np.uint8).flat[-1] ^= 1
    with pytest.raises(ValueError, match="acquisition mismatch"):
        look(np.arange(4), [0, 0, 0, 1], ["O"], acquisitions=packed)


@pytest.mark.parametrize(
    "kw",
    [
        dict(epoch_sha="different"),
        dict(fold=0),
        dict(fold=True),
        dict(certified=False),
        dict(acquisitions=None),
    ],
)
def test_requires_certified_training_epoch_and_full_packed_evidence(kw):
    with pytest.raises(ValueError):
        look(np.array([0]), [1], ["CC"], **kw)


def test_reject_duplicate_scan_or_drawing_and_changed_peak_boundaries():
    with pytest.raises(ValueError, match="scan axis"):
        look(np.array([0, 0]), [1, 1], ["CC", "CO"])
    with pytest.raises(ValueError, match="duplicate retrieved drawing"):
        look(np.array([0]), [2], ["CO", "CO"])
    packed = synthetic()[2]
    packed["off"][1] = 1
    with pytest.raises(ValueError, match="acquisition mismatch"):
        look(np.arange(4), [0, 0, 0, 1], ["O"], acquisitions=packed)


def test_index_forbids_duplicate_score_and_nonphysical_precision():
    args = list(synthetic())
    args[-1] = args[-1].astype(float)
    with pytest.raises(ValueError, match="fit grid"):
        rp._index(*args)
    args = synthetic()
    args[-2][1] = 0
    with pytest.raises(ValueError, match="duplicate fit key"):
        rp._index(*args)
