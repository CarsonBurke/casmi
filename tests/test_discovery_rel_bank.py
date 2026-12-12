"""Composition indexing, direct transport and separate exact FIT addresses."""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import rel_bank as bank
from scripts.discovery import rel_bank_io as transfer
from scripts.discovery import rel_bank_issue as issue
from scripts.discovery import rel_bank_witness as witness


def arrays():
    # Shared formula 1 begins after an unrelated formula. Formula 2 is
    # contiguous in physical bytes. Formula 4 follows a hole in the old bank.
    native = np.array([2, 3, 2, 1, 3, 4])
    off = np.r_[0, native.cumsum()]
    base = np.array([-1, 2, 5, -1, 10, -1])

    def matrix(rows):
        return np.broadcast_to(np.array(rows, dtype=np.uint8)[:, None], (len(rows), bank.WIDTH)).copy()

    shared = matrix([91, 92, 2, 3, 4, 5, 6, 93, 94, 95, 8, 9, 10])
    extra = matrix([0, 1, 7, 11, 12, 13, 14])
    return (off, base, shared, extra), matrix(range(15))


def test_all_partial_intervals():
    args, dense = arrays()
    x = bank.Packed(*args)
    assert len(x) == len(dense) and x.nbytes == dense.nbytes and x.shape == dense.shape
    assert len(x._delta) == 5  # The two neighboring shared ranges are coalesced.
    with ExitStack() as stack:
        readers = [stack.enter_context(transfer.PackedReader(a)) for a in x._data]
        for a in range(len(dense) + 1):
            for z in range(a, len(dense) + 1):
                expected = dense[a:z]
                dest = np.empty_like(expected)
                transfer.direct(x, readers, a, dest)
                np.testing.assert_array_equal(dest, expected)
                np.testing.assert_array_equal(x[a:z], expected)


def test_sparse_unsorted_gather_with_multiplicity():
    args, dense = arrays()
    packed = bank.Packed(*args)
    ids = np.array([[14, 8, 8], [1, 5, 6]])
    np.testing.assert_array_equal(packed[ids], dense[ids])
    np.testing.assert_array_equal(packed[3], dense[3])
    np.testing.assert_array_equal(packed[::-2], dense[::-2])
    assert packed[np.empty((3, 0), dtype="i8")].shape == (3, 0, bank.WIDTH)


@pytest.mark.parametrize("key", [-1, 15, [1.0, 2.0], True])
def test_bad_gather_rejected(key):
    packed = bank.Packed(*arrays()[0])
    with pytest.raises(ValueError, match="invalid bit slot"):
        packed[key]


@pytest.mark.parametrize("which", ["overlap", "empty", "too few", "invalid source", "bad padding"])
def test_range_validation(which):
    (off, base, shared, extra), _ = arrays()
    if which == "overlap":
        base[2] -= 1
    elif which == "empty":
        off[1] = 0
    elif which == "too few":
        extra = extra[:-1]
    elif which == "invalid source":
        base[4] += 1
    elif which == "bad padding":
        base[-1] = -2
    with pytest.raises(ValueError, match="feature ranges"):
        bank.Packed(off, base, shared, extra)


def test_signed_physical_translation_and_misses():
    b = SimpleNamespace(off=np.array([0, 2, 7]), rep_start=np.array([14, 20]))
    ids = np.array([[0, 1, 2], [6, -1, 2]], dtype=np.int32)
    np.testing.assert_array_equal(bank.sids(b, ids), [[14, 15, 20], [24, -1, 20]])
    for bad in (-2, 7, 2.5):
        with pytest.raises(ValueError):
            bank.sids(b, bad)


def test_partition_requires_matching_formula_and_native_size():
    physical = dict(
        rep_start=np.array([10, 20, 30]), off=np.array([0, 4, 6, 14]), formula=np.array([4, 2, 1])
    )
    shared = dict(rep_start=np.array([4, 10, 30]), off=np.array([0, 2, 6, 14]), formula=np.array([5, 4, 1]))
    base, extra = issue.partition(physical, shared)
    np.testing.assert_array_equal(base, [2, -1, 6])
    np.testing.assert_array_equal(extra["rep_start"], [20])
    np.testing.assert_array_equal(extra["off"], [0, 2])
    for field in ("formula", "off"):
        bad = {k: v.copy() for k, v in shared.items()}
        bad[field][-1] += 1
        with pytest.raises(ValueError, match="shared representative"):
            issue.partition(physical, bad)


def test_lexicographic_exclusion_proof_is_independent_of_physical_order():
    physical = dict(
        formula=np.array([[2, 3], [1, 1], [1, 2]]), off=np.array([0, 4, 7, 9]), group=np.array([1, 2, 0, 0])
    )
    # Old order 1, 2, 0 with widths 3, 2, 4.
    slots = np.array([6, -1, 0, 3])
    np.testing.assert_array_equal(witness.exclusions(physical, slots), [2, 5, 8])


def test_descriptor_checks_identity_even_for_identical_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(issue, "EXTRA", 2)
    payload = bytes(2 * bank.WIDTH)
    path = tmp_path / "bits"
    path.write_bytes(payload)
    path.chmod(0o400)
    t = path.stat()
    proof = dict(dev=t.st_dev, ino=t.st_ino, bytes=t.st_size, ctime=t.st_ctime_ns, mtime=t.st_mtime_ns)
    mapped = bank._extra(path, proof)
    with path.open("rb") as f:
        transfer._verify(f, proof)
    path.rename(tmp_path / "held")
    path.write_bytes(payload)
    path.chmod(0o400)
    with pytest.raises(ValueError, match="projection identity"):
        bank._extra(path, proof)
    with transfer.PackedReader(mapped) as reader, pytest.raises(ValueError, match="projection descriptor"):
        transfer._verify(reader.file, proof)


def test_skeleton_group_all_members_and_key_join():
    from scripts.discovery.rel_bank_keys import ambiguous, repeated

    skel = np.array([9, 0, 9, 0, 0, 8, 9, 5], dtype=np.uint64)
    ids = np.array([[1, 3, 5, 7, 4, -1], [0, 2, -1, -1, -1, -1], [-1] * 6])
    a, b = ambiguous(ids, skel)
    np.testing.assert_array_equal(a, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(b, [1, 3, 4, 0, 2])
    assert repeated(a, np.array([b"B", b"C", b"B", b"C", b"B"])) == 1
    assert repeated(a, np.array([b"B", b"C", b"D", b"C", b"B"])) == 0
    with pytest.raises(ValueError, match="unknown key"):
        repeated(a, np.array([b"B", b"", b"D", b"C", b"B"]))
    with pytest.raises(ValueError, match="padding"):
        ambiguous(np.array([[0, -1, 2]]), skel)


def test_all_small_skeleton_equivalence_classes():
    from itertools import product

    from scripts.discovery.rel_bank_keys import ambiguous

    input_ids = np.arange(5)
    for skels in product(range(3), repeat=5):
        s = np.array(skels, dtype=np.uint64)
        a, b = ambiguous(np.r_[input_ids, -1, -1][None, :], s)
        expected = sorted(i for i in input_ids if skels.count(skels[i]) >= 2)
        assert sorted(b.tolist()) == expected and not a.any()
