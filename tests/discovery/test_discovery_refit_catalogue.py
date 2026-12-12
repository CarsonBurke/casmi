"""Synthetic tests of the authorized catalogue bridge and separate witness ledger."""

from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import refit_catalogue as c
from scripts.discovery import refit_catalogue_build as issue


def layout():
    return dict(
        owners=np.array([5, 7, 9], "<u4"),
        group=np.array([1, 0, 1]),
        off=np.array([0, 2, 5]),
        formula=np.array([[2, 4], [2, 6]], "<i2"),
        rep_start=np.array([1, 6]),
    )


def test_all_physical_addresses_and_identity_prefix():
    layout_axes = layout()
    np.testing.assert_array_equal(issue.addresses(layout_axes, 0, 5), [1, 2, 6, 7, 8])
    np.testing.assert_array_equal(issue.addresses(layout_axes, 1, 4), [2, 6, 7])
    for a, b in [(-1, 4), (0, 6), (3, 3)]:
        with pytest.raises(ValueError):
            issue.addresses(layout_axes, a, b)


def test_label_independent_competition_and_unavailable_answer():
    layout_axes = layout()
    skel = np.array([0, 10, 11, 0, 0, 0, 11, 11, 12])
    wanted = np.array([11, 10, 16])
    fixed = issue.addresses(layout_axes, 0, 5)
    possible = issue._possible(layout_axes, wanted, skel)
    np.testing.assert_array_equal(possible, [0, 2, 3])
    target = np.array([b"B", b"A", b"Z"])
    keys = np.array([b"A", b"A", b"B"])
    truth, unknown = issue._lookup(layout_axes, possible, keys, wanted, skel, target)
    np.testing.assert_array_equal(truth, [3, 0, -1])
    assert not unknown.any()
    keys[0] = b""
    _, unknown = issue._lookup(layout_axes, possible, keys, wanted, skel, target)
    np.testing.assert_array_equal(unknown, [False, True, False])
    keys[2] = b"A"
    with pytest.raises(ValueError, match="two metric"):
        issue._lookup(layout_axes, possible, keys, wanted, skel, target)
    np.testing.assert_array_equal(fixed, issue.addresses(layout_axes, 0, 5))


@pytest.mark.parametrize("truth", [[2, 0, 2], [0, 1, 3], [-2, 1, 3], [2, 1, 5], [2, 1]])
def test_wrong_formula_or_repeated_target_rejected(truth):
    layout_axes = layout()
    with pytest.raises(ValueError, match="address"):
        c._answer_axis(np.array(truth, "<i8").tobytes(), layout_axes["group"], layout_axes["off"])


def test_packed_bit_order_and_sparse_checks():
    out = np.zeros((2, 1152), np.uint8)
    row = np.array([1, 0])
    slot = np.array([0, 1])
    idx = np.array([0, 7, 8, 4095, 4096, 6144, 7167, 1, 3], np.uint16)
    off = np.array([0, 7, 9])
    assert issue._wide(row, slot, off, idx, out)
    for a, b in zip((0, 1), (1, 0), strict=True):
        np.testing.assert_array_equal(np.flatnonzero(np.unpackbits(out[a, 256:])), idx[off[b] : off[b + 1]])
    idx[1] = idx[0]
    assert not issue._wide(row, slot, off, idx, out)
    idx[1] = 7
    idx[6] = 7168
    assert not issue._wide(row, slot, off, idx, out)


def test_certificate_binds_files_and_answer_in_separate_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("catalogue")
    root.mkdir()
    layout_axes = layout()
    monkeypatch.setattr(c, "ROWS", 5)
    monkeypatch.setattr(c, "SHAPES", {k: (v.dtype.str, v.shape) for k, v in layout_axes.items()})
    monkeypatch.setattr(c, "ROOT", root)
    bits = root / "bits.u8"
    bits.write_bytes(bytes(5 * 1152))
    bits.chmod(0o400)
    st = bits.stat()
    np.savez(root / "layout.npz", **layout_axes)
    h = dict(
        schema="casmi.discovery.refit-catalogue.v1",
        plan=c.refit_structure.PLAN,
        structure=c.refit_structure.RECEIPT_SHA,
        fold=0,
        channels=list(c.refit_structure.CHANNELS),
        dimensions=[5, 1152],
        catalogue=c.MANIFEST,
        isomer_meta=c.META,
        allow_evaluation=False,
        allow_promotion=False,
        assignments=issue.sha(root / "layout.npz"),
    )
    proof = dict(
        sha256=issue.sha(bits),
        dev=st.st_dev,
        ino=st.st_ino,
        bytes=st.st_size,
        mtime=st.st_mtime_ns,
        ctime=st.st_ctime_ns,
    )
    pin = issue._record(root / "receipt.json", dict(header=h, bits=proof))
    monkeypatch.setattr(c, "RECEIPT_SHA", pin)
    bank = c.load(verify_bits=True)
    assert not bank.bits.flags.writeable and not bank.group.flags.writeable
    # The scoring bank opened before the answer files existed.
    np.array([3, 1, -1], "<i8").tofile(root / "answers.i64le")
    ans = issue._record(
        root / "answers.json",
        dict(
            schema="casmi.discovery.refit-catalogue-answers.v1",
            catalogue=pin,
            targets=c.panel_targets.RECEIPT_SHA,
            addresses=issue.sha(root / "answers.i64le"),
            stats=dict(found=2, cold=0, unresolved=0, empty=0, direct_mismatch=0),
            allow_promotion=False,
            allow_evaluation=False,
        ),
    )
    monkeypatch.setattr(c, "ANSWER_SHA", ans)
    np.testing.assert_array_equal(c.answers(bank), [3, 1, -1])
    (root / "answers.i64le").write_bytes(bytes(24))
    with pytest.raises(ValueError, match="untrusted"):
        c.answers(bank)
    bits.chmod(0o600)
    with pytest.raises(ValueError, match="identity"):
        c.load()
