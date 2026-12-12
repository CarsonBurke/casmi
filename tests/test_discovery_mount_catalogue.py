"""Strict identity checks for the private catalogue preparation scripts."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import mount_catalogue_io as io_source
from scripts.discovery import mount_catalogue_kernels as kernels
from scripts.discovery import mount_catalogue_presence as presence
from scripts.discovery import mount_catalogue_run as runtime


def test_physical_and_compact_axes_reject_missing_duplicate_and_tail_rows():
    raw = np.array([1, 3, -1, 0, 2], np.int32)
    np.testing.assert_array_equal(io_source.invert.py_func(raw, 4), [3, 0, 4, 1])
    for bad in ([1, 1], [0, -1], [2, 3], [1, -2]):
        with pytest.raises(ValueError):
            io_source.invert.py_func(np.array(bad), 2)
    off = np.array([0, 5, 9, 11])
    rep = np.array([3, 1, 2])
    np.testing.assert_array_equal(io_source.prefixes.py_func(off, rep, 6), [0, 1, 2, 5, 9, 10])
    with pytest.raises(ValueError):
        io_source.prefixes.py_func(off, rep, 7)
    rep[1] = 5
    with pytest.raises(ValueError):
        io_source.prefixes.py_func(off, rep, 10)


def test_forward_stream_requires_every_original_byte(tmp_path):
    path = tmp_path / "object"
    path.write_bytes(b"abcdefgh")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with io_source.Forward(path, digest, 8) as f:
        assert f.take(5) == b"abcde" and f.take(3) == b"fgh"
    with pytest.raises(ValueError, match="incomplete"), io_source.Forward(path, digest, 8) as f:
        f.take(7)
    path.write_bytes(b"0bcdefgh")
    with pytest.raises(ValueError, match="incomplete"), io_source.Forward(path, digest, 8) as f:
        f.take(8)
    raw = io.BytesIO()
    np.save(raw, np.array([10, 3], dtype="<i4"))
    np.testing.assert_array_equal(io_source.array(raw.getvalue(), "<i4"), [10, 3])
    with pytest.raises(ValueError, match="wrong native"):
        io_source.array(raw.getvalue(), "<u4")


def test_signed_frame_little_endian_gaps_match_two_independent_csr_ranges():
    columns = np.array([0, 1, 7, 8, 63, 64, 255, 4095, 4096, 6143, 6144, 7167], np.uint16)
    idx = np.r_[columns, np.uint16(303)]
    off = np.array([0, len(columns), len(columns) + 1], np.int64)
    morgan = np.zeros((2, 32), np.uint64)
    morgan[0, -1] = np.uint64(1) << np.uint64(63)
    morgan[1, 0] = np.uint64(17)
    physical = np.array([1, 0, 0], np.int32)
    db = np.array([1_000_001, 0, 1_000_000], np.int32)
    reference = bytearray()
    for i, j in zip(physical, db, strict=True):
        row = j % io_source.SHARD
        bits = np.zeros(7168, np.uint8)
        bits[idx[off[row] : off[row + 1]]] = 1
        packed = np.r_[morgan[i].view(np.uint8), np.packbits(bits)]
        coords = np.flatnonzero(np.unpackbits(packed, bitorder="little"))
        for gap in np.diff(np.r_[-1, coords]):
            if gap >= 128:
                reference.extend([int(gap & 127) | 128, int(gap >> 7)])
            else:
                reference.append(int(gap))
        reference.append(0)
    args = morgan, physical, db, 0, off, idx, off, idx
    result = presence.encode(len(reference), *args)
    assert result.tobytes() == bytes(reference)
    with pytest.raises(ValueError):
        presence.encode(len(reference) - 1, *args)
    idx[1] = 0
    with pytest.raises(ValueError):
        presence.encode(len(reference), *args)


def test_preparation_targets_only_the_four_private_sources(tmp_path):
    for prefix in (Path("."), Path("datasets"), Path("datasets/marvintmb")):
        mount = tmp_path / str(len(prefix.parts))
        for i, name in enumerate(
            (
                "casmi-inverse-catalogue.json",
                "casmi-isomers.json",
                "casmi-isomers-index.json",
                "residual/mount.json",
            )
        ):
            file = mount / prefix / f"bundle{i}" / name
            file.parent.mkdir(parents=True)
            file.touch()
        assert len(io_source.find(mount)) == 4
        (mount / prefix / "bundle2/mount.json").touch()
        with pytest.raises(ValueError):
            io_source.find(mount)
    for role, expected in kernels.KERNELS.items():
        cfg = kernels.metadata(role)
        assert cfg["id"] == expected
        assert cfg["is_private"] and not cfg["enable_gpu"] and not cfg["enable_internet"]
        assert not cfg["competition_sources"] and not cfg["kernel_sources"]
        assert len(cfg["dataset_sources"]) == 4
        script, pins = kernels.render(role)
        compile(script, "prepare.py", "exec")
        assert all(name.encode() in script and pin.encode() in script for name, pin in pins.items())
    lengths = np.array([2, 1], np.uint16)
    with pytest.raises(ValueError, match="changed spelling"):
        runtime.compress_names(lengths, b"CCC", (1, 4, "wrong"))
