"""TRAIN fold 0 full indexed formula bank. Answer addresses use a separate receipt.

Ordinal of slot i in compact group j = rep_start[j] + i - off[j]. All four packed
channels are identical to refit_structure. No standard DB identifier is a metric label.
"""

from __future__ import annotations

import hashlib
import io
import json
import mmap
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import panel_targets, refit_structure

ROOT = Path("data/tmp/discovery_refit_catalogue_20261211")
RECEIPT_SHA = "7ba25b150e2454d89ab73dd2e59dd47599ba664841ff5b32e6f7bdb547cda902"
ANSWER_SHA = "cf03152a364fac889385868ccc0f493c0b887d0c09270ec03909b8f99b3c30c8"
MANIFEST = "d52f708b7f562da9de26d5d2a0f50ed1a4183703885c8ce2c4db1604706a50a4"
META = "4fce4598eb36d6a50d0ff0c5a337b0037cee927c6bac362c213f5e3c767b7503"
SHAPES = {
    "owners": ("<u4", (18038,)),
    "group": ("<i8", (18038,)),
    "formula": ("<i2", (8352, 16)),
    "off": ("<i8", (8353,)),
    "rep_start": ("<i8", (8352,)),
}
ROWS = 20785817


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _small(root, name, sha):
    path = root / name
    _check(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1, "alias in catalogue")
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    _check(len(data) <= 1024 * 1024 and hashlib.sha256(data).hexdigest() == sha, "untrusted catalogue bytes")
    return data


def _header(root, pin):
    _check(root.resolve() == Path.cwd() / root and not root.is_symlink(), "noncanonical catalogue")
    doc = json.loads(_small(root, "receipt.json", pin))
    h = doc["header"]
    _check(
        h["schema"] == "casmi.discovery.refit-catalogue.v1"
        and h["plan"] == refit_structure.PLAN
        and h["structure"] == refit_structure.RECEIPT_SHA
        and h["fold"] == 0
        and h["catalogue"] == MANIFEST
        and h["isomer_meta"] == META
        and h["channels"] == list(refit_structure.CHANNELS)
        and h["dimensions"] == [ROWS, 1152]
        and h["allow_promotion"] is h["allow_evaluation"] is False,
        "invalid catalogue declaration",
    )
    return doc


def _layout(root, doc):
    body = _small(root, "layout.npz", doc["header"]["assignments"])
    with np.load(io.BytesIO(body), allow_pickle=False) as data:
        _check(len(data.files) == len(SHAPES) and set(data.files) == set(SHAPES), "unknown layout")
        arrays = {}
        for name, (dtype, shape) in SHAPES.items():
            values = data[name]
            _check(values.shape == shape and values.dtype == np.dtype(dtype), "invalid catalogue axis")
            arrays[name] = np.frombuffer(values.tobytes(), dtype).reshape(shape)
    _validate(**arrays)
    return arrays


def _validate(owners, group, formula, off, rep_start):
    _check(
        len(owners) == len(group)
        and len(off) == len(rep_start) + 1 == len(formula) + 1
        and (owners[1:] > owners[:-1]).all()
        and np.array_equal(np.unique(group), np.arange(len(formula)))
        and (formula >= 0).all()
        and (formula.sum(1) > 0).all()
        and len(np.unique(formula, axis=0)) == len(formula)
        and off[0] == 0
        and off[-1] == ROWS
        and (np.diff(off) > 0).all()
        and (rep_start >= 0).all()
        and (rep_start + np.diff(off) <= 90821723).all()
        and (np.diff(rep_start) >= np.diff(off)[:-1]).all(),
        "damaged catalogue layout",
    )


def _bits(root, doc, verify):
    path = root / "bits.u8"
    proof = doc["bits"]
    _check(path.is_file() and not path.is_symlink(), "missing or aliased catalogue bit table")
    with path.open("rb") as f:
        t = os.fstat(f.fileno())
        _check(
            t.st_nlink == 1
            and not t.st_mode & 0o222
            and t.st_size == ROWS * 1152 == proof["bytes"]
            and (t.st_dev, t.st_ino, t.st_mtime_ns, t.st_ctime_ns)
            == (proof["dev"], proof["ino"], proof["mtime"], proof["ctime"]),
            "changed catalogue payload identity",
        )
        if verify:
            _check(
                hashlib.file_digest(f, "sha256").hexdigest() == proof["sha256"], "bad catalogue bit digest"
            )
        view = np.memmap(f, dtype=np.uint8, mode="r", shape=(ROWS, 1152))
        view._mmap.madvise(mmap.MADV_SEQUENTIAL)
        return view


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Catalogue:
    owners: np.ndarray
    group: np.ndarray
    formula: np.ndarray
    off: np.ndarray
    rep_start: np.ndarray
    bits: np.memmap
    sha256: str


def load(*, verify_bits=False) -> Catalogue:
    """CPU issuer verified the bit hash. Recheck the inode and nanosecond identity at every open."""
    doc = _header(ROOT, RECEIPT_SHA)
    return Catalogue(**_layout(ROOT, doc), bits=_bits(ROOT, doc, verify_bits), sha256=RECEIPT_SHA)


def _answer_axis(raw, group, off):
    ids = np.frombuffer(raw, "<i8")
    _check(
        ids.shape == group.shape
        and ((ids == -1) | ((ids >= off[group]) & (ids < off[group + 1]))).all()
        and np.unique(ids[ids >= 0]).size == np.count_nonzero(ids >= 0),
        "bad target address",
    )
    return ids


def answers(bank: Catalogue) -> np.ndarray:
    """For post-issue evaluation only. Absolute flat slots, −1 for catalogue misses."""
    _check(type(bank) is Catalogue and bank.sha256 == RECEIPT_SHA, "wrong catalogue")
    original = _layout(ROOT, _header(ROOT, RECEIPT_SHA))
    for name, axis in original.items():
        view = getattr(bank, name)
        _check(view.dtype == axis.dtype and np.array_equal(axis, view), "wrong answer alignment")
    doc = json.loads(_small(ROOT, "answers.json", ANSWER_SHA))
    stats = doc["stats"]
    _check(
        doc["schema"] == "casmi.discovery.refit-catalogue-answers.v1"
        and doc["catalogue"] == RECEIPT_SHA
        and doc["targets"] == panel_targets.RECEIPT_SHA
        and doc["allow_promotion"] is doc["allow_evaluation"] is False
        and stats["cold"] == stats["unresolved"] == stats["empty"] == stats["direct_mismatch"] == 0,
        "unresolved catalogue answers",
    )
    result = _answer_axis(_small(ROOT, "answers.i64le", doc["addresses"]), bank.group, bank.off)
    _check(np.count_nonzero(result >= 0) == stats["found"], "target count changed")
    return result
