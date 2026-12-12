"""All catalogue representatives of the fixed FIT compositions. Answers open separately."""

from __future__ import annotations

import io
import json
import mmap
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import catalogue_replay as replay
from scripts.discovery import fit_projection
from scripts.discovery import refit_catalogue as original
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import rel_bank_issue as issue
from scripts.discovery.refit_catalogue import _check as require

RECEIPT_SHA = "8c9c9b2bf0671d3cd00f4d33faadebdb494f4c7c538fabdd3f6c4558bec8b3d5"
ANSWER_SHA = "b9450e0de55831691140d308ee09ed456786ccac4f4a0d4b4c7beddee3e65ab9"
ROOT = issue.ROOT
ROWS = issue.ROWS
COMPARISONS = issue.COMPARISONS
WIDTH = stream.WIDTH


class Packed:
    """Logical FIT order over two monotone backing files, compatible with stream.PackedReader."""

    ndim = 2
    dtype = np.dtype(np.uint8)

    def __init__(self, off, base, shared, extra):
        widths = np.diff(off)
        reuse = base >= 0
        start = np.where(reuse, base, 0)
        remaining = widths[~reuse]
        start[~reuse] = remaining.cumsum() - remaining
        require(
            off[0] == 0
            and np.all(widths > 0)
            and np.all(base >= -1)
            and np.all(np.diff(base[reuse]) >= widths[reuse][:-1])
            and np.all((base + widths)[reuse] <= len(shared))
            and remaining.sum() == len(extra)
            and shared.shape[1:] == extra.shape[1:] == (WIDTH,)
            and shared.dtype == extra.dtype == self.dtype,
            "inconsistent feature ranges",
        )
        # Coalesce adjacent extents in each source once. Slicing a run can then
        # lend a read-only view directly to the pinned transfer buffer.
        first = np.r_[True, (reuse[1:] != reuse[:-1]) | (np.diff(start) != widths[:-1])]
        self._off = np.r_[off[:-1][first], off[-1]]
        self._delta = (start - off[:-1])[first]
        self._source = reuse[first]
        self._data = (extra, shared)
        self._read = 0
        self.shape = (int(off[-1]), WIDTH)
        self.nbytes = self.shape[0] * WIDTH

    def __len__(self):
        return self.shape[0]

    def _slice(self, a, b):
        if b <= a:
            return np.empty((0, WIDTH), self.dtype)
        k = int(self._off.searchsorted(a, side="right")) - 1
        if self._read >= 128 * 2**20:
            for x in self._data:
                if isinstance(x, np.memmap):
                    x._mmap.madvise(mmap.MADV_DONTNEED)
            self._read = 0
        self._read += (b - a) * WIDTH
        if b <= self._off[k + 1]:
            shift = self._delta[k]
            return self._data[int(self._source[k])][a + shift : b + shift]
        out = np.empty((b - a, WIDTH), self.dtype)
        pos = a
        while pos < b:
            end = min(b, self._off[k + 1])
            shift = self._delta[k]
            out[pos - a : end - a] = self._data[int(self._source[k])][pos + shift : end + shift]
            pos, k = end, k + 1
        return out

    def __getitem__(self, key):
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            if step == 1:
                return self._slice(a, b)
            key = np.arange(a, b, step)
        slots = np.asarray(key)
        require(slots.dtype.kind in "iu" and np.all((slots >= 0) & (slots < len(self))), "invalid bit slot")
        flat = slots.reshape(-1).astype(np.int64, copy=False)
        k = np.searchsorted(self._off, flat, side="right") - 1
        loc = flat + self._delta[k]
        out = np.empty((len(flat), WIDTH), dtype=self.dtype)
        for i, backing in enumerate(self._data):
            selected = self._source[k] == i
            out[selected] = backing[loc[selected]]
        return out.reshape(*slots.shape, WIDTH)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Bank:
    owners: np.ndarray
    group: np.ndarray
    formula: np.ndarray
    off: np.ndarray
    rep_start: np.ndarray
    bits: Packed
    sha256: str


def sids(bank, slots):
    """Absolute FIT slots to physical isomer-store rows. Preserve -1 for padding or missing."""
    x = np.asarray(slots)
    require(x.dtype.kind in "iu" and np.all((x >= -1) & (x < bank.off[-1])), "invalid physical address")
    x = x.astype(np.int64, copy=False)
    group = np.searchsorted(bank.off, x, side="right") - 1
    return np.where(x == -1, -1, x + bank.rep_start[group] - bank.off[group])


def _extra(path, proof):
    require(path.is_file() and not path.is_symlink(), "missing projection")
    with path.open("rb") as f:
        t = os.fstat(f.fileno())
        require(
            t.st_nlink == 1
            and not t.st_mode & 0o222
            and t.st_size == issue.EXTRA * WIDTH == proof["bytes"]
            and (t.st_dev, t.st_ino, t.st_mtime_ns, t.st_ctime_ns)
            == (proof["dev"], proof["ino"], proof["mtime"], proof["ctime"]),
            "changed projection identity",
        )
        values = np.memmap(f, dtype=np.uint8, mode="r", shape=(issue.EXTRA, WIDTH))
        values._mmap.madvise(mmap.MADV_SEQUENTIAL)
        return values


def open_bank(pin=RECEIPT_SHA):
    """Verify the declaration, logical rows and both physical files. Never open witness data."""
    require(
        pin == RECEIPT_SHA and ROOT.resolve() == Path.cwd() / ROOT and not ROOT.is_symlink(),
        "unknown composition release",
    )
    doc = json.loads(original._small(ROOT, "receipt.json", pin))
    require(
        doc["schema"] == "casmi.fit.compositions.v1"
        and doc["teacher"] == [0]
        and doc["fit"] == fit_projection.RECEIPT_SHA
        and doc["shared"] == replay.RECEIPT_SHA
        and doc["code"] == issue.sources()
        and issue.sha(Path(stream.__file__)) == replay.STREAM
        and doc["allow_promotion"] is doc["allow_evaluation"] is False,
        "changed composition policy",
    )
    raw = fit_projection._read(ROOT / "layout.npz", doc["assignments"], 1_913_906)
    arrays = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        for name in f:
            x = f[name]
            arrays[name] = np.frombuffer(x.tobytes(), x.dtype).reshape(x.shape)
    layout = stream.Layout(arrays["group"], arrays["off"])
    _, proof = replay._proof()
    shared = original._bits(replay.ROOT, proof, verify=False)
    extra = _extra(ROOT / "bits.u8", doc["bits"])
    bits = Packed(arrays["off"], arrays.pop("base"), shared, extra)
    bank = Bank(**arrays, bits=bits, sha256=pin)
    require(
        len(bank.owners) == len(bank.group) == 70_902
        and len(bank.formula) == len(bank.rep_start) == 18_957
        and bank.off[-1] == len(bits) == ROWS
        and layout.scores[-1] == COMPARISONS
        and fit_projection.data.sha(bank.owners) == fit_projection.OWNERS_SHA,
        "different FIT population",
    )
    return bank, layout


def answers(bank):
    """Post-issue only. Absolute FIT slots or -1 when the native representative is absent."""
    require(type(bank) is Bank and bank.sha256 == RECEIPT_SHA, "other bank")
    signed, _ = open_bank()
    for k in ("owners", "group", "formula", "off", "rep_start"):
        a, b = getattr(bank, k), getattr(signed, k)
        require(a.dtype == b.dtype and np.array_equal(a, b), "witness axes changed")
    root = ROOT / "target"
    require(not root.is_symlink(), "aliased targets")
    doc = json.loads(original._small(root, "receipt.json", ANSWER_SHA))
    require(
        doc["schema"] == "casmi.fit.compositions.witness.v1"
        and doc["teacher"] == [0]
        and doc["catalogue"] == RECEIPT_SHA
        and doc["stats"]["cold"] == 0
        and doc["allow_promotion"] is doc["allow_evaluation"] is False,
        "different target release",
    )
    raw = original._small(root, "slots.i64", doc["slots"])
    ids = original._answer_axis(raw, bank.group, bank.off)
    require(np.count_nonzero(ids >= 0) == doc["stats"]["found"] == 69_112, "changed hits")
    return ids
