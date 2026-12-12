"""Approved owner-local CSR observations. Subset by complete role pairs before fitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_spectra as physical

RELEASE = Path("data/tmp/refit_spectra_20261211/receipt.json")
RECEIPT_SHA = "1749ccdc3289b2d3fb28036f78e7ce365a465101e45be1805e0aa1fc659ef611"
WIDTH = 65536
MAX_TOKENS = 640
TYPES = dict(owners="<u4", owner_offsets="<i8", scan="<u4", indptr="<i8", indices="<i4", values="<f4")
FEATURES = Path(__file__).with_name("refit_spectra_features.py")


def _require(ok: bool, reason: str):
    if not ok:
        raise ValueError(reason)


def _header() -> dict:
    return dict(
        schema="casmi.train.sparse-spectra.v1",
        width=WIDTH,
        max_tokens=MAX_TOKENS,
        pairs_sha256=allowed.PAIRS_SHA,
        measurement_sha256=physical.RECEIPT_SHA,
        encoder_sha256=hashlib.sha256(FEATURES.read_bytes()).hexdigest(),
        allow_evaluation=False,
        allow_promotion=False,
    )


def _offsets(counts):
    return np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)]


@dataclass(frozen=True, slots=True, eq=False)
class Spectra:
    """Byte-backed, immutable public arrays with fresh headers on every access."""

    _owners: bytes
    _owner_offsets: bytes
    _scan: bytes
    _indptr: bytes
    _indices: bytes
    _values: bytes
    sha256: str
    width = WIDTH

    def __len__(self):
        return len(self._owners) // 4

    @property
    def owners(self):
        return np.frombuffer(self._owners, "<u4")

    @property
    def owner_offsets(self):
        return np.frombuffer(self._owner_offsets, "<i8")

    @property
    def scan(self):
        return np.frombuffer(self._scan, "<u4")

    @property
    def indptr(self):
        return np.frombuffer(self._indptr, "<i8")

    @property
    def indices(self):
        return np.frombuffer(self._indices, "<i4")

    @property
    def values(self):
        return np.frombuffer(self._values, "<f4")

    def row_ids(self, rows: np.ndarray) -> np.ndarray:
        """Validate sorted [physical scan, owner] roles, returning ascending owner positions."""
        _require(
            type(rows) is np.ndarray
            and rows.ndim == 2
            and rows.shape[1] == 2
            and len(rows)
            and rows.dtype.kind in "iu"
            and rows.min() >= 0
            and rows.max() <= 2**32 - 1
            and np.all(rows[1:, 0] > rows[:-1, 0]),
            "invalid physical role",
        )
        owners, counts = np.unique(rows[:, 1], return_counts=True)
        ids = np.searchsorted(self.owners, owners)
        _require(
            np.all(ids < len(self))
            and np.array_equal(self.owners[ids], owners)
            and np.array_equal(np.diff(self.owner_offsets)[ids], counts),
            "incomplete owner role",
        )
        selected = np.zeros(len(self), bool)
        selected[ids] = True
        scans = self.scan[np.repeat(selected, np.diff(self.owner_offsets))]
        order = np.argsort(scans, kind="stable")
        _require(
            np.array_equal(scans[order], rows[:, 0])
            and np.array_equal(np.repeat(owners, counts)[order], rows[:, 1]),
            "substituted physical pair",
        )
        return ids

    def for_fit(self, rows: np.ndarray) -> Spectra:
        """Project approved observations onto a declared fit or scoring role, without refitting weights."""
        ids = self.row_ids(rows)
        keep = np.zeros(len(self), bool)
        keep[ids] = True
        counts = np.diff(self.indptr)
        tokens = np.repeat(keep, counts)
        lengths = np.diff(self.owner_offsets)
        samples = np.repeat(keep, lengths)
        return Spectra(
            self.owners[ids].tobytes(),
            _offsets(lengths[ids]).tobytes(),
            self.scan[samples].tobytes(),
            _offsets(counts[ids]).tobytes(),
            self.indices[tokens].tobytes(),
            self.values[tokens].tobytes(),
            self.sha256,
        )


def _validate_csr(ptr, indices, values, count):
    _require(
        len(ptr) == count + 1
        and ptr[0] == 0
        and ptr[-1] == len(indices) == len(values)
        and np.all((np.diff(ptr) > 0) & (np.diff(ptr) <= MAX_TOKENS)),
        "invalid sparse row bounds",
    )
    for start in range(0, count, 4096):
        sub = ptr[start : min(start + 4096, count) + 1]
        ids = indices[sub[0] : sub[-1]]
        w = values[sub[0] : sub[-1]]
        inc = ids[1:] > ids[:-1]
        offsets = sub[:-1] - sub[0]
        inc[offsets[1:] - 1] = True
        _require(ids.min() >= 0 and ids.max() < WIDTH and inc.all(), "invalid spectral token")
        _require(
            np.all(w > 0) and np.all(np.abs(np.add.reduceat(w * w, offsets) - 1) < 1e-5),
            "invalid spectral weight",
        )


def _load(path: Path, expected: str) -> Spectra:
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, "changed sparse receipt")
    record = json.loads(raw)
    files = record.pop("files")
    _require(record == _header() and set(files) == set(TYPES), "changed spectral inputs")
    blobs = []
    for name in TYPES:
        data = (path.parent / name).read_bytes()
        _require(
            files[name] == dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)),
            "changed sparse data",
        )
        blobs.append(data)
    result = Spectra(*blobs, expected)
    _require(
        len(result) == allowed.OWNERS
        and len(result.scan) == allowed.SCANS
        and len(result.owner_offsets) == len(result) + 1
        and result.owner_offsets[0] == 0
        and result.owner_offsets[-1] == allowed.SCANS
        and np.all(np.diff(result.owner_offsets) > 0)
        and np.all(result.owners[1:] > result.owners[:-1]),
        "incomplete physical axes",
    )
    _require(len(result.row_ids(allowed.Allowlist().pairs)) == len(result), "incomplete training projection")
    _validate_csr(result.indptr, result.indices, result.values, len(result))
    return result


def load() -> Spectra:
    return _load(RELEASE, RECEIPT_SHA)
