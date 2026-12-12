"""Read the fixed prospective training allowlist and check observed acquisition pairs.

One instance keeps a verified immutable snapshot. Call require_pairs at each
physical input boundary, before changing identifiers, merging or filtering.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("data/tmp/panel_allowlist_20261211")
PAIRS = "scan_owner.u32le"
RECEIPT = "receipt.json"
LOCK = "c4e4461e2967f5fac5afda3fe67c7ca5ccffc7c67949d226a3b807f51c4c433b"
METADATA_SHA = "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790"
STRUCTURES_SHA = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
PAIRS_SHA = "2f308faabe0d2b7953f7b30b4463f1a4023274d76c2e3963006e40c16f2681c5"
SCANS = 530024
OWNERS = 88940


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _receipt() -> bytes:
    spec = {
        "schema": "casmi.board.train-pairs.v1",
        "plan_sha256": LOCK,
        "metadata": {"path": "data/corpus/spectra_store/meta.parquet", "sha256": METADATA_SHA},
        "structures": {"path": "data/library_open_v2/structures.parquet", "sha256": STRUCTURES_SHA},
        "train": {
            "file": PAIRS,
            "sha256": PAIRS_SHA,
            "bytes": SCANS * 8,
            "scans": SCANS,
            "owners": OWNERS,
            "columns": ["scan", "mol_id"],
            "encoding": "row-major little-endian uint32 sorted by scan",
        },
        "allow_evaluation": False,
        "allow_promotion": False,
    }
    return (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode()


def _read(root: Path) -> np.ndarray:
    # Verify the same bytes we return. Do not accept a digest supplied by the directory.
    _require(not root.is_symlink() and {p.name for p in root.iterdir()} == {PAIRS, RECEIPT}, "wrong package")
    for name in (PAIRS, RECEIPT):
        _require(not (root / name).is_symlink() and (root / name).is_file(), "unexpected file")
    expected = _receipt()
    with (root / RECEIPT).open("rb") as f:
        _require(f.read(len(expected) + 1) == expected, "changed training receipt")
    with (root / PAIRS).open("rb") as f:
        raw = f.read(SCANS * 8 + 1)
    _require(len(raw) == SCANS * 8 and hashlib.sha256(raw).hexdigest() == PAIRS_SHA, "changed training rows")
    rows = np.frombuffer(raw, dtype="<u4").reshape(SCANS, 2)
    _require(np.all(rows[1:, 0] > rows[:-1, 0]), "unordered or repeated scan")
    _require(len(np.unique(rows[:, 1])) == OWNERS, "changed owner roster")
    return rows


class Allowlist:
    def __init__(self):
        self._rows = _read(ROOT)

    @property
    def pairs(self) -> np.ndarray:
        """Read-only two-column [scan, mol_id] in the signed physical namespaces."""
        return self._rows.view()

    def require_pairs(
        self, scans: np.ndarray, mol_ids: np.ndarray, *, metadata_sha256: str, structures_sha256: str
    ) -> None:
        """Reject the whole batch on a mismatched source, recording or owner.

        Repeated use of a valid recording is permitted. A subset cannot be
        enlarged by looking up other scans from the same owner.
        """
        _require(
            type(metadata_sha256) is str
            and type(structures_sha256) is str
            and (metadata_sha256, structures_sha256) == (METADATA_SHA, STRUCTURES_SHA),
            "wrong namespace",
        )
        for ids in (scans, mol_ids):
            _require(
                type(ids) is np.ndarray
                and ids.ndim == 1
                and ids.size
                and ids.dtype.kind in "iu"
                and ids.min() >= 0
                and ids.max() <= np.iinfo(np.uint32).max,
                "expected nonempty unsigned-range integer vector",
            )
        _require(scans.shape == mol_ids.shape, "unaligned physical identities")
        positions = np.searchsorted(self._rows[:, 0], scans.astype("<u4", copy=False))
        _require(
            np.all(positions < len(self._rows))
            and np.array_equal(self._rows[positions, 0], scans)
            and np.array_equal(self._rows[positions, 1], mol_ids),
            "unauthorized scan or owner",
        )


if __name__ == "__main__":
    from casmi import usage

    Allowlist()
    print(
        json.dumps(
            dict(
                receipt_sha256=hashlib.sha256(_receipt()).hexdigest(),
                scans=SCANS,
                owners=OWNERS,
                process=usage.process(),
            )
        )
    )
