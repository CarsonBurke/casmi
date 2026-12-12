from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def axis_digest(inventory):
    digest = hashlib.sha256()
    size = len(inventory.mass)
    for name, dtype, shape in (
        ("mass", "<f8", (size,)),
        ("formula", "<i2", (size, 16)),
        ("off", "<i8", (size + 1,)),
        ("reps", "<i4", (size,)),
    ):
        value = getattr(inventory, name)
        if value.shape != shape or not np.can_cast(value.dtype, dtype, casting="same_kind"):
            raise ValueError("incorrect catalogue layout")
        raw = np.ascontiguousarray(value, dtype)
        if not np.array_equal(value, raw):
            raise ValueError("lossy catalogue conversion")
        digest.update(raw)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class Density:
    counts: np.ndarray
    axis: str

    def __post_init__(self):
        n = self.counts
        if not (
            n.dtype == np.uint32
            and n.ndim == 2
            and n.shape[1] == 3
            and len(n) > 0
            and (n[:, 1] <= n[:, 0]).all()
            and (n[:, 2] <= n[:, 0]).all()
            and (n.sum(0) > 0).all()
            and len(self.axis) == 64
            and bytes.fromhex(self.axis).hex() == self.axis
        ):
            raise ValueError("invalid population summary")
        n.flags.writeable = False

    @property
    def totals(self):
        return self.counts.sum(0, dtype=np.int64)

    def dense(self):
        total = self.totals
        n, p, t = self.counts.T
        numerator = p * (total[0] / total[1]) + t * (total[0] / total[2])
        return np.log1p(numerator / np.maximum(n, 1))

    def offset(self, groups):
        return project(self.dense(), groups)

    def save(self, path):
        with Path(path).open("xb") as handle:
            np.savez_compressed(handle, counts=self.counts, axis=np.asarray(self.axis, dtype="S64"))


def project(values, groups):
    if not (
        values.ndim == 1
        and values.dtype == np.float64
        and groups.dtype.kind == "i"
        and (groups >= -1).all()
        and (groups < len(values)).all()
    ):
        raise ValueError("invalid formula addresses")
    return np.where(groups >= 0, values[groups], 0.0)


def load(path, expected_sha256, inventory):
    with Path(path).open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_sha256:
            raise ValueError("changed density table")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as f:
            if set(f.files) != {"axis", "counts"} or f["axis"].item().decode() != axis_digest(inventory):
                raise ValueError("different physical composition order")
            table = Density(f["counts"], f["axis"].item().decode())
    if len(table.counts) != len(inventory.mass) or (table.counts[:, 0] > inventory.reps).any():
        raise ValueError("different physical population")
    return table
