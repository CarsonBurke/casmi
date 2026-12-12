"""Bounded ion output for a reflinked synthesis store."""

from __future__ import annotations

import numpy as np
import polars as pl

ION_FIELDS = ("ion_mz", "ion_logp")


class IonWriter:
    """Update both registered layouts and their presence index in batch-sized writes."""

    def __init__(self, out):
        self.present = np.load(out / "present.npy", mmap_mode="r+")
        self.at = np.load(out / "c_at.npy", mmap_mode="r+")
        self.ok = np.load(out / "ok.npy", mmap_mode="r+")
        self.full = {name: np.load(out / f"{name}.npy", mmap_mode="r+") for name in ION_FIELDS}
        self.compact = {name: np.load(out / f"c_{name}.npy", mmap_mode="r+") for name in ION_FIELDS}
        self.written = self.absent = 0

    def append(self, rows, cond, mz, logp):
        slots = self.at[rows, cond]
        assert (slots >= 0).all() and self.present[rows, cond].all(), "a condition the source has no ions for"
        mz = np.asarray(mz, dtype=self.full["ion_mz"].dtype)
        logp = np.asarray(logp, dtype=self.full["ion_logp"].dtype)
        has = mz[:, 0] > 0
        for name, values in zip(ION_FIELDS, (mz, logp), strict=True):
            self.full[name][rows, cond] = values
            self.compact[name][slots[has]] = values[has]
        self.present[rows[~has], cond[~has]] = False
        self.at[rows[~has], cond[~has]] = -1
        self.ok[rows] &= self.present[rows].any(axis=1)
        self.written += int(has.sum())
        self.absent += int((~has).sum())
        return has

    def finish(self, failed):
        for target, fill in zip(self.full.values(), (0, -np.inf), strict=True):
            target[failed] = fill
        self.present[failed] = False
        self.at[failed] = -1
        self.ok[failed] = False
        for target in (*self.full.values(), *self.compact.values(), self.present, self.at, self.ok):
            target.flush()
        return {"conditions_written": self.written, "conditions_made_absent": self.absent,
                "rows_made_absent": len(failed)}


class IonSummary:
    """Keep per-condition scalars for the existing report and discard each batch's ion tensors."""

    def __init__(self, source, rows, conditions, ion_cosine, tolerance):
        self.rows = rows
        self.cosine = np.full((len(rows), conditions), np.nan)
        self.ion_count = np.zeros((len(rows), conditions), np.int16)
        self.mass = np.full((len(rows), conditions, 2), np.nan, np.float32)
        self.at = np.load(source / "c_at.npy", mmap_mode="r")
        self.mz = np.load(source / "c_ion_mz.npy", mmap_mode="r")
        self.lp = np.load(source / "c_ion_logp.npy", mmap_mode="r")
        self.ion_cosine = ion_cosine
        self.tolerance = tolerance

    def append(self, unit, cond, mz, lp):
        slots = self.at[self.rows[unit], cond]
        reference_mz = np.asarray(self.mz[slots], np.float64)
        reference_w = np.exp(np.asarray(self.lp[slots], np.float64))
        weights = np.exp(lp)
        self.cosine[unit, cond] = self.ion_cosine(
            mz, weights, reference_mz, np.where(reference_mz > 0, reference_w, 0.0), self.tolerance
        )
        self.ion_count[unit, cond] = (mz > 0).sum(axis=1)
        self.mass[unit, cond, 0] = weights[:, :8].sum(axis=1)
        self.mass[unit, cond, 1] = weights[:, :32].sum(axis=1)

    def table(self, state):
        columns = {"row": self.rows, "state": state, "written": (self.ion_count > 0).sum(axis=1).astype(np.uint32)}
        conditions, cosines = [], []
        for c in range(self.cosine.shape[1]):
            name, seen = f"cosine_{c}", f"seen_{c}"
            columns[name], columns[seen] = self.cosine[:, c], np.isfinite(self.mass[:, c, 0])
            cosines.append(pl.when(pl.col(seen)).then(pl.col(name)))
            conditions.append(pl.when(pl.col(seen)).then(pl.lit(c, dtype=pl.Int64)))
        return pl.DataFrame(columns).with_columns(
            pl.concat_list(conditions).list.drop_nulls().alias("cond"),
            pl.concat_list(cosines).list.drop_nulls().alias("cos"),
        ).select("row", "state", "cond", "cos", "written").with_columns(
            pl.when(pl.col("cond").list.len() > 0).then(pl.col(name)).alias(name)
            for name in ("cond", "cos", "written")
        )
