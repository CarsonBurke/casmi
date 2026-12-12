"""Bind the exact FIT reference universe to cache rows and independent scan provenance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import fit_projection, panel_allowlist, panel_nested, panel_spectra, rel_ions, rel_oof
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROUTES = "d86e28843d4639a606292461a260bc593f47f35d93eed466d4e0cb74429dd949"


def groups():
    owners, routes = rel_oof._axes(rel_oof._plan())
    require(data.sha(routes) == ROUTES, "wrong reference assignment")
    return owners, routes


def pairs(role):
    if role == "fit":
        return fit_projection.fit_rows()
    require(role == "receiver", "unknown query role")
    plan = panel_nested.Plan()
    require(plan.sha256 == data.PLAN, "wrong role plan")
    return plan.rows(0)


def metadata(role):
    records = pairs(role)
    frame = (
        pl.scan_parquet(panel_spectra.CORPUS / "meta.parquet")
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(records[:, 0]).implode()))
        .select("scan", "mol_id", "lib", "domain", "adduct", "mode", "precursor_mz", "n_peaks")
        .collect()
        .sort("scan")
    )
    scans, owners = (frame[k].to_numpy() for k in ("scan", "mol_id"))
    panel_allowlist.Allowlist().require_pairs(scans, owners, **panel_spectra.observed_sources())
    require(np.array_equal(records, np.column_stack([scans, owners])), "crossed approved scans")
    return frame.sort("mol_id", "scan")


@dataclass(frozen=True, eq=False)
class Raw:
    starts: np.ndarray
    pmz: np.ndarray
    negative: np.ndarray
    scans: np.ndarray
    offsets: np.ndarray
    mz: np.ndarray
    power: np.ndarray

    @classmethod
    def from_role(cls, role, owners):
        frame = metadata(role)
        scans = frame["scan"].to_numpy()
        unique, count = np.unique(frame["mol_id"].to_numpy(), return_counts=True)
        require(np.array_equal(unique, owners), "different role axes")
        mz, power, offsets = (
            panel_spectra._array(panel_spectra.CORPUS, k, d)
            for k, d in (("mz", "<f8"), ("intensity", "<f4"), ("peak_off", "<i8"))
        )
        require(
            np.array_equal(offsets[scans + 1] - offsets[scans], frame["n_peaks"].to_numpy()),
            "unaligned approved physical spans",
        )
        return cls(
            np.r_[0, count.cumsum()],
            frame["precursor_mz"].to_numpy(),
            (frame["mode"] == "negative").to_numpy(),
            scans,
            offsets,
            mz,
            power,
        )


def census():
    fit, routes = groups()
    refs = rel_ions.load_fit()
    require(np.array_equal(fit, refs.owners), "bad reference order")
    frame = metadata("fit")
    print(frame.group_by("lib").agg(pl.len(), pl.col("mol_id").n_unique()).sort("len", descending=True))
    for columns in [["mol_id"], ["mol_id", "mode"], ["mol_id", "adduct"]]:
        independent = frame.group_by(columns).agg(pl.col("lib").n_unique()).filter(pl.col("lib") > 1)
        print(columns, independent.height, independent["mol_id"].n_unique())
    print("routed", np.bincount(routes))
    for j in range(2):
        examples = refs.values
        cell = np.where(
            (examples[..., 1] > 1.6) & refs.valid,
            np.rint(examples[..., j] * 100).astype(np.int32) * (examples[..., 7].astype(np.int32)),
            np.iinfo(np.int32).max,
        )
        cell.sort(1)
        order = np.r_[np.ones((1, len(cell)), bool), np.diff(cell, axis=1).T].T.astype(bool)
        unique, counts = np.unique(cell[order & (cell < np.iinfo(np.int32).max)], return_counts=True)
        print(
            "channel",
            j,
            "bins",
            len(unique),
            "positions",
            counts.sum(),
            "self",
            counts @ counts,
            "common",
            sorted(zip(counts, unique, strict=True), reverse=True)[:10],
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        census()
    print(usage.process(), scope.report())
