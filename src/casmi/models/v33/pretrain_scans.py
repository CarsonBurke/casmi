"""The joint and detached builders must feed Forward the same MS2 observations."""

from __future__ import annotations

import fcntl
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from casmi.forward.serve_scorer import ServeScanRecord

PEAK_VIEWS = ("raw", "legacy-clean")


def bind_peak_view(directory: Path, view: str) -> None:
    """Prevent a resume or another shard writer from mixing two observation recipes."""
    if view not in PEAK_VIEWS:
        raise ValueError(f"Unknown pretrain peak view {view!r}")
    with (directory / ".pretrain_peak_view").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        existing = f.read().strip()
        if not existing:
            # Packs produced before this marker always preferred clean peaks.
            patterns = ("part-*.npz", "part-*.pt", "chunk_*.npz", "chunk_*.pt", "bags_shard_*.pt")
            prior = any(
                next(root.glob(pattern), None) is not None
                for root in (directory, directory / "train", directory / "val")
                for pattern in patterns
            )
            existing = "legacy-clean" if prior else view
            f.write(existing + "\n")
        if view != existing:
            raise ValueError(f"Pretrain peak view {view} conflicts with {existing} packs in {directory}")


def pretrain_scans(
    row: Mapping[str, Any], *, peak_view: str = "raw"
) -> Iterator[tuple[int, ServeScanRecord, np.ndarray, np.ndarray]]:
    """Yield original index, scoring scan, raw m/z and raw intensity for absence checks.

    Slate raw spectra already passed the serving sanitizer. The modified-cosine
    view strips the precursor and weak peaks. Reuse that view only for replay.
    """
    if peak_view not in PEAK_VIEWS:
        raise ValueError(f"Unknown pretrain peak view {peak_view!r}")
    clean = peak_view == "legacy-clean" and row.get("scan_clean_mzs") is not None
    raw_mz, raw_it = row["scan_raw_mzs"], row["scan_raw_ints"]
    fields = (
        raw_mz,
        raw_it,
        row["scan_clean_mzs"] if clean else raw_mz,
        row["scan_clean_ints"] if clean else raw_it,
        row["scan_precursor_mz"],
        row["scan_adduct"],
        row["scan_ce"],
        row["scan_instrument"],
    )
    for i, (rmz, rit, mz, it, pmz, adduct, energies, domain) in enumerate(zip(*fields, strict=True)):
        if pmz is None or not math.isfinite(float(pmz)) or float(pmz) <= 0:
            continue
        x = np.asarray(rmz, dtype=np.float64)
        y = np.asarray(rit, dtype=np.float32)
        ce = tuple(
            float(e) for e in (energies or ()) if e is not None and math.isfinite(float(e)) and float(e) > 0
        )
        scan = ServeScanRecord(
            mz=np.asarray(mz, dtype=np.float64) if clean else x,
            intensity=np.asarray(it, dtype=np.float32) if clean else y,
            precursor_mz=float(pmz),
            adduct=str(adduct or "[M+H]+"),
            ce=ce,
            domain=str(domain or "timstof"),
        )
        yield i, scan, x, y
