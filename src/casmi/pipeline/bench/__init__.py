"""Fixed-roster candidate scoring with shared graph and acquisition stores."""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from casmi.receipt import file_digest
from casmi.structure.graph import graph_cache

if TYPE_CHECKING:
    from casmi.molgraph import GraphStore

INCUMBENTS = ("stage1", "stage2", "q", "stage2_q", "release")
VERSION = 2
READ_CACHE = "read_cache_v2"
RELEASE = Path("tmp/toys_20261119/astra/challenge_f0_placement/policy/release_order.parquet")
RELEASE_SHA256 = "0414d1ce6eab986844d749c845f46f785d21e596adb9f90254839df5169bcb79"
# A query whose richest spectrum keeps at most this many peaks after the library search's cleaning carries almost no
# structure evidence (npchem's replicate read: such records match anything). Reported as its own stratum, never dropped.
SINGLE_PEAK = 1


def peak_strata(cleaned_peaks: np.ndarray) -> np.ndarray:
    """Per query, "single" when its richest cleaned spectrum (`Bench.cleaned_peaks`) has at most SINGLE_PEAK peaks,
    else "multi"."""
    return np.where(np.asarray(cleaned_peaks) <= SINGLE_PEAK, "single", "multi")


def require_release(binding: dict) -> None:
    if binding.get("sha256") != RELEASE_SHA256:
        raise ValueError("the issued .510 archive differs from the frozen benchmark reference")


@dataclass(frozen=True)
class Query:
    """Inputs for one scorer call. Row indexes address the split's contiguous candidate arrays."""

    query_id: str
    formula: str | None
    candidates: dict[str, np.ndarray]
    scans: pl.DataFrame
    peaks: tuple[tuple[np.ndarray, np.ndarray], ...]


class Bench:
    """Open an immutable train or development split. Candidate columns and raw peaks are read-only maps."""

    def __init__(self, path: Path, data: Path):
        self.path = path
        self.data = data
        binding_path = path.parent / "binding.json"
        packed = json.loads(binding_path.read_text())
        require_release(packed["inputs"].get(str(RELEASE), {}))
        self.manifest = json.loads((path / "binding.json").read_text())
        if self.manifest["version"] != VERSION:
            raise ValueError("unrecognized bench format")
        self.incumbents = tuple(self.manifest.get("incumbents", INCUMBENTS))
        self.roster_scope = self.manifest.get("roster_scope", "archived_shortlist")
        self.rosters = tuple(self.manifest.get("rosters", ("predicted", "all", "truth")))
        query_file = path / "queries.parquet"
        self.np_membership = None
        historical_v3 = False
        canonical = data / "bench/v3/binding.json"
        if path.name == "dev" and canonical.is_file():
            canonical_digest = file_digest(canonical)
            historical_v3 = canonical_digest in (file_digest(binding_path), packed["inputs"].get("base"))
        if historical_v3 and file_digest(query_file) != packed["dev"]["outputs"][query_file.name]:
            raise ValueError("NP membership requires the signed historical query metadata")
        self.queries = pl.read_parquet(query_file)
        if historical_v3:
            from casmi.bench.membership import read

            members, self.np_membership = read(data, self.queries)
            self.queries = self.queries.with_columns(members)
        self.scan_meta = pl.read_parquet(path / "scans.parquet")
        self.formulas = pl.read_parquet(path / "formulas.parquet")["formula"].to_numpy()
        self.query_off = self._array("query_off")
        self.scan_off = self._array("scan_off")
        raw = path.parent / "peaks"
        self.peak_off = np.load(raw / "peak_off.npy", mmap_mode="r")
        self.mz = np.asarray(np.load(raw / "mz.npy", mmap_mode="r"))
        self.intensity = np.asarray(np.load(raw / "intensity.npy", mmap_mode="r"))
        self.rows = {name: np.asarray(self._array(name)) for name in self.manifest["columns"]}
        n = self.manifest["queries"]
        if len(self.queries) != n or self.query_off.shape != (n + 1,) or self.scan_off.shape != (n + 1,):
            raise ValueError("pack query indexes do not match the declared population")
        if (self.query_off[-1] != self.manifest["rows"] or self.scan_off[-1] != len(self.scan_meta)
                or any(a.shape != (self.query_off[-1],) for a in self.rows.values())):
            raise ValueError("pack row columns do not match the CSR indexes")
        if self.peak_off[-1] != len(self.mz) or self.mz.shape != self.intensity.shape:
            raise ValueError("pack raw peak columns have inconsistent lengths")
        cache = path.parent / READ_CACHE
        self.read_cache = None
        if (cache / "binding.json").exists():
            saved = json.loads((cache / "binding.json").read_text())
            if saved["pack"] != file_digest(binding_path):
                raise ValueError("the scorer read cache belongs to a different bench")
            self.read_cache = cache

    def _array(self, name: str) -> np.ndarray:
        return np.load(self.path / f"{name}.npy", mmap_mode="r")

    def graphs(self) -> dict[str, np.ndarray]:
        """Shared graph CSR columns, addressed by nonnegative `sid` or `score_sid`."""
        store = graph_cache(self.data / "cache")
        if store.generation() != self.manifest["graph_generation"]:
            raise ValueError("the graph-store ordinals in this bench refer to a different generation")
        return store.columns()

    def legacy_graphs(self) -> GraphStore:
        """Inverse graph byte records for nonnegative `molgraph_row` pointers in a full pool."""
        from casmi.molgraph import GraphStore
        from casmi.molgraph import graph_cache as inverse_graph_cache

        store = inverse_graph_cache(self.data / "cache")
        generation = self.manifest.get("molgraph_generation")
        if generation is None or store.generation() != generation:
            raise ValueError("the bench has no pointers into this inverse graph-store generation")
        return GraphStore.cached(store)

    def row_mask(self, roster: str) -> np.ndarray:
        if roster not in self.rosters:
            raise ValueError(f"roster {roster!r} is not available for {self.roster_scope}")
        if roster == "all":
            return self.rows["key"] != b""
        if roster == "predicted":
            return self.rows["predicted_formula"] & (self.rows["key"] != b"")
        if roster == "truth":
            return self.rows["truth_formula"] & (self.rows["key"] != b"")
        raise ValueError(f"unknown roster {roster}")

    def training_mask(self, role: str = "fit", excluded_libs: Collection[str] = ()) -> np.ndarray:
        """Query mask for a training role, optionally withholding every bag with a named acquisition source."""
        if self.path.name != "train":
            raise ValueError("training roles are defined only on the training split")
        keep = self.queries["panel"].to_numpy() == role
        if excluded_libs:
            group = np.repeat(np.arange(len(self.queries)), np.diff(self.scan_off))
            excluded = self.scan_meta["lib"].is_in(list(excluded_libs)).to_numpy()
            keep &= np.bincount(group[excluded], minlength=len(keep)) == 0
        return keep

    def cleaned_peaks(self) -> np.ndarray:
        """Per query, the most peaks any of its spectra keeps after the library search's cleaning
        (`casmi.analogs._clean`: centroided, 1% noise floor, below precursor - 1.6); 0 for a query without spectra."""
        from casmi.analogs import _clean

        counts = np.array([
            len(_clean(self.mz[a:b], self.intensity[a:b], precursor))
            for a, b, precursor in zip(self.peak_off[self.scan_meta["peak_row"].to_numpy()],
                                       self.peak_off[self.scan_meta["peak_row"].to_numpy() + 1],
                                       self.scan_meta["precursor_mz"].to_numpy(), strict=True)
        ], dtype=np.int64)
        out = np.zeros(len(self.scan_off) - 1, np.int64)
        np.maximum.at(out, np.repeat(np.arange(len(out)), np.diff(self.scan_off)), counts)
        return out

    def items(self, roster: str = "predicted") -> Iterator[tuple[np.ndarray, Query]]:
        cols = {name: arr for name, arr in self.rows.items() if name not in ("truth_formula", "formula_code")}
        selected = self.row_mask(roster)
        formula_col = "truth_formula" if roster == "truth" else "formula"
        for i, (qid, formula) in enumerate(self.queries.select("query_id", formula_col).iter_rows()):
            a, b = self.query_off[i : i + 2]
            rows = np.flatnonzero(selected[a:b]) + a
            scan_a, scan_b = self.scan_off[i : i + 2]
            scans = self.scan_meta.slice(int(scan_a), int(scan_b - scan_a))
            peaks = []
            for raw_row in scans["peak_row"]:
                start, stop = self.peak_off[raw_row : raw_row + 2]
                peaks.append((self.mz[start:stop], self.intensity[start:stop]))
            candidates = {c: v[rows] for c, v in cols.items()}
            candidates["formula"] = self.formulas[self.rows["formula_code"][rows]]
            yield rows, Query(qid, formula, candidates, scans, tuple(peaks))
