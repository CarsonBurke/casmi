"""Zero-RDKit mmap CSR CountFP sidecar (`Morgan r<=3 4096 + AtomPair 2048 + Torsion 1024`, dim=7168) for `IsoFormer-E2E`.

Maps `PackedMols.row -> (fp_off, fp_idx, fp_val)` via a compact `row_to_local.npy (int32)` table and CSR payload
copied once from the shared `fp_cache()` (`casmi.inverse.fingerprint.fp_cache`), with `@njit` batch gathering in
`< 0.05 ms` per batch and `< 10 MB` mmap RSS.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.inverse.fingerprint import FP_DIM, fp_cache

FORMAT = "isoformer-fp-sidecar-v1"


@njit(cache=True, nogil=True)
def _gather_csr(
    local_rows: np.ndarray,
    src_off: np.ndarray,
    src_idx: np.ndarray,
    src_val: np.ndarray,
    dst_off: np.ndarray,
    dst_idx: np.ndarray,
    dst_val: np.ndarray,
) -> None:
    pos = 0
    dst_off[0] = 0
    for i in range(len(local_rows)):
        r = local_rows[i]
        if r >= 0:
            s = src_off[r]
            e = src_off[r + 1]
            n = e - s
            for j in range(n):
                dst_idx[pos + j] = src_idx[s + j]
                dst_val[pos + j] = src_val[s + j]
            pos += n
        dst_off[i + 1] = pos


@njit(cache=True, nogil=True)
def _count_nnz(local_rows: np.ndarray, src_off: np.ndarray) -> int:
    total = 0
    for i in range(len(local_rows)):
        r = local_rows[i]
        if r >= 0:
            total += int(src_off[r + 1] - src_off[r])
    return total


class FpSidecar:
    """Memory-mapped CSR CountFP sidecar indexed by `PackedMols` row ID."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._open()
        # Warm up Numba JIT once on the main thread before ThreadPoolExecutor workers call gather() concurrently
        self.gather(np.zeros(0, dtype=np.int64))

    def _open(self) -> None:
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{self.root}: unsupported FP sidecar format {manifest.get('format')!r}")
        self.manifest = manifest
        self.fp_dim = int(manifest["fp_dim"])
        self.row_to_local = np.load(self.root / "row_to_local.npy", mmap_mode="r")
        self.fp_off = np.load(self.root / "fp_off.npy", mmap_mode="r")
        self.fp_idx = np.load(self.root / "fp_idx.npy", mmap_mode="r")
        self.fp_val = np.load(self.root / "fp_val.npy", mmap_mode="r")
        self.n_packed_mols = int(self.row_to_local.shape[0])

    def __getstate__(self) -> dict:
        # Pickle only the directory path so forkserver/spawn workers reopen read-only mmaps with zero RAM copy
        return {"root": self.root}

    def __setstate__(self, state: dict) -> None:
        self.root = state["root"]
        self._open()

    def gather(self, mol_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gather `(fp_idx[uint16], fp_val[uint8], fp_off[int64])` for `M` packed molecule row IDs."""
        rows = np.asarray(mol_rows, dtype=np.int64)
        M = len(rows)
        if self.n_packed_mols == 0 or M == 0:
            local = np.full(M, -1, dtype=np.int32)
        else:
            valid = (rows >= 0) & (rows < self.n_packed_mols)
            safe = np.where(valid, rows, 0)
            local = np.where(valid, self.row_to_local[safe], -1).astype(np.int32, copy=False)
        nnz = _count_nnz(local, self.fp_off)
        dst_off = np.empty(M + 1, dtype=np.int64)
        dst_idx = np.empty(nnz, dtype=np.uint16)
        dst_val = np.empty(nnz, dtype=np.uint8)
        _gather_csr(local, self.fp_off, self.fp_idx, self.fp_val, dst_off, dst_idx, dst_val)
        return dst_idx, dst_val, dst_off


class FpCacheSidecar:
    """Zero-duplication CountFP sidecar backed directly by persistent `fp_cache()` mmap via `row_to_cache.npy`.

    Matches `FpSidecar.gather(mol_rows)` bit-for-bit while avoiding copying gigabytes of CSR arrays
    for 3.58M-molecule training packs (`28 MB` index on disk, `< 50 MB` mmap RSS).
    """

    def __init__(self, index_path: Path):
        self.index_path = Path(index_path)
        self._open()
        self.gather(np.zeros(0, dtype=np.int64))

    def _open(self) -> None:
        self.row_to_cache = np.load(self.index_path, mmap_mode="r")
        self.n_packed_mols = int(self.row_to_cache.shape[0])
        fc = fp_cache()
        src_idx, src_val, src_off = fc.arrays()
        if src_val is None:
            raise ValueError("fp_cache() has no count values")
        self.fp_idx = src_idx
        self.fp_val = src_val
        self.fp_off = src_off
        self.fp_dim = FP_DIM

    def __getstate__(self) -> dict:
        return {"index_path": self.index_path}

    def __setstate__(self, state: dict) -> None:
        self.index_path = state["index_path"]
        self._open()

    def gather(self, mol_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = np.asarray(mol_rows, dtype=np.int64)
        M = len(rows)
        if self.n_packed_mols == 0 or M == 0:
            c_rows = np.full(M, -1, dtype=np.int64)
        else:
            valid = (rows >= 0) & (rows < self.n_packed_mols)
            safe = np.where(valid, rows, 0)
            c_rows = np.where(valid, self.row_to_cache[safe], -1).astype(np.int64, copy=False)
        nnz = _count_nnz(c_rows, self.fp_off)
        dst_off = np.empty(M + 1, dtype=np.int64)
        dst_idx = np.empty(nnz, dtype=np.uint16)
        dst_val = np.empty(nnz, dtype=np.uint8)
        _gather_csr(c_rows, self.fp_off, self.fp_idx, self.fp_val, dst_off, dst_idx, dst_val)
        return dst_idx, dst_val, dst_off


def build_fp_sidecar(
    out_dir: Path,
    n_packed_mols: int,
    mol_rows: np.ndarray,
    smiles: Sequence[str],
    *,
    compute_missing: bool = False,
    workers: int = 4,
    packed_header: Path | None = None,
) -> dict:
    """Build CSR CountFP; a bound build needs the pack's authoritative row-to-drawing projection."""
    out_dir = Path(out_dir)
    packed = None
    if packed_header is not None:
        header = packed_header.read_bytes()
        metadata = json.loads(header)
        if (not isinstance(metadata.get("rows_id"), str) or not metadata["rows_id"]
                or metadata.get("molecules") != n_packed_mols):
            raise ValueError("fingerprint sidecar requires a counted graph row identity and matching molecule count")
        packed = {"sha256": hashlib.sha256(header).hexdigest(), "bytes": len(header)}
    rows_arr = np.asarray(mol_rows, dtype=np.int64)
    if len(rows_arr) != len(smiles):
        raise ValueError(f"mol_rows ({len(rows_arr)}) and smiles ({len(smiles)}) length mismatch")
    if rows_arr.size and (rows_arr.min() < 0 or rows_arr.max() >= n_packed_mols):
        raise ValueError(f"mol_rows out of bounds [0, {n_packed_mols})")

    df = pl.DataFrame({"mol_row": rows_arr, "smiles": list(smiles)}, schema_overrides={"smiles": pl.String})
    if packed is not None:
        df = df.unique(["mol_row", "smiles"])
        if df["mol_row"].is_duplicated().any() or df["smiles"].null_count():
            raise ValueError("a bound fingerprint sidecar needs one exact drawing per packed row")
    else:
        df = df.unique(subset=["mol_row"])
    df = df.sort("mol_row")
    fc = fp_cache()
    if compute_missing:
        uniq_sm = df["smiles"].unique()
        # Fast lock-free lookup first: if 100% of requested SMILES are already cached (e.g. pre-populated in
        # parent before multi-GPU sharding), skip fc.rows() write lock & featurise warmup completely!
        found = fc.found(uniq_sm)
        if found.height < uniq_sm.len():
            c_rows = fc.rows(uniq_sm, workers=workers)
            found = pl.DataFrame({"smiles": uniq_sm, "row": c_rows.astype(np.int64)})
    else:
        found = fc.found(df["smiles"])

    joined = df.join(found.rename({"row": "cache_row"}), on="smiles", how="left")
    missing = int(joined["cache_row"].is_null().sum())
    hit = joined.filter(pl.col("cache_row").is_not_null()).sort("mol_row")
    active_mol = hit["mol_row"].to_numpy().astype(np.int64)
    cache_rows = hit["cache_row"].to_numpy().astype(np.int64)

    row_to_local = np.full(n_packed_mols, -1, dtype=np.int32)
    row_to_local[active_mol] = np.arange(len(active_mol), dtype=np.int32)

    src_idx, src_val, src_off = fc.arrays()
    if src_val is None:
        raise ValueError("fp_cache() has no count values")
    c_i32 = cache_rows.astype(np.int64, copy=False)
    # Count & copy directly from mmap fp_cache via @njit
    nnz = _count_nnz(c_i32, src_off)
    dst_off = np.empty(len(active_mol) + 1, dtype=np.int64)
    dst_idx = np.empty(nnz, dtype=np.uint16)
    dst_val = np.empty(nnz, dtype=np.uint8)
    _gather_csr(c_i32, src_off, src_idx, src_val, dst_off, dst_idx, dst_val)

    files = {
        "row_to_local.npy": row_to_local,
        "fp_off.npy": dst_off,
        "fp_idx.npy": dst_idx,
        "fp_val.npy": dst_val,
    }
    manifest = {
        "format": FORMAT,
        "fp_dim": FP_DIM,
        "n_packed_mols": int(n_packed_mols),
        "n_requested": int(df.height),
        "n_active": int(len(active_mol)),
        "n_missing": missing,
        "nnz": int(nnz),
        "mean_nnz": round(float(nnz / max(1, len(active_mol))), 2),
        "fp_cache_root": str(fc.root),
    }
    if packed is None:
        out_dir.mkdir(parents=True, exist_ok=True)
        publication = nullcontext(out_dir)
    else:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        publication = TemporaryDirectory(dir=out_dir.parent, prefix=".countfp-")
        manifest["packed"] = packed
    with publication as path:
        stage = Path(path)
        outputs = {}
        for name, arr in files.items():
            p = stage / name
            np.save(p, arr)
            outputs[name] = receipt.file_digest(p)
        manifest["outputs"] = outputs
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if packed_header is not None:
            if receipt.file_digest(packed_header) != packed:
                raise ValueError("counted graph row identity changed during fingerprint build")
            stage.rename(out_dir)
    return manifest
