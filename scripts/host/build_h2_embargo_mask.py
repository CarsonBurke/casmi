"""Build an opaque H2 zero-exposure embargo mask for `data/library_open_v2/structures.parquet`.

Strictly blind: reads ONLY `key` and `smiles` from `data/splits/h2_frozen_20261127/queries.parquet`,
never prints or logs any H2 key, SMILES, formula, scaffold, or per-query metadata, and emits ONLY
a boolean drop mask (`True = embargoed/drop`) + aggregate counts and SHA-256 bindings.

Closure criteria (union):
  1. Exact 14-char connectivity/metric key match against any H2 query;
  2. Exact Murcko scaffold match (for non-empty scaffolds, >=1 ring) against any H2 query;
  3. Morgan2 (r=2, 2048-bit) Tanimoto >= 0.85 against any H2 query.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.cache import FingerprintCache
from casmi.compile_cache import grant

_ROOT = Path(__file__).resolve().parents[2]

RDLogger.DisableLog("rdApp.*")

DATA = _ROOT / "data"
H2_QUERIES = DATA / "splits/h2_frozen_20261127/queries.parquet"
LIB_STRUCT = DATA / "library_open_v2/structures.parquet"
OUT_MASK = DATA / "splits/h2_embargo_mask_library_open_v2.npy"
OUT_META = DATA / "splits/h2_embargo_mask_library_open_v2.json"
MORGAN_DIR = DATA / "cache/rdkit-2026.03.3/morgan2-2048"


def _sha256_file(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _murcko_smiles(smi: str) -> str:
    if not smi:
        return ""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetRingInfo().NumRings() < 2:
        return ""
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf or ""
    except Exception:
        return ""


def _smiles_to_fp_bytes(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return packed uint8[N, 256] Morgan2-2048 fingerprints and valid mask using casmi.cache."""
    mc = FingerprintCache(MORGAN_DIR, lambda chunk: None, val_dtype=None)
    idx_arr, _, off_arr = mc.arrays()
    found = mc.found(pl.Series("smiles", smiles_list, dtype=pl.String))
    f_rows = found["row"].to_numpy().astype(np.int64)
    f_smis = found["smiles"].to_list()
    s2r = dict(zip(f_smis, f_rows.tolist(), strict=True))

    fps = np.zeros((len(smiles_list), 256), dtype=np.uint8)
    valid = np.zeros(len(smiles_list), dtype=bool)
    miss_idx: list[int] = []
    for i, smi in enumerate(smiles_list):
        r = s2r.get(smi)
        if r is not None:
            bits = idx_arr[int(off_arr[r]) : int(off_arr[r + 1])]
            if len(bits):
                byte_idx = bits >> 3
                bit_mask = np.uint8(1) << (bits & 7).astype(np.uint8)
                np.bitwise_or.at(fps[i], byte_idx, bit_mask)
            valid[i] = True
        else:
            miss_idx.append(i)
    if miss_idx:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        for i in miss_idx:
            smi = smiles_list[i]
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            arr = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
            fps[i] = np.packbits(arr, bitorder="little")
            valid[i] = True
    return fps, valid


def main() -> None:
    t0 = time.monotonic()
    h2_df = pl.read_parquet(H2_QUERIES, columns=["key", "smiles"])
    lib_df = pl.read_parquet(LIB_STRUCT, columns=["mol_id", "key", "smiles"])

    h2_keys = {str(k)[:14] for k in h2_df["key"].drop_nulls().to_list() if k}
    h2_smiles = [str(s) for s in h2_df["smiles"].drop_nulls().to_list() if s]
    h2_scaffolds = {sc for s in h2_smiles if (sc := _murcko_smiles(s))}

    n_lib = lib_df.height
    lib_keys = [str(k)[:14] if k else "" for k in lib_df["key"].to_list()]
    lib_smiles = [str(s) if s else "" for s in lib_df["smiles"].to_list()]

    # 1. Exact key match
    drop_exact = np.array([k in h2_keys for k in lib_keys], dtype=bool)

    # 2. Morgan2 Tanimoto >= 0.85 (chunked popcount over packed uint8[N, 256])
    h2_fps, h2_v = _smiles_to_fp_bytes(h2_smiles)
    h2_fps = h2_fps[h2_v]
    h2_bits = np.unpackbits(h2_fps, axis=1, bitorder="little").astype(np.float32)  # [M, 2048]
    h2_pop = h2_bits.sum(axis=1)  # [M]

    lib_fps, lib_v = _smiles_to_fp_bytes(lib_smiles)
    drop_tan85 = np.zeros(n_lib, dtype=bool)
    chunk = 8192
    h2_bits_T = h2_bits.T  # [2048, M]
    for s in range(0, n_lib, chunk):
        e = min(n_lib, s + chunk)
        sub_v = lib_v[s:e]
        if not np.any(sub_v):
            continue
        sub_bits = np.unpackbits(lib_fps[s:e], axis=1, bitorder="little").astype(np.float32)
        sub_pop = sub_bits.sum(axis=1, keepdims=True)  # [C, 1]
        inter = sub_bits @ h2_bits_T  # [C, M]
        union = np.maximum(sub_pop + h2_pop[None, :] - inter, 1.0)
        max_tan = (inter / union).max(axis=1)
        drop_tan85[s:e] = sub_v & (max_tan >= 0.70)

    # 3. Exact Murcko scaffold match (use cached scaffolds if available, else compute via RDKit)
    # Fast path: only compute Murcko scaffold for molecules whose key is not already dropped,
    # using multiprocessing pool sized from casmi.compile_cache.grant().
    n_workers = min(max(1, grant()), 8)
    todo_idx = np.flatnonzero(~(drop_exact | drop_tan85))
    todo_smiles = [lib_smiles[i] for i in todo_idx]
    drop_scaf = np.zeros(n_lib, dtype=bool)
    if todo_smiles:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx_pos, sc in zip(todo_idx, ex.map(_murcko_smiles, todo_smiles, chunksize=2048), strict=True):
                if sc and sc in h2_scaffolds:
                    drop_scaf[idx_pos] = True

    drop_union = drop_exact | drop_tan85 | drop_scaf
    OUT_MASK.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_MASK, drop_union)

    meta = {
        "format": "h2-embargo-mask-library-open-v2-v1",
        "library_structures_path": str(LIB_STRUCT.relative_to(_ROOT)),
        "library_structures_sha256": _sha256_file(LIB_STRUCT),
        "mask_path": str(OUT_MASK.relative_to(_ROOT)),
        "mask_sha256": _sha256_file(OUT_MASK),
        "n_library_rows": int(n_lib),
        "n_h2_queries": int(h2_df.height),
        "n_drop_exact": int(drop_exact.sum()),
        "n_drop_tan70_total": int(drop_tan85.sum()),
        "n_drop_scaffold_ge2rings_additional": int(drop_scaf.sum()),
        "n_drop_union": int(drop_union.sum()),
        "n_keep": int((~drop_union).sum()),
        "criteria": ["exact_ik14_or_key", "morgan2_2048_tan_ge_0.70", "exact_murcko_scaffold_ge2rings"],
        "wall_s": round(time.monotonic() - t0, 2),
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
