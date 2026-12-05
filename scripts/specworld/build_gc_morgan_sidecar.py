"""Build 1-to-1 Morgan2-2048 packed uint8 sidecar aligned with existing 713,721-graph CSR prep.

Reuses `data/tmp/specworld_graph_completion_20261204/prep/` WITHOUT rebuilding the CSR store,
reads precomputed bits from `FingerprintCache("data/cache/rdkit-2026.03.3/morgan2-2048")`,
and only runs RDKit in parallel for any cache misses. Verifies exact 1-to-1 row alignment
via heavy-atom count check on all 713,721 molecules.

Run via `scripts/host/cpujob --mem 12G --threads 4 --name sw-gc-v2-fp -- ...`.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT if (ROOT / "data/library_open_v2").exists() else ROOT.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from casmi import compile_cache, usage  # noqa: E402
from casmi.cache import FingerprintCache  # noqa: E402
from casmi.chem import _morgan_chunk, pack_morgan  # noqa: E402
from casmi.distill.store import DistillStore  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def _compute_missing_morgan(items: list[tuple[int, str]]) -> list[tuple[int, bytes]]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[int, bytes]] = []
    for idx, smi in items:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((idx, bytes(256)))
            continue
        arr = gen.GetFingerprintAsNumPy(mol)
        out.append((idx, np.packbits(arr.astype(np.uint8)).tobytes()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prep-dir",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_graph_completion_20261204/prep",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DATA_ROOT / "data/tmp/specworld_graph_completion_v2_20261205/mol_morgan2048_packed.npy",
    )
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    n_workers = args.workers if args.workers > 0 else max(1, min(4, compile_cache.grant()))
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with usage.Scope() as sc:
        prep = check_unsealed(args.prep_dir)
        mol_source = np.load(prep / "mol_source.npy")
        mol_real_idx = np.load(prep / "mol_real_idx.npy")
        mol_dist_idx = np.load(prep / "mol_dist_idx.npy")
        mol_n_heavy = np.load(prep / "mol_n_heavy.npy")
        real_scan_off = np.load(prep / "real_scan_off.npy")
        real_scan_lib_row = np.load(prep / "real_scan_lib_row.npy")
        n_mols = len(mol_source)

        # 1. Recover exact SMILES for every row in prep (zero H2 access!)
        lib_dir = check_unsealed(DATA_ROOT / "data/library_open_v2")
        sp_store = SpectrumStore(lib_dir / "spectra_store")
        sp_mol_ids = sp_store.meta["mol_id"].to_numpy()
        lib_df = pl.read_parquet(lib_dir / "structures.parquet", columns=["mol_id", "smiles", "n_heavy"])
        lib_smi_map = dict(zip(lib_df["mol_id"].to_list(), lib_df["smiles"].to_list(), strict=True))
        lib_nh_map = dict(zip(lib_df["mol_id"].to_list(), lib_df["n_heavy"].to_list(), strict=True))
        del lib_df

        ds = DistillStore(check_unsealed(DATA_ROOT / "data/cache/distill_coconut_lotus_fwd5_v4clean"))
        dist_smi_map = dict(zip(ds.meta["mol_idx"].to_list(), ds.meta["smiles"].to_list(), strict=True))
        dist_nh_map = dict(zip(ds.meta["mol_idx"].to_list(), ds.meta["n_heavy"].to_list(), strict=True))
        del ds

        smiles_list: list[str] = [""] * n_mols
        nh_mismatch = 0
        for i in range(n_mols):
            if int(mol_source[i]) == 0:
                ridx = int(mol_real_idx[i])
                lr = int(real_scan_lib_row[int(real_scan_off[ridx])])
                mid = int(sp_mol_ids[lr])
                smi = lib_smi_map[mid]
                if int(lib_nh_map[mid]) != int(mol_n_heavy[i]):
                    nh_mismatch += 1
            else:
                didx = int(mol_dist_idx[i])
                smi = dist_smi_map[didx]
                if int(dist_nh_map[didx]) != int(mol_n_heavy[i]):
                    nh_mismatch += 1
            smiles_list[i] = smi

        del lib_smi_map, lib_nh_map, dist_smi_map, dist_nh_map, sp_mol_ids, sp_store
        gc.collect()
        if nh_mismatch > 0:
            raise RuntimeError(f"Alignment error: {nh_mismatch} molecules had n_heavy mismatch!")
        print(
            f"[1/3] Recovered & n_heavy-verified {n_mols:,} SMILES (0 mismatches) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

        # 2. Batch lookup from persistent Morgan2-2048 cache
        uniq_smis = list(dict.fromkeys(smiles_list))
        mc = FingerprintCache(DATA_ROOT / "data/cache/rdkit-2026.03.3/morgan2-2048", _morgan_chunk, val_dtype=None)
        idx_arr, _, off_arr = mc.arrays()
        found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
        f_rows = found["row"].to_numpy().astype(np.int64)
        f_smis = found["smiles"].to_list()
        smi_to_fp: dict[str, np.ndarray] = {}
        for c0 in range(0, len(f_rows), 32768):
            c1 = min(c0 + 32768, len(f_rows))
            p_u8 = pack_morgan(idx_arr, off_arr, f_rows[c0:c1]).view(np.uint8).copy()
            for j, s in enumerate(f_smis[c0:c1]):
                smi_to_fp[s] = p_u8[j]
        del idx_arr, off_arr, found, f_rows, f_smis, mc
        gc.collect()

        missing_smis = [s for s in uniq_smis if s not in smi_to_fp]
        print(
            f"[2/3] Cache hits={len(smi_to_fp):,}/{len(uniq_smis):,} unique SMILES, "
            f"RDKit misses={len(missing_smis):,} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

        if missing_smis:
            todo = list(enumerate(missing_smis))
            chunks = [todo[i : i + 2048] for i in range(0, len(todo), 2048)]
            ctx = mp.get_context("forkserver")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for res in ex.map(_compute_missing_morgan, chunks):
                    for idx_m, fp_b in res:
                        smi_to_fp[missing_smis[idx_m]] = np.frombuffer(fp_b, dtype=np.uint8).copy()

        fp_out = np.empty((n_mols, 256), dtype=np.uint8)
        n_nonzero = 0
        for i, s in enumerate(smiles_list):
            v = smi_to_fp[s]
            fp_out[i] = v
            if v.any():
                n_nonzero += 1

        np.save(args.out, fp_out)
        meta = {
            "prep_dir": str(prep),
            "n_mols": n_mols,
            "n_unique_smiles": len(uniq_smis),
            "n_cache_misses": len(missing_smis),
            "n_nonzero_fp": n_nonzero,
            "shape": list(fp_out.shape),
            "dtype": "uint8",
            "bit_order": "big_endian_packbits",
            "wall_s": round(time.monotonic() - t0, 2),
        }
        args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"[3/3] Saved {args.out} ({fp_out.nbytes / 1e6:.1f} MB): {json.dumps(meta)}", flush=True)
    print(f"[scope] {sc.report()}", flush=True)


if __name__ == "__main__":
    main()
