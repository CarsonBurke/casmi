"""Compute Morgan2-2048 bit-packed fingerprints ONCE on CPU (`cpujob`) for all `clean_lib` molecules
in `analog_store` (plus exact oracle ceiling diagnostics on `np500` and `clean_z`).

Saves `clean_fp_bits.npy` (N_mols, 256) uint8 bit-packed + `clean_fp_pop.npy` (N_mols,) uint16 popcount
inside `analog_store` (~64 MB total) so both GPU fingerprint-retriever training and fast exact Tanimoto
retrieval read arrays directly with zero RDKit calls on hot paths.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.aligned.holdout import NOVEL_Z
from casmi.aligned.holdout import queries as holdout_queries
from casmi.aligned.pack import STRUCTURES, WriterPack

BITS = 2048
BYTES = BITS // 8


def _init_worker() -> None:
    global _GEN
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)


def _fp_chunk(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem

    n = len(smiles_list)
    out = np.zeros((n, BYTES), dtype=np.uint8)
    pop = np.zeros(n, dtype=np.uint16)
    for i, s in enumerate(smiles_list):
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        arr = _GEN.GetFingerprintAsNumPy(mol)
        pop[i] = int(arr.sum())
        out[i] = np.packbits(arr)
    return out, pop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--analog-store", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    t0 = time.monotonic()
    with usage.Scope() as scope:
        pack = WriterPack(args.pack)
        n_mols = len(pack.molecules)
        m_smi = dict(pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"]).iter_rows())
        smiles = [m_smi.get(int(mid), "") for mid in pack.molecules["mol_id"].to_list()]

        chunk = 4096
        tasks = [smiles[a : a + chunk] for a in range(0, n_mols, chunk)]
        bits = np.zeros((n_mols, BYTES), dtype=np.uint8)
        pop = np.zeros(n_mols, dtype=np.uint16)
        with ProcessPoolExecutor(args.workers, mp.get_context("forkserver"), _init_worker) as ex:
            at = 0
            for b_part, p_part in ex.map(_fp_chunk, tasks):
                k = len(p_part)
                bits[at : at + k] = b_part
                pop[at : at + k] = p_part
                at += k

        np.save(args.analog_store / "m_fp2048_bits.npy", bits)
        np.save(args.analog_store / "m_fp2048_pop.npy", pop)

        # Quick oracle ceiling report on clean_z (z_np, z_other) and np500 against clean_lib
        clean_lib = np.load(args.analog_store / "clean_lib.npy")
        clean_idx = np.flatnonzero(clean_lib & (pop > 0))
        lib_f = np.unpackbits(bits[clean_idx], axis=1).astype(np.float32)  # (248k, 2048) -> ~2GB transient? No, compute in chunks!
        del lib_f

        # Memory-bounded chunked exact Tanimoto ceiling (uses < 200 MB!)
        def oracle_ceiling(q_smiles: list[str]) -> dict:
            _init_worker()
            qb, qp = _fp_chunk(q_smiles)
            qf = np.unpackbits(qb, axis=1).astype(np.float32)
            best = np.zeros(len(q_smiles), dtype=np.float32)
            for a in range(0, len(clean_idx), 16384):
                sub = clean_idx[a : a + 16384]
                lf = np.unpackbits(bits[sub], axis=1).astype(np.float32)
                inter = qf @ lf.T
                denom = qp[:, None].astype(np.float32) + pop[sub][None, :].astype(np.float32) - inter
                tani = np.divide(inter, denom, out=np.zeros_like(inter), where=denom > 0)
                best = np.maximum(best, tani.max(axis=1))
            return {
                "n": len(best),
                "ge_0.5": float((best >= 0.5).mean()),
                "ge_0.6": float((best >= 0.6).mean()),
                "ge_0.7": float((best >= 0.7).mean()),
                "mean": float(best.mean()),
            }

        hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"])).sort("qid")
        z_np_s = [m_smi.get(int(mid), "") for mid in hq.filter(pl.col("pool") == "z_np")["mol_id"].to_list()]
        z_ot_s = [m_smi.get(int(mid), "") for mid in hq.filter(pl.col("pool") == "z_other")["mol_id"].to_list()]
        np_rows = pl.read_parquet("data/tmp/verifier_20261122/np500/rows.parquet", columns=["qid", "smiles", "is_true"]).filter("is_true").unique("qid")
        np_s = np_rows["smiles"].to_list()

        report = {
            "n_mols": n_mols,
            "clean_lib_valid": int(len(clean_idx)),
            "oracle_ceiling": {
                "z_np": oracle_ceiling(z_np_s),
                "z_other": oracle_ceiling(z_ot_s),
                "np500": oracle_ceiling(np_s),
            },
            "seconds": time.monotonic() - t0,
        }
    report["scope"] = scope.report()
    (args.analog_store / "fp2048_meta.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
