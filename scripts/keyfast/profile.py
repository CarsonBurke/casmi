"""Where `casmi.chem.metric_key`'s time goes, per molecule: parse, stereo removal, tautomer enumeration (its size and
status), canonicalization, InChIKey, and the whole call, in CPU ns of the worker (single-threaded RDKit)."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger

from casmi.chem import _TAUTOMER, metric_key
from casmi.usage import Scope

RDLogger.DisableLog("rdApp.*")
clock = time.thread_time_ns


def one(smiles: str) -> dict:
    t0 = clock()
    mol = Chem.MolFromSmiles(smiles)
    t1 = clock()
    if mol is None:
        return {"ok": False}
    Chem.RemoveStereochemistry(mol)
    t2 = clock()
    Chem.MolToSmiles(mol)
    t3 = clock()
    res = _TAUTOMER.Enumerate(mol)
    t4 = clock()
    try:
        canon = _TAUTOMER.Canonicalize(mol)
        t5 = clock()
        Chem.MolToInchiKey(canon)
        t6 = clock()
    except (ValueError, RuntimeError):
        return {"ok": False}
    metric_key(smiles)
    t7 = clock()
    return {"ok": True, "heavy": mol.GetNumHeavyAtoms(), "n_taut": len(res), "status": str(res.status),
            "parse": t1 - t0, "unstereo": t2 - t1, "to_smiles": t3 - t2, "enumerate": t4 - t3, "canonicalize": t5 - t4,
            "inchikey": t6 - t5, "total": t7 - t6}


def chunk(smiles: list[str]) -> list[dict]:
    return [one(s) for s in smiles]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    df = pl.read_parquet(a.sample)
    smiles = df["smiles"].to_list()
    tasks = [smiles[i:i + 64] for i in range(0, len(smiles), 64)]
    with Scope() as scope, mp.get_context("forkserver").Pool(a.workers) as pool:
        rows = [r for part in pool.imap(chunk, tasks) for r in part]
    out = pl.concat([df, pl.DataFrame(rows, infer_schema_length=None)], how="horizontal")
    out.write_parquet(a.out)
    print(scope.report())
    ms = lambda c: (pl.col(c).mean() / 1e6).round(3)  # noqa: E731
    cols = ["parse", "unstereo", "to_smiles", "enumerate", "canonicalize", "inchikey", "total"]
    print(out.filter("ok").group_by("cls").agg(pl.len(), pl.col("heavy").mean().round(1), pl.col("n_taut").mean().round(1),
                                               (pl.col("status") != "Completed").sum().alias("capped"),
                                               *[ms(c) for c in cols], (pl.col("total").sum() / 1e9).round(1).alias("cpu_s"))
          .sort("cls"))


if __name__ == "__main__":
    main()
