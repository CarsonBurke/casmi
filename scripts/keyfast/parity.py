"""Parity of the metric-key store with `casmi.chem.metric_key`, and the reads that decide which speedups are exact.

  --sample P    every SMILES of P (cls, smiles): `metric_key` called directly, against `MetricKeys.keys` in a fresh
                store (computed in a pool, committed every few thousand rows, the key index merged repeatedly), then
                read back from it in a shuffled query with duplicates and nulls.
  --old-cache N N random rows of the parquet key cache (`metric_keys_nostereo`) against `metric_key`.
  --capped P    rows of a profile (`profile.py` output) whose enumeration stopped at RDKit's limits, plus as many that
                completed: the key under a lower tautomer/transform cap (256, 500), and of a random respelling.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi.cache import CACHE, ROOT
from casmi.chem import KEY, MetricKeys, metric_key
from casmi.usage import Scope

OUT = ROOT / "data/tmp/keyfast_20261121"


def reference(smiles: list[str]) -> list[str]:
    return [metric_key(s) or "" for s in smiles]


def pooled(fn, items: list, workers: int, chunk: int = 32) -> list:
    tasks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with mp.get_context("forkserver").Pool(workers) as pool:
        return [x for part in pool.imap(fn, tasks) for x in part]


def sample_parity(path: Path, workers: int) -> dict:
    df = pl.read_parquet(path).unique("smiles", keep="first", maintain_order=True)
    smiles = df["smiles"].to_list()
    t = time.time()
    want = np.array(pooled(reference, smiles, workers), KEY)
    t_ref = time.time() - t
    root = OUT / "parity_store"
    shutil.rmtree(root, ignore_errors=True)
    store = MetricKeys(root)
    store.COMMIT_ROWS, store.KEY_TAIL = 4096, 20000  # many commits and key-index merges
    t = time.time()
    computed = store.keys(smiles, workers)
    t_new = time.time() - t
    rng = random.Random(0)
    query = smiles + rng.sample(smiles, len(smiles) // 4) + [None] * 7
    rng.shuffle(query)
    t = time.time()
    read = MetricKeys(root).keys(query, workers)
    t_read = time.time() - t
    expect = dict(zip(smiles, want.tolist(), strict=True))
    read_ok = np.array([read[i] == (expect[s] if s is not None else b"") for i, s in enumerate(query)])
    by = df.with_columns(computed_ok=pl.Series(computed == want), none=pl.Series(want == b""))
    return {
        "rows": len(smiles), "store_rows": len(store), "computed_mismatches": int((computed != want).sum()),
        "read_rows": len(query), "read_mismatches": int((~read_ok).sum()),
        "by_class": by.group_by("cls").agg(pl.len(), (~pl.col("computed_ok")).sum().alias("mismatches"),
                                           pl.col("none").sum().alias("no_key")).sort("cls").rows(named=True),
        "wall_s": {"reference": t_ref, "store_compute": t_new, "store_read": t_read},
    }


def old_cache_parity(n: int, workers: int) -> dict:
    parts = sorted((CACHE / "metric_keys_nostereo").glob("*.parquet"))
    sizes = np.array([pl.scan_parquet(p).select(pl.len()).collect().item() for p in parts])
    rng = np.random.default_rng(0)
    picks = np.sort(rng.choice(sizes.sum(), n, replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)])
    rows = []
    for i, p in enumerate(parts):
        mine = picks[(picks >= starts[i]) & (picks < starts[i + 1])] - starts[i]
        if len(mine):
            rows.append(pl.read_parquet(p, columns=["smiles", "key"])[mine])
    df = pl.concat(rows)
    got = np.array(pooled(reference, df["smiles"].to_list(), workers), KEY)
    old = df["key"].fill_null("").to_numpy().astype(KEY)
    bad = np.flatnonzero(got != old)
    return {"rows": df.height, "of": int(sizes.sum()), "mismatches": len(bad),
            "examples": df[bad[:5]].rows() if len(bad) else []}


def _bounded(smiles: list[str]) -> list[tuple]:
    """(key, key under 256 and 500 tautomers and transforms, key of a random respelling) of each SMILES."""
    capped = []
    for m in (256, 500):
        e = rdMolStandardize.TautomerEnumerator()
        e.SetMaxTautomers(m)
        e.SetMaxTransforms(m)
        capped.append(e)
    out = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        keys = []
        for e in capped:
            m = Chem.Mol(mol)
            Chem.RemoveStereochemistry(m)
            try:
                keys.append(Chem.MolToInchiKey(e.Canonicalize(m))[:14])
            except (ValueError, RuntimeError):
                keys.append("")
        (respelled,) = Chem.MolToRandomSmilesVect(mol, 1, randomSeed=i + 1)
        out.append((metric_key(s) or "", *keys, metric_key(respelled) or ""))
    return out


def capped_reads(path: Path, workers: int) -> dict:
    prof = pl.read_parquet(path).filter("ok").unique("smiles")
    capped = prof.filter(pl.col("status") != "Completed")
    done = prof.filter(pl.col("status") == "Completed").sample(capped.height, seed=0)
    out = {}
    for name, df in (("capped", capped), ("completed", done)):
        res = np.array(pooled(_bounded, df["smiles"].to_list(), workers, chunk=4))
        out[name] = {"rows": df.height, "differ_at_256": int((res[:, 1] != res[:, 0]).sum()),
                     "differ_at_500": int((res[:, 2] != res[:, 0]).sum()),
                     "differ_respelled": int((res[:, 3] != res[:, 0]).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--old-cache", type=int)
    ap.add_argument("--capped", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    report = {}
    with Scope() as scope:
        if a.sample:
            report["sample"] = sample_parity(a.sample, a.workers)
            print(json.dumps(report["sample"], default=str), flush=True)
        if a.old_cache:
            report["old_cache"] = old_cache_parity(a.old_cache, a.workers)
            print(json.dumps(report["old_cache"], default=str), flush=True)
        if a.capped:
            report["capped"] = capped_reads(a.capped, a.workers)
            print(json.dumps(report["capped"], default=str), flush=True)
    report["scope"] = scope.report()
    a.report.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["scope"], default=str))


if __name__ == "__main__":
    main()
