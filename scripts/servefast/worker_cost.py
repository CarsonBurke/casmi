"""What one `FingerprintCache.rows` worker costs: each cache's worker processes' memory (USS, PSS, RSS from
/proc/PID/smaps_rollup, sampled every 50 ms; the largest each reaches) and start time, as the served pipeline
starts them (forkserver, from a process whose __main__ is a `python -m` module that imported `casmi.submit`).

    python -m worker_cost SRC OUT [--n 20000] [--workers 4] [--caches fp molgraph morgan] [--main-import casmi.submit]

Run with this script's directory on sys.path (`PYTHONPATH=scripts/servefast:SRC`). Every cache is a fresh one
under OUT, so every row is computed. The SMILES are random catalogue rows.
"""

import argparse
import importlib
import json
import os
import shutil
import threading
import time
from pathlib import Path


def rollup(pid: int) -> dict:
    out = {}
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            k, *v = line.split()
            if k in ("Rss:", "Pss:", "Private_Clean:", "Private_Dirty:"):
                out[k[:-1]] = int(v[0]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        return {}
    out["Uss"] = out.get("Private_Clean", 0) + out.get("Private_Dirty", 0)
    return out


def children(pid: int) -> set[int]:
    """Every descendant: a forkserver's workers are its children, not ours."""
    seen, todo = set(), [pid]
    while todo:
        p = todo.pop()
        for t in os.listdir(f"/proc/{p}/task"):
            try:
                kids = Path(f"/proc/{p}/task/{t}/children").read_text().split()
            except FileNotFoundError:
                continue
            for k in map(int, kids):
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--caches", nargs="*", default=["fp", "molgraph", "morgan"])
    ap.add_argument("--main-import", default="casmi.submit")
    ap.add_argument("--db", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data/db/structures.parquet"))
    a = ap.parse_args()
    import sys

    sys.path.insert(0, str(a.src))
    import numpy as np
    import polars as pl
    import pyarrow.parquet as pq

    t0 = time.monotonic()
    if a.main_import:
        importlib.import_module(a.main_import)
    import_s = time.monotonic() - t0
    from casmi import cache as cache_mod

    pf = pq.ParquetFile(a.db)
    groups = np.random.default_rng(0).choice(pf.num_row_groups, 3, replace=False)
    smiles = pl.concat([pl.from_arrow(pf.read_row_group(int(g), columns=["smiles"])) for g in groups])["smiles"]
    smiles = smiles.sample(a.n, seed=0)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"src": str(a.src), "main_import": a.main_import, "main_import_s": round(import_s, 2),
              "parent": rollup(os.getpid()), "caches": {}}
    from casmi import chem, molgraph
    from casmi.inverse import data

    tasks = {"fp": (data._fp_chunk, {}),  # molgraph as `GraphCache` computes a row the drawn store lacks
             "molgraph": (molgraph._graph_chunk, {"idx_dtype": np.uint8, "val_dtype": None}),
             "morgan": (chem._morgan_bits_chunk, {"val_dtype": None})}
    for name in a.caches:
        fn, kw = tasks[name]
        root = a.out / name
        shutil.rmtree(root, ignore_errors=True)
        c = cache_mod.FingerprintCache(root, fn, **kw)
        peaks: dict[int, dict] = {}
        first_seen: dict[int, float] = {}
        stop = threading.Event()

        def sample(peaks=peaks, first_seen=first_seen, stop=stop):
            while not stop.is_set():
                for p in children(os.getpid()):
                    r = rollup(p)
                    if not r:
                        continue
                    first_seen.setdefault(p, time.monotonic())
                    old = peaks.setdefault(p, r)
                    for k, v in r.items():
                        old[k] = max(old.get(k, 0), v)
                time.sleep(0.05)

        th = threading.Thread(target=sample, daemon=True)
        t1 = time.monotonic()
        th.start()
        c.rows(smiles, workers=a.workers)
        wall = time.monotonic() - t1
        stop.set()
        th.join()
        workers = sorted(peaks.values(), key=lambda r: -r.get("Uss", 0))
        report["caches"][name] = {
            "fn": f"{fn.__module__}.{fn.__qualname__}",
            "rows": a.n, "wall_s": round(wall, 2), "processes": len(workers),
            "uss_mb": [round(w.get("Uss", 0)) for w in workers], "pss_mb": [round(w.get("Pss", 0)) for w in workers],
            "rss_mb": [round(w.get("Rss", 0)) for w in workers]}
        print(name, json.dumps(report["caches"][name]), flush=True)
    (a.out / "worker_cost.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
