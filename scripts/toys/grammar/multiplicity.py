"""Toy T-D, G1: from closure pairs to distinct products. closure.py counts pairs (c, b); a product with k qualifying
cuts is k pairs. On a sample of targets, closure pairs are drawn uniformly (all pairs, and those the P1 / P2 prior
puts above the truth); each is built (`couple`), standardised to the metric form, cut again, and its qualifying
representations counted: cuts whose core is a world core with heavy(core) >= heavy(sub) and whose substituent is in
the vocabulary, and not a world molecule. Then

    distinct ~ pairs * mean(valid * novel / k)   (Horvitz-Thompson over the uniform pair sample)

and the same for the pairs above the truth gives the truth's rank among distinct products (each counted once if
any representation is above it, by 1/k_above). Products that fail to build or that are world molecules under
another cut are counted as such.

    python multiplicity.py G1_DIR CLOSURE_OUT_DIR OUT_DIR [targets] [draws]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closure import EPS, HEAVY, find, fkey, load, p2_score, target_formulas  # noqa: E402

from casmi.usage import Scope, Workers, process  # noqa: E402



@nb.njit(cache=True)
def pairs_of(f, keys_sorted, keys_fid, fvec, heavy_mask, v_sid, v_fid, v_logv, core_start, core_cid, core_logm,
             cs_start, cs_sid, cs_m, r_start, r_b, r_rate, cap):
    ne = f.shape[0]
    hf = 0
    for e in range(ne):
        if heavy_mask[e]:
            hf += f[e]
    oc = np.empty(cap, np.int64)
    ob = np.empty(cap, np.int64)
    o1 = np.empty(cap, np.float64)
    o2 = np.empty(cap, np.float64)
    n = 0
    h = np.empty(ne, np.int64)
    for k in range(v_sid.shape[0]):
        g = fvec[v_fid[k]]
        ok = True
        hg = 0
        for e in range(ne):
            h[e] = f[e] - g[e]
            if h[e] < 0:
                ok = False
                break
            if heavy_mask[e]:
                hg += g[e]
        if not ok or hf - hg < hg or hf - hg == 0:
            continue
        key = fkey(h)
        i = np.searchsorted(keys_sorted, key)
        if i >= keys_sorted.shape[0] or keys_sorted[i] != key:
            continue
        fid = keys_fid[i]
        same = True
        for e in range(ne):
            if fvec[fid, e] != h[e]:
                same = False
        if not same:
            continue
        b = v_sid[k]
        for j in range(core_start[fid], core_start[fid + 1]):
            c = core_cid[j]
            if find(cs_sid, cs_start[c], cs_start[c + 1], b) >= 0:
                continue
            if n >= cap:
                return oc[:n], ob[:n], o1[:n], o2[:n], False
            oc[n] = c
            ob[n] = b
            o1[n] = core_logm[j] + v_logv[k]
            o2[n] = p2_score(c, b, cs_start, cs_sid, cs_m, r_start, r_b, r_rate)
            n += 1
    return oc[:n], ob[:n], o1[:n], o2[:n], True


def _init() -> None:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def _product(task: tuple[str, str]) -> tuple[str | None, list[tuple[str, str]]]:
    """(metric key, the (core, substituent) of each cut with heavy(core) >= heavy(sub)) of core + substituent.
    Workers return strings only; the main process matches them against the world (no per-worker copy of it)."""
    from rdkit import Chem
    from casmi.generate.cuts import couple, single_cuts, standardise
    smi = couple(task[0], (task[1],))
    std = standardise(smi) if smi is not None else None
    if std is None:
        return None, []
    mol = Chem.MolFromSmiles(std[0])
    return std[1], [(c.core, c.subs[0]) for c in single_cuts(mol) if c.n_core >= c.n_subs[0]]


def _batch(tasks: list[tuple[str, str]]) -> tuple[list, dict]:
    return [_product(t) for t in tasks], process()


if __name__ == "__main__":
    g1, res, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    n_targets = int(sys.argv[4]) if len(sys.argv) > 4 else 120
    draws = int(sys.argv[5]) if len(sys.argv) > 5 else 150
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Scope() as scope:
        d = load(g1)
        t = pl.read_parquet(res / "targets.parquet").filter(pl.col("reached") & (pl.col("pairs") <= 20_000_000))
        t = t.sample(min(n_targets, t.height), seed=0)
        tf = target_formulas(t)
        cores = pl.read_parquet(g1 / "cores.parquet", columns=["core"])["core"]
        subs = pl.read_parquet(g1 / "subs.parquet", columns=["sub"])["sub"]
        rng = np.random.default_rng(0)
        tasks, meta = [], []
        for i, row in enumerate(t.iter_rows(named=True)):
            c, b, s1, s2, complete = pairs_of(tf[i], d["keys_sorted"], d["keys_fid"], d["fvec"], HEAVY, d["v_sid"],
                                              d["v_fid"], d["v_logv"], d["core_start"], d["core_cid"], d["core_logm"],
                                              d["cs_start"], d["cs_sid"], d["cs_m"], d["r_start"], d["r_b"],
                                              d["r_rate"], 20_000_001)
            assert complete and len(c) == row["pairs"], (row["formula"], len(c), row["pairs"])
            above1 = np.flatnonzero(s1 > row["s0"] + EPS)
            above2 = np.flatnonzero(np.log(s2 + 1e-12) + 1e-6 * s1 > row["s1"] + EPS)  # closure.py's P2 form
            for kind, pool in (("all", np.arange(len(c))), ("above_p1", above1), ("above_p2", above2)):
                pick = rng.choice(pool, min(draws, len(pool)), replace=False) if len(pool) else np.array([], int)
                for j in pick:
                    tasks.append((cores[int(c[j])], subs[int(b[j])]))
                    meta.append((row["id"], kind, len(pool)))
        t1 = time.time()
        workers = Workers()
        chunks = [tasks[i:i + 64] for i in range(0, len(tasks), 64)]
        results = []
        ctx = mp.get_context("forkserver")
        with ctx.Pool(8, initializer=_init) as pool:
            for r, usage in pool.imap(_batch, chunks):
                results.extend(r)
                workers.add(usage)
        cut = pl.DataFrame([(i, cc, ss) for i, r in enumerate(results) for cc, ss in r[1]],
                           schema={"draw": pl.Int64, "core": pl.String, "sub": pl.String}, orient="row")
        wc = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "core"])
        ws = pl.read_parquet(g1 / "subs.parquet", columns=["sid", "sub", "vocab"]).filter("vocab").drop("vocab")
        cs = pl.read_parquet(g1 / "cs.parquet", columns=["cid", "sid"]).with_columns(world=pl.lit(True))
        q = (cut.join(wc, on="core").join(ws, on="sub").join(cs, on=["cid", "sid"], how="left")
             .group_by("draw").agg(k=(~pl.col("world").fill_null(False)).sum(), world=pl.col("world").fill_null(False).any()))
    rows = (pl.DataFrame({"draw": np.arange(len(meta)), "id": [m[0] for m in meta], "kind": [m[1] for m in meta],
                          "pool": [m[2] for m in meta], "key": [r[0] for r in results]})
            .join(q, on="draw", how="left").with_columns(pl.col("k").fill_null(0), pl.col("world").fill_null(False)))
    rows.write_parquet(out / "draws.parquet")
    report = {"targets": t.height, "draws": len(tasks), "enumerate_s": t1 - t0, "build_s": time.time() - t1,
              "scope": scope.report(), "main": process(), "workers": workers.report()}
    (out / "multiplicity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
