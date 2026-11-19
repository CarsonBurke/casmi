"""D5: catalogue neighbourhood (series support) of every panel truth and confusable rival, exact.

Reference: the catalogue's natural products (COCONUT | LOTUS representatives), or with `--ref other` a uniform
sample of other representatives for a density ratio. Per query its truth is removed from the reference (it plays an
unlisted structure); variant `series` also removes the truth's series (reference rows at Tanimoto >= .7 to it).
Output knn_<ref>.npz: q, row (-1 = truth), counts (n, 2, len(EDGES)), top (n, 2).

    PYTHONPATH=src python scripts/toys/prior/knn.py [--ref np|other] [--limit N]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.isomers import IsomerStore
from casmi.studies import prior as pr
from casmi.usage import Scope, process

OUT = "data/tmp/toys_20261119/prior/"
SERIES = 0.7
N_OTHER = 2_000_000


def main(args):
    t0 = time.time()
    s = IsomerStore(unmasked=True)
    flags = np.asarray(s.flags)
    rep = np.asarray(s.ident) == np.arange(len(flags), dtype=np.uint32)
    is_np = (flags & pr.NP_FLAGS) > 0
    if args.ref == "np":
        ref_row = np.flatnonzero(rep & is_np)
    else:
        other = np.flatnonzero(rep & ~is_np)
        ref_row = np.sort(np.random.default_rng(2).choice(other, N_OTHER, replace=False))
        del other
    del rep
    ref_fp = np.asarray(s.fp[ref_row])
    Q = pl.read_parquet(OUT + "queries.parquet", columns=["q", "t_row"])
    t_fp = np.load(OUT + "t_fp.npy")
    R = pl.read_parquet(OUT + "rivals.parquet", columns=["q", "row", "tan"]).filter(pl.col("tan") > 0.3)
    nq = len(Q) if args.limit is None else args.limit
    R = R.filter(pl.col("q") < nq)
    # candidates per query: the truth first, then its confusable rivals
    rq, rr = R["q"].to_numpy().astype(np.int64), R["row"].to_numpy()
    cq = np.concatenate([np.arange(nq), rq])
    crow = np.concatenate([np.full(nq, -1), rr])
    order = np.argsort(cq, kind="stable")
    cq, crow = cq[order], crow[order]
    t_row = Q["t_row"].to_numpy()[:nq]
    c_fp = np.empty((len(cq), 32), np.uint64)
    tr = crow < 0
    c_fp[tr] = t_fp[cq[tr]]
    rows = crow[~tr]
    o = np.argsort(rows)
    g = np.empty_like(c_fp[~tr])
    g[o] = np.asarray(s.fp[rows[o]])
    c_fp[~tr] = g
    c_row = np.where(tr, t_row[cq], crow)  # the truth's own row (or -1): never its own neighbour
    q_off = np.concatenate([[0], np.cumsum(np.bincount(cq, minlength=nq))])
    print(
        f"[{time.time() - t0:.0f} s] {nq} queries, {len(cq):,} candidates, {len(ref_row):,} references",
        flush=True,
    )
    t1 = time.time()
    counts, top = pr.neighbour_profile(q_off, c_fp, c_row, t_fp[:nq], t_row, ref_fp, ref_row, SERIES)
    print(f"[{time.time() - t0:.0f} s] profile {time.time() - t1:.0f} s", flush=True)
    np.savez(
        OUT + f"knn_{args.ref}{'' if args.limit is None else '_limit'}.npz",
        q=cq.astype(np.int32),
        row=crow,
        counts=counts,
        top=top,
        edges=pr.EDGES,
        n_ref=len(ref_row),
    )
    return {
        "queries": int(nq),
        "candidates": int(len(cq)),
        "references": int(len(ref_row)),
        "profile_s": time.time() - t1,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=["np", "other"], default="np")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    with Scope() as scope:
        rep = main(args)
    rep.update({"scope": scope.report(), "main": process()})
    Path(OUT + f"knn_{args.ref}{'' if args.limit is None else '_limit'}.json").write_text(
        json.dumps(rep, indent=1)
    )
    print(json.dumps(rep))
