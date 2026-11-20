"""q split into its two parts and re-weighted, cross-fitted by formula fold (CPU, archived reads only).

    PYTHONPATH=src python scripts/dc2/twoterm.py OUT ARM=READ_DIR ... [--pack PACK] [--join qid drawing_id]

Any bench pack (`casmi.bench.Bench`) runs: the arm's READ_DIR/eval.parquet holds (join columns, q_cond, q_prior) for the
pack's rows. A pack with an archived release order (bench v3) reorders it; one without (the held series panels) uses
the fused stage-2 order, z(stage2) + a z(score) within (query, formula), under the same cross-fitted grid.

c2's q(G | s) = PMI(s, G) + b(G). b(G) here is the arm's formula-only read (q_prior: no spectra), so
PMI = q_cond - q_prior. Two serving orders, each over a weight grid, on bench v3 dev (predicted roster):
  standalone  PMI + w b                                  (w = 1 is q itself)
  release     the .510 order with each (query, formula) group's listed rows reordered by
              z(stage2) + a z(PMI + w b)                 (a = 2, w = 1 is the served fusion, W1 + 2q, exactly)
The terms combine in nats before the one z: z(PMI) + c z(b) (each standardised alone, an earlier form) discards their
relative scale within a group, which carries information, and its best grid point fell below the incumbent.
Weights are cross-fitted: queries are split into 5 folds by a hash of their truth formula (all queries of a formula in
one fold); each fold is scored with the grid point that maximises mean RR@25 on the other four. Reported per arm:
the cross-fitted orders, the arm's served-fusion order (W1 + 2q, the incumbent form) and the in-sample best (an upper
bound, for reference only), with the paired stratified bootstrap of `casmi.bench.__main__.summarize`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import PACK, per_query  # noqa: E402

from casmi.bench import Bench  # noqa: E402
from casmi.bench.__main__ import summarize  # noqa: E402
from casmi.fusion import fused, reordered, z  # noqa: E402

FOLDS = 5
W = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
A = (1.0, 1.5, 2.0, 3.0, 4.0)


def terms(rows: pl.DataFrame, read: Path, join: list[str]) -> tuple[np.ndarray, np.ndarray]:
    t = pl.read_parquet(read / "eval.parquet").select(*join, "q_cond", "q_prior")
    t = t.with_columns(*[pl.col(c).cast(rows[c].dtype) for c in join])
    if t["q_prior"].null_count():
        raise ValueError(f"{read}: q_prior missing on {t['q_prior'].null_count()} rows; re-read with scripts/dc2/read.py")
    j = rows.join(t, on=join, how="left", maintain_order="left")
    q = j["q_cond"].fill_null(np.nan).to_numpy()
    b = j["q_prior"].fill_null(np.nan).to_numpy()
    return q - b, b


def release(rows: pl.DataFrame, score: np.ndarray, a: float) -> np.ndarray:
    """The release order with listed rows reordered by z(stage2) + a z(score) (orders() in report.py); without an
    archived release order, stage 2's own order fused the same way."""
    t = rows.with_columns(score=pl.Series(score).fill_nan(None))
    if "release" not in rows.columns:
        listed = t.filter(pl.col("stage2").is_not_nan())
        f = fused(listed.select("row", "qid", "formula", "stage2", "score"), "score", a, ["stage2"])
        out = np.full(len(rows), np.nan)
        out[f["row"].to_numpy()] = f["stage2"].to_numpy()
        return out
    rel = t.filter(pl.col("release").is_not_nan() & pl.col("stage2").is_not_nan() & ~pl.col("written"))
    rel = rel.with_columns(key=z("stage2") + a * z("score"))
    re = reordered(rel.select("row", "qid", "formula", "release", "key"), ["release"], ["key"])
    out = rows["release"].to_numpy().copy()
    out[re["row"].to_numpy()] = re["release"].to_numpy()
    return out


def crossfit(pq: pl.DataFrame, names: list[str], fold: np.ndarray) -> tuple[np.ndarray, list[str]]:
    rr = np.stack([pq[n].to_numpy() for n in names], 1)  # (queries, grid)
    out, chosen = np.empty(len(pq)), []
    for k in range(FOLDS):
        held = fold == k
        best = int(np.argmax(rr[~held].mean(0)))
        out[held] = rr[held, best]
        chosen.append(names[best])
    return out, chosen


def frame(pack: Path, join: list[str]) -> tuple[Bench, pl.DataFrame, np.ndarray]:
    """The pack's dev split, its rows (row, qid, formula, stage2, join columns, and the release order if archived) and
    each query's truth-formula fold."""
    root = json.loads((pack / "binding.json").read_text())
    bench = Bench(pack / "dev", Path(root["request"]["data"]))
    n = bench.query_off[-1]
    qid = np.repeat(bench.queries["qid"].to_numpy(), np.diff(bench.query_off))
    cols = {"row": np.arange(n), "qid": qid, "formula": bench.rows["formula_code"], "stage2": bench.rows["stage2"]}
    cols |= {c: bench.rows[c] for c in join if c != "qid"}
    if "release" in bench.rows and np.isfinite(np.asarray(bench.rows["release"], float)).any():
        cols |= {"release": bench.rows["release"], "written": bench.rows["written"]}
    fold = np.array([int.from_bytes(hashlib.sha256(f.encode()).digest()[:8], "little") % FOLDS
                     for f in bench.queries["truth_formula"].to_list()])
    return bench, pl.DataFrame(cols), fold


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("arms", nargs="+", help="ARM=READ_DIR")
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--join", nargs="+", default=["qid", "drawing_id"])
    ap.add_argument("--roster", default="predicted")
    args = ap.parse_args()
    out = args.out
    reads = {k: Path(v) for k, v in (a.split("=", 1) for a in args.arms)}
    bench, rows, fold = frame(args.pack, args.join)
    out.mkdir(parents=True, exist_ok=True)
    summary, final = {}, None
    for arm, read in reads.items():
        pmi, b = terms(rows, read, args.join)
        scores = {f"{arm}:s{w}": pmi + w * b for w in W}
        scores[f"{arm}:incumbent"] = release(rows, pmi + b, 2.0)
        for a, w in product(A, W):
            scores[f"{arm}:r{a},{w}"] = release(rows, pmi + w * b, a)
        pq = per_query(bench, scores, args.roster)
        s_names, r_names = [f"{arm}:s{w}" for w in W], [f"{arm}:r{a},{w}" for a, w in product(A, W)]
        s_cf, s_chosen = crossfit(pq, s_names, fold)
        r_cf, r_chosen = crossfit(pq, r_names, fold)
        means = {k: float(pq[k].mean()) for k in s_names + r_names + [f"{arm}:incumbent"]}
        summary[arm] = {"standalone_crossfit": float(s_cf.mean()), "standalone_chosen": s_chosen,
                        "standalone_q": means[f"{arm}:s1.0"],
                        "standalone_best_insample": max((means[k], k) for k in s_names),
                        "release_crossfit": float(r_cf.mean()), "release_chosen": r_chosen,
                        "release_incumbent": means[f"{arm}:incumbent"],
                        "release_best_insample": max((means[k], k) for k in r_names), "grid": means}
        keep = pq.select("query_id", "qid", "panel", "stratum", "pool", "cls", "truth_retrieved").with_columns(
            pl.Series(f"{arm}:s_cf", s_cf), pl.Series(f"{arm}:r_cf", r_cf), pq[f"{arm}:s1.0"].alias(f"{arm}:q"),
            pq[f"{arm}:incumbent"].alias(f"{arm}:inc"),
            *[pq[f"{arm}:{src}_truth_scored"].alias(f"{arm}:{x}_truth_scored")
              for x, src in (("s_cf", "s1.0"), ("r_cf", "incumbent"), ("q", "s1.0"), ("inc", "incumbent"))])
        final = keep if final is None else final.join(keep.drop("qid", "panel", "stratum", "pool", "cls", "truth_retrieved"),
                                                      on="query_id")
        print(arm, json.dumps({k: v for k, v in summary[arm].items() if k != "grid"}), flush=True)
    final.write_parquet(out / "queries.parquet")
    cells = {}
    for kind in ("s_cf", "r_cf", "q", "inc"):
        names = [f"{arm}:{kind}" for arm in reads]
        for first in names:
            cells[first] = summarize(final, (first, *[x for x in names if x != first]
                                             + [f"{first.split(':')[0]}:{o}" for o in ("q", "inc") if o != kind]), 2000)
    (out / "twoterm.json").write_text(json.dumps({"arms": summary, "cells": cells}, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
