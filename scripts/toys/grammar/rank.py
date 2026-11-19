"""Toy T-D: the truth's rank in its closure list (`lists.py`) under each score: the spectrum-free closure priors
(s1..s4 = P1..P4), c2's q (`writer_prior` without spectra, `writer_canon` with them) and fwd-v2 F (`score.py`).

Two reads per score:
- oracle: the truth is always a row, so its rank says how well the score orders the prior's top 1,000 near isomers;
- pipeline: the list is what the prior put first; a truth outside it scores 0 (RR@25 over all reached targets).
Ties take the expected rank; an unscored row (no spelling, no featurisation) ranks last. Each cell is read on the
targets whose truth every score covers (`n` of `n_targets`, `covered` per score); `all_targets_mrr` keeps the others
with the unscored truth ranked last. P1 and P3 are re-ranks of P4's list (rows scored on their best-P4 cut), not
the standalone priors.

Fast-key lists: rivals above the truth inside a score's top 25 are standardised to the metric key (RDKit, that set
only); a rival carrying any of the truth's `own_keys` is dropped and rivals sharing a metric key count once.

    python rank.py LISTS_DIR [PRIOR.parquet: id, in_prior]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, Workers, process

TOP = 25
LABELS = {"s1": "P1 re-rank of P4 list", "s3": "P3 re-rank of P4 list", "s4": "P4", "writer_prior": "c2 q prior",
          "writer_canon": "c2 q with spectra", "fwd_ll": "F ll (high-res)", "fwd_explained": "F explained (high-res)",
          "p4+writer_prior": "P4 + q prior (rank avg)"}


def ranks(g: pl.DataFrame, score: str) -> tuple[int, int, list[int]]:
    """(rows strictly above the truth, rows tied with it including itself, the above rows within TOP) of one
    target."""
    s = g[score].fill_null(-np.inf).to_numpy().astype(np.float64)
    t = int(np.flatnonzero(g["is_true"].to_numpy())[0])
    above = np.flatnonzero(s > s[t])
    return len(above), int((s == s[t]).sum()), above[np.argsort(-s[above])][:TOP].tolist()


def rr(greater: int, ties: int) -> float:
    r = np.arange(greater + 1, greater + ties + 1)
    return float(np.where(r <= TOP, 1.0 / r, 0.0).mean())


def _metric(smiles: list[str]) -> tuple[list[str | None], dict]:
    from rdkit import RDLogger
    from casmi.generate.cuts import standardise
    RDLogger.DisableLog("rdApp.*")
    return [(standardise(s) or (None, None))[1] if s else None for s in smiles], process()


if __name__ == "__main__":
    lists = Path(sys.argv[1])
    prior = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].endswith(".parquet") else None
    with Scope() as scope:
        rows = pl.read_parquet(lists / "rows.parquet").hstack(pl.read_parquet(lists / "scores.parquet"))
        fast = json.loads((lists / "lists.json").read_text()).get("key") == "fast"
        targets = pl.read_parquet(lists / "targets.parquet")
        if prior is not None:
            targets = targets.join(pl.read_parquet(prior), on="id", how="left")
        scores = [c for c in ("s1", "s3", "s4", "writer_prior", "writer_canon", "fwd_ll", "fwd_explained")
                  if c in rows.columns and rows[c].is_not_null().any()]
        # diagnostic fusion: the c2 prior and P4 by rank average inside each list
        rows = rows.with_columns(
            (pl.col("s4").rank("average").over("tid") + pl.col("writer_prior").fill_null(-1e30).rank("average").over("tid"))
            .alias("p4+writer_prior"))
        scores.append("p4+writer_prior")
        per, above = [], {}
        for (tid,), g in rows.group_by("tid", maintain_order=True):
            rec = {"tid": tid, "n": g.height}
            for sc in scores:
                gt, eq, a = ranks(g, sc)
                rec[f"g:{sc}"], rec[f"e:{sc}"] = gt, eq
                if fast and gt < TOP and a:
                    above[(tid, sc)] = g[a]["smiles"].to_list(), set(g.filter("is_true")["own_keys"][0])
            truth = g.filter("is_true")
            for sc in scores:
                rec[f"c:{sc}"] = truth[sc][0] is not None
            per.append(rec)
        per = pl.DataFrame(per)
        workers = Workers()
        if above:  # exact keys for the rivals that decide RR@25
            todo = sorted({s for v in above.values() for s in v[0] if s})
            chunks = [todo[i:i + 64] for i in range(0, len(todo), 64)]
            key = {}
            with mp.get_context("forkserver").Pool(8) as pool:
                for chunk, (k, usage) in zip(chunks, pool.imap(_metric, chunks)):
                    key.update(zip(chunk, k))
                    workers.add(usage)
            fix = []
            for (tid, sc), (smiles, truth) in above.items():
                seen, drop = set(), 0
                for k in (key.get(s) for s in smiles):
                    if k is None:
                        continue
                    if k in truth or k in seen:
                        drop += 1
                    seen.add(k)
                fix.append({"tid": tid, "score": sc, "drop": drop})
            fix = pl.DataFrame(fix)
            for sc in scores:
                d = fix.filter(pl.col("score") == sc).select("tid", pl.col("drop").alias("_d"))
                per = per.join(d, on="tid", how="left").with_columns((pl.col(f"g:{sc}") - pl.col("_d").fill_null(0)).alias(f"g:{sc}")).drop("_d")
            exact = {"rivals_checked": len(todo), "tautomer_or_duplicate_drops": int(fix["drop"].sum()),
                     "targets_changed": int(fix.filter(pl.col("drop") > 0)["tid"].n_unique())}
        else:
            exact = None
    t = targets.join(per, on="tid")
    out = {"lists": str(lists), "targets": t.height, "in_list": float(t["in_list"].mean()), "exact": exact,
           "scope": scope.report(), "workers": workers.report(), "cells": {}}
    cells = [("all", t)]
    if "in_prior" in t.columns:
        cells += [("c2-prior-clean", t.filter(~pl.col("in_prior"))), ("c2-prior-member", t.filter("in_prior"))]
    out["labels"] = LABELS
    for name, g0 in cells:
        # every score is read on the same targets: those whose truth all of them score (`common`); `covered` gives
        # each score's own count, and `all_targets_mrr` the reading with an unscored truth ranked last
        common = pl.all_horizontal([pl.col(f"c:{sc}") for sc in scores])
        g = g0.filter(common)
        c = {"n_targets": g0.height, "n": g.height, "in_list": float(g["in_list"].mean()),
             "list_median": float(g["n"].median()), "covered": {sc: int(g0[f"c:{sc}"].sum()) for sc in scores}}
        for sc in scores:
            gt, eq = g[f"g:{sc}"].to_numpy(), g[f"e:{sc}"].to_numpy()
            r = gt + (eq + 1) / 2
            oracle = np.array([rr(a, b) for a, b in zip(gt, eq)])
            whole = np.array([rr(a, b) for a, b in zip(g0[f"g:{sc}"].to_numpy(), g0[f"e:{sc}"].to_numpy())])
            c[sc] = {"oracle_mrr": float(oracle.mean()), "oracle_top1": float(np.mean(1.0 / eq * (gt == 0))),
                     "oracle_at25": float(np.mean(np.clip((TOP - gt) / eq, 0, 1))), "oracle_median_rank": float(np.median(r)),
                     "pipeline_mrr": float(np.where(g["in_list"].to_numpy(), oracle, 0.0).mean()),
                     "all_targets_mrr": float(whole.mean())}
        out["cells"][name] = c
    t.write_parquet(lists / "ranks.parquet")
    (lists / "ranks.json").write_text(json.dumps(out, indent=1))
    for name, c in out["cells"].items():
        print(f"== {name}  n {c['n']} of {c['n_targets']} (covered {c['covered']})  in_list {c['in_list']:.3f}  "
              f"list median {c['list_median']:.0f}")
        for sc in scores:
            v = c[sc]
            print(f"  {LABELS.get(sc, sc):28s} oracle MRR {v['oracle_mrr']:.3f} top1 {v['oracle_top1']:.3f} @25 {v['oracle_at25']:.3f} "
                  f"median rank {v['oracle_median_rank']:7.1f} | pipeline MRR {v['pipeline_mrr']:.3f}")
    print(json.dumps({"exact": exact, "scope": scope.report()}, indent=1))
