"""Correct candidate-score calibration for scaffold multiplicity on frozen rosters."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.cache import random_access
from casmi.chem import morgan_cache, pack_morgan
from scripts.rerank.allocate import GRAPH, ISOMERS, ISSUED, MANIFEST, REFERENCE
from scripts.rerank.f0_centre import formula_family
from scripts.rerank.f0_centre_read import uncertainty

OUT = Path("data/tmp/cached_rerank_20261120")
GRID = [(a, h) for a in (0., .1, .25, .5) for h in (0., .15, .35, .7)]


def fingerprints(cands):
    bind, = GRAPH.glob("rdkit-*/graph_drawn_a9_b3_387346d8e26b/database.json")
    g = json.loads(bind.read_text())
    if g["store_build"] != json.loads((ISOMERS / "meta.json").read_text())["build"]:
        raise ValueError("fingerprints do not use the graph store's row IDs")
    db = np.load(ISOMERS / "fp.npy", mmap_mode="r")
    random_access(db)
    sids = cands["sid"].fill_null(-1).to_numpy()
    valid = (sids >= 0) & (sids < len(db))
    fp = np.zeros((len(cands), 32), np.uint64)
    rows, loc = np.unique(sids[valid], return_inverse=True)
    fp[valid] = db[rows][loc]
    off = np.flatnonzero(~valid)
    if len(off):
        cache = morgan_cache()
        req = cands[off].select("smiles").with_columns(at=pl.Series(off))
        hit = req.join(cache.found(req["smiles"].drop_nulls()), on="smiles", validate="m:1")
        cols = cache.columns()
        rows, loc = np.unique(hit["row"].to_numpy(), return_inverse=True)
        fp[hit["at"].to_numpy()] = pack_morgan(cols["idx"], cols["off"], rows)[loc]
    return fp


def clusters(fp):
    labels = np.full(len(fp), -1, np.int64)
    nonempty = fp.any(axis=1)
    counts = np.bitwise_count(fp).sum(axis=1)
    for i in range(len(fp)):
        if labels[i] >= 0:
            continue
        labels[i] = i
        if not nonempty[i]:
            continue
        at = np.flatnonzero((labels < 0) & nonempty)
        common = np.bitwise_count(fp[at] & fp[i]).sum(axis=1)
        # 10 * Tanimoto numerator >= 7 * denominator.
        labels[at[17 * common >= 7 * (counts[at] + counts[i])]] = i
    return labels


@njit(cache=True)
def reorder(score, labels, a, h):
    n = len(score)
    size = np.bincount(labels, minlength=n)
    chosen = np.zeros(n, np.int64)
    pending = score - a * np.log(size[labels])
    order = np.empty(min(25, n), np.int64)
    for i in range(len(order)):
        at = np.argmax(pending - h * np.log1p(chosen[labels]))
        order[i] = at
        pending[at] = -np.inf
        chosen[labels[at]] += 1
    return order


def rosters():
    ship = pl.read_parquet(ISSUED).select(
        "qid", "metric_key", "sid", "smiles", order="issued_rank").with_columns(
            s=-pl.col("order").cast(pl.Float64).log())
    w1 = (pl.scan_parquet(MANIFEST / "rows.parquet")
          .filter(pl.col("source") == "listed", pl.col("metric_key").is_not_null(), pl.col("w1_raw_rank") <= 100)
          .sort("qid", "w1_raw_rank", "ik14").unique(["qid", "metric_key"], keep="first", maintain_order=True)
          .select("qid", "metric_key", sid="issued_sid", smiles="issued_smiles", order="w1_raw_rank", s="w1_score")
          .collect())
    return {"shipped25": ship, "w1_top100": w1}


def evaluate(rows, q, reference):
    rows = rows.sort("qid", "order").join(q.select("qid", "key"), on="qid", maintain_order="left")
    packed = fingerprints(rows)
    qid = rows["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(qid[1:] != qid[:-1]) + 1, len(rows)]
    s = rows["s"].to_numpy()
    hit = (rows["metric_key"] == rows["key"]).to_numpy()
    result = np.zeros((len(GRID), len(q)))
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        labels = clusters(packed[lo:hi])
        score = s[lo:hi].copy()
        # Score temperature is fixed within each query and positive, preserving incumbent order.
        finite = np.isfinite(score)
        if finite.any():
            score[~finite] = score[finite].min() - 1.
        else:
            score[:] = 0.
        score = (score - score[0]) / max(np.std(score), .01)
        for j, (a, h) in enumerate(GRID):
            at = reorder(score, labels, a, h)
            wins = np.flatnonzero(hit[lo + at])
            result[j, qid[lo]] = 1. / (wins[0] + 1) if len(wins) else 0.
    np.testing.assert_allclose(result[0], reference, atol=1e-12, rtol=0)
    return result, int((~packed.any(axis=1)).sum())


def summary(q, result, based):
    folds = q["fold"].to_numpy()
    weights = q["judge_weight"].to_numpy()
    delta = result - result[0]
    cv = np.zeros(len(q))
    picks = []
    for fold in range(5):
        train = folds != fold
        j = int(np.argmax(delta[:, train] @ weights[train]))
        cv[~train] = result[j, ~train]
        picks.append(dict(fold=fold, size=GRID[j][0], hedge=GRID[j][1]))
    t = q.select("qid", "pool", "cls", "family", "judge_weight").with_columns(
        incumbent=pl.Series(result[0]), rerank=pl.Series(cv), delta=pl.Series(cv - result[0]))
    cells = []
    for key, sub in [(("all", "all"), t), *t.group_by("pool", "cls")]:
        for weighting, w in (("uniform", pl.lit(1.)), ("judge", pl.col("judge_weight"))):
            x = sub.with_columns(weight=w)
            weight = x["weight"].sum()
            if weight <= 0.:
                continue
            before, after, gain = x.select((pl.col("incumbent", "rerank", "delta") * pl.col("weight")).sum() / weight).row(0)
            cells.append(dict(roster=based, pool=key[0], cls=key[1], weight=weighting, n=len(x),
                              before=before, after=after, gain=gain,
                              cluster90=uncertainty(x, "delta") if key[0] == "all" else None))
    grid = [dict(size=a, hedge=h, judge_gain=float(d @ weights / weights.sum()), uniform_gain=float(d.mean()))
            for (a, h), d in zip(GRID, delta, strict=True)]
    return t.with_columns(roster=pl.lit(based)), dict(cells=cells, picks=picks, grid=grid)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        q = (pl.read_parquet(MANIFEST / "queries.parquet").sort("qid")
             .with_columns(pl.col("judge_weight").fill_null(0), family=pl.col("formula").map_elements(
                 formula_family, return_dtype=pl.String))
             .with_columns(fold=pl.col("family").hash(0) % 5))
        ref = pl.read_parquet(REFERENCE, columns=["qid", "release"]).sort("qid")["release"].to_numpy()
        wref = (pl.read_parquet("data/tmp/rerank_20261119/allocation_queries.parquet")
                .filter(pl.col("arm") == "w1").sort("qid")["rr"].to_numpy())
        all_results, report = [], {}
        for name, rows in rosters().items():
            results, missing = evaluate(rows, q, ref if name == "shipped25" else wref)
            t, stats = summary(q, results, name)
            all_results.append(t)
            report[name] = stats | {"missing_fps": missing, "candidates": len(rows)}
        pl.concat(all_results).write_parquet(OUT / "cluster_queries.parquet")
    report["scope"] = scope.report()
    (OUT / "cluster.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["cells"][:2] for k, v in report.items() if k != "scope"}, indent=2))


if __name__ == "__main__":
    main()
