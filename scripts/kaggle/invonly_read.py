"""The inverse-only token pair's dev read (`invonly_rescore.py`'s scores): each query's known candidates ranked by
`inv_mean` alone under timstof (submission A) and under qtof (B), RR@25 per query, by pool x class and stratum, and on
the ranker lab's board mixes (`lab.BOARDW`: np and pub equal within the board's class mix; `lab.BOARD14W`: with the
board posterior's e180-like share), under the lab's obscurity weights, at which the popularity prior alone reproduces
the board's prior-only probe. Paired B - A with the lab's family-cluster bootstrap (90%).

RR@25 reads the board's 25-answer list: a query's candidates are distinct InChIKey14s (the pool's rows), the truth's
rank is its expected rank under ties, and a truth below 25, or absent (a novel truth), scores 0.

usage: invonly_read.py OUT_DIR   (reads OUT_DIR/scores.parquet; writes read.json, per_query.parquet)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranker"))
import lab  # noqa: E402  (the lab's query table, board mixes and family bootstrap)
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.eval.report import query_weights  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

ARMS = {"A": "inv_mean_timstof", "B": "inv_mean_qtof"}
CUT = 25


def rr_at(scores: pl.DataFrame, column: str) -> pl.DataFrame:
    """(qid, rr): the truth's reciprocal expected rank among its query's rows by `column`, 0 below CUT or absent."""
    s = pl.col(column)
    ranked = scores.with_columns(
        above=(s.rank("min", descending=True).over("qid") - 1).cast(pl.Float64),
        ties=pl.len().over("qid", column).cast(pl.Float64))
    truth = (ranked.filter("is_true").group_by("qid")
             .agg(rank=(pl.col("above") + (pl.col("ties") + 1) / 2).min()))
    return (scores.select("qid").unique().join(truth, on="qid", how="left")
            .select("qid", rr=pl.when(pl.col("rank") <= CUT).then(1 / pl.col("rank")).otherwise(0.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    scores = pl.read_parquet(args.out / "scores.parquet")
    if scores.select(pl.struct("qid", "ik14").is_duplicated().any()).item():
        raise SystemExit("a query's candidates are not distinct InChIKey14s")
    per = None
    for arm, column in ARMS.items():
        rr = rr_at(scores, column).rename({"rr": arm})
        per = rr if per is None else per.join(rr, on="qid")
    q = pl.read_parquet(lab.LAB / "queries.parquet", columns=["qid", "pool", "cls", "family", "member"])
    w = query_weights(read_queries(lab.DATA / "splits/queries.parquet"), pl.read_parquet(lab.R.S2 / "popularity.parquet"),
                      pools={"np": 1.0, "pub": 1.0})
    q = (q.join(w, on="qid", how="left").with_columns(
        w_obs=(pl.col("w") / pl.col("w").mean().over("pool", "cls")).fill_null(1.0),
        cell=pl.col("pool") + "/" + pl.col("cls"),
        unit=pl.col("pool") + pl.when("member").then(pl.lit("·member")).otherwise(pl.lit("·non"))).drop("w"))
    per = per.with_columns(pl.col("qid").cast(q.schema["qid"])).join(q, on="qid", how="inner").sort("qid")
    per.write_parquet(args.out / "per_query.parquet")

    a, b = per["A"].to_numpy(), per["B"].to_numpy()
    fam, cell = per["family"].to_numpy(), per["cell"].to_numpy()
    report = {"queries": per.height, "cut": CUT}
    for key in ("cell", "unit", "pool"):
        groups = report.setdefault(key, {})
        for (g,), part in per.group_by(key, maintain_order=True):
            d = (part["B"] - part["A"]).to_numpy()
            ids, inv = np.unique(part["family"].to_numpy(), return_inverse=True)
            rng = np.random.default_rng(0)
            sums, counts = np.bincount(inv, weights=d), np.bincount(inv)
            pick = rng.integers(0, len(ids), size=(2000, len(ids)))
            means = sums[pick].sum(1) / counts[pick].sum(1)
            groups[g] = {"n": part.height, "A": float(part["A"].mean()), "B": float(part["B"].mean()),
                         "B-A": float(d.mean()), "ci90": [float(np.quantile(means, .05)), float(np.quantile(means, .95))]}
    for name, mix in lab.mixes(True).items():
        level = {arm: lab.mix_mean(x, per, mix) for arm, x in (("A", a), ("B", b))}
        boot = lab.cluster_boot((b - a)[:, None], cell, fam, mix, qw=per["w_obs"].to_numpy())[:, 0]
        report[name] = {**level, "B-A": level["B"] - level["A"],
                        "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))]}
    (args.out / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("queries", "pool", "boardw", "board14w")}, indent=1))


if __name__ == "__main__":
    main()
