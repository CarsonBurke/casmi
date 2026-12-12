"""Readings of the writer's reach against what W1's pool already holds (CPU).

    python -m casmi.aligned.reads pool                 # once: W1's pool per evaluation query (POOL)
    python -m casmi.aligned.reads reach DIR [DIR ...]  # each DIR a `casmi.aligned.reach` output of the eval set

`pool`: per evaluation query of `data/splits/queries.parquet`, from W1's served pool with its row sources
(`data/eval_v2g/pool.parquet`: `generated` by structural edits, `guided` by the guided generator) and W1's final
order (`casmi.e2s.evaluate.SERVED`'s `rank_score`): the pool's size, how many rows were made (generated or
guided; a made row can be a database row too, so the flags separate sources only where the truth cannot be retrieved:
C3), whether the truth is in the pool as a row that was not made, its rank in the whole pool and among the made rows.
The rank among made rows is the generator control at a matched budget, and a generous one: W1's order is its full
ranker's, which reads the spectra with every score W1 has.

`reach`: reach@k of each DIR (truth among the writer's k best distinct structures) per cell, beside W1's made rows
at the same k; then on the truths W1's pool lacks, where a writer is the only source; then by how near the truth is
to a structure the writer trained on (`data/aligned/novelty.parquet`, bands of max(prior_nn, train_nn)).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.aligned.novelty import OUT as NOVELTY
from casmi.aligned.pack import OUT as PACK
from casmi.aligned.reach import KS

POOL = PACK.parent / "w1pool.parquet"
FLAGS = PACK.parents[1] / "eval_v2g/pool.parquet"
BANDS = (0.0, 0.6, 0.7, 0.85, 1.01)  # under .5 holds under 1.5% of any cell's truths


def pool(out: Path) -> None:
    from casmi.e2s.evaluate import SERVED, SPLIT_QUERIES
    from casmi.queries import read_queries

    made = pl.col("generated") | pl.col("guided")
    order = dict(method="ordinal", descending=True)
    rows = pl.scan_parquet(FLAGS).select("qid", "ik14", "generated", "guided", "is_true").join(
        pl.scan_parquet(SERVED).select("qid", "ik14", "rank_score"), on=["qid", "ik14"], how="left")
    per = rows.with_columns(rank=pl.col("rank_score").rank(**order).over("qid"),
                            made_rank=pl.col("rank_score").rank(**order).over("qid", made)).group_by("qid").agg(
        n_pool=pl.len(), n_made=made.sum(), unranked=pl.col("rank_score").is_null().sum(),
        truth_rank=pl.col("rank").filter("is_true").min(), truth_retrieved=(~made & pl.col("is_true")).any(),
        truth_made_rank=pl.col("made_rank").filter(pl.col("is_true") & made).min()).collect(engine="streaming")
    q = read_queries(SPLIT_QUERIES).select("qid", "mol_id", "pool", "cls").join(per, on="qid", how="left")
    q = q.with_columns(pl.col("n_pool", "n_made", "unranked").fill_null(0), pl.col("truth_retrieved").fill_null(False))
    assert q["unranked"].sum() == 0, "a pool row W1 did not rank"
    print(f"{(q['n_pool'] == 0).sum()} of {len(q)} queries have no pool")
    q.write_parquet(out)
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=200):
        print(q.group_by("pool", "cls").agg(
            n=pl.len(), n_pool=pl.col("n_pool").median(), n_made=pl.col("n_made").median(),
            in_pool=pl.col("truth_rank").is_not_null().mean().round(3), retrieved=pl.col("truth_retrieved").mean().round(3),
            **{f"made@{k}": (pl.col("truth_made_rank") <= k).fill_null(False).mean().round(3) for k in KS}).sort("pool", "cls"))


def reach_tables(rows: pl.DataFrame, w1: pl.DataFrame, novelty: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The three readings of one reach output's rows (qid = mol_id, pool, cls, rank)."""
    t = rows.select("mol_id", "pool", "cls", "rank").join(w1.select("mol_id", "truth_rank", "truth_made_rank"), on="mol_id", how="left").join(
        novelty.filter(set="eval").select("mol_id", nn=pl.max_horizontal("prior_nn", "train_nn")), on="mol_id", how="left")
    hit = {f"reach@{k}": (pl.col("rank") <= k).fill_null(False).mean().round(3) for k in KS}
    w1_made = {f"w1_made@{k}": (pl.col("truth_made_rank") <= k).fill_null(False).mean().round(3) for k in KS}
    band = pl.col("nn").cut(list(BANDS[1:-1]), left_closed=True).alias("nn_band")
    cell = ["pool", "cls"]
    return {"cells": t.group_by(cell).agg(n=pl.len(), **hit, **w1_made).sort(cell),
            "outside_w1_pool": t.filter(pl.col("truth_rank").is_null()).group_by(cell).agg(n=pl.len(), **hit).sort(cell),
            "by_novelty": t.with_columns(band).group_by(*cell, "nn_band").agg(n=pl.len(), **hit, **w1_made).sort(*cell, "nn_band")}


def board(tb: Path, tables: dict[str, pl.DataFrame], step: int, formula_only: bool) -> None:
    """A reach output's tables into the run's TensorBoard at its checkpoint's step: reach/<pool>_<cls>_at_<k> (the
    share of evaluation queries whose truth the writer wrote within rank k), reach_outside_w1/ (the queries whose
    truth W1's pool lacks: what only generation can score), reach_novelty/ (by the truth's nearest training or prior
    structure), and W1's generator on the same queries as reach/w1_made_...; the formula-only control under
    reach_formula_only*/."""
    from casmi.tb import SummaryWriter

    arm = "reach_formula_only" if formula_only else "reach"
    writer = SummaryWriter(tb)
    for name, section in (("cells", arm), ("outside_w1_pool", f"{arm}_outside_w1"), ("by_novelty", f"{arm}_novelty")):
        for row in tables[name].iter_rows(named=True):
            cell = "_".join(str(row[k]) for k in ("pool", "cls") if k in row)
            if "nn_band" in row:  # "[0.6, 0.7)": the band's lower edge names it
                cell += "_nn_from_" + str(row["nn_band"]).strip("[(").split(",")[0].replace("-inf", "0")
            for k, x in row.items():
                if k.startswith("reach@") or (k.startswith("w1_made@") and name == "cells" and not formula_only):
                    kind, at = k.split("@")
                    head = cell if kind == "reach" else f"w1_made_{cell}"
                    writer.add_scalar(f"{section}/{head}_at_{at}", x, step)
    writer.close()


def tables(d: Path, pool: Path = POOL) -> dict[str, pl.DataFrame]:
    """`reach_tables` of the reach output `d` (of the evaluation queries), written beside its rows."""
    out = reach_tables(pl.read_parquet(d / "rows.parquet"), pl.read_parquet(pool), pl.read_parquet(NOVELTY))
    for name, table in out.items():
        table.write_parquet(d / f"{name}.parquet")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("pool", "reach"))
    ap.add_argument("dirs", nargs="*", type=Path)
    ap.add_argument("--pool", type=Path, default=POOL)
    args = ap.parse_args()
    if args.stage == "pool":
        pool(args.pool)
        return
    for d in args.dirs:
        report = json.loads((d / "report.json").read_text())
        assert report["set"] == "eval", "W1's pool is of the evaluation queries"
        print(f"\n== {d}: step {report['step']}, formula only {report['formula_only']}, {report['draws']} draws")
        out = tables(d, args.pool)
        for name, table in out.items():
            with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200):
                print(name, table)
        board(Path(report["run"]) / "tb", out, report["step"], report["formula_only"])


if __name__ == "__main__":
    main()
