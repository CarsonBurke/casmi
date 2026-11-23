"""Rival-class within-query score shift between two reads of one matched scope (S1's counterfactual checks).

For each query, the scores of its catalogue rivals (and its truth) are z-scored within the query under the base
read and under the altered read (an intervention, or another conditioning). shift = z(altered) - z(base). The
shift is then averaged by rival class: NP-database member (COCONUT or LOTUS), and Enveda-180 training structure
under the given splits. The 95% intervals come from a bootstrap that resamples queries, so a query's rivals move
together. The MRR of the truth among the same rows (catalogue rivals, every roster row, ties at half) is reported
under both reads. It is a paired diagnostic, not bench's issued metric: on np113 under f844f216 it gives .126 where
bench's issued catalogue joint_mean gives .259.

    intervention_shift.py --roster R --base DIR [DIR ...] --altered DIR [DIR ...] --splits SPLITS [--channel C]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parents[4] / "data"
BOOT = 2000


def scores(dirs: list[Path], channel: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(d / "inverse.parquet", columns=["qid", "ik14", channel]) for d in dirs])


def e180_training(splits: Path) -> pl.DataFrame:
    held = np.load(splits / "train_excluded_mols.npy")
    return (pl.scan_parquet(DATA / "corpus/structures.parquet").filter(~pl.col("mol_id").is_in(held))
            .filter(pl.col("libs").list.contains("enveda-180"))
            .select(ik14=pl.col("key").str.slice(0, 14)).unique().collect())


def frame(roster: Path, base: list[Path], altered: list[Path], splits: Path, channel: str) -> pl.DataFrame:
    r = pl.read_parquet(roster, columns=["qid", "ik14", "is_true", "cat"]).filter(pl.col("cat") | pl.col("is_true"))
    for name, dirs in (("b", base), ("a", altered)):
        s = scores(dirs, channel).rename({channel: name})
        if s.select("qid", "ik14").is_duplicated().any():
            raise ValueError(f"duplicate (qid, ik14) rows in {dirs}")
        r = r.join(s, on=["qid", "ik14"], how="left")
        if r[name].null_count():
            raise ValueError(f"{r[name].null_count()} roster rows unscored in {dirs}")
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("qid")) / pl.col(c).std().over("qid")
    keys = r["ik14"].unique().implode()
    np_db = (pl.scan_parquet(DATA / "db/structures.parquet").filter(pl.col("ik14").is_in(keys))
             .select("ik14", np_db=pl.col("in_coconut") | pl.col("in_lotus")).unique("ik14").collect())
    return (r.with_columns(shift=z("a") - z("b"))
            .join(np_db, on="ik14", how="left").with_columns(pl.col("np_db").fill_null(False))
            .with_columns(e180_train=pl.col("ik14").is_in(e180_training(splits)["ik14"].implode())))


def reciprocal_ranks(r: pl.DataFrame, col: str) -> np.ndarray:
    truth = r.filter("is_true").select("qid", t=col)
    return (r.join(truth, on="qid").group_by("qid", maintain_order=True)
            .agg(rr=1.0 / (1 + (pl.col(col) > pl.col("t")).sum() + 0.5 * ((pl.col(col) == pl.col("t")).sum() - 1)))
            .sort("qid")["rr"].to_numpy())


def clustered(per_query: pl.DataFrame, rng: np.random.Generator) -> dict:
    """Mean of shift over rivals, with a query bootstrap: per_query holds each query's shift sum and count."""
    s, n = per_query["s"].to_numpy(), per_query["n"].to_numpy()
    draws = rng.integers(0, len(s), (BOOT, len(s)))
    boot = s[draws].sum(1) / np.maximum(n[draws].sum(1), 1)
    return {"queries": len(s), "rivals": int(n.sum()), "mean": float(s.sum() / n.sum()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def summarise(r: pl.DataFrame, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rivals = r.filter(~pl.col("is_true"))
    out = {"classes": {}}
    for label, cond in (("np_member", pl.col("np_db")), ("e180_train", pl.col("e180_train")),
                        ("other", ~pl.col("np_db") & ~pl.col("e180_train")), ("all", pl.lit(True))):
        g = rivals.filter(cond).group_by("qid").agg(s=pl.col("shift").sum(), n=pl.len())
        if len(g):
            out["classes"][label] = clustered(g, rng)
    truths = r.filter("is_true")
    out["truth_shift"] = float(truths["shift"].mean())
    rb, ra = reciprocal_ranks(r, "b"), reciprocal_ranks(r, "a")
    d = ra - rb
    boot = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    out["mrr"] = {"queries": len(d), "base": float(rb.mean()), "altered": float(ra.mean()),
                  "delta": float(d.mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roster", required=True, type=Path)
    p.add_argument("--base", required=True, nargs="+", type=Path)
    p.add_argument("--altered", required=True, nargs="+", type=Path)
    p.add_argument("--splits", required=True, type=Path, help="the arm's inverse-prepared/splits")
    p.add_argument("--channel", default="joint_mean")
    a = p.parse_args()
    result = summarise(frame(a.roster, a.base, a.altered, a.splits, a.channel))
    print(json.dumps({"channel": a.channel, "base": [str(d) for d in a.base],
                      "altered": [str(d) for d in a.altered]} | result, indent=1))


if __name__ == "__main__":
    main()
