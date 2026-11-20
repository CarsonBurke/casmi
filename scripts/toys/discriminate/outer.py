"""The frozen outer test (folds 1-4): per arm RR by band, known-rival populations, matched membership, exposure,
and c2 / F on the same clean queries.

    python scripts/toys/discriminate/outer.py [--folds 1,2,3,4] ARM [ARM ...]      # reads runs/o_<arm>_f<fold>/

Known rivals: the truths a run trained on as positives (its fold's training series minus the inner dev series,
recomputed exactly as train.py draws them). Per test view, from every candidate's score:
  rr_known / rr_never  RR@25 of the truth ranked against known rivals only / against never-positive rivals only
  exposure             queries with no known rival in their list vs at least one
  matched membership   within one view, rivals of the same Tanimoto band, popularity bin and COCONUT/LOTUS
                       membership: the mean score percentile of known rivals minus that of never-positive ones
                       (percentile among all the view's rivals; 0 = no membership effect)
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data/tmp/toys_20261119/discriminate")
FOLDS = (1, 2, 3, 4)


def known_truths(q: pl.DataFrame, fold: int) -> set[int]:
    """Store rows of the truths train.py fitted for this fold (frac 1): training series minus the dev 10%."""
    rng = np.random.default_rng(0)
    train_q = q.filter((pl.col("tier") == "D") & (pl.col("fold") != fold))
    series = np.unique(train_q["series"].to_numpy())
    perm = rng.permutation(series)
    fit = perm[max(1, len(series) // 10):]
    return set(train_q.filter(pl.col("series").is_in(fit))["row"].to_list())


def rr(better: np.ndarray, tied: np.ndarray) -> np.ndarray:
    from casmi.metric import expected_rr

    return expected_rr(better, tied)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=",".join(map(str, FOLDS)))
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()
    folds = tuple(int(f) for f in args.folds.split(","))
    q = pl.read_parquet(DATA / "queries.parquet")
    cands = pl.read_parquet(DATA / "cands.parquet", columns=["row"]).with_row_index("cand")
    riv = pl.read_parquet(DATA / "rivals.parquet", columns=["row", "pc_literature", "member"])
    cands = cands.join(riv, on="row", how="left", maintain_order="left")
    lists = pl.read_parquet(DATA / "lists.parquet", columns=["qid", "cand", "is_true", "tan"])
    base = pl.read_parquet(DATA / "baselines.parquet").filter((pl.col("band") == "all") & ~pl.col("core"))
    for arm in args.arms:
        per_view, matched = [], []
        for f in folds:
            run = DATA / f"runs/o_{arm}_f{f}"
            test = pl.read_parquet(run / "test.parquet")
            sc = pl.read_parquet(run / "scores.parquet")
            known = known_truths(q, f)
            v_q = test.select("view", "qid")
            x = (sc.join(v_q, on="view").join(lists, on=["qid", "cand"], how="left")
                 .join(cands, on="cand", how="left")
                 .with_columns(known=pl.col("row").is_in(list(known)) & ~pl.col("is_true"),
                               pop=pl.col("pc_literature").fill_null(0).cut([0.5, 10, 100]),
                               band=pl.col("tan").cut([0.5, 0.7])))
            ts = x.filter("is_true").group_by("view").agg(ts=pl.col("score").max())
            x = x.filter(~pl.col("is_true")).join(ts, on="view")
            x = x.with_columns(pct=(pl.col("score").rank("average").over("view") / pl.len().over("view")))
            g = x.group_by("view").agg(
                bk=((pl.col("score") > pl.col("ts")) & pl.col("known")).sum(), tk=((pl.col("score") == pl.col("ts")) & pl.col("known")).sum(),
                bn=((pl.col("score") > pl.col("ts")) & ~pl.col("known")).sum(), tn=((pl.col("score") == pl.col("ts")) & ~pl.col("known")).sum(),
                n_known=pl.col("known").sum())
            # a list holding only the truth has no rival rows: keep it (no rival above it)
            per_view.append(test.join(g, on="view", how="left").fill_null(0).with_columns(fold=pl.lit(f)))
            st = x.group_by("view", "band", "pop", "member").agg(
                k=pl.col("pct").filter(pl.col("known")).mean(), n=pl.col("pct").filter(~pl.col("known")).mean(),
                nk=pl.col("known").sum(), nn=(~pl.col("known")).sum()).filter((pl.col("nk") > 0) & (pl.col("nn") > 0))
            matched.append(st)
        t = pl.concat(per_view, how="diagonal_relaxed")
        t = t.with_columns(rr_known=pl.Series(rr(t["bk"].to_numpy(), t["tk"].to_numpy())),
                           rr_never=pl.Series(rr(t["bn"].to_numpy(), t["tn"].to_numpy())),
                           exposed=pl.col("n_known") > 0)
        t = t.join(q.select("qid", "mol_id", "eval_pool"), on="qid", how="left")
        if folds == FOLDS:
            t.write_parquet(DATA / f"runs/outer_{arm}.parquet")
        agg = [pl.len().alias("n"), *[pl.col(f"rr_{b}").mean().round(3).alias(b) for b in ("all", "far", "mid", "near", "core", "noncore")],
               (pl.col("better_all") == 0).mean().round(3).alias("top1")]
        print(f"== {arm}: outer folds {folds}")
        print(t.select(agg))
        print("by known-rival exposure:")
        print(t.group_by("exposed").agg(*agg, pl.col("rr_known").mean().round(3), pl.col("rr_never").mean().round(3)).sort("exposed"))
        m = pl.concat(matched)
        d = (m["k"] - m["n"]).to_numpy()
        w = m["nk"].to_numpy()
        print(f"matched membership: strata {len(m)}, known-minus-never percentile {np.average(d, weights=w):+.3f} "
              f"(unweighted {d.mean():+.3f}; share of strata with known above never {np.mean(d > 0):.2f})")
        same = t.filter(pl.col("eval_pool").is_not_null()).select("mol_id", "eval_pool", pl.col("rr_all").alias(arm))
        cmp = same.join(base.pivot(on="scorer", index="mol_id", values="rr"), on="mol_id", how="left")
        print("clean eval queries, same queries:")
        print(cmp.group_by("eval_pool").agg(pl.len(), pl.col(arm).mean().round(3), pl.col("c2").mean().round(3),
                                            pl.col("c2").is_not_null().sum().alias("n_c2"),
                                            pl.col(arm).filter(pl.col("c2").is_not_null()).mean().round(3).alias(f"{arm}_on_c2"),
                                            pl.col("F").mean().round(3), pl.col(arm).filter(pl.col("F").is_not_null()).mean().round(3).alias(f"{arm}_on_F")))


if __name__ == "__main__":
    main()
