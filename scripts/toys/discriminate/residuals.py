"""Classify a run's residual errors: is the rival that outranks the truth separable by ion formulas alone?

    python scripts/toys/discriminate/residuals.py [--dh K] RUN [RUN ...]

For every read view whose truth is not first, each rival ranked above it (of the run's top 5): the view's tokens
that one of the two candidates' bond-cleavage fragments (k <= 3, H within +-DH, as frag reads them) explains and
the other does not, as a share of the view's matched weight (wmax). Classes, by d = truth_only - rival_only:
  truth  d >= SEP: the truth explains observed ions the rival cannot; the evidence is in the formulas and the
         scorer did not use it (a model failure)
  rival  d <= -SEP: the rival's fragments explain more of the spectrum than the truth's (ions the truth makes by
         rearrangement or H transfer outside the k <= 3 / +-DH reading): the representation points the wrong way
  tied   |d| < SEP: the two explain the same observed ions; separating them needs intensities (the observability
         regime toy-observe measures)
Support (Astra's correction: equal net weight is not equal support): `support` identical when the two explain
exactly the same tokens (truth_only = rival_only = 0), small when they differ by < SEP of the weight, else differ.
Writes runs/<run>/residuals.parquet (`--dh` other than 3: residuals_dh<k>.parquet); prints the classes of the top
rival by Tanimoto band.
"""

from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data/tmp/toys_20261119/discriminate")
DH = 3
SEP = 0.05
WMAX = 32  # wmax column of the token features (16 element counts, 16 loss counts, then wmax)


def explained(pack: dict, cand: int, gid: np.ndarray, h: np.ndarray, dh: int = DH) -> np.ndarray:
    a, b = pack["frag_off"][cand], pack["frag_off"][cand + 1]
    fk = pack["frag_heavy"][a:b].astype(np.int64) * 256 + pack["frag_h"][a:b].astype(np.int64)
    keys = np.unique((fk[:, None] + np.arange(-dh, dh + 1)).ravel())
    return np.isin(gid.astype(np.int64) * 256 + h, keys)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dh", type=int, default=DH, help="H window of an explanation")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    pack = {k: np.load(DATA / f"pack/{k}.npy", mmap_mode="r") for k in ("frag_off", "frag_heavy", "frag_h")}
    v = np.load(DATA / "views.npz")
    t_off, gid, h, w = v["t_off"], v["gid"], v["h"].astype(np.int64), v["feats"][:, WMAX]
    lists = pl.read_parquet(DATA / "lists.parquet", columns=["qid", "cand", "is_true", "tan"])
    for run in args.runs:
        test = pl.read_parquet(DATA / f"runs/{run}/test.parquet")
        rows = []
        for r in test.filter(pl.col("better_all") > 0).iter_rows(named=True):
            lq = lists.filter(pl.col("qid") == r["qid"])
            truth = int(lq.filter("is_true")["cand"][0])
            tan = dict(zip(lq["cand"].to_list(), lq["tan"].to_list(), strict=True))
            a, b = t_off[r["view"]], t_off[r["view"] + 1]
            g, hh, ww = gid[a:b], h[a:b], w[a:b]
            et = explained(pack, truth, g, hh, args.dh)
            for rank, c in enumerate(r["top_cands"][:min(5, r["better_all"])]):
                if c == truth:
                    continue
                ec = explained(pack, c, g, hh, args.dh)
                tot = max(ww.sum(), 1e-9)
                rows.append({"qid": r["qid"], "view": r["view"], "rank": rank, "cand": c, "tan": tan[c],
                             "truth_only": float(ww[et & ~ec].sum() / tot), "rival_only": float(ww[ec & ~et].sum() / tot),
                             "truth_expl": float(ww[et].sum() / tot), "rival_expl": float(ww[ec].sum() / tot)})
        res = pl.DataFrame(rows).with_columns(d=pl.col("truth_only") - pl.col("rival_only"))
        res = res.with_columns(cls=pl.when(pl.col("d") >= SEP).then(pl.lit("truth")).when(pl.col("d") <= -SEP)
                               .then(pl.lit("rival")).otherwise(pl.lit("tied")),
                               support=pl.when((pl.col("truth_only") == 0) & (pl.col("rival_only") == 0)).then(pl.lit("identical"))
                               .when(pl.col("truth_only") + pl.col("rival_only") < SEP).then(pl.lit("small")).otherwise(pl.lit("differ")),
                               band=pl.col("tan").cut([0.3, 0.5, 0.7, 0.85], labels=["<.3", ".3-.5", ".5-.7", ".7-.85", ">=.85"]))
        res.write_parquet(DATA / f"runs/{run}/residuals{'' if args.dh == DH else f'_dh{args.dh}'}.parquet")
        top = res.filter(pl.col("rank") == 0)
        print(run, "views with the truth not first:", len(test.filter(pl.col("better_all") > 0)), "of", len(test))
        print(top.group_by("band").agg(pl.len(), *[(pl.col("cls") == c).mean().round(3).alias(c) for c in ("truth", "rival", "tied")],
                                       pl.col("truth_only").mean().round(3), pl.col("rival_only").mean().round(3)).sort("band"))
        print(top.group_by("cls", "support").len().sort("cls", "support"))


if __name__ == "__main__":
    main()
