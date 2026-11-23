"""The token's qtof - own RR@25 change on np, pub and e180 queries, split by whether the truth is a training structure of W1's
v3_frag (data/splits): an Enveda-180 training structure (token_axis's membership) or any library's. By class, families
resampled. Existing outputs only (the token rescore, token_axis's per-row axis). The structure-or-calibration record,
casmi-ce's addition.
usage: token_trained.py AXIS_PARQUET OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

D = Path("/home/marvin/Documents/repositories/casmi/data")
TOKEN = D / "tmp/kaggle_20261122/token/scores.parquet"
BOOT = 1000
rng = np.random.default_rng(0)


def rr(frame: pl.DataFrame, col: str) -> pl.DataFrame:
    best = frame.group_by("qid").agg(t=pl.col(col).filter("is_true").max())
    return (frame.join(best, on="qid").group_by("qid")
            .agg(rank=(pl.col(col) > pl.col("t")).sum() + 1, listed=pl.col("t").is_not_null().first())
            .select("qid", pl.when(pl.col("listed") & (pl.col("rank") <= 25)).then(1 / pl.col("rank"))
                    .otherwise(0.0).alias(col)))


def ci(x: np.ndarray, fam: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0}
    _, g = np.unique(fam, return_inverse=True)
    s, c = np.bincount(g, x), np.bincount(g)
    boot = [s[p].sum() / c[p].sum() for p in (rng.integers(0, len(s), len(s)) for _ in range(BOOT))]
    return {"mean": round(float(x.mean()), 4), "ci90": [round(float(v), 4) for v in np.quantile(boot, [.05, .95])],
            "n": int(len(x))}


if __name__ == "__main__":
    axis_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    axis = pl.read_parquet(axis_path, columns=["qid", "ik14", "is_true", "pool", "family", "a_u_other"])
    tok = pl.read_parquet(TOKEN, columns=["qid", "ik14", "inv_mean_own", "inv_mean_qtof"])
    assert tok.select("qid", "ik14").equals(axis.select("qid", "ik14"))
    t = axis.hstack(tok.select("inv_mean_own", "inv_mean_qtof"))
    cls = pl.read_parquet(D / "tmp/ranker_20261121/queries.parquet", columns=["qid", "cls", "truth_key"]).with_columns(
        pl.col("qid").cast(pl.UInt32))
    meta = pl.read_parquet(D / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib", "high_res"]).with_row_index("spec")
    trained = meta.filter(pl.col("high_res") & ~pl.col("mol_id").is_in(np.load(D / "splits/train_excluded_mols.npy").tolist())
                          & ~pl.col("spec").is_in(np.load(D / "splits/train_excluded_spectra.npy").tolist()))
    keys = pl.read_parquet(D / "corpus/structures.parquet", columns=["mol_id", "key"])
    any_keys = keys.filter(pl.col("mol_id").is_in(trained["mol_id"].unique().implode()))["key"]
    e180_keys = keys.filter(pl.col("mol_id").is_in(trained.filter(pl.col("lib") == "enveda-180")["mol_id"].unique()
                                                   .implode()))["key"]
    q = (t.filter(pl.col("pool").is_in(["np", "pub", "e180"])).group_by("qid")
         .agg(pl.col("pool").first(), pl.col("family").first()).join(cls, on="qid"))
    q = q.with_columns(stratum=pl.when(pl.col("truth_key").is_in(e180_keys.implode())).then(pl.lit("e180_trained"))
                       .when(pl.col("truth_key").is_in(any_keys.implode())).then(pl.lit("other_trained"))
                       .otherwise(pl.lit("novel")))
    f = t.filter(pl.col("qid").is_in(q["qid"].implode()))
    r = rr(f, "inv_mean_own").join(rr(f, "inv_mean_qtof"), on="qid").join(q, on="qid")
    r = r.with_columns(delta=pl.col("inv_mean_qtof") - pl.col("inv_mean_own"))
    # the truth's within-query axis AUC (high = lifted by qtof)
    ax = (f.with_columns(rk=pl.col("a_u_other").rank("average").over("qid"), n=pl.len().over("qid"))
          .filter("is_true").group_by("qid").agg(auc=((pl.col("rk") - 1) / (pl.col("n") - 1)).max()))
    r = r.join(ax, on="qid", how="left")
    report = {"truth_keys_resolved": int(q["truth_key"].is_not_null().sum()), "queries": q.height,
              "share_by_pool": q.group_by("pool", "stratum").len().sort("pool", "stratum").rows(),
              "share_by_pool_cls": q.group_by("pool", "cls", "stratum").len().sort("pool", "cls", "stratum").rows()}
    cells = {}
    for keys_ in (("stratum",), ("pool", "stratum"), ("pool", "cls", "stratum"), ("cls", "stratum")):
        for k, g in r.group_by(keys_):
            name = "/".join(map(str, k))
            cells[name] = {"delta": ci(g["delta"].to_numpy(), g["family"].to_numpy()),
                           "own": round(float(g["inv_mean_own"].mean()), 4), "qtof": round(float(g["inv_mean_qtof"].mean()), 4),
                           "truth_axis_auc": round(float(g["auc"].drop_nulls().mean()), 4) if g["auc"].drop_nulls().len() else None}
    report["cells"] = dict(sorted(cells.items()))
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
