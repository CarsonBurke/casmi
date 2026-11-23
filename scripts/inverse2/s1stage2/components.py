"""S1-P through stage 2, the CPU half after `score.py`: the release-train components (lab.py `variant --replace`) and
the standalone read.

Components (OUT/components/<arm>.parquet: qid u32, ik14, the six native stage-2 inverse columns, the lab's row order):
- self: the stored native columns themselves (v3_frag, as stage 2 is fit on). Its variant must reproduce mk's
  matrices bit for bit (the half-swap guard: the lab's prep today equals mk's).
- s1-p, s1-a, f844: each model's own conditioning (S1-P has only that).
- s1-a-rep, f844-rep: qtof where a query's spectra are timsTOF (all np and e180 queries), own elsewhere: the served
  qtof swap, as kaggle's token component's `_rep` (no query mixes timsTOF with another domain).
Standalone (OUT/standalone.json): each model's inv_mean alone ranking each query's shortlist, best-of-spellings RR@25
and RR (kaggle's token_read.py convention: the lab's grouped RR), by pool and by stratum, paired against the stored
v3_frag own, with 90% family-cluster intervals; v3_frag's qtof swap (kaggle 22716's rescore) beside them.
usage: components.py SCORES_DIR OUT"""
import json
import sys
from pathlib import Path

CASMI = Path("/home/marvin/Documents/repositories/casmi")
sys.path.insert(0, str(CASMI / ".worktrees/inverse2/scripts/ranker"))
import lab  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from casmi.bench.__main__ import query_rr  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

D = CASMI / "data"
SCORES = tuple(f"{k}_{a}" for k in ("inv", "xe", "joint") for a in ("mean", "max"))
V3_TOKEN = D / "tmp/kaggle_20261122/token/scores.parquet"  # v3_frag under own and qtof, 22716


def timstof_queries(qids: pl.Series) -> pl.DataFrame:
    """(qid, own_is_timstof): a query's spectra all timsTOF (token_component.py's rule)."""
    meta = pl.read_parquet(D / "corpus/spectra_store/meta.parquet", columns=["domain"]).with_row_index("row")
    q = read_queries(D / "splits/queries.parquet").select(pl.col("qid").cast(pl.UInt32), "spectra")
    own = (q.filter(pl.col("qid").is_in(qids.unique().implode())).explode("spectra")
           .join(meta, left_on=pl.col("spectra").cast(pl.UInt32), right_on="row", how="left").group_by("qid")
           .agg(own_is_timstof=(pl.col("domain") == "timstof").all(),
                mixed=(pl.col("domain") == "timstof").any() & (pl.col("domain") != "timstof").any(),
                unmapped=pl.col("domain").is_null().any()))
    assert not own["unmapped"].any() and not own["mixed"].any() and own.height == qids.n_unique()
    return own.select("qid", "own_is_timstof")


def boot(delta: np.ndarray, fam: np.ndarray, draws: int = 2000, seed: int = 0) -> list[float]:
    ids, inv = np.unique(fam, return_inverse=True)
    sums, counts = np.bincount(inv, weights=delta), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(ids), size=(draws, len(ids)))
    m = sums[pick].sum(1) / counts[pick].sum(1)
    return [round(float(np.quantile(m, .05)), 4), round(float(np.quantile(m, .95)), 4)]


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    (out / "components").mkdir(parents=True, exist_ok=True)
    rows = pl.read_parquet(lab.R.assemble(lab.NET), columns=["qid", "ik14", *SCORES]).with_columns(
        pl.col("qid").cast(pl.UInt32))
    ts = rows.select("qid").join(timstof_queries(rows["qid"]), on="qid", how="left", maintain_order="left")
    assert ts.height == rows.height
    rep = ts["own_is_timstof"]
    scored = {n: pl.read_parquet(src / f"{n}.parquet") for n in ("s1-p", "s1-a", "f844")}
    for n, s in scored.items():
        assert s.select("qid", "ik14").equals(rows.select("qid", "ik14")), f"{n}: not the lab's rows, in order"
    comps = {"self": rows.select("qid", "ik14", *SCORES)}
    for n, s in scored.items():
        comps[n] = s.select("qid", "ik14", *(pl.col(f"{c}_own").alias(c) for c in SCORES))
        if f"{SCORES[0]}_qtof" in s.columns:
            comps[f"{n}-rep"] = s.select("qid", "ik14", *(
                pl.when(rep).then(pl.col(f"{c}_qtof")).otherwise(pl.col(f"{c}_own")).alias(c) for c in SCORES))
    for n, c in comps.items():
        assert c.height == 1_371_319 and c.select(pl.exclude("qid", "ik14")).null_count().sum_horizontal().item() == 0
        c.write_parquet(out / "components" / f"{n}.parquet")
    print(json.dumps({"components": list(comps), "timstof_queries": int(
        ts.unique("qid")["own_is_timstof"].sum())}), flush=True)

    # standalone: inv_mean alone
    v3 = pl.read_parquet(V3_TOKEN, columns=["qid", "ik14", "inv_mean_qtof"])
    assert v3.select("qid", "ik14").equals(rows.select("qid", "ik14"))
    arms = {"v3_frag": rows["inv_mean"], "v3_frag-rep": pl.Series(np.where(rep, v3["inv_mean_qtof"], rows["inv_mean"]))}
    arms |= {n: c["inv_mean"] for n, c in comps.items() if n != "self"}
    b, listed, idx, _, _, q = lab.read_base("all")
    bench = {n: lab.R.to_bench(b, x.to_numpy().astype(np.float64), listed, idx) for n, x in arms.items()}
    per = pl.concat([query_rr(b, bench, "all"), q], how="horizontal")
    per = per.with_columns(pl.when(pl.col(n) >= 1 / 25).then(pl.col(n)).otherwise(0.0).alias(f"{n}@25") for n in arms)
    per.write_parquet(out / "standalone_per_query.parquet")
    report = {"queries": per.height}
    for metric in ("@25", ""):
        rr, delta = report.setdefault(f"rr{metric}", {}), report.setdefault(f"delta{metric}", {})
        for key in ("pool", "unit"):
            for (g,), part in per.group_by(key, maintain_order=True):
                rr[g] = {n: round(float(part[f"{n}{metric}"].mean()), 4) for n in arms} | {"n": part.height}
                fam = part["family"].to_numpy()
                pairs = {f"{a}-v3_frag": (a, "v3_frag") for a in arms if a != "v3_frag"}
                pairs |= {"s1-p-s1-a": ("s1-p", "s1-a"), "s1-p-f844-rep": ("s1-p", "f844-rep"),
                          "s1-p-v3_frag-rep": ("s1-p", "v3_frag-rep"), "s1-p-s1-a-rep": ("s1-p", "s1-a-rep")}
                delta[g] = {}
                for k, (a, r) in pairs.items():
                    x = (part[f"{a}{metric}"] - part[f"{r}{metric}"]).to_numpy()
                    delta[g][k] = {"mean": round(float(x.mean()), 4), "ci90": boot(x, fam)}
    (out / "standalone.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["delta@25"]), flush=True)
