"""Ceiling of neighbour-structure rescoring on bench v3 np C2 (clean refit inverse, strict HELD_EXCLUDE, truth formula).

Each np C2 query's candidates get z(base) + lam * max_j edit(c, s_j) + mu * max_j tan(c, s_j) over its linked
neighbours j, with s_j the neighbour structure in `--rel` (the true structure for the oracle). RR@25 over all rows
and known-only rows (catalogued or truth, as bench's summarize.py), grouped by metric key.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.candidates import metric_keys
from casmi.metric import grouped_rr

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
REFIT = DATA / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
CHANNELS = ("xe_mean", "joint_mean", "xe_max")


def table() -> pl.DataFrame:
    roster = pl.read_parquet(REFIT / "np-roster.parquet", columns=["ordinal", "qid", "ik14", "smiles", "is_true", "cat", "mkey"])
    scores = pl.read_parquet(REFIT / "np/score-0000/inverse.parquet", columns=["qid", "ik14", *CHANNELS])
    assert scores.select("qid", "ik14").equals(roster.select("qid", "ik14"))
    t = roster.hstack(scores.select(CHANNELS)).with_columns(pl.col("mkey").replace("", None))
    missing = t.filter(pl.col("mkey").is_null())["smiles"].unique()
    if len(missing):
        rec = metric_keys(missing.to_list(), 1).rename({"key": "cached_key"})
        t = t.join(rec, on="smiles", how="left", maintain_order="left").with_columns(
            pl.coalesce("mkey", "cached_key").alias("mkey")).drop("cached_key")
    return t


def features(t: pl.DataFrame, rel: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    rel = rel.join(pairs, on=["qid", "neighbour"], how="semi")
    agg = rel.group_by("qid", "ordinal").agg(edit=pl.col("edit").max(), tan=pl.col("tan").max())
    return t.join(agg, on=["qid", "ordinal"], how="left", maintain_order="left").with_columns(
        pl.col("edit").fill_null(False), pl.col("tan").fill_null(0.0))


def directed_links() -> pl.DataFrame:
    """np-ex query pairs linked by modified cosine >= .5, both directions: (qid, neighbour, score, label)."""
    links = pl.read_parquet(DATA / "tmp/joint_20261121/relate/pairs_eval.parquet").filter(pl.col("pool") == "np")
    return pl.concat([links.select(qid="a", neighbour="b", score="score", label="label"),
                      links.select(qid="b", neighbour="a", score="score", label="label")])


def rr(frame: pl.DataFrame, score: np.ndarray) -> np.ndarray:
    q = frame["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    return grouped_rr(starts, frame["is_true"].to_numpy(), score, frame["mkey"].to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--links", type=Path, help="directed links replacing the eval links (placebo)")
    args = ap.parse_args()
    t = table()
    rel = pl.read_parquet(args.rel)
    links = (pl.read_parquet(args.links) if args.links else directed_links()).with_columns(
        pl.col("qid").cast(pl.UInt32), pl.col("neighbour").cast(pl.Int32))
    neighbour_sets = {
        ">=.6 delta": links.filter((pl.col("score") >= .6) & (pl.col("label") != -1)),
        ">=.7 delta": links.filter((pl.col("score") >= .7) & (pl.col("label") != -1)),
        ">=.6 any": links.filter(pl.col("score") >= .6),
        ">=.5 any": links,
    }
    report: dict = {}
    per_query = []
    for scope in ("all", "known"):
        base_t = t if scope == "all" else t.filter(pl.col("cat") | pl.col("is_true"))
        for nset, pairs in neighbour_sets.items():
            f = features(base_t, rel, pairs.select("qid", "neighbour"))
            touched = f.group_by("qid", maintain_order=True).agg(pl.col("edit").any().alias("any_edit"),
                                                                 pl.col("edit").mean().alias("edit_share"),
                                                                 pl.col("edit").filter(pl.col("is_true")).any().alias("truth_edit"))
            entry = {"queries": int(base_t["qid"].n_unique()),
                     "queries_with_neighbour": int(pairs.filter(pl.col("qid").is_in(base_t["qid"].unique().implode()))["qid"].n_unique()),
                     "queries_any_edit_candidate": int(touched["any_edit"].sum()),
                     "queries_truth_edit": int(touched["truth_edit"].fill_null(False).sum()),
                     "median_edit_share_where_any": float(touched.filter("any_edit")["edit_share"].median() or 0)}
            for ch in CHANNELS:
                z = f.with_columns(((pl.col(ch) - pl.col(ch).mean().over("qid")) / pl.col(ch).std().over("qid")).alias("z"))
                base = rr(z, z["z"].to_numpy())
                res = {"base": float(np.nanmean(base))}
                best = (-1.0, None)
                for lam in (0.5, 1, 2, 4, 8, 1e3):
                    for mu in (0, 1, 2, 4):
                        s = z["z"].to_numpy() + lam * z["edit"].to_numpy() + mu * z["tan"].to_numpy()
                        v = rr(z, s)
                        res[f"lam{lam:g}_mu{mu}"] = float(np.nanmean(v))
                        if np.nanmean(v) > best[0]:
                            best = (float(np.nanmean(v)), (lam, mu), v)
                for mu in (1, 2, 4, 8):
                    s = z["z"].to_numpy() + mu * z["tan"].to_numpy()
                    res[f"tan_only_mu{mu}"] = float(np.nanmean(rr(z, s)))
                res["best"] = {"rr": best[0], "lam_mu": best[1], "delta": best[0] - res["base"]}
                entry[ch] = res
                if ch == "xe_mean":
                    per_query.append(pl.DataFrame({"qid": z["qid"].unique(maintain_order=True), "scope": scope,
                                                   "nset": nset, "base": base, "best": best[2]}))
            report[f"{scope} | {nset}"] = entry
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    pl.concat(per_query).write_parquet(args.out / "per_query.parquet")
    for k, v in report.items():
        x = v["xe_mean"]
        print(k, {kk: v[kk] for kk in v if not isinstance(v[kk], dict)}, "base", round(x["base"], 4),
              "best", round(x["best"]["rr"], 4), x["best"]["lam_mu"], "lam4mu0", round(x["lam4_mu0"], 4),
              "lam1000mu0", round(x["lam1000_mu0"], 4), "tan2", round(x["tan_only_mu2"], 4))


if __name__ == "__main__":
    main()
