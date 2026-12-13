from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import nnls

from casmi.core.chem import metric_keys
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import ROOT, panel, roster

HELD = ROOT / "runs/crossfit/heldout"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212"
NOISE = 0.035
SEED = 20261212


def bags(table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    staged = pl.read_parquet(STAGED / "staged_bags.parquet", columns=["bag", "molecule_id", "batch", "design_weight", "cluster", "w1", "k"])
    labels = pl.read_parquet(panel.PANEL / "removal.parquet", columns=["bag", "class", "cell", "domain"])
    t = table.with_columns(roster.cell(table)).filter(~pl.col("store_dropped"))
    public = t.filter(pl.col("domain") != "timstof")["mol_id"].unique()
    paired = t.filter((pl.col("domain") == "timstof") & pl.col("mol_id").is_in(public.implode())).group_by("cell").agg(pl.len().alias("available"))
    out = staged.join(labels, on="bag").with_columns(kind=pl.col("cell").str.split("|").list.get(1).replace({"synth": "other"})).join(paired, on="cell", how="left")
    one = pl.col("class") == 1
    return out.with_columns(design_weight=pl.when(one).then(pl.col("available") / pl.len().over(one, "cell")).otherwise("design_weight")).drop("available")


def issued_from_csv(root: Path, name: str) -> pl.DataFrame:
    parts = [pl.read_csv(p).with_columns(batch=pl.lit(int(p.parent.parent.name[-2:]))) for p in sorted(root.glob(f"batch*/out/{name}.csv"))]
    t = pl.concat(parts).with_columns(pl.col("smiles").str.split(";")).explode("smiles").with_columns(rank=pl.int_range(pl.len()).over("molecule_id"))
    smiles = t["smiles"].unique().to_list()
    keys = pl.DataFrame({"smiles": smiles, "key": metric_keys(smiles, 4)})
    return t.join(keys, on="smiles", how="left").select("molecule_id", "rank", "key")


def issued_from_ik14(path: Path) -> pl.DataFrame:
    s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    own = s.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key").explode("ik14").unique("ik14", keep="first")
    return pl.read_parquet(path).join(own, on="ik14", how="left").with_columns(pl.col("key").fill_null(pl.col("ik14"))).select("molecule_id", "rank", "key")


def judge(issued: pl.DataFrame, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    b = bags(table)
    truth = b.select("bag", "molecule_id").join(table.select("bag", pl.col("key").alias("truth")), on="bag")
    ranked = (issued.drop_nulls("key").sort("molecule_id", "rank").unique(["molecule_id", "key"], keep="first", maintain_order=True)
              .with_columns(place=pl.int_range(pl.len()).over("molecule_id")).filter(pl.col("place") < MAX_RANK))
    hit = ranked.join(truth, on="molecule_id").filter(pl.col("key") == pl.col("truth")).select("bag", "place")
    size = ranked.group_by("molecule_id").agg(pl.len().alias("issued"))
    return (truth.join(hit, on="bag", how="left").join(size, on="molecule_id", how="left")
            .select("bag", rr=pl.when(pl.col("place").is_null()).then(0.0).otherwise(1.0 / (pl.col("place") + 1)), issued=pl.col("issued").fill_null(0)))


def cells(arm: pl.DataFrame, everything: pl.DataFrame | None) -> pl.DataFrame:
    b = bags()
    one = b.join(arm, on="bag").with_columns(cell3=pl.format("class{}|{}", "class", "kind"), instrument=pl.when(pl.col("domain") == "timstof").then(pl.lit("timstof")).otherwise(pl.lit("public")))
    if everything is not None:
        two = (b.filter(pl.col("class") == 1).join(everything, on="bag")
               .with_columns(cell3=pl.format("class{}|{}", pl.when(pl.col("cell").str.starts_with("absent")).then(3).otherwise(2), "kind"), instrument=pl.lit("timstof")))
        one = pl.concat([one, two.select(one.columns)])
    return one


def summarise(frame: pl.DataFrame, draws: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    for (cell, instrument), g in frame.group_by("cell3", "instrument", maintain_order=True):
        w, rr, cluster = g["design_weight"].to_numpy(), g["rr"].to_numpy(), g["cluster"].to_numpy()
        ids, inverse = np.unique(cluster, return_inverse=True)
        num, den = np.bincount(inverse, w * rr), np.bincount(inverse, w)
        pick = rng.integers(0, len(ids), (draws, len(ids)))
        boot = num[pick].sum(1) / den[pick].sum(1)
        out[f"{cell}|{instrument}"] = {"bags": g.height, "clusters": len(ids), "ess": float(w.sum() ** 2 / (w * w).sum()),
                                      "rr": float(num.sum() / den.sum()), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975))}
    return out


def simplex_fit(a: np.ndarray, y: np.ndarray, weight: float = 1e3) -> np.ndarray:
    w, _ = nnls(np.vstack([a, weight * np.ones(a.shape[1])]), np.concatenate([y, [weight]]))
    return w


def heldout(matrix: dict[str, dict[str, float]], public: dict[str, float], columns: list[str]) -> dict:
    names = [n for n in public if n in matrix]
    a = np.array([[matrix[n][c] for c in columns] for n in names])
    y = np.array([public[n] for n in names])
    full = simplex_fit(a, y)
    out = {"systems": names, "cells": columns, "weights_all": dict(zip(columns, full.round(4).tolist(), strict=True)),
           "fit_all": dict(zip(names, (a @ full).round(4).tolist(), strict=True)), "singular_values": np.linalg.svd(a, compute_uv=False).round(4).tolist(),
           "leave_one_out": {}, "leave_two_out": {}}
    for i, n in enumerate(names):
        keep = np.arange(len(names)) != i
        w = simplex_fit(a[keep], y[keep])
        out["leave_one_out"][n] = {"public": float(y[i]), "predicted": float(a[i] @ w), "residual": float(a[i] @ w - y[i]),
                                   "weights": dict(zip(columns, w.round(3).tolist(), strict=True))}
    for i, j in combinations(range(len(names)), 2):
        keep = ~np.isin(np.arange(len(names)), [i, j])
        if keep.sum() >= 2:
            w = simplex_fit(a[keep], y[keep])
            out["leave_two_out"][f"{names[i]}+{names[j]}"] = [float(a[i] @ w - y[i]), float(a[j] @ w - y[j])]
    residual = np.array([v["residual"] for v in out["leave_one_out"].values()])
    out["loo_rmse"] = float(np.sqrt((residual ** 2).mean()))
    out["loo_within_noise"] = int((np.abs(residual) <= NOISE).sum())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--system", required=True)
    j.add_argument("--arm", required=True)
    j.add_argument("--csv", type=Path)
    j.add_argument("--name")
    j.add_argument("--ik14", type=Path)
    f = sub.add_parser("fit")
    f.add_argument("--public", type=Path, default=HELD / "public.json")
    f.add_argument("--instrument", default="timstof")
    args = parser.parse_args()
    (HELD / "rr").mkdir(parents=True, exist_ok=True)
    if args.command == "judge":
        issued = issued_from_ik14(args.ik14) if args.ik14 else issued_from_csv(args.csv, args.name)
        got = judge(issued)
        got.write_parquet(HELD / "rr" / f"{args.system}__{args.arm}.parquet")
        print(args.system, args.arm, got.height, round(got["rr"].mean(), 4))
        return
    public = json.loads(args.public.read_text())
    matrix, detail = {}, {}
    for name in public:
        arm = HELD / "rr" / f"{name}__class.parquet"
        if not arm.exists():
            continue
        everything = HELD / "rr" / f"{name}__all.parquet"
        detail[name] = summarise(cells(pl.read_parquet(arm), pl.read_parquet(everything) if everything.exists() else None))
        served = HELD / "rr" / f"{name}__served.parquet"
        if served.exists():
            detail[name]["served"] = summarise(cells(pl.read_parquet(served), None))
    columns = sorted({c for d in detail.values() for c in d if c != "served" and c.endswith(args.instrument)})
    columns = [c for c in columns if all(c in d for d in detail.values())]
    matrix = {n: {c: d[c]["rr"] for c in columns} for n, d in detail.items()}
    out = {"detail": detail, "test": heldout(matrix, {k: v["score"] for k, v in public.items()}, columns)}
    (HELD / "heldout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["test"], indent=1))


if __name__ == "__main__":
    main()
