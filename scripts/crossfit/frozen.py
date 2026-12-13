from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.pipeline.crossfit import ROOT, component, roster

MAP = ROOT / "data/tmp/exposure_map_20261212"
OUT = ROOT / "runs/crossfit/frozen"
SLICES = {"any": component.TRAINED_BITS, "measured": 1, "library": 8, "fitted_query": 32}


def bags_of(table: pl.DataFrame, evalset: str, scores: pl.DataFrame) -> pl.DataFrame:
    sets = pl.read_parquet(MAP / "evalsets.parquet", columns=["evalset", "qid", "mol_id", "instrument"]).filter(pl.col("evalset") == evalset)
    joined = scores.join(sets, on="qid", how="inner").join(
        table.select("bag", "mol_id", pl.col("domain").alias("instrument"), "store_dropped"), on=["mol_id", "instrument"], how="inner")
    return joined.filter(~pl.col("store_dropped")).group_by("bag").agg(pl.col("score").mean(), pl.len().alias("queries")).sort("bag")


def run(path: Path, column: str, draws: int) -> dict:
    table = roster.load()
    scores = pl.read_parquet(path)
    evalset = scores["evalset"][0]
    got = bags_of(table, evalset, scores)
    bags, rr = got["bag"].to_numpy(), got["score"].to_numpy()
    out = {"scores": path.name, "exposure_column": column, "queries": scores.height, "queries_joined": int(got["queries"].sum()), "bags": got.height,
           "mean_all_queries": float(scores["score"].mean()), "mean_joined_bags": float(rr.mean()), "slices": {}}
    for label, bits in SLICES.items():
        declared = component.from_exposure_table(MAP / "exposure_table.parquet", column, "end_to_end", exposed=True, name=f"{path.stem}|{label}", bits=bits)
        res = component.judge_scored(declared, bags, rr, table, draws)
        if label == "any":
            out.update(column=res["column"], cells=res["metrics"]["rr"], by_nearest_training_molecule=res["by_nearest_training_molecule"])
        out["slices"][label] = res["by_exposure"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", nargs="+", required=True)
    parser.add_argument("--column", default="v13_served_union")
    parser.add_argument("--draws", type=int, default=2048)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.scores:
        out = run(MAP / "scores" / name, args.column, args.draws)
        (OUT / f"{Path(name).stem}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: out[k] for k in ("scores", "queries", "queries_joined", "bags", "mean_all_queries", "mean_joined_bags", "column")}))


if __name__ == "__main__":
    main()
