from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.nn.cuda_graph import use_expandable_segments
from casmi.pipeline.crossfit import OUT, ROOT, component, forward, roster

RUN = ROOT / "runs/crossfit/heldout/forward_clean"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212/staged_bags.parquet"
EXPOSURE = ROOT / "data/tmp/exposure_map_20261212/exposure_table.parquet"
SERVED = "enveda-np-examples|timstof"
SEED = 20261212


def relabel():
    spec = importlib.util.spec_from_file_location("forward_relabel", Path(__file__).with_name("forward_relabel.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measures(lists: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    frame = lists.join(scores.select("bag", "row", pl.col("score").cast(pl.Float64)), on=["bag", "row"], how="left")
    return pl.concat([forward._measures(forward._places(frame, "score", forward._scope(s), s)) for s in forward.SCOPES]).filter("covered")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pair-budget", type=int, default=500_000)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    use_expandable_segments()
    RUN.mkdir(parents=True, exist_ok=True)
    grid = relabel()
    table = roster.load()
    labels = pl.read_parquet(OUT / "panel_labels_20261212_s1.parquet").join(pl.read_parquet(STAGED, columns=["bag", "batch", "nearest_in_fit"]), on="bag")
    bags = labels.filter((pl.col("cell") == "present|np|timstof") & (pl.col("batch") == 0))
    lists = pl.scan_parquet(forward.LISTS).filter(pl.col("bag").is_in(bags["bag"].implode())).collect()
    if not (RUN / "scores.parquet").exists():
        grid.CELLS = tuple(c for c in grid.CELLS if c[0] == SERVED)
        grid.score(lists, table, args.workers, args.pair_budget, OUT / "forward_relabel_cache").write_parquet(RUN / "scores.parquet")
    scored = pl.read_parquet(RUN / "scores.parquet")
    lists = lists.join(scored.select("bag", "row", "scored"), on=["bag", "row"]).filter(pl.col("scored") | pl.col("is_truth")).drop("scored")
    served = scored.select("bag", "row", pl.col(SERVED).alias("score"))
    oracle = forward.oracle_scores(lists, table)
    systems = {"forward v2 as served": served, "random": forward.random_scores(lists), "permuted forward v2": forward.permuted_scores(served.drop_nulls()),
               "measured-spectrum oracle": oracle, "permuted oracle": forward.permuted_scores(oracle)}
    arm = component.from_exposure_table(EXPOSURE, "forward_v2", "forward", exposed=True, bits=component.EXPOSURE_BITS["measured"])
    info = bags.select("bag", "class", "nearest_in_fit").join(table.select("bag", "mol_id", "cluster"), on="bag").with_columns(
        trained=pl.col("mol_id").map_elements(lambda m: bool(arm.trained[m]), return_dtype=pl.Boolean))
    info = info.with_columns(slice=pl.when("trained").then(pl.lit("trained")).otherwise(pl.lit("untrained")),
                             near=pl.col("nearest_in_fit").cut(list(component.SIMILARITY_BINS[1:-1]), left_closed=True).cast(pl.String))
    rng = np.random.default_rng(SEED)
    rows, parts = [], []
    for name, scores in systems.items():
        per = measures(lists.filter(pl.col("bag").is_in(scores["bag"].unique().implode())), scores).join(info, on="bag").with_columns(system=pl.lit(name))
        parts.append(per)
        cuts = [("all", per), *((f"{k[0]}", g) for k, g in per.sort("slice").group_by("slice", maintain_order=True)),
                *((f"untrained, nearest {k[0]}", g) for k, g in per.filter(~pl.col("trained")).sort("near").group_by("near", maintain_order=True)),
                ("untrained, class 1", per.filter(~pl.col("trained") & (pl.col("class") == 1)))]
        for label, g in cuts:
            for scope, h in g.sort("scope").group_by("scope", maintain_order=True):
                c = h["cluster"].to_numpy()
                rows.append({"system": name, "slice": label, "scope": scope[0], "bags": h.height, "clusters": h["cluster"].n_unique(), "median_list": float(h["n"].median())}
                            | {m: forward._boot(h[m].to_numpy().astype(np.float64), c, args.draws, rng) for m in ("rr", "top1", "percentile")})
    pl.concat(parts).write_parquet(RUN / "per_bag.parquet")
    (RUN / "forward_clean.json").write_text(json.dumps({"rows": lists.height, "scored": int(scored["scored"].sum()), "table": rows}, indent=1))
    for r in rows:
        print(r["system"], "|", r["slice"], "|", r["scope"], r["bags"], r["clusters"], int(r["median_list"]), "rr", [round(x, 3) for x in r["rr"]], "top1", round(r["top1"][0], 3),
              "pct", [round(x, 3) for x in r["percentile"]])


if __name__ == "__main__":
    main()
