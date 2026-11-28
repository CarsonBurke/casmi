"""Measure Top3 catalogue recall and source order on exact held slate prefixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import query_outcomes
from scripts.specworld.held_formula_top3 import POLICY, RESERVE, SLATE_FORMAT
from scripts.specworld.pack_union_ranker import SELECTION_FORMAT, SELECTION_OWNERS, SELECTION_SHA

TRUTH_FORMAT = "casmi.specworld.formula-picker-truth-panels.v1"
TRUTH_SHA256 = "24e82f08542defe36c87f8f55d5087ef4a0c2ebf400d93026c217f36d744bbfd"
CAPS = (16, 32, 64, 96, 128, 256, 512)


def _caps(queries: pl.DataFrame, rows: pl.DataFrame, limit: int) -> pl.DataFrame:
    if (rows.filter(~pl.col("source_rank").is_between(1, limit)).height
            or rows.group_by("qid").agg(pl.col("source_rank").max().alias("last"), pl.len())
            .filter(pl.col("last") != pl.col("len")).height):
        raise ValueError("issued source ranks must be contiguous and satisfy the registered cap")
    # One full-key join suffices: a prefix either preserves the truth's initial rank or misses it.
    full = query_outcomes(queries, rows, rank_column="source_rank")
    hits = rows.join(queries.select("qid", pl.col("truth_key").alias("metric_key")),
                     on=["qid", "metric_key"], how="semi").select("qid", "source_rank")
    terms = queries.select("qid", "cls", "pool").join(full.select("qid", "rr"), on="qid", validate="1:1").join(
        hits, on="qid", how="left", validate="1:1",
    )
    results = []
    for cap in sorted({limit, *(k for k in CAPS if k <= limit)}):
        fixed = terms.with_columns(
            reached=pl.col("source_rank").le(cap).fill_null(False),
            rr=pl.when(pl.col("source_rank") <= cap).then(pl.col("rr")).otherwise(0.),
        )
        stats = (pl.len().alias("queries"), pl.col("reached").sum(), pl.col("rr").mean().alias("mrr25"))
        cells = fixed.group_by("cls", "pool").agg(*stats)
        whole = fixed.select(pl.lit("all").alias("cls"), pl.lit("all").alias("pool"), *stats)
        result = pl.concat([whole, cells])
        results.append(result.with_columns(cap=pl.lit(cap), recall=pl.col("reached") / pl.col("queries")))
    return pl.concat(results).sort("cap", "cls", "pool")


def read(slate_root: Path, truth: Path, out: Path) -> dict:
    with usage.Scope() as scope:
        slate_root, truth, out = map(check_unsealed, (slate_root, truth, out))
        manifest = check_unsealed(slate_root / "manifest.json")
        plan = json.loads(manifest.read_text())
        labels = json.loads(truth.read_text())
        cohort = plan["panel"]
        reserve = cohort == RESERVE
        label_file = "keys.parquet" if reserve else "queries.parquet"
        files = {
            "truth": check_unsealed(truth.parent / label_file),
            "queries": check_unsealed(slate_root / "queries.parquet"),
            "slate": check_unsealed(slate_root / "slate.parquet"),
        }
        stamps = {name: receipt.file_digest(path) for name, path in files.items()}
        truth_ok = (labels["format"] == SELECTION_FORMAT and labels["counts"]["owners"] == SELECTION_OWNERS
                    and labels["inputs"]["selection_manifest"]["sha256"] == SELECTION_SHA) if reserve else (
                        labels["format"] == TRUTH_FORMAT and stamps["truth"]["sha256"] == TRUTH_SHA256)
        if (plan["format"] != SLATE_FORMAT or plan["policy"] != POLICY or not truth_ok
                or stamps["truth"] != labels["outputs"][label_file]
                or any(stamps[name] != plan["outputs"][f"{name}.parquet"] for name in ("slate", "queries"))):
            raise ValueError("held slate or truth roles differ from their verified inputs")
        queries = pl.read_parquet(files["truth"]).sort("qid")
        if reserve:
            keys = ["qid"]
            queries = queries.rename({"metric_key": "truth_key"}).with_columns(cls=pl.lit("reserve"),
                                                                                  pool=pl.lit("reserve"))
        else:
            keys = ["qid", "bag_id"]
            queries = queries.filter(pl.col("panel") == cohort)
        physical = pl.read_parquet(files["queries"], columns=keys).sort("qid")
        candidates = pl.read_parquet(files["slate"], columns=["qid", "metric_key", "source_rank"])
        if (not queries.select(keys).equals(physical)
                or (len(queries), len(candidates)) != (plan["queries"], plan["rows"])):
            raise ValueError("held cap read changed the signed owner or candidate denominator")
        result = {
            "panel": cohort, "scope": "catalogue proposal and fixed source order", "inputs": stamps,
            "slate_manifest": receipt.file_digest(manifest), "truth_manifest": receipt.file_digest(truth),
            "prefixes": _caps(queries, candidates, plan["limit"]).to_dicts(), "usage": scope.report(),
        }
        receipt.write(out, result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("slate-root", "truth", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    print(json.dumps(read(**vars(parser.parse_args()))), flush=True)


if __name__ == "__main__":
    main()
