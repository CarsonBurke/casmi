"""Bind W1 top-64 nominations to one reader and the current physical acquisitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import usage
from casmi.cache import write_durable
from casmi.omni.evaluate import readable_spectra
from casmi.queries import read_queries
from casmi.receipt import file_digest, receipt
from casmi.spectra import SpectrumStore

SOURCES = ("w1-fix", "w1-rest", "w1")
READER = "omni-kin2-fp16"
ID = ["qid", "ik14"]
QUERY_META = "tmp/ranker_20261121/queries.parquet"
ROWS = "tmp/ranker_20261121/rows_full.parquet"
BASELINE_LIMIT = 64


def current_rows(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Path], dict[str, int]]:
    query_file = data / "splits/queries.parquet"
    q = read_queries(query_file).select(pl.col("qid").cast(pl.UInt32), "spectra")
    scan_store = data / "corpus/spectra_store"
    readable = readable_spectra(SpectrumStore(scan_store), True)
    current = q.select("qid", scans=pl.Series(
        [sorted(int(i) for i in bag if readable[i]) for bag in q["spectra"]], dtype=pl.List(pl.Int64),
    ))
    meta = pl.read_parquet(data / QUERY_META, columns=["qid", "truth_key", "family", "fold_family", "pool", "cls"])
    queries = meta.rename({"truth_key": "metric_key"}).join(
        current, on="qid", validate="1:1", maintain_order="left",
    )
    if len(queries) != len(meta) or len(queries) != len(current):
        raise ValueError("W1 query roster changed")
    inputs = {"queries": query_file, "scan_meta": scan_store / "meta.parquet",
              "query_meta": data / QUERY_META, "rows": data / ROWS}
    parts, stale = [], {}
    for name in SOURCES:
        src = data / "e2s/omni" / name
        seen = (pl.read_parquet(src / "queries.parquet").join(current, on="qid", validate="1:1")
                .with_columns(same=pl.col("spectra").list.sort() == pl.col("scans")))
        stale[name] = seen.filter(~pl.col("same")).height
        current_qids = seen.filter("same").select("qid")
        score_file = src / "scores" / f"{READER}_channels.parquet"
        table_file = src / "table.parquet"
        score_meta = src / "scores" / f"{READER}.json"
        run = json.loads(score_meta.read_text())
        if not run["network"]["ckpt"].endswith("/omni-kin2/ema_2822.pt") or run["precision"] != "float16":
            raise ValueError(f"{name} uses a different checkpoint or precision")
        rows = (pl.scan_parquet(score_file).select(*ID, "score", "ll", "r_cell", "spec_min")
                .join(current_qids.lazy(), on="qid", how="semi").filter(pl.col("score").is_finite()))
        spatial = (pl.scan_parquet(table_file).select(*ID, "row", "ok", "formula")
                   .filter("ok").drop("ok").rename({"formula": "packed_formula"}))
        rows = rows.join(spatial, on=ID, how="left", validate="1:1").collect()
        if rows["row"].null_count():
            raise ValueError(f"{name} has a finite score without a packed drawing")
        parts.append(rows.with_columns(source=pl.lit(name)))
        inputs.update({f"{name}_{label}": path for label, path in (
            ("queries", src / "queries.parquet"), ("scores", score_file), ("table", table_file), ("run", score_meta),
        )})
    scores = pl.concat(parts).unique(ID, keep="first", maintain_order=True)
    roster = (pl.read_parquet(data / ROWS, columns=[*ID, "mkey", "formula"])
              .cast({"mkey": pl.String}).filter(pl.col("mkey").str.len_chars() == 14))
    x = roster.join(scores, on=ID, how="left", validate="1:1")
    if x["score"].null_count():
        raise ValueError(f"{x['score'].null_count()} keyed W1 candidates lack current Omni/Kin2 scores")
    if x.select((pl.col("formula") != pl.col("packed_formula")).fill_null(True).any()).item():
        raise ValueError("packed and frozen formulas disagree")
    return queries, x.drop("packed_formula"), inputs, stale


def plan(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    queries, x, inputs, stale = current_rows(data)
    nominated = (x.sort(["qid", "score", "ik14"], descending=[False, True, False])
                 .unique(["qid", "mkey"], keep="first", maintain_order=True)
                 .group_by("qid", maintain_order=True).head(BASELINE_LIMIT))
    splits = (nominated.group_by("qid", "formula").agg(pl.col("source").n_unique().alias("sources"))
              .filter(pl.col("sources") > 1))
    if splits.height:
        raise ValueError("a nominated formula spans packed stores; pack these rows together before comparative reads")
    known = queries.select("qid", "metric_key")
    query_hits = queries
    for label, pool in (("full_hit", x), ("hit", nominated)):
        hits = (pool.select("qid", pl.col("mkey").alias("metric_key"))
                .join(known, on=["qid", "metric_key"], how="semi").select("qid").unique()
                .with_columns(pl.lit(True).alias(label)))
        query_hits = query_hits.join(hits, on="qid", how="left", validate="1:1").with_columns(
            pl.col(label).fill_null(False),
        )
    report = {"binding": receipt(inputs, {"reader": READER, "source_order": SOURCES, "topk": BASELINE_LIMIT}),
              "nominees": len(nominated), "full_keyed": len(x), "queries": len(queries),
              "queries_with_rows": nominated["qid"].n_unique(), "stale_qids_by_source": stale,
              "recall": query_hits.group_by("pool", "cls").agg(pl.len().alias("queries"),
                                                               pl.col("full_hit", "hit").sum())
              .sort("pool", "cls").to_dicts()}
    return queries, nominated, report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    outputs = {}
    with usage.Scope() as scope:
        queries, rows, report = plan(args.data)
        for name, frame in (("w1-current-queries", queries), ("w1-current-top64", rows)):
            out = args.out / f"{name}.parquet"
            temp = out.with_suffix(".tmp")
            frame.write_parquet(temp)
            temp.replace(out)
            outputs[name] = file_digest(out)
    report["usage"] = scope.report()
    report["outputs"] = outputs
    write_durable(json.dumps(report, indent=2) + "\n", args.out / "w1-current.json")
    print(json.dumps({key: value for key, value in report.items() if key != "binding"}), flush=True)


if __name__ == "__main__":
    main()
