"""Compare frozen librival scores with omni-full's published held-negative incumbent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from paired import ro, shortlist

from casmi import usage
from casmi.bench.__main__ import paired_intervals, query_rr
from casmi.receipt import file_digest


def summarize(per: pl.DataFrame) -> dict:
    result = {}
    for (scope, mode, pool, cls), cell in per.group_by("scope", "mode", "pool", "cls"):
        delta = cell.select("lr", "lib").to_numpy() - cell["guarded"].to_numpy()[:, None]
        ci = paired_intervals(delta, np.zeros(len(cell), dtype=np.int8), 2000)
        result[f"{scope}/{mode}/{pool}/{cls}"] = {
            "n": len(cell),
            "rr": {col: cell[col].mean() for col in ("guarded", "lib", "lr")},
            "delta_ci95": {col: [float(delta[:, i].mean()), *ci[i].tolist()] for i, col in enumerate(("lr", "lib"))},
        }
    return dict(sorted(result.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--guarded", type=Path, required=True)
    args = ap.parse_args()
    manifest = args.guarded.with_suffix(".json")
    archived = args.run / "paired_queries.parquet"
    evidence = args.run / "evidence/bench_lr.parquet"
    with usage.Scope(whole=True) as scope:
        incumbent = json.loads(manifest.read_text())
        if incumbent["arm"] != "S2o-nbL" or incumbent["held_rows_dropped"] <= 0:
            raise ValueError("expected omni-full's held-negative S2o-nbL")
        b = ro.bench()
        listed, idx = ro.shortlist_index(b)
        scores = np.load(args.guarded)
        if scores.shape != idx.shape or not np.isfinite(scores).all():
            raise ValueError("external incumbent does not cover the shortlist")
        raw = ro.to_bench(b, scores, listed, idx)
        fused = ro.fuse_q(b, raw)
        rows, _ = shortlist(b, pl.read_parquet(evidence))
        known = np.zeros(len(raw), dtype=bool)
        known[listed] = rows["known"].to_numpy()[idx]
        previous = pl.read_parquet(archived, columns=["query_id", "pool", "cls", "scope", "mode", "lr", "lib"])
        parts = []
        for name, vectors in (
            ("all", {"guarded_raw": raw, "guarded_fused": fused}),
            ("known", {"guarded_raw": np.where(known, raw, np.nan), "guarded_fused": np.where(known, fused, np.nan)}),
        ):
            rr = query_rr(b, vectors, "all")
            for mode in ("raw", "fused"):
                cell = previous.filter(pl.col("scope") == name, pl.col("mode") == mode).join(
                    rr.select("query_id", guarded=pl.col(f"guarded_{mode}")), on="query_id", validate="1:1",
                )
                if len(cell) != len(b.queries):
                    raise ValueError("guarded baseline and paired-score queries differ")
                parts.append(cell)
        result = {"results": summarize(pl.concat(parts)),
                  "inputs": {str(p): file_digest(p) for p in (args.guarded, manifest, archived, Path(__file__))}}
    result.update(usage=scope.report(), process=usage.process())
    (args.run / "external_guarded.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
