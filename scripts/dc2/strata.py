"""Two-term orders split by the donor stratum of each query's truth formula, and the donor bank's b_hat against the
formula-only prior (CPU, archived reads only).

    PYTHONPATH=src python scripts/dc2/strata.py OUT --strata DERIVED/strata.parquet --twoterm DIR ... \\
        --terms ARM=READ ... --compare FIRST,OTHER,... ...

--twoterm: `twoterm.py` outputs whose per-query columns (ARM:s_cf, ARM:r_cf, ARM:q, ARM:inc) are joined on query_id.
--terms: reads whose two terms are scored alone here: ARM:pmi (PMI ranked alone) and ARM:b (the prior term alone).
--compare: paired cells, the first column against each other, per donor stratum of the truth formula: "same 4" (all
four donors share the formula), "same 1-3", "same 0" (nearest formulas only) and "none" (truth formula unread).
Per --terms pair given as --corr A,B: within-query Spearman between A's and B's prior term over the truth formula's
rows (how alike two estimates of b(G) rank the candidates).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import PACK, per_query  # noqa: E402
from twoterm import frame, terms  # noqa: E402

from casmi.bench.__main__ import summarize  # noqa: E402

JOIN = ["qid", "drawing_id"]


def stratum(same: pl.Expr) -> pl.Expr:
    return (pl.when(same.is_null()).then(pl.lit("none")).when(same == 4).then(pl.lit("same 4"))
            .when(same == 0).then(pl.lit("same 0")).otherwise(pl.lit("same 1-3")))


def spearman(rows: pl.DataFrame, a: np.ndarray, b: np.ndarray, truth_formula: pl.DataFrame) -> dict:
    t = (rows.select("qid", "formula").with_columns(a=pl.Series(a), b=pl.Series(b))
         .join(truth_formula, on=["qid", "formula"], how="semi")
         .filter(pl.col("a").is_finite() & pl.col("b").is_finite()))
    r = (t.with_columns(pl.col("a").rank().over("qid"), pl.col("b").rank().over("qid"))
         .group_by("qid").agg(rho=pl.corr("a", "b"), n=pl.len()).filter(pl.col("n") >= 3))
    return {"queries": r.height, "median": float(r["rho"].median()), "mean": float(r["rho"].mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--strata", type=Path, required=True)
    ap.add_argument("--twoterm", type=Path, nargs="*", default=[])
    ap.add_argument("--terms", nargs="*", default=[], help="ARM=READ_DIR")
    ap.add_argument("--compare", nargs="+", required=True)
    ap.add_argument("--corr", nargs="*", default=[])
    ap.add_argument("--roster", default="predicted")
    args = ap.parse_args()
    bench, rows, _ = frame(PACK, JOIN)
    reads = {k: Path(v) for k, v in (a.split("=", 1) for a in args.terms)}
    split = {arm: terms(rows, read, JOIN) for arm, read in reads.items()}
    scores = {f"{arm}:{name}": x for arm, (pmi, b) in split.items() for name, x in (("pmi", pmi), ("b", b))}
    pq = per_query(bench, scores, args.roster) if scores else bench.queries.select("query_id")
    for d in args.twoterm:
        t = pl.read_parquet(d / "queries.parquet")
        pq = pq.join(t.drop([c for c in t.columns if c in pq.columns and c != "query_id"]), on="query_id")
    same = pl.read_parquet(args.strata)
    s = bench.queries.select("query_id", "truth_formula").join(same, left_on="truth_formula", right_on="formula",
                                                                how="left")
    pq = pq.drop([c for c in ("stratum",) if c in pq.columns]).join(
        s.select("query_id", stratum=stratum(pl.col("same"))), on="query_id")
    pq.write_parquet(args.out.with_suffix(".parquet"))
    cells = {}
    for spec in args.compare:
        names = tuple(spec.split(","))
        cells[spec] = summarize(pq, names, 2000)
        for c in cells[spec]:
            line = " ".join(f"vs {x['incumbent']} {x['delta']:+.4f} [{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]"
                            for x in c["comparisons"])
            print(f"{names[0]:<22} {c['stratum'] or 'all':<9} n={c['queries']:>5} rr={c['rr']:.4f} {line}", flush=True)
    code = {f: i for i, f in enumerate(bench.formulas.tolist())}
    truth_formula = bench.queries.select("qid", formula=pl.col("truth_formula").replace_strict(
        code, default=-1, return_dtype=rows.schema["formula"]))
    corr = {}
    for spec in args.corr:
        a, b = spec.split(",")
        corr[spec] = spearman(rows, split[a][1], split[b][1], truth_formula)
        print("spearman b", spec, json.dumps(corr[spec]), flush=True)
    args.out.with_suffix(".json").write_text(json.dumps({"cells": cells, "spearman_b": corr}, indent=1) + "\n")


if __name__ == "__main__":
    main()
