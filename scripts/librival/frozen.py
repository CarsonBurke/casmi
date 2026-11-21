"""Read cached libmatch GBM decisions on omni-full's frozen stage-2 shortlist."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "omni-full/scripts/omni"))
import readout as ro  # noqa: E402

from casmi import usage  # noqa: E402
from casmi.bench.__main__ import paired_intervals  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.receipt import file_digest  # noqa: E402

DATA = ro.DATA
LIST = DATA / "libmatch/lists/bench_rivals_v2"
GBM = DATA / "libmatch/control/v1/bench_rivals_v2.parquet"
STRUCTURES = DATA / "library/structures.parquet"
PARITY = DATA / "tmp/omnifull_20261120/ship/parity_nbl_dev.parquet"
SHORTLIST = ro.S2 / "cands.parquet"
INCUMBENT_RR = ro.OUT / "omni-kin2/per_query_all.parquet"


def list_margins(meta: pl.DataFrame, offsets: np.ndarray, candidates: np.ndarray,
                 keys: pl.Series, gbm: pl.DataFrame) -> pl.DataFrame:
    """Decode (list index, local candidate index) without reading peaks or reparsing structures."""
    sizes = np.diff(offsets)
    li = np.repeat(np.arange(len(sizes)), sizes)
    mapping = pl.DataFrame({
        "li": li,
        "ci": np.arange(len(li)) - offsets[li],
        "key": keys.gather(candidates),
    })
    null = gbm.filter(pl.col("ci") == -1).select("li", null_score="gbm")
    scores = gbm.filter(pl.col("ci") >= 0)
    decoded = (mapping.join(scores, on=["li", "ci"], validate="1:1")
               .join(null, on="li", validate="m:1")
               .join(meta.select("qid", li="list_id"), on="li", validate="m:1"))
    if decoded.height != mapping.height or decoded.height != scores.height:
        raise ValueError("cached GBM scores do not cover the bound candidate lists")
    return decoded.select("qid", "key", margin=pl.col("gbm") - pl.col("null_score"))


def frozen_rows():
    bench = ro.bench()
    listed, idx = ro.shortlist_index(bench)
    sc = pl.read_parquet(PARITY, columns=["qid", "ik14", "score_oof", "score_oof_2q"])
    roster = pl.read_parquet(SHORTLIST, columns=[
        "qid", "ik14", "in_pubchem", "in_coconut", "in_lotus", "in_library", "pc_literature",
    ])
    if not sc.select("qid", "ik14").equals(roster.select("qid", "ik14")):
        raise ValueError("incumbent scores are out of shortlist order")
    row_order = np.argsort(idx)
    bench_rows = listed[row_order]
    qi = np.searchsorted(bench.query_off[1:], bench_rows, side="right")
    if not np.array_equal(idx[row_order], np.arange(len(sc))):
        raise ValueError("shortlist rows are missing from the bench")
    if not np.array_equal(sc["qid"].to_numpy(), bench.queries["qid"].to_numpy()[qi]):
        raise ValueError("shortlist query mapping differs from the bench")
    meta = pl.read_parquet(LIST / "meta.parquet").sort("list_id")
    if not meta.select("qid", "query_id").cast(bench.queries.select("qid", "query_id").schema).equals(
            bench.queries.select("qid", "query_id")):
        raise ValueError("libmatch query lists differ from the bench")
    keys = pl.read_parquet(STRUCTURES, columns=["key"])["key"].unique().sort()
    margin = list_margins(meta, np.load(LIST / "c_off.npy"), np.load(LIST / "c_key.npy"),
                          keys, pl.read_parquet(GBM))
    rows = (
        roster.drop("ik14").hstack(sc.select("score_oof", "score_oof_2q"))
        .with_columns(key=pl.Series(bench.rows["key"][bench_rows].astype(str)),
                      truth_key=pl.Series(bench.queries["truth_key"].to_numpy()[qi]),
                      qi=pl.Series(qi))
        .with_columns(
            known=pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "in_library").fill_null(False)
            .any().over("qid", "key"),
            truth=(pl.col("key") == pl.col("truth_key")).fill_null(False),
        )
        .join(margin.cast({"qid": sc.schema["qid"]}), on=["qid", "key"], how="left",
              validate="m:1", maintain_order="left")
    )
    return bench, rows.filter(pl.col("key") != "")


def read_rr(rows: pl.DataFrame, column: str, n_queries: int) -> pl.DataFrame:
    """Diagnose removal of covered candidates on the fixed score scale."""
    qi = rows["qi"].to_numpy()
    if not rows["qi"].is_sorted():
        raise ValueError("shortlist rows must be ordered by query")
    off = np.searchsorted(qi, np.arange(n_queries + 1))
    nonempty = np.diff(off) > 0
    keys = rows["key"].to_numpy()
    truth = rows["truth"].to_numpy()
    covered = rows["margin"].is_not_null().to_numpy()
    margin = rows["margin"].to_numpy()
    score = rows[column].to_numpy()
    result = {}
    for name, values in {
        "incumbent": score,
        "gbm_veto": np.where(margin < 0, np.nan, score),
        "covered_oracle": np.where(covered & ~truth, np.nan, score),
    }.items():
        rr = np.zeros(n_queries)
        rr[nonempty] = np.nan_to_num(grouped_rr(off[:-1][nonempty], truth, values, keys=keys))
        result[name] = rr
    support = (rows.group_by("qi").agg(
        covered_any=pl.col("margin").is_not_null().any(),
        covered_truth=pl.col("margin").filter("truth").is_not_null().any(),
        vetoed_truth=(pl.col("margin").filter("truth") < 0).any(),
        n_scored=pl.col(column).is_finite().sum(),
    ))
    rival = rows.filter(~pl.col("truth") & pl.col(column).is_finite()).group_by("qi").agg(
        top_covered=pl.col("margin").filter(pl.col(column) == pl.col(column).max()).is_not_null().any(),
        top_library=pl.col("in_library").filter(pl.col(column) == pl.col(column).max()).any(),
    )
    return (pl.DataFrame({"qi": np.arange(n_queries), **result}).join(support, on="qi", how="left")
            .join(rival, on="qi", how="left").with_columns(
                pl.col("covered_any", "covered_truth", "vetoed_truth", "top_covered", "top_library").fill_null(False),
                pl.col("n_scored").fill_null(0),
            ).sort("qi"))


def summary(block: pl.DataFrame) -> dict:
    names = ("gbm_veto", "covered_oracle")
    delta = block.select(names).to_numpy() - block["incumbent"].to_numpy()[:, None]
    ci = paired_intervals(delta, block["pool"].to_numpy(), 2000)
    return {
        "n": len(block),
        "base": block["incumbent"].mean(),
        "coverage": {k: int(block[k].sum()) for k in (
            "covered_any", "covered_truth", "top_covered", "top_library", "vetoed_truth",
        )},
        **{name: {
            "delta_ci95": [float(delta[:, j].mean()), *map(float, ci[j])],
            "improved": int((delta[:, j] > 1e-12).sum()),
            "worsened": int((delta[:, j] < -1e-12).sum()),
        } for j, name in enumerate(names)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    with usage.Scope(whole=True) as scope:
        bench, rows = frozen_rows()
        archived = pl.read_parquet(INCUMBENT_RR, columns=["query_id", "S2o-nbL", "S2o-nbL+2q"])
        literature = rows.filter("truth").group_by("qi").agg(
            truth_literature=pl.col("pc_literature").fill_null(0).max()
        )
        query = bench.queries.with_row_index("qi").select(pl.col("qi").cast(pl.Int64), "qid", "pool", "cls", "query_id")
        query = query.join(literature, on="qi", how="left").with_columns(
            obscurity=pl.when(pl.col("truth_literature").is_null()).then(pl.lit("truth unavailable"))
            .when(pl.col("truth_literature") == 0).then(pl.lit("zero or missing"))
            .when(pl.col("truth_literature") <= 5).then(pl.lit("1–5"))
            .otherwise(pl.lit(">5"))
        )
        annotated_np = query.filter(
            (pl.col("pool") == "np") & pl.col("cls").is_in(["C1", "C2"]) & pl.col("truth_literature").is_not_null()
        ).select(
            "qi", literature_tercile=pl.col("truth_literature").qcut(3, allow_duplicates=True).over("cls").cast(pl.String),
        )
        query = query.join(annotated_np, on="qi", how="left", validate="1:1")
        reads = []
        report = {}
        for roster, t in (("all", rows), ("known", rows.filter("known"))):
            report[roster] = {}
            for scoring, column in (("raw", "score_oof"), ("fused", "score_oof_2q")):
                per = query.join(read_rr(t, column, len(query)), on="qi", validate="1:1")
                if roster == "all":
                    name = "S2o-nbL" if scoring == "raw" else "S2o-nbL+2q"
                    parity = per.join(archived, on="query_id", validate="1:1")
                    if len(parity) != len(per) or not parity["incumbent"].equals(parity[name]):
                        raise ValueError(f"{name} RR differs from omni-full's archived readout")
                reads.append(per.with_columns(roster=pl.lit(roster), scoring=pl.lit(scoring)))
                per = per.filter(pl.col("cls").is_in(["C1", "C2"]))
                blocks = {"/".join(k): v for k, v in per.group_by("pool", "cls")}
                for name, block in list(blocks.items()):
                    for status in ("top_covered", "top_library"):
                        blocks.update({f"{name}/{status}={value}": v for (value,), v in block.group_by(status)})
                    if name.startswith("np/"):
                        for annotation in ("obscurity", "literature_tercile"):
                            blocks.update({f"{name}/{annotation}={label}": v for (label,), v in block.group_by(annotation)})
                report[roster][scoring] = {name: summary(block) for name, block in sorted(blocks.items())}
        out.mkdir(parents=True, exist_ok=True)
        pl.concat(reads).write_parquet(out / "per_query.parquet")
        binding = {str(p.relative_to(DATA)): file_digest(p) for p in (
            GBM, GBM.with_name("model.txt"), LIST / "meta.parquet", LIST / "c_off.npy", LIST / "c_key.npy",
            PARITY, SHORTLIST, ro.S2 / "pool_row.npy", INCUMBENT_RR, STRUCTURES, bench.path / "binding.json",
        )}
    (out / "frozen.json").write_text(json.dumps(
        {"results": report, "inputs": binding,
         "code": {"readout": file_digest(Path(ro.__file__)), "frozen": file_digest(Path(__file__))},
         "usage": scope.report(), "process": usage.process()},
        indent=2,
    ) + "\n")


if __name__ == "__main__":
    main()
