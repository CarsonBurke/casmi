"""Read exact-key W1 nomination against the guarded Stage 3 union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.queries import read_queries
from casmi.setrank_nomination import KEY, nominate_many
from scripts.omni_np.evaluate import ID, join_score, score_path, w1_copy_flags
from scripts.setrank import current_w1, prep_cv, union_w1

GUARD = Path("tmp/setrank_20261124/cv")


def run(data: Path, name: str, checkpoint: Path | None, copy_audit: Path | None) -> dict:
    queries, rows, inputs, _ = current_w1.current_rows(data)
    query_path = data / "splits/queries.parquet"
    queries = queries.join(read_queries(query_path).select(pl.col("qid").cast(pl.UInt32), "mass"),
                           on="qid", validate="1:1")
    rows = prep_cv.analog(data, "w1", rows).select(*ID, "mkey", "source", "score", "analog_ctx")
    if rows.height != 1_370_803 or queries.height != 2_750:
        raise ValueError("current W1 full-roster denominator changed")
    analog_scores = data / prep_cv.ANALOG / "scores"
    guarded = data / GUARD
    control = guarded / "w1.slots.parquet"
    binding = json.loads((guarded / "w1-read.json").read_text())["binding"]["inputs"]
    if receipt.file_digest(control) != binding[control.name]:
        raise ValueError("the guarded Stage 3 slate changed")
    inputs |= {"analog_scores": analog_scores / "w1.parquet", "analog_binding": analog_scores / "scores.json",
               "guarded_slate": control, "guarded_binding": guarded / "w1-read.json"}

    arms = {"kin2_guarded_128": ("score", "analog_ctx")}
    channels = {"kin2": "score", "analog": "analog_ctx"}
    if checkpoint is not None:
        live = []
        for src in current_w1.SOURCES:
            pack = data / "e2s/omni" / src
            score, model = score_path(pack, name, checkpoint)
            live.append(join_score(rows.filter(pl.col("source") == src).select(ID), score, "candidate"))
            inputs.update({f"{src}_score": score, f"{src}_model": model})
        rows = rows.join(pl.concat(live), on=ID, validate="1:1")
        arms["candidate_guarded_128"] = ("candidate", "analog_ctx")
        channels["candidate"] = "candidate"
        inputs["candidate_checkpoint"] = checkpoint

    proposals = {k: x.select(*KEY) for k, x in nominate_many(rows, arms).items()}
    if not proposals["kin2_guarded_128"].sort(*KEY).equals(pl.read_parquet(control, columns=list(KEY)).sort(*KEY)):
        raise ValueError("guarded Kin2 plus AnalogCtx does not reproduce the exact Stage 3 keys")
    for label, channel in channels.items():
        finite = rows.filter(pl.col(channel).is_finite()).select(*ID, "mkey", score=pl.col(channel))
        nominated = union_w1.kin2_prefix(finite, 128).select(*KEY)
        proposals[f"{label}_128"] = nominated
        proposals[f"{label}_64"] = union_w1.prefix(nominated, 64)
    for label in ("kin2", "candidate") if checkpoint is not None else ("kin2",):
        proposals[f"{label}_literal_union"] = pl.concat([proposals[f"{label}_64"], proposals["analog_64"]]).unique()

    cells = queries.select("qid", "pool", "cls", "mass")
    proposals["full"] = rows.select(*KEY)
    for label, slate in proposals.items():
        selected = union_w1.hit_rows(queries, slate).with_columns(pl.lit(True).alias(label))
        size = slate.group_by("qid").len(name=f"{label}_size")
        cells = (cells.join(selected, on="qid", how="left", validate="1:1")
                 .join(size, on="qid", how="left", validate="1:1")
                 .with_columns(pl.col(label).fill_null(False), pl.col(f"{label}_size").fill_null(0)))
    comparisons = {"kin2_guarded_128": "kin2_128", "candidate_128": "kin2_128",
                   "candidate_guarded_128": "kin2_guarded_128", "candidate_literal_union": "kin2_literal_union"}
    for label, reference in comparisons.items():
        if label in proposals:
            base, other = pl.col(reference), pl.col(label)
            cells = cells.with_columns((other & ~base).alias(f"{label}_rescue"), (~other & base).alias(f"{label}_loss"))
    rates = [pl.col(c).sum() for c, v in cells.schema.items() if v == pl.Boolean]
    sizes = [pl.col(f"{k}_size").mean() for k in proposals if k != "full"]
    aggs = [pl.len().alias("queries"), *rates, *sizes]
    strata = [cells.with_columns(pl.lit("all").alias("group")),
              cells.with_columns(pl.concat_str("pool", "cls", separator="/").alias("group")),
              cells.with_columns(pl.concat_str("pool", pl.when(pl.col("mass") >= 550).then(pl.lit("≥550"))
                                                .otherwise(pl.lit("<550")), separator="/").alias("group"))]
    if copy_audit is not None:
        flags, flag_table = w1_copy_flags(copy_audit, queries)
        clear = cells.join(flags, on="qid", validate="1:1").filter(~pl.col("exclude_from_strict_w1"))
        strata.append(clear.select(*cells.columns).with_columns(pl.lit("unimplicated").alias("group")))
        inputs |= {"copy_binding": copy_audit, "copy_flags": flag_table}
    result = pl.concat(strata).group_by("group").agg(*aggs).sort("group")
    headline = result.filter(pl.col("group") == "all").row(0, named=True)
    if headline["kin2_guarded_128"] != 2032 or headline["kin2_128"] != 2057 or headline["full"] != 2218:
        raise ValueError("the guarded W1 coverage controls changed")
    return {"groups": result.to_dicts(), "inputs": {k: receipt.file_digest(p) for k, p in inputs.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--score-name", default="omni-np")
    ap.add_argument("--copy-audit", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = run(args.data, args.score_name, args.checkpoint, args.copy_audit)
    receipt.write(args.out, result | {"usage": scope.report()})
    print(json.dumps(result["groups"][0]), flush=True)


if __name__ == "__main__":
    main()
