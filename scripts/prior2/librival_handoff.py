"""Pair the fixed librival C2 cohort with the signed prior2 score sidecars."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.eval.report import POPULARITY_EDGES, prior_score
from scripts.prior2.legacy_read import missing_keys
from scripts.prior2.v3_np_start import COUNTS, MATCHED, NP

COHORT = "tmp/librival_20261121/hard/types/rival_types.parquet"
MODEL = "tmp/prior2_20261121/model-v1"


def verified(path, expected):
    actual = receipt.file_digest(path)
    if actual != expected:
        raise ValueError(f"{path} does not match its receipt")
    return actual


def summarize(pairs):
    finite = pairs.filter(
        pl.col("truth_plant").is_finite() & pl.col("rival_plant").is_finite()
    )
    gates = finite.group_by("truth_any_obscure", "rival_any_obscure").len()
    plant_win = pl.col("truth_plant") > pl.col("rival_plant")
    pop_win = pl.col("truth_popularity") > pl.col("rival_popularity")
    return {
        "cases": len(pairs),
        "paired": len(finite),
        "truth_plant_wins": finite.filter(plant_win).height,
        "ties": finite.filter(pl.col("truth_plant") == pl.col("rival_plant")).height,
        "truth_popularity_wins": finite.filter(pop_win).height,
        "plant_only_pick": finite.filter(plant_win & ~pop_win).height,
        "popularity_only_pick": finite.filter(pop_win & ~plant_win).height,
        "annotated_truths": finite.filter("truth_annotated").height,
        "annotated_rivals": finite.filter("rival_annotated").height,
        "truth_mixed_popularity_aliases": finite.filter(pl.col("truth_any_obscure") & ~pl.col("truth_all_obscure")).height,
        "rival_mixed_popularity_aliases": finite.filter(pl.col("rival_any_obscure") & ~pl.col("rival_all_obscure")).height,
        "obscure_endpoints": gates.sort("truth_any_obscure", "rival_any_obscure").to_dicts(),
    }


def build(data):
    run = data / MODEL
    manifest = json.loads((run / "legacy.json").read_text())
    match = json.loads((data / MATCHED / "np/result.json").read_text())
    roster_path = data / MATCHED / "np-roster.parquet"
    pool_path = data / "eval_v2g/pool.parquet"
    # This is the same pool release used by both signed analyses.
    pool_info = manifest["inputs"]["eval_v2g/pool.parquet"]
    if pool_path.stat().st_size != pool_info["bytes"]:
        raise ValueError("pool size differs from the prior score binding")
    inputs = {str(roster_path): verified(roster_path, match["roster"])}
    parts = []
    for name, info in manifest["sidecars"].items():
        if name.startswith("mapped-np-"):
            path = run / "legacy.scores" / name
            inputs[str(path)] = verified(path, info)
            parts.append(path)
    cohort_path = data / COHORT
    inputs[str(cohort_path)] = receipt.file_digest(cohort_path)
    cohort = pl.read_parquet(cohort_path).filter(pl.col("cls") == "C2")
    if len(cohort) != 31 or cohort["qid"].n_unique() != 31:
        raise ValueError("unexpected frozen C2 cohort")
    target = cohort.select("qid", pl.col("truth_key").alias("key"), pl.col("truth_formula").alias("formula")).with_columns(
        endpoint=pl.lit("truth")
    )
    rival = cohort.select("qid", "key", "formula").with_columns(endpoint=pl.lit("rival"))
    keys = pl.concat([target, rival])
    rows = (
        pl.scan_parquet(roster_path).join(cohort.select("qid").lazy(), on="qid", how="semi")
        .with_columns(pl.col("mkey").replace("", None).alias("key")).collect()
    )
    unknown = rows.filter(pl.col("key").is_null())["smiles"].unique().drop_nulls()
    if len(unknown):
        fallback = missing_keys(data, set(unknown.to_list()), workers=1)
        rows = rows.join(fallback, on="smiles", how="left", validate="m:1").with_columns(
            key=pl.coalesce("key", "recovered")
        )
    unkeyed = rows["key"].null_count()
    rows = rows.join(keys, on=["qid", "key", "formula"], validate="m:1").sort("ordinal")
    if rows.filter((pl.col("endpoint") == "truth") != pl.col("is_true")).height:
        raise ValueError("matched metric truth disagrees with the frozen roster labels")
    ids = rows["ordinal"]
    metadata = pl.from_arrow(take_rows(
        pool_path, ["qid", "ik14", "smiles", "in_coconut", "in_lotus", *COUNTS], ids.to_numpy()
    ))
    if not metadata.select("qid", "ik14", "smiles").equals(rows.select("qid", "ik14", "smiles")):
        raise ValueError("physical eval_v2g rows differ from the matched roster")
    scores = pl.scan_parquet(parts).select("qid", "ordinal", "plant").filter(
        pl.col("ordinal").is_in(ids.implode())
    ).collect()
    if len(scores) != len(rows):
        raise ValueError("the score sidecar does not cover the fixed pairs")
    evidence = (
        rows.hstack(metadata.select(prior_score().alias("popularity"), NP.alias("annotated")))
        .join(scores, on=["qid", "ordinal"], validate="1:1")
        .group_by("qid", "endpoint").agg(
            pl.col("plant").fill_nan(None).max(),
            pl.col("popularity").max(),
            pl.col("annotated").any(),
            (pl.col("popularity") < POPULARITY_EDGES[1]).any().alias("any_obscure"),
            (pl.col("popularity") < POPULARITY_EDGES[1]).all().alias("all_obscure"),
        )
    )
    paired = cohort
    for endpoint in ("truth", "rival"):
        metrics = evidence.filter(pl.col("endpoint") == endpoint).drop("endpoint")
        paired = paired.join(
            metrics.rename({name: f"{endpoint}_{name}" for name in metrics.columns if name != "qid"}),
            on="qid", how="left", validate="1:1",
        )
    return {
        "all": summarize(paired),
        "common_lr": summarize(paired.filter(pl.col("original").is_not_null(), pl.col("hard").is_not_null())),
        "by_type": {name: summarize(paired.filter(pl.col("rival_type") == name))
                    for name in sorted(paired["rival_type"].unique())},
        "inputs": inputs,
        "unkeyed_matching_query_drawings_after_cache": unkeyed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=.05) as scope:
        result = build(args.data.resolve())
    receipt.write(args.out, result | {"scope": scope.report(), "process": usage.process(),
                                      "source": receipt.file_digest(Path(__file__))})


if __name__ == "__main__":
    main()
