"""Partition the replayed spectrum-conditional mass over paths, drawings and competition keys."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.eval.candidates import metric_keys
from casmi.usage import Scope, process
from scripts.denovo.td_keys import element_counts


def quantiles(series):
    if not len(series):
        return None
    return {str(q): float(series.quantile(q, "linear")) for q in (.50, .90, .99, 1.0)}


def sampled_chemistry(paths, plan, td, workers):
    vocab = Vocab(tuple(json.loads((td / "plan.json").read_text())["vocab"]))
    sampled = paths.filter((pl.col("draws") > 0) & pl.col("finished"))
    samples = sampled.with_columns(
        raw=pl.Series([vocab.decode(path) for path in sampled["tokens"]]),
    ).join(
        plan.select("qid", "formula").with_columns(
            expected=pl.Series([element_counts(f) for f in plan["formula"]]),
        ).drop("formula"),
        on="qid", validate="m:1",
    )
    chem = (
        pl.scan_parquet(td / "lexical_chemistry.parquet")
        .join(samples.select("raw").unique().lazy(), on="raw", how="semi")
        .select("raw", "canonical", "elements").collect(engine="streaming")
    )
    if chem.height != samples["raw"].n_unique():
        raise ValueError("A completed tape row lacks the original lexical cache entry")
    exact = samples.join(chem, on="raw", validate="m:1").filter(pl.col("elements") == pl.col("expected"))
    distinct = exact["canonical"].unique().sort().to_list()
    keys = metric_keys(distinct, workers).rename({"smiles": "canonical"})
    # The tokenized exact canonical spelling is only needed for literal text matches.
    canonical_spelling = {
        raw: vocab.encode(raw).astype(np.uint8).tobytes()
        for raw in exact.filter(pl.col("raw") == pl.col("canonical"))["raw"].unique()
    }
    literal = pl.Series("canonical_path", [canonical_spelling.get(raw) == token
                                          for raw, token in exact.select("raw", "tokens").iter_rows()])
    keyed = exact.with_columns(literal).join(keys, on="canonical", validate="m:1")
    return keyed.select("path_id", "qid", "key", "canonical", "canonical_path"), {
        "sampled_finished": len(sampled), "formula_valid": len(exact), "distinct_drawings_for_lookup": len(distinct),
        "unkeyed_formula_valid": keyed["key"].null_count(),
    }


def grouped_mass(rows):
    groups = ["qid", "key", "canonical"]
    # Each path gets one term. Frequency is recorded separately.
    drawings = rows.group_by(groups).agg(
        paths=pl.len(), draws=pl.col("draws").sum(),
        mass=pl.col("teacher").exp().sum(),
        incremental_mass=pl.col("incremental").exp().sum(),
        modal_path_mass=pl.col("teacher").max().exp(),
        canonical_path_mass=pl.col("teacher").filter("canonical_path").exp().sum(),
    ).with_columns(
        canonical_path_share=pl.col("canonical_path_mass") / pl.col("mass"),
        other_paths_share=1 - pl.col("modal_path_mass") / pl.col("mass"),
    )
    keys = drawings.group_by("qid", "key").agg(
        drawings=pl.len(), paths=pl.col("paths").sum(), draws=pl.col("draws").sum(),
        mass=pl.col("mass").sum(), incremental_mass=pl.col("incremental_mass").sum(),
        modal_path_mass=pl.col("modal_path_mass").max(),
        modal_drawing_mass=pl.col("mass").max(),
        total_canonical_path_mass=pl.col("canonical_path_mass").sum(),
    ).with_columns(
        alias_share=1 - pl.col("modal_drawing_mass") / pl.col("mass"),
        alternate_traversal_share=(pl.col("modal_drawing_mass") - pl.col("modal_path_mass")) / pl.col("mass"),
        canonical_path_share=pl.col("total_canonical_path_mass") / pl.col("mass"),
    )
    return drawings, keys


def truth_partition(paths, plan, data):
    truth = (
        pl.scan_parquet(data / "corpus/structures.parquet").select(pl.col("mol_id").cast(pl.Int64).alias("qid"),
                                                                  pl.col("key").alias("truth"))
        .filter(pl.col("qid").is_in(plan["qid"].implode())).collect()
    )
    rows = paths.join(truth, on="qid", validate="m:1")
    if rows.filter(pl.col("d1_row").is_not_null() & pl.col("key").is_not_null() & (pl.col("key") != pl.col("truth"))).height:
        raise ValueError("A sampled D1 path resolved to a different competition key")
    hit = pl.col("key") == pl.col("truth")
    cached = pl.col("d1_row").is_not_null()
    sampled_only = hit & ~cached
    overlap = hit & cached
    return (
        rows.filter(hit | cached).group_by("qid").agg(
            d1_paths=cached.sum(), d1_mass=pl.col("teacher").filter(cached).exp().sum(),
            sampled_truth_paths=hit.sum(), sampled_truth_draws=pl.col("draws").filter(hit).sum(),
            sampled_truth_drawings=pl.col("canonical").filter(hit).n_unique(),
            sampled_truth_mass=pl.col("teacher").filter(hit).exp().sum(),
            sampled_truth_incremental_mass=pl.col("incremental").filter(hit).exp().sum(),
            sampled_only_paths=sampled_only.sum(), sampled_only_mass=pl.col("teacher").filter(sampled_only).exp().sum(),
            overlap_paths=overlap.sum(), overlap_mass=pl.col("teacher").filter(overlap).exp().sum(),
            d1_canonical_mass=pl.col("teacher").filter("d1_canonical").exp().sum(),
            union_mass=pl.col("teacher").exp().sum(),
        ).with_columns(sampled_only_share=pl.col("sampled_only_mass") / pl.col("union_mass"))
        .join(plan.select("qid", "pool"), on="qid", validate="1:1").sort("qid")
    )


def key_paths(td, out, workers):
    plan = pl.read_parquet(td / "plan.parquet").select("qid", "formula")
    paths = pl.read_parquet(out / "paths.parquet").select("path_id", "qid", "tokens", "finished", "draws")
    labels, stats = sampled_chemistry(paths, plan, td, workers)
    labels.sort("path_id").write_parquet(out / "path_keys.parquet")
    return stats


def reduce(data, td, out):
    plan = pl.read_parquet(td / "plan.parquet").select("qid", "pool", "formula")
    tape = pl.read_parquet(out / "paths.parquet").join(
        pl.read_parquet(out / "teacher.parquet"), on="path_id", validate="1:1",
    )
    if len(tape) != json.loads((out / "prepare.json").read_text())["unique_union"]:
        raise ValueError("Incomplete independent replay")
    labels = pl.read_parquet(out / "path_keys.parquet")
    paths = (
        tape.drop("tokens").join(labels, on=["path_id", "qid"], how="left", validate="1:1")
        .with_columns(pl.col("teacher").cast(pl.Float64))
        .with_columns(difference=pl.col("teacher") - pl.col("incremental"))
    )
    valid = paths.drop_nulls("key").filter(pl.col("teacher").is_finite())
    drawings, keys = grouped_mass(valid)
    truth = truth_partition(paths, plan, data)
    if not len(truth) == len(plan):
        raise ValueError("Missing truth replay rows")
    for name, t in (("path_labels", paths), ("drawings", drawings), ("keys", keys), ("truth", truth)):
        t.sort([name for name in ("qid", "key", "canonical", "path_id") if name in t.columns]).write_parquet(
            out / f"{name}.parquet"
        )

    compared = paths.filter(pl.col("incremental").is_not_null()).join(
        plan.select("qid", "pool"), on="qid", validate="m:1",
    )
    parity = {}
    for tag, group in {"all": compared, "finished": compared.filter("finished"),
                       "unfinished": compared.filter(~pl.col("finished")),
                       **{k[0]: g for k, g in compared.partition_by("pool", as_dict=True).items()}}.items():
        finite = group.filter(pl.col("teacher").is_finite())
        parity[tag] = {"n": len(group), "teacher_nonfinite": len(group) - len(finite),
                       "signed": quantiles(finite["difference"]), "abs": quantiles(finite["difference"].abs())}
    multi = drawings.filter(pl.col("paths") > 1)
    alias = keys.filter(pl.col("drawings") > 1)
    hit = truth.filter(pl.col("sampled_truth_paths") > 0)
    return {
        "parity": parity,
        "partitions": {
            "drawings": len(drawings), "multipath_drawings": len(multi), "keys": len(keys), "alias_keys": len(alias),
            "multipath_other_share": quantiles(multi["other_paths_share"]),
            "alias_share": quantiles(alias["alias_share"]),
            "drawings_with_canonical_path": drawings.filter(pl.col("canonical_path_mass") > 0).height,
            "canonical_share_when_observed": quantiles(
                drawings.filter(pl.col("canonical_path_mass") > 0)["canonical_path_share"]
            ),
            "all_drawings_mass": drawings["mass"].sum(),
            "all_drawings_incremental_mass": drawings["incremental_mass"].sum(),
            "total_mass_nonmodal_traversals": float((drawings["mass"] - drawings["modal_path_mass"]).sum()),
            "total_mass_nonmodal_drawings": float((keys["mass"] - keys["modal_drawing_mass"]).sum()),
        },
        "teacher_nonfinite": paths.filter(~pl.col("teacher").is_finite()).height,
        "truth_hits": hit.to_dicts(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("key", "partition"))
    for flag in ("data", "td", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with Scope(.2, whole=True) as scope:
        report = (key_paths(args.td, args.out, args.workers) if args.stage == "key"
                  else reduce(args.data, args.td, args.out))
    report.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / f"{args.stage}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
