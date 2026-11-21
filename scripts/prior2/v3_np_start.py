"""Read static priors on bench's signed matched bench-v3 NP C2 roster."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.build import take_rows
from casmi.cache import CACHE, cached_values
from casmi.chem import metric_key
from casmi.eval.report import prior_score
from casmi.metric import grouped_rr

MATCHED = "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
JOIN = ["qid", "ik14"]
NP = pl.any_horizontal("in_coconut", "in_lotus").fill_null(False)
KNOWN = pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus", "in_library").fill_null(False)
COUNTS = ["pc_literature", "pc_patents", "pc_synonyms"]


def keys(smiles):
    return [(metric_key(value),) for value in smiles]


def measure(data):
    files = {}

    def checked(path, expected):
        files[path] = receipt.file_digest(data / path)
        if files[path] != expected:
            raise ValueError(f"input does not match the bench receipt: {path}")
        return data / path

    report_path = f"{MATCHED}/np/result.json"
    report = json.loads((data / report_path).read_text())
    files[report_path] = receipt.file_digest(data / report_path)
    census_path = f"{MATCHED}/census-verification.json"
    census = json.loads((data / census_path).read_text())
    files[census_path] = receipt.file_digest(data / census_path)
    sample = census["cells"]["np"]
    if not report["checkpoint"]["sha256"].startswith("f844f216") or (
        sample["bags"], sample["held_owners"], sample["selection_overlap"]
    ) != (113, 113, 0):
        raise ValueError("the expected guarded 113-bag comparison is unavailable")
    roster = pl.read_parquet(checked(f"{MATCHED}/np-roster.parquet", report["roster"]))
    inverse = pl.read_parquet(
        checked(f"{MATCHED}/np/rr.parquet", report["per_query"]),
        columns=["qid", "joint_mean_catalogue_refit", "joint_mean_all_refit"],
    )
    pool_path = "eval_v2g/pool.parquet"
    pool = checked(pool_path, census["inputs"][f"data/{pool_path}"])
    ordinals = roster["ordinal"].sort()
    metadata = pl.from_arrow(
        take_rows(pool, [*JOIN, "in_pubchem", "in_coconut", "in_lotus", "in_library", *COUNTS], ordinals.to_numpy())
    ).select(
        *JOIN, ordinals, NP.alias("np"), KNOWN.alias("known_flag"), prior_score().alias("popularity")
    )
    rows = roster.join(metadata, on=["ordinal", *JOIN], how="inner", validate="1:1", maintain_order="left")
    if len(rows) != report["rows"] or rows.filter(pl.col("cat") != pl.col("known_flag")).height:
        raise ValueError("the metadata projection does not match the signed roster")
    missing = rows.filter(~pl.col("projection_hit"))["smiles"].unique()
    cache = data / "cache" / CACHE.name / "metric_keys_nostereo"
    recovered = cached_values(cache, missing.to_list(), keys, {"key": pl.String}, 1)
    rows = (
        rows.join(recovered, on="smiles", how="left", validate="m:1", maintain_order="left")
        .with_columns(
            pl.coalesce(pl.col("mkey").replace("", None), "key").alias("mkey"),
            (pl.col("popularity") + 1000 * pl.col("np")).alias("np_first"),
        )
        .drop("smiles", "key", "known_flag", "projection_hit")
    )
    if rows["mkey"].null_count() != report["unresolved_metric_drawings"]:
        raise ValueError("metric key resolution changed relative to the inverse archive")
    truth_counts = (
        rows.filter(pl.col("is_true"))
        .group_by("qid")
        .agg(pl.col("mkey").drop_nulls().n_unique().alias("truth_keys"), pl.len().alias("truth_drawings"))
    )
    if len(truth_counts) != sample["bags"] or truth_counts["truth_keys"].min() < 1:
        raise ValueError("a matched query has no normalized truth identity")

    # Match bench's (qid, ik14) admission, including its truth exception.
    admission = rows.filter(pl.col("cat") | pl.col("is_true")).select(JOIN).unique()
    rng = np.random.default_rng(0)
    scopes = {}
    for name, frame in (
        ("known", rows.join(admission, on=JOIN, how="semi", maintain_order="left")),
        ("all", rows),
    ):
        qid = frame["qid"].to_numpy()
        starts = np.r_[0, 1 + np.flatnonzero(qid[1:] != qid[:-1])]
        truth = frame["is_true"].to_numpy()
        metric_keys = frame["mkey"].to_numpy()
        pairs = (
            pl.DataFrame({
                "qid": qid[starts],
                "popularity": grouped_rr(starts, truth, frame["popularity"].to_numpy(), metric_keys),
                "np_first": grouped_rr(starts, truth, frame["np_first"].to_numpy(), metric_keys),
            })
            .join(inverse, on="qid", validate="1:1")
            .join(truth_counts, on="qid", validate="1:1")
            .sort("qid")
        )
        if len(pairs) != sample["bags"]:
            raise ValueError(f"missing query in {name} scope")
        column = "joint_mean_catalogue_refit" if name == "known" else "joint_mean_all_refit"
        scopes[name] = {}
        for label, subset in (
            ("all_bags", pairs),
            ("single_truth", pairs.filter(pl.col("truth_keys") == 1)),
            ("multi_truth", pairs.filter(pl.col("truth_keys") > 1)),
        ):
            if subset.is_empty():
                scopes[name][label] = {"bags": 0}
                continue
            prior = subset["np_first"].to_numpy()
            evidence = subset[column].to_numpy()
            delta = np.maximum(prior, evidence) - evidence
            draws = rng.integers(len(delta), size=(2000, len(delta)))
            scopes[name][label] = {
                "bags": len(subset),
                "popularity": subset["popularity"].mean(),
                "np_first": float(prior.mean()),
                "inverse": float(evidence.mean()),
                "selector_gain": float(delta.mean()),
                "selector_gain_ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
            }
    return {
        "panels": scopes, "inputs": files, "inverse": report["checkpoint"],
        "bags_with_multiple_labelled_drawings": int((truth_counts["truth_drawings"] > 1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with usage.Scope(whole=True, interval=0.05) as scope:
        result = measure(args.data)
    io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    receipt.write(args.out, result | {
        "builder": receipt.file_digest(Path(__file__)),
        "scope": scope.report(),
        "process": usage.process(),
        "read_bytes": int(io["read_bytes"]),
        "write_bytes": int(io["write_bytes"]),
    })


if __name__ == "__main__":
    main()
