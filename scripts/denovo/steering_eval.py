"""Evaluate paired soft guidance against fresh A under a fixed 32-key F budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.denovo.tokens import Vocab
from casmi.usage import Scope, process
from scripts.denovo.steering_decode import ARMS
from scripts.denovo.td_decode import digest
from scripts.denovo.td_keys import lookup_chemistry, outcomes, raw_paths
from scripts.denovo.td_score import finish


def plan(out):
    guide = out / "guide.parquet"
    recorded = json.loads((out / "decode.json").read_text())
    guide_receipt = json.loads((out / "guide.json").read_text())
    if recorded["guide_sha256"] != digest(guide) or tuple(recorded["arms"]) != ARMS:
        raise ValueError("Paired outputs are incompatible with the guide")
    return pl.read_parquet(guide).select("qid", "pool", "readable", "formula").sort("qid"), Vocab(tuple(guide_receipt["vocab"]))


def key(data, out):
    queries, vocab = plan(out)
    tokens, scores = [np.load(out / f"{name}.npy", mmap_mode="r") for name in ("tokens", "logp")]
    paths, counts = raw_paths(tokens, scores, queries, vocab, arms=ARMS)
    # The same persistent raw normalization table has the entire T-D tranche.
    cache = data / "tmp/td_20261119/lexical_chemistry.parquet"
    chemistry, usage = lookup_chemistry(paths, cache, workers=4)
    results, proposals = outcomes(
        data, queries.with_columns(prefix_length=pl.lit(0)), paths, counts, chemistry, workers=4,
    )
    results.write_parquet(out / "reach.parquet")
    proposals.write_parquet(out / "proposals.parquet")
    return {"normalization_workers": usage, "lexical_cache_rows": len(chemistry),
            "reached_queries": results.filter("raw_hit")["qid"].n_unique(),
            "retained_queries": results.filter("retained_hit")["qid"].n_unique(), "cap_roster": len(proposals)}


def evaluate(root, out):
    queries, _ = plan(out)
    finish(root, out, arms=ARMS, report_reach25=True)
    rows = pl.read_parquet(out / "rr.parquet").join(queries.select("qid", "readable"), on="qid", validate="m:1")
    groups = {}
    for label, t in (("all", rows), ("f_readable", rows.filter("readable")),
                     ("np", rows.filter(pl.col("pool") == "z_np")),
                     ("f_readable_np", rows.filter(pl.col("readable") & (pl.col("pool") == "z_np")))):
        if label in {"all", "f_readable"} and len(t) != (564 if label == "all" else 322) * len(ARMS):
            raise ValueError("Wrong primary cohort denominator")
        groups[label] = t.group_by("arm").agg(
            n=pl.len(), raw=pl.col("raw_hit").sum(), retained=pl.col("retained_hit").sum(),
            mean_reach25=pl.col("reach25").mean(), mean_rr=pl.col("rr").mean(),
        ).sort("arm").to_dicts()
    return {"groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("key", "finish"))
    for flag in ("root", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with Scope(.1, whole=True) as scope:
        result = key(args.root / "data", args.out) if args.stage == "key" else evaluate(args.root, args.out)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.out / f"{args.stage}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
