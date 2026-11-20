"""Bound credit from new identities and from judging the existing writer's reached keys."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.usage import Scope, process

ABSENCE_SCENARIOS = (0.002, 0.32, 0.451)
RESCUE_RANKS = (1, 5, 25)


def endpoint(label, n, reached, credited, mean_rr, wrong_formula_on_miss=0):
    if not 0 <= credited <= reached <= n or not 0 <= wrong_formula_on_miss <= n - reached:
        raise ValueError(f"Invalid availability accounting for {label}")
    new_key_bound = (n - reached - wrong_formula_on_miss) / n
    return {
        "panel": label,
        "n": n,
        "reached": reached,
        "credited": credited,
        "wrong_formula_on_miss": wrong_formula_on_miss,
        "baseline_rr": mean_rr,
        "generation_fixed_formula": new_key_bound,
        "generation_with_formula_search": (n - reached) / n,
        "judgement_credits_at_cutoff": (reached - credited) / n,
        "judgement_rank_one": reached / n - mean_rr,
        "generation_headline_by_absence_and_rank": {
            str(h): {str(r): h * new_key_bound / r for r in RESCUE_RANKS}
            for h in ABSENCE_SCENARIOS
        },
    }


def crossover(clean, served, rescue_rank=1):
    """Clean-like fraction where equal capture of the respective bounds ties."""
    def net(e):
        return e["generation_fixed_formula"] / rescue_rank - e["judgement_rank_one"]

    g_clean, g_served = net(clean), net(served)
    if g_served >= 0:
        return 0.0
    if g_clean <= 0:
        return None
    return -g_served / (g_clean - g_served)


def build(area):
    d0 = json.loads((area / "result.json").read_text())
    clean = {
        label: endpoint(label, r["n"], r["reached"], r["credited"], r["mrr"])
        for label, r in d0["clean_z"].items()
    }
    serving = (
        pl.scan_parquet(area / "per_query.parquet")
        .filter((pl.col("cls") == "C3") & ~pl.col("in_pool"))
        .with_columns(reached=pl.col("emitted_truth") | (pl.col("baseline_rr") > 0))
        .group_by("pool")
        .agg(
            n=pl.len(),
            reached=pl.col("reached").sum(),
            credited=(pl.col("baseline_rr") > 0).sum(),
            mrr=pl.col("baseline_rr").mean(),
            wrong_formula=(~pl.col("reached") & ~pl.col("formula_ok")).sum(),
        )
        .collect()
    )
    served = {}
    for label, n, reached, credited, mrr, wrong_formula in serving.iter_rows():
        reference = d0["serving_reach"][label]
        if (n, reached, credited) != tuple(reference[k] for k in ("n", "reached", "credited")):
            raise ValueError(f"D0 coverage changed for {label}")
        served[label] = endpoint(label, n, reached, credited, mrr, wrong_formula)

    return {
        "clean_z": clean,
        "serving": served,
        "clean_share_for_equal_capture_against_e180": {
            str(rank): crossover(clean["all"], served["e180"], rank)
            for rank in RESCUE_RANKS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", type=Path, required=True)
    args = parser.parse_args()
    with Scope(0.05, whole=True) as scope:
        result = build(args.area)
    result.update(scope=scope.report(), process=process(), gpu_s=0)
    (args.area / "headroom.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
