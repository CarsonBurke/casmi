"""Evaluate actual open-context false acceptance and closed-context yield."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.gems_pl.calibrate import Counts, confidence, minimum_prevalence, precision


JOIN = ["qid", "ik14"]
PREVALENCE = (.05, .10, .25, 1.)
FLOORS = (None, 0., 2., 4., 6.)
MARGINS = (0., .5, 1.)
GROUNDING = (None, .9)


def winners(rows: pl.DataFrame) -> pl.DataFrame:
    groups = rows.sort("score", descending=True).group_by("case_id", "state").agg(
        candidates=pl.len(),
        score=pl.col("score").first(),
        second=pl.col("score").get(1, null_on_oob=True),
        correct=pl.col("is_true").first(),
        grounded=pl.col("grounded").first(),
    )
    return groups.with_columns(gap=pl.col("score") - pl.col("second"))


def rule_heads(ranked: pl.DataFrame, score: float | None, gap: float, ground: float | None) -> dict:
    n_closed = ranked.filter(state="closed").height
    n_open = ranked.filter(state="open").height
    eligible = pl.col("gap").is_null() | (pl.col("gap") > 0)
    if gap:
        eligible &= pl.col("gap") >= gap
    if score is not None:
        eligible &= pl.col("score") >= score
    if ground is not None:
        eligible &= pl.col("grounded") >= ground
    accepted = ranked.filter(eligible)
    good = accepted.filter(pl.col("correct") & (pl.col("state") == "closed")).height
    wrong = accepted.filter(~pl.col("correct") & (pl.col("state") == "closed")).height
    false = accepted.filter(state="open").height
    counts = Counts(n_closed, good, wrong, n_open, false)
    point = (good / n_closed, wrong / n_closed, false / n_open)
    bounds = confidence(counts)
    return {"min_score": score, "min_gap": gap, "min_grounded": ground, "counts": asdict(counts),
            "closed_precision": precision(1., *point), "closed_recall": point[0], "open_false_accept": point[2],
            "pooled_control_precision": good / len(accepted) if len(accepted) else None,
            "precision_at_prevalence": {str(p): precision(p, *point) for p in PREVALENCE},
            "lower_at_prevalence": {str(p): precision(p, *bounds) for p in PREVALENCE},
            "min_prevalence_for_95pct_lower": minimum_prevalence(.95, *bounds)}


def analyse(table: Path, roster: Path, scores: Path) -> dict:
    roster_manifest = roster / "manifest.json"
    staged = json.loads(roster_manifest.read_text())
    build = json.loads((table.parent / "build.json").read_text())
    if build["inputs"]["roster"] != receipt.file_digest(roster_manifest):
        raise ValueError("the score table addresses a different calibration roster")
    cases = pl.read_parquet(signed(roster / "cases.parquet", staged["outputs"]["cases.parquet"]),
                            columns=["case_id", "panel", "open_size"])
    candidates = pl.read_parquet(table, columns=[*JOIN, "case_id", "state", "is_true", "grounded"])
    predicted = pl.read_parquet(scores, columns=[*JOIN, "score", "scored_by_iso"])
    if (len(predicted) != len(candidates) or predicted.join(candidates.select(JOIN), on=JOIN, how="anti").height
            or predicted["scored_by_iso"].null_count() or not predicted["scored_by_iso"].all()
            or predicted["score"].null_count() or not predicted["score"].is_finite().all()):
        raise ValueError("scores omit, add, or fail a frozen physical hypothesis")
    rows = candidates.join(predicted.select(*JOIN, "score"), on=JOIN, validate="1:1")
    if rows.filter(state="open")["is_true"].any() or rows.filter(state="closed")["is_true"].sum() != 361:
        raise ValueError("warped open or closed candidate context")
    ranked = winners(rows).join(cases, on="case_id", validate="m:1")
    if ranked.filter(state="open").height != 554 or ranked.filter(state="closed").height != 361:
        raise ValueError("the scored context ledger lost measured cases")
    policies = [rule_heads(ranked, s, g, f) for s, g, f in product(FLOORS, MARGINS, GROUNDING)]
    complete_pairs = ranked.filter(state="closed")["case_id"].implode()
    groups = {label: rule_heads(sub, None, 0., None) for label, sub in (
        *ranked.partition_by("panel", as_dict=True).items(),
        (("paired",), ranked.filter(pl.col("case_id").is_in(complete_pairs))),
        (("singleton",), ranked.filter(pl.col("open_size") == 1)),
        (("multiple",), ranked.filter(pl.col("open_size") > 1)),
    ) if sub["state"].n_unique() == 2}
    return {"rules": policies, "permissive_by_stratum": {k[0]: v for k, v in groups.items()},
            "inputs": {k: receipt.file_digest(path) for k, path in
                       (("table", table), ("roster", roster / "manifest.json"), ("scores", scores))}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("roster", type=Path)
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = analyse(args.table, args.roster, args.scores)
        receipt.write(args.out, result | {"usage": scope.report()})


if __name__ == "__main__":
    main()
