"""Read exact nomination survival and paired issuance on the C3 panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from scripts.editsearch.c3_beam import _write
from scripts.editsearch.c3_evolve import build_slates
from scripts.editsearch.c3_evolve_inputs import _verified_output
from scripts.editsearch.c3_inputs import PANELS
from scripts.editsearch.c3_read import KEY, QUERY, _read_arm, summarize, truth_aliases

CROSS = pl.col("evolve_depth").is_not_null()
ARMS = {
    "base": pl.col("anchor"),
    "direct": pl.col("direct"),
    "incumbent": pl.col("direct") | pl.col("incumbent"),
    "round1": pl.col("direct") | (pl.col("evolve_depth") == 1),
    "evolved": pl.col("direct") | CROSS,
}


def _label(rows: pl.DataFrame, truths: pl.DataFrame) -> pl.DataFrame:
    aliases = truth_aliases(rows, truths)
    return (rows.join(truths.select(*QUERY, "mkey", "pool"), on=QUERY, validate="m:1")
            .join(aliases, on=KEY, how="left", validate="1:1")
            .with_columns(is_true=(pl.col("mkey") == pl.col("ik14")) | pl.col("match").fill_null(False)))


def _support(rows: pl.DataFrame, truths: pl.DataFrame,
             witness_tables: list[pl.DataFrame]) -> tuple[pl.DataFrame, list[dict]]:
    masks = {"nominated": CROSS, **ARMS}
    per_query = rows.group_by(QUERY).agg(
        *(pl.col("is_true").filter(keep).any().alias(name) for name, keep in masks.items()),
        n_nominated=CROSS.sum(), n_incumbent=pl.col("incumbent").sum())
    if witness_tables:
        witnesses = (pl.concat(witness_tables).filter(pl.col("distance") == 1).select(QUERY)
                     .unique().with_columns(one_edit_witness=pl.lit(True)))
        per_query = per_query.join(witnesses, on=QUERY, how="full", coalesce=True, validate="1:1")
    else:
        per_query = per_query.with_columns(one_edit_witness=pl.lit(False))
    per_query = (truths.select(*QUERY, "pool").join(per_query, on=QUERY, how="left", validate="1:1")
                 .with_columns(pl.col(*masks, "one_edit_witness").fill_null(False),
                               pl.col("n_nominated", "n_incumbent").fill_null(0)).sort(QUERY))
    summary = (per_query.group_by("pool").agg(
        n=pl.len(), **{f"hits_{name}": pl.col(name).sum() for name in masks},
        witness_queries=pl.col("one_edit_witness").sum(),
        witness_nominated=(pl.col("one_edit_witness") & pl.col("nominated")).sum(),
        median_nominated=pl.col("n_nominated").median(), median_incumbent=pl.col("n_incumbent").median())
        .sort("pool").to_dicts())
    return per_query, summary


def _paired(ranks: pl.DataFrame, reference: str) -> list[dict]:
    compared = (ranks.filter(pl.col("arm").is_in([reference, "round1", "evolved"]))
                .with_columns(arm=pl.col("arm").replace(reference, "base")))
    return summarize(compared)[1]


def _truth_path(root: Path) -> Path:
    root = root.resolve()
    stage = root / "panels.json"
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["inputs"][str(stage)] != receipt.file_digest(stage):
        raise ValueError("C3 manifest does not bind the truth panel receipt")
    return _verified_output(root, json.loads(stage.read_text()), "truths.parquet")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--panel", choices=PANELS)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--rounds", type=Path, nargs="+")
    src.add_argument("--scored", type=Path)
    ap.add_argument("--witnesses", type=Path, nargs="+", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    inputs = {"truths": _truth_path(a.inputs), "reference": a.reference / "rows.parquet", "witnesses": a.witnesses}
    truths = pl.read_parquet(inputs["truths"])
    if a.panel is not None:
        truths = truths.filter(panel=a.panel)
    with usage.Scope() as scope:
        if a.scored is None:
            inputs["rounds"] = a.rounds
            rows = build_slates(pl.read_parquet(inputs["reference"]), pl.concat([pl.read_parquet(p) for p in a.rounds]))
        else:
            inputs["scored"] = a.scored
            score = json.loads(a.scored.with_suffix(".json").read_text())
            if (score["config"]["output"] != receipt.file_digest(a.scored)
                    or score["inputs"]["reference"] != receipt.file_digest(a.reference / "reference.json")):
                raise ValueError("score table does not bind this candidate comparison")
            rows = pl.read_parquet(a.scored)
        if a.panel is not None:
            rows = rows.filter(panel=a.panel)
        rows = _label(rows, truths)
        support, counts = _support(rows, truths, [pl.read_parquet(p) for p in a.witnesses])
        a.out.mkdir(parents=True, exist_ok=True)
        _write(a.out / "support.parquet", support)
        report = {"exact_support": counts}
        if a.scored is not None:
            ranks = pl.concat([_read_arm(rows.filter(membership), truths, name) for name, membership in ARMS.items()])
            _write(a.out / "per_query.parquet", ranks.sort("arm", *QUERY))
            stats, contrasts = summarize(ranks)
            report.update(metrics=stats, versus_base=contrasts, versus_direct=_paired(ranks, "direct"),
                          versus_incumbent=_paired(ranks, "incumbent"))
    report["scope"] = scope.report()
    receipt.write(a.out / "read.json", receipt.receipt(inputs, report))
    print(pl.DataFrame(counts), flush=True)


if __name__ == "__main__":
    main()
