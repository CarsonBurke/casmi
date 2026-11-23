"""Compare a candidate scorer with the frozen priors on either fresh formula roster."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.bench.__main__ import load_scorer, projected_rr
from casmi.e2s.isomers import IsomerStore

PRIORS = ("popularity_rr", "np_member_rr", "np_first_rr")


@dataclass(frozen=True)
class CatalogueBag:
    qid: int
    formula: str
    candidates: slice
    scans: pl.DataFrame
    store: IsomerStore


def signed(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"the frozen catalogue read input changed: {path}")
    return path


def clustered_delta(values: np.ndarray, weight: np.ndarray, cluster: np.ndarray, draws: int) -> dict:
    _, index = np.unique(cluster, return_inverse=True)
    mass = np.bincount(index, weights=weight)
    totals = np.zeros((len(mass), values.shape[1]))
    np.add.at(totals, index, values * weight[:, None])
    if not (mass >= 0).all() or mass.sum() <= 0:
        raise ValueError("the selected weighting has no support")
    rng = np.random.default_rng(0)
    sampled = np.empty((draws, values.shape[1]))
    for i in range(0, draws, 32):
        block = sampled[i:i + 32]
        picked = rng.integers(len(mass), size=(len(block), len(mass)))
        divisor = mass[picked].sum(axis=1)
        numerator = totals[picked].sum(axis=1)
        np.divide(numerator, divisor[:, None], out=block, where=divisor[:, None] > 0)
        block[divisor == 0] = np.nan
    return {"clusters": len(mass), "cluster_ess": float(mass.sum() ** 2 / np.square(mass).sum()),
            "delta": (totals.sum(axis=0) / mass.sum()).tolist(),
            "ci95": np.nanquantile(sampled, (.025, .975), axis=0).T.tolist()}


def query_rr(scores: np.ndarray, identities: np.ndarray, truth_row: int) -> tuple[float, bool]:
    if scores.shape != identities.shape or np.isinf(scores).any():
        raise ValueError("the scorer must return one finite score or NaN per physical drawing")
    representatives, index = np.unique(identities, return_inverse=True)
    truth = representatives == truth_row
    if truth.sum() != 1:
        raise ValueError("the signed truth identity is missing from the formula window")
    rr, scored = projected_rr(index, np.array([0, len(representatives)]), truth, scores)
    return float(rr[0]), bool(scored[0])


def evaluate(data: Path, arm: str, scorer, draws: int, checkpoint: Path | None) -> tuple[pl.DataFrame, dict]:
    panel = data / "bench" / arm
    roster = panel / "catalogue-v1"
    manifest = json.loads((roster / "manifest.json").read_text())
    membership = signed(panel / "v1/manifest.json", manifest["panel"])
    signed(panel / "input-v1/manifest.json", manifest["inputs"])
    rows = pl.read_parquet(signed(roster / "rosters.parquet", manifest["outputs"]["rosters.parquet"]))
    scans = pl.read_parquet(signed(panel / "input-v1/blind.parquet", manifest["blind_full_peaks"]))
    prior_path = signed(panel / "prior-v1/report.json", manifest["prior"])
    prior = pl.read_parquet(signed(prior_path.with_name("per-query.parquet"), json.loads(prior_path.read_text())["per_query"]))
    weight_path = data / "bench/series-guard/weights-v3/report.json"
    weights = json.loads(weight_path.read_text())
    strata = pl.read_parquet(signed(weight_path.with_name("per-query.parquet"), weights["outputs"]["per-query.parquet"]))
    strata = strata.filter(pl.col("panel") == arm).select("qid", "key", "cluster", "weight", "domain", "np_db")
    rows = rows.join(strata, on=["qid", "key"], validate="1:1").join(
        prior.select("qid", *PRIORS), on="qid", validate="1:1",
    ).sort("qid")
    if rows.height != prior.height or rows.height != strata.height or set(rows["molecule_id"]) != set(scans["molecule_id"]):
        raise ValueError("roster, spectra and evaluation metadata disagree")
    extra_columns, extra_inputs = [], {}
    overlap = data / "bench/series-guard/formula-overlap-v1/manifest.json"
    if overlap.is_file():
        binding = json.loads(overlap.read_text())
        signed(membership, binding["inputs"][f"bench/{arm}/v1/manifest.json"])
        ledger = signed(overlap.with_name("per-query.parquet"), binding["outputs"]["per-query.parquet"])
        measured = pl.read_parquet(ledger).filter(pl.col("arm") == arm).select("qid", "formula_shared")
        rows = rows.join(measured, on="qid", how="left", validate="1:1", maintain_order="left")
        if len(measured) != len(rows) or rows["formula_shared"].null_count():
            raise ValueError("the signed formula-overlap stratum differs from the panel")
        extra_columns.append("formula_shared")
        extra_inputs["formula_overlap"] = receipt.file_digest(overlap)
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    if store.meta["build"] != manifest["isomer_store"]:
        raise ValueError("the catalogue was rebuilt after roster binding")
    if checkpoint is not None:
        scorer = scorer(checkpoint, store)
    bags = scans.partition_by("molecule_id", as_dict=True, maintain_order=True)
    outcomes = []
    for qid, molecule, formula, lo, hi, truth in rows.select(
        "qid", "molecule_id", "formula", "isomer_start", "isomer_stop", "catalogue_row"
    ).iter_rows():
        block = slice(lo, hi)
        score = np.asarray(scorer(CatalogueBag(qid, formula, block, bags[(molecule,)], store)), dtype=np.float64)
        outcomes.append(query_rr(score, store.ident[block], truth))
    rows = rows.select("qid", "domain", "np_db", "cluster", "weight", *extra_columns, *PRIORS).with_columns(
        scorer_rr=pl.Series([rr for rr, _ in outcomes]), truth_scored=pl.Series([scored for _, scored in outcomes]),
    ).sort("qid")
    summary = []
    for field in ("all", "domain", "np_db", *extra_columns):
        groups = [("all", rows)] if field == "all" else [(key[0], table) for key, table in rows.group_by(field, maintain_order=True)]
        for name, table in groups:
            values = table.select("scorer_rr", *PRIORS).to_numpy()
            cell = {"field": field, "stratum": name, "queries": table.height, "truth_scored": int(table["truth_scored"].sum())}
            for label, weight in (("unweighted", np.ones(table.height)), ("obscurity_1", table["weight"].to_numpy())):
                if weight.sum() > 0:
                    cell[label] = {"rr": np.average(values, axis=0, weights=weight).tolist()} | clustered_delta(
                        values[:, :1] - values[:, 1:], weight, table["cluster"].to_numpy(), draws)
            summary.append(cell)
    return rows, {"arm": arm, "membership": receipt.file_digest(membership), "roster": receipt.file_digest(roster / "manifest.json"),
                  "weighting": receipt.file_digest(weight_path), "methods": ["scorer_rr", *PRIORS], "cells": summary,
                  **extra_inputs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("arm", choices=("enveda-series", "np-series"))
    parser.add_argument("scorer", help="module:function or module:loader for --checkpoint")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    scorer, source = load_scorer(args.scorer)
    with usage.Scope(whole=True) as scope:
        rows, result = evaluate(args.data.resolve(), args.arm, scorer, args.bootstrap, args.checkpoint)
    args.out.mkdir(parents=True)
    per_query = args.out / "per-query.parquet"
    rows.write_parquet(per_query)
    receipt.write(args.out / "report.json", result | {"scope": scope.report(), "scorer": args.scorer, "source": source,
                  "checkpoint": receipt.file_digest(args.checkpoint) if args.checkpoint else None, "bootstrap": args.bootstrap,
                  "per_query": receipt.file_digest(per_query), "reader": receipt.file_digest(Path(__file__))})


if __name__ == "__main__":
    main()
