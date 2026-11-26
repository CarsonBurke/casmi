"""Reduce writer scores under the exact NP500 right and independent permutation tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.metric import grouped_rr

KEY = ["qid", "ik14"]
SCORES = ["canonical", "live_pmi", "frozen_pmi"]


def score_rows(candidate: pl.DataFrame, parent: pl.DataFrame, score: str) -> pl.DataFrame:
    """Apply identical drawing/formula identity before subtracting frozen scores."""
    base = parent.select(*KEY, "formula", "is_true", frozen_prior=pl.col("writer_prior"))
    scored = candidate.select(*KEY, "formula", "is_true", "writer_prior", score)
    measured = scored.join(base, on=[*KEY, "formula", "is_true"], validate="1:1")
    if len(measured) != len(parent) or len(measured) != len(candidate):
        raise ValueError("parent and treatment have different NP500 candidate drawings/formulas")
    return measured.select(
        *KEY, "is_true", canonical=pl.col(score),
        live_pmi=pl.col(score) - pl.col("writer_prior"),
        frozen_pmi=pl.col(score) - pl.col("frozen_prior"),
    )


def nominal_rows(table_path: Path, kin_path: Path) -> pl.DataFrame:
    """Nominate separately on the roster's own Kin2 scores before checking native support."""
    table = pl.read_parquet(table_path, columns=[*KEY, "pool", "ok"]).filter(pool="db")
    roster = table.join(pl.read_parquet(kin_path, columns=[*KEY, "score"]), on=KEY,
                        how="left", maintain_order="left", validate="1:1")
    return (roster.with_columns(rank=pl.col("score").fill_nan(-1e9).fill_null(-1e9)
                               .rank(method="ordinal", descending=True).over("qid"))
            .filter((pl.col("rank") <= 64) & pl.col("ok")).select(*KEY))


def read_scope(labels: pl.DataFrame, scores: pl.DataFrame, restrict: pl.DataFrame | None = None) -> dict:
    if restrict is not None:
        if restrict.join(labels, on=KEY, how="anti").height:
            raise ValueError("proposed rows address a different NP500 population")
        scores = scores.join(restrict, on=KEY, how="semi")
    scored = labels.join(scores.drop("is_true"), on=KEY, how="left", validate="1:1").sort("qid")
    qid = scored["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    if len(starts) != 500:
        raise ValueError("the NP500 read requires all 500 registered queries")
    result = {"queries": len(starts), "candidates": len(scored)}
    for name in SCORES:
        values = scored[name].cast(pl.Float64).to_numpy()
        rr = grouped_rr(starts, scored["is_true"].to_numpy(), values, scored["ik14"].to_numpy())
        result[name] = {"mrr25": float(np.nan_to_num(rr).mean()),
                        "finite_truths": int(scored.filter(pl.col("is_true") & pl.col(name).is_finite()).height)}
    return result


def evaluate(archive: Path, matched: Path, treatment: Path, *, perm_k64: bool = False) -> tuple[dict, dict]:
    labels_path = archive / "rows.parquet"
    labels = (pl.scan_parquet(labels_path).filter(pool="db").select(*KEY, "is_true").collect())
    parent, model = pl.read_parquet(matched), pl.read_parquet(treatment)
    files = {"labels": labels_path, "parent": matched, "treatment": treatment}
    result = {"whole": {}}
    for split in ("table", "table_perm"):
        table, kin = archive / split / "table.parquet", archive / split / "scores/kin2.parquet"
        roster = nominal_rows(table, kin)
        score = "writer_canon" if split == "table" else "writer_perm"
        files.update({split: table, f"{split}_nomination": kin})
        baseline, trained = score_rows(parent, parent, score), score_rows(model, parent, score)
        result[split] = {"parent": read_scope(labels, baseline, roster), "treatment": read_scope(labels, trained, roster)}
        result["whole"][split] = {"parent": read_scope(labels, baseline)}
        if split != "table_perm" or not perm_k64:
            result["whole"][split]["treatment"] = read_scope(labels, trained)
    deployed = result["table_perm"]["treatment"]
    result["permutation_cap"] = .10
    result["pass"] = {score: deployed[score]["mrr25"] <= .10 for score in SCORES}
    return result, files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--np500", type=Path, default=Path("data/tmp/verifier_20261122/np500"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--perm-k64", action="store_true", help="The treatment swap tape covers only K64")
    args = parser.parse_args()
    result, files = evaluate(args.np500, args.parent, args.treatment, perm_k64=args.perm_k64)
    receipt.write(args.out, receipt.receipt(files, result))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
