"""Read fixed-weight forward intensity complementarity on the sealed V3 W1 slate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.omni.startup import file_identity
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.collect import _load_fit
from scripts.w1_autopsy.inputs import RANKER, V3, load
from scripts.w1_autopsy.report import ID, rank, role

BASE = "v3_rag"
FORWARD = ("forward_oof", "fwd_ll", "fwd_explained", "fwd_readout")
WEIGHTS = {name: (.25, .5, 1.) if name in FORWARD[:2] else (.5,) for name in FORWARD}


def _name(signal: str, weight: float) -> str:
    return f"v3_plus_{signal}_{int(weight * 100)}"


def fuse(rows: pl.DataFrame, base: str, weights: dict[str, tuple[float, ...]]) -> pl.DataFrame:
    """Keep the base score gauge and add only observed within-bag forward contrasts."""
    scale = pl.col(base).cast(pl.Float64).std(ddof=0).over("bag_id")
    additions = []
    for name, points in weights.items():
        v = pl.col(name).cast(pl.Float64)
        valid = pl.when(v.is_finite()).then(v)
        spread = valid.std(ddof=0).over("bag_id")
        increment = (pl.when(spread > 0).then((valid - valid.mean().over("bag_id")) / spread) * scale).fill_null(0.)
        additions.extend((pl.col(base).cast(pl.Float64) + weight * increment).alias(_name(name, weight))
                         for weight in points)
    return rows.with_columns(additions)


def _forward_inputs(data: Path, root: Path, candidates: pl.DataFrame) -> tuple[dict, pl.DataFrame, dict[str, Path]]:
    plan = root / "stage/plan.json"
    old = read_json(plan)
    refs = [old["inputs"][f"{a}_archive_fit"] for a in old["config"]["archived"]]
    doc, cfg = _load_fit(root / "refits/only-forward", receipt.file_digest(plan), old["inputs"]["candidates"],
                         refs, "only-forward", old["config"]["subsets"]["only-forward"])
    file = cfg.pop("scored_path")
    scores = pl.read_parquet(file)
    if not candidates.equals(scores.select(candidates.columns)):
        raise ValueError("forward-only OOF tape differs from the fixed candidate rows")
    prep = require_digest(data / RANKER / "variants/mk/prep.json", old["inputs"]["mk_prep"])
    prepared = read_json(prep)["names"]
    matrix_path = prep.with_name("X_full.npy")
    stamp = cfg["matrix_identities"]["X_full"]
    if file_identity(matrix_path) != stamp:
        raise ValueError("native forward columns differ from the archived fit matrix generation")
    matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
    if matrix.dtype != np.float32 or matrix.shape[1] != len(prepared):
        raise ValueError("unexpected native ranker matrix schema")
    raw = matrix[np.ix_(candidates["full_row"].to_numpy(), [prepared.index(c) for c in FORWARD[1:]])]
    if file_identity(matrix_path) != stamp:
        raise ValueError("native forward matrix changed during projection")
    channels = pl.DataFrame(raw, schema=FORWARD[1:], orient="row").with_columns(scores["score"].alias(FORWARD[0]))
    files = {"parent_plan": plan, "forward_fit": doc, "forward_scores": file, "matrix_prep": prep}
    return {"X_full_file_identity": stamp}, channels, files


def _summary(rows: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    family = rows["family"].to_numpy()
    base = rows[BASE].to_numpy()
    evidence = rows[FORWARD[0]].to_numpy()
    oracle = np.maximum(base, evidence)
    return {
        "queries": len(rows), "supported": int(rows["supported"].sum()),
        "mrr_at_25": {arm: rows[arm].mean() for arm in arms},
        "top25": {arm: int((rows[arm] > 0).sum()) for arm in arms},
        "paired_vs_v3": {arm: paired(rows[arm].to_numpy() - base, family) for arm in arms if arm != BASE},
        "paired_vs_forward_oof": {arm: paired(rows[arm].to_numpy() - evidence, family)
                                  for arm in arms if arm.startswith("v3_plus_")},
        "only_forward_top25": int(((evidence > 0) & (base == 0)).sum()),
        "only_v3_top25": int(((base > 0) & (evidence == 0)).sum()),
        "reader_selection_oracle_mrr": float(oracle.mean()),
        "reader_selection_oracle_vs_v3": paired(oracle - base, family),
    }


def run(data: Path, root: Path, out: Path) -> None:
    with usage.Scope() as scope:
        prior = root / "stage-v3/read.json"
        proof = read_json(prior)
        permutation_path = data.resolve() / V3 / "np500_true_perm_report.json"
        control = read_json(permutation_path)["perm_control"]
        candidate_path = require_digest(prior.with_name("candidates.parquet"), proof["outputs"]["candidates.parquet"])
        baseline_path = require_digest(prior.with_name("baselines.parquet"), proof["outputs"]["baselines.parquet"])
        candidates = pl.read_parquet(candidate_path)
        pack = load(data, include_v3=True)
        if not pack.rows.select(ID).with_columns(pl.Series("full_row", pack.row_index)).equals(candidates):
            raise ValueError("V3 rows differ from their signed W1 physical projection")
        if BASE not in pack.rows or not pack.rows[BASE].is_finite().all():
            raise ValueError("the original V3 R4 score must be available for all physical candidates")
        matrix, channels, inputs = _forward_inputs(data.resolve(), root, candidates)
        rows = fuse(pack.rows.select(*ID, BASE).hstack(channels), BASE, WEIGHTS)
        arms = (BASE, *FORWARD, *(_name(k, w) for k, values in WEIGHTS.items() for w in values))
        per = rank(pack.queries, rows, arms)
        common = ("bag_id", "qid", "family", "guarded", "guarded_original", "supported", "truth_identity_donor",
                  "any_candidate_identity_donor", BASE)
        if not per.select(common).equals(pl.read_parquet(baseline_path, columns=common).select(common)):
            raise ValueError("forward replay does not preserve the signed V3 ranks and evaluation masks")
        strict = per.filter("guarded")
        scopes = {
            "strict": strict,
            "strict_historical": per.filter("guarded_original"),
            "pure_analog": strict.filter(~pl.col("any_candidate_identity_donor")),
            "np_nonmember": strict.filter((pl.col("pool") == "np") & ~pl.col("member")),
            "pub_nonmember": strict.filter((pl.col("pool") == "pub") & ~pl.col("member")),
            "diagnostic_role_violation": strict.filter((pl.col("cls") != "C1") & pl.col("truth_identity_donor")),
        }
        cells = [
            {"pool": pool, "member": member, "role": case, **_summary(group, arms)}
            for (pool, member, case), group in strict.with_columns(role()).partition_by(
                "pool", "member", "role", as_dict=True, maintain_order=True,
            ).items()
        ]
        out.mkdir(parents=True)
        ranks = out / "per-query.parquet"
        per.drop("truth_key").write_parquet(ranks)
        result = receipt.receipt(pack.sources | inputs | {
            "v3_read": prior, "v3_baselines": baseline_path, "w1_projected_candidates": candidate_path,
            "v3_np500_permutation": permutation_path,
        }, {
            **matrix, "weights": WEIGHTS, "scopes": {name: _summary(rows, arms) for name, rows in scopes.items()},
            "cells": cells, "row_count": len(candidates), "usage": scope.report(), "v3_permutation": control,
            "native_forward_finite_rows": {col: int(channels[col].is_finite().sum()) for col in FORWARD[1:]},
        })
        result["outputs"] = {ranks.name: receipt.file_digest(ranks)}
        receipt.write(out / "read.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.root, args.out)


if __name__ == "__main__":
    main()
