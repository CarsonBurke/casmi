"""Read count add-backs against the authenticated W1 retrieval-off refit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.omni.startup import file_identity
from scripts.iso_unified.evaluate import paired
from scripts.w1_autopsy.collect import run as aggregate
from scripts.w1_autopsy.inputs import RANKER
from scripts.w1_autopsy.report import role
from scripts.w1_autopsy.route_evidence import ADDITIONS

OFF = "nopop-without-retrieval"
COUNTS_OFF = "nopop-without-route-counts"
ANCHORS = ("bag_id", "qid", "family", "supported", "pool", "member", "cls", "guarded", "guarded_original",
           "any_candidate_identity_donor", "truth_same_key", "nopop")


def _summary(rows: pl.DataFrame) -> dict:
    family = rows["family"].to_numpy()
    off = rows[OFF].to_numpy()
    return {
        "queries": rows.height,
        "mrr_at_25": {a: rows[a].mean() for a in ("nopop", OFF, COUNTS_OFF, *ADDITIONS)},
        "lost_no_counts": paired(rows["nopop"].to_numpy() - rows[COUNTS_OFF].to_numpy(), family),
        "lost_all_retrieval": paired(rows["nopop"].to_numpy() - off, family),
        "recovered": {a: paired(rows[a].to_numpy() - off, family) for a in ADDITIONS},
        "both_counts_beyond_guided": paired((rows["retrieval-off-plus-both-counts"]
                                             - rows["retrieval-off-plus-guided-count"]).to_numpy(), family),
    }


def run(data: Path, root: Path, out: Path) -> None:
    with usage.Scope() as scope:
        source = root / "route-evidence"
        aggregate(source / "stage", source / "refits", out, evaluation_stage=root / "stage-v3")
        new_path = out / "read.json"
        new = read_json(new_path)
        previous_path = root / "slate-geometry/read/read.json"
        previous = read_json(previous_path)
        old_fit = require_digest(root / f"slate-geometry/refits/{OFF}/fit.json", previous["inputs"][f"{OFF}_fit"])
        old_plan = require_digest(root / "slate-geometry/stage/plan.json", previous["inputs"]["plan"])
        plan_path = require_digest(source / "stage/plan.json", new["inputs"]["plan"])
        plan, seal = read_json(plan_path), read_json(old_plan)
        base, stamp = seal["config"]["subsets"][OFF], plan["config"]["matrix_identities"]
        proof = read_json(old_fit)
        if (stamp != proof["config"]["matrix_identities"] or proof["config"]["features"] != base
                or plan["inputs"]["parent_plan"] != seal["inputs"]["parent_plan"]
                or any([c for c in plan["config"]["subsets"][a] if c not in fields] != base
                       for a, fields in ADDITIONS.items())):
            raise ValueError("route-count bases differ from the original retrieval-off refit")
        before_path = require_digest(previous_path.with_name("per-query.parquet"),
                                     previous["outputs"]["per-query.parquet"])
        after_path = require_digest(new_path.with_name("per-query.parquet"), new["outputs"]["per-query.parquet"])
        before = pl.read_parquet(before_path, columns=[*ANCHORS, OFF]).select(*ANCHORS, OFF)
        after = pl.read_parquet(after_path)
        if not before.select(ANCHORS).equals(after.select(ANCHORS)):
            raise ValueError("route-count results differ in query identity, support or baseline scores")
        q = after.with_columns(before[OFF])
        strict = q.filter("guarded")
        np_non = strict.filter((pl.col("pool") == "np") & ~pl.col("member"))
        scopes = {
            "strict": strict,
            "historical": q.filter("guarded_original"),
            "np_nonmember": np_non,
            "pub_nonmember": strict.filter((pl.col("pool") == "pub") & ~pl.col("member")),
            "donor_disjoint": strict.filter(~pl.col("any_candidate_identity_donor")),
            "c3": strict.filter(pl.col("cls") == "C3"),
        }
        cells = [
            {"pool": pool, "member": member, "role": case, **_summary(cell)}
            for (pool, member, case), cell in strict.with_columns(role()).partition_by(
                "pool", "member", "role", as_dict=True, maintain_order=True,
            ).items()
        ]

        cand_path = require_digest(plan_path.with_name("candidates.parquet"), plan["inputs"]["candidates"])
        queries_path = require_digest(plan_path.with_name("queries.parquet"), plan["inputs"]["queries"])
        truth_keys = pl.read_parquet(queries_path, columns=["bag_id", "truth_key"])
        rows = (pl.read_parquet(cand_path, columns=["bag_id", "full_row", "key"])
                .join(np_non.select("bag_id"), on="bag_id", how="semi")
                .join(truth_keys, on="bag_id", validate="m:1"))
        prep = require_digest(data / RANKER / "variants/mk/prep.json", plan["inputs"]["mk_prep"])
        names = read_json(prep)["names"]
        matrix = prep.with_name("X_full.npy")
        fields = ("in_library", "guided_routes", "n_routes")
        if file_identity(matrix) != stamp["X_full"]:
            raise ValueError("archived route column matrix changed")
        values = np.load(matrix, mmap_mode="r", allow_pickle=False)
        features = values[np.ix_(rows["full_row"].to_numpy(), [names.index(k) for k in fields])]
        if file_identity(matrix) != stamp["X_full"]:
            raise ValueError("archived route column matrix changed during read")
        rows = rows.hstack(pl.DataFrame(features, schema=fields, orient="row"))
        stats = {}
        for label, part in (("truths", rows.filter(pl.col("key") == pl.col("truth_key"))),
                            ("rivals", rows.filter(pl.col("key") != pl.col("truth_key")))):
            stats[label] = {"candidate_rows": part.height,
                            "bags_with_library_flag": part.filter(pl.col("in_library") > 0)["bag_id"].n_unique(),
                            "rows_with_library_flag": part.filter(pl.col("in_library") > 0).height,
                            **{k: {f"at_least_{n}": part.filter(pl.col(k).is_finite() & (pl.col(k) >= n)).height
                                   for n in (1, 2, 4)} for k in fields[1:]}}
        result = receipt.receipt({"refits": new_path, "retrieval_off_read": previous_path, "retrieval_off_fit": old_fit,
                                  "mk_prep": prep}, {
            "scopes": {k: _summary(v) for k, v in scopes.items()}, "cells": cells, "np_route_features": stats,
            "X_full_file_identity": stamp["X_full"], "usage": scope.report(),
        })
        receipt.write(out / "comparison.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.root, args.out)


if __name__ == "__main__":
    main()
