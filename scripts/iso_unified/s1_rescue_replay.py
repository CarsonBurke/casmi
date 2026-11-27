"""Compare K128 nomination overlays on the complete frozen widened W1 issue path."""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.c3_rerank import w1
from scripts.c3_rerank.report import blend
from scripts.editsearch.c3_w1_writer_issue import baseline, read, signed, sources
from scripts.iso_unified.evaluate import expected_rr, paired
from scripts.setrank.current_w1 import ID, current_rows

WIDEN = Path("tmp/c3_rerank_20261126/widened-w1")
PREFIX = Path("tmp/c3_rerank_20261126/physical-k16")
SET = Path("tmp/setrank_20261124")
PREFIX_RR = "e2e_rrf_at16_guarded"
RELEASE_RR = "verifier_50_e2e_rrf_at16_guarded"
WINDOW_FIELDS = (*ID, "mkey", "formula")
KEYS = ["qid", "key"]
UNIT = ["qid", "formula"]


def prefix_actions(data: Path, plan: Path, e2e: Path) -> pl.DataFrame:
    pool = w1.candidate_pool(data).select(*w1.ID, "writer_rank")
    physical = pool.filter(pl.col("writer_rank") <= 16)
    scores = pl.read_parquet(e2e).select(*w1.ID, "e2e")
    bound = physical.join(scores, on=w1.ID, validate="1:1")
    if len(bound) != len(physical) or len(bound) != len(scores):
        raise ValueError("the physical K16 prefix uses different candidate drawings")
    fused, _ = blend(bound, ("e2e",))
    pool = (pool.join(fused.select(*w1.ID, "e2e_rrf"), on=w1.ID, how="left", validate="1:1")
            .sort("qid", "writer_rank"))
    by_group = {qid: (group["key"].to_numpy(), group["e2e_rrf"].to_numpy())
                for (qid,), group in pool.group_by("qid", maintain_order=True)}
    original = pl.read_parquet(plan, columns=["qid", "keys", "slots"]).sort("qid")
    if original["qid"].n_unique() != 549 or original.height != 549:
        raise ValueError("the 20% prefix has a different request roster")
    reordered = []
    for qid, keys, slots in original.iter_rows():
        base, weight = by_group.get(qid, (np.empty(0, dtype=str), np.empty(0)))
        n = len(keys)
        if n != len(slots) or base[:n].tolist() != keys:
            raise ValueError(f"archived writer action disagrees with its frozen candidate order at qid {qid}")
        reordered.append(w1.rerank_prefix(base, weight, 16)[:n].tolist())
    return original.with_columns(pl.Series("keys", reordered, dtype=pl.List(pl.String)))


def window_inputs(data: Path, amendments: Path, inputs: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    union_receipt = data / SET / "w1-union.json"
    union = read(union_receipt)
    path = signed(data / SET / "w1-union-top128-diagnostic.parquet", union["slate"])
    nomination = amendments.with_name("w1-nomination.json")
    seal = read(nomination)
    signed(amendments, seal["inputs"]["amendments"])
    if seal["inputs"]["union"] != union["slate"] or seal["config"]["labels"] is not False:
        raise ValueError("the reserve is not a label-free amendment of the frozen K128 window")
    prior = pl.read_parquet(path, columns=list(WINDOW_FIELDS))
    delta = pl.read_parquet(amendments).filter(pl.col("arm") == "reserve16")
    added = delta.filter(pl.col("placement") == "add").select(WINDOW_FIELDS).cast(prior.schema)
    dropped = delta.filter(pl.col("placement") == "drop").select(WINDOW_FIELDS).cast(prior.schema)
    if dropped.join(prior, on=WINDOW_FIELDS, how="anti").height or added.join(prior, on=ID, how="semi").height:
        raise ValueError("amendments do not match the exact baseline drawings")
    changed = pl.concat([prior.join(dropped, on=ID, how="anti"), added])
    if (changed.select("qid", "mkey").is_duplicated().any()
            or not prior.group_by("qid").len().sort("qid").equals(changed.group_by("qid").len().sort("qid"))):
        raise ValueError("reserve16 repeated candidate keys or changed the K128 budget")

    _, physical, source_paths, _ = current_rows(data)
    for name, infile in source_paths.items():
        signed(infile, union["binding"]["inputs"][name])
        inputs[f"current_{name}"] = infile
    evidence = (pl.concat([prior, added]).unique(ID)
                .join(physical.select(*WINDOW_FIELDS, "ll", pl.lit(True).alias("_bound")),
                      on=WINDOW_FIELDS, how="left", validate="1:1"))
    if evidence["_bound"].null_count():
        raise ValueError("a candidate in the alternative windows lacks current physical row binding")
    inputs.update(union=path, union_receipt=union_receipt, amendments=amendments, nomination=nomination)
    return prior, changed, evidence.select(*ID, "ll")


def standardize(name: str) -> pl.Expr:
    x = pl.col(name)
    scale = x.std(ddof=0).over(UNIT)
    return pl.when(scale > 0).then((x - x.mean().over(UNIT)) / scale).otherwise(0.)


def slot_overlay(shelf: pl.DataFrame, window: pl.DataFrame, evidence: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    # The parent maximum determines each key's occupied slot. For an unusual
    # alias with another formula, only a formula-matching slot may move.
    selected = (window.rename({"mkey": "key"}).join(evidence, on=ID, validate="1:1")
                .join(shelf.select("qid", "key", "formula", "legacy_2q"),
                      on=["qid", "key", "formula"], validate="1:1")
                .filter(pl.col("ll").is_finite() & pl.col("legacy_2q").is_finite()))
    available = selected.height
    selected = selected.with_columns(_n=pl.len().over(UNIT)).filter(pl.col("_n") >= 2).drop("_n")
    weights = selected.with_columns(_proxy=.75 * standardize("legacy_2q") + .25 * standardize("ll"))
    link = (
        weights.sort(["qid", "formula", "_proxy", "legacy_2q", "key"], descending=[False, False, True, True, False])
        .with_columns(_slot=pl.col("key").cum_count().over(UNIT))
        .select(*UNIT, "key", "_slot")
        .join(
            selected.sort(["qid", "formula", "legacy_2q", "key"], descending=[False, False, True, False])
            .with_columns(_slot=pl.col("key").cum_count().over(UNIT))
            .select(*UNIT, "_slot", pl.col("legacy_2q").alias("_new")),
            on=[*UNIT, "_slot"], validate="1:1",
        ).drop("_slot", "formula")
    )
    changed = (link.join(selected.select(*KEYS, "legacy_2q"), on=KEYS, validate="1:1")
               .filter(pl.col("_new") != pl.col("legacy_2q")).drop("legacy_2q"))
    rearranged = (shelf.join(changed, on=KEYS, how="left", validate="m:1")
                  .with_columns(pl.coalesce("_new", "legacy_2q").alias("legacy_2q")).drop("_new"))
    if rearranged.height != shelf.height:
        raise ValueError("the overlay changed the complete parent key inventory")
    return rearranged, {"matched_slots": available, "keys_moved": changed.height,
                        "queries_moved": changed["qid"].n_unique()}


def summarize(per: pl.DataFrame) -> dict:
    summary = {}
    for scope, frame in (("strict", per), ("disjoint", per.filter(~pl.col("any_candidate_identity_donor")))):
        base, bare, rescue = (frame[c].to_numpy() for c in ("frozen", "old", "reserve16"))
        families = frame["family"].to_numpy()
        summary[scope] = {
            "n": len(frame), "frozen": float(base.mean()), "old": float(bare.mean()), "reserve16": float(rescue.mean()),
            "old_minus_frozen": paired(bare - base, families),
            "reserve_minus_frozen": paired(rescue - base, families),
            "reserve_minus_old": paired(rescue - bare, families),
            "reserve_evictions_from_frozen": int(((base > 0) & (rescue == 0)).sum()),
        }
    return summary


def replay(data: Path, amendments: Path, out: Path) -> None:
    archive, _, feature_path, _ = w1._archives(data)
    root = data / WIDEN
    report = root / "report/report.json"
    materialized = root / "materialized-verification.json"
    widened = read(signed(report, read(materialized)["inputs"]["report"]))
    label = signed(data / w1.LABELS, widened["inputs"]["labels"])
    prefix_report = signed(data / PREFIX / "report/report.json", widened["inputs"]["prefix_report"])
    prefix_score_receipt = signed(data / PREFIX / "scores/scores.json", read(prefix_report)["inputs"]["scores"])
    prefix_score = signed(prefix_score_receipt.with_name("e2e.parquet"),
                          read(prefix_score_receipt)["outputs"]["e2e.parquet"])
    prefix_query = signed(prefix_report.with_name("query.parquet"), widened["inputs"]["prefix"])
    suffix_actions = signed(report.with_name("verifier-at50-actions.parquet"),
                            widened["outputs"]["verifier-at50-actions.parquet"])
    release = signed(report.with_name("query.parquet"), widened["outputs"]["query.parquet"])
    writer_plan = signed(archive / "oof_final/writer-multi-guarded.parquet",
                         widened["inputs"]["writer_prefix_guarded_plan"])
    assembler = signed(archive / "oof_verify/slate_verify.py", read(materialized)["inputs"]["assembler"])
    slots = runpy.run_path(str(assembler))["slots"]
    paths, _ = sources(data)
    for name in ("rows", "fit", "oof", "legacy"):
        signed(paths[name], widened["inputs"][name])
    inputs = {**paths, "labels": label, "widened": report, "materialized": materialized,
              "prefix_report": prefix_report, "prefix_score_receipt": prefix_score_receipt,
              "prefix_score": prefix_score, "prefix_query": prefix_query, "suffix_actions": suffix_actions,
              "release": release, "writer_plan": writer_plan, "assembler": assembler,
              "prefix_features": feature_path, "writer_oof": archive / "oof_final/report.json",
              "writer_candidates": feature_path.with_name("candidates.parquet"),
              "writer_requests": feature_path.with_name("requests.parquet"),
              "writer_scores": archive / "oof_final/writer-scores.parquet"}
    out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        prior, rescue, evidence = window_inputs(data, amendments, inputs)
        prefix = prefix_actions(data, writer_plan, prefix_score)
        suffix = pl.read_parquet(suffix_actions, columns=["qid", "keys", "slots"])
        if prefix.join(suffix.select("qid"), on="qid", how="semi").height:
            raise ValueError("the frozen prefix and suffix routes overlap")
        actions = pl.concat([prefix, suffix]).sort("qid")
        actions.write_parquet(out / "frozen-actions.parquet")

        bags = (pl.read_parquet(label).filter("guarded")
                .select("qid", "bag_id", "family", "cls", "pool", "truth_key", "any_candidate_identity_donor").sort("qid"))
        if (len(bags), bags.filter(~pl.col("any_candidate_identity_donor")).height) != (2736, 1713):
            raise ValueError("the guarded W1 population changed")
        parent = baseline(paths, bags)
        anchored = expected_rr(bags, parent, ("legacy_2q",)).sort("qid")
        original_prefix = slots(prefix, parent, anchored).sort("qid")
        original_release = slots(actions, parent, anchored).sort("qid")
        for expected, tab, column in ((prefix_query, original_prefix, PREFIX_RR), (release, original_release, RELEASE_RR)):
            archive_rr = pl.read_parquet(expected, columns=["qid", column]).sort("qid")
            if not tab["qid"].equals(archive_rr["qid"]) or not np.allclose(
                    tab["score"].to_numpy(), archive_rr[column].to_numpy(), rtol=0, atol=1e-14):
                raise ValueError(f"the independently reconstructed {column} differs from the release")
        if abs(original_release["score"].mean() - .7116524154560568) > 1e-14:
            raise ValueError("the widened W1 baseline score changed")
        per = (anchored.drop("truth_key").join(original_release.rename({"score": "frozen"}), on="qid", validate="1:1")
               .sort("qid"))
        print(f"W1 frozen-control strict RR {per['frozen'].mean():.8f}", flush=True)

        # The exact slot assembler collapses aliases at their best finite score.
        # Keep those same representatives before assigning the within-formula seats.
        formula = pl.read_parquet(paths["rows"], columns=[*ID, "formula"])
        shelf = (parent.filter(pl.col("legacy_2q").is_finite())
                 .sort(["legacy_2q", "ik14"], descending=[True, False])
                 .with_columns(_null_key=pl.when(pl.col("key").is_null()).then(pl.col("ik14")))
                 .unique(["qid", "key", "_null_key"], keep="first").drop("_null_key")
                 .join(formula, on=ID, validate="1:1"))
        del formula, parent
        moved = {}
        for name, window in (("old", prior), ("reserve16", rescue)):
            result, moved[name] = slot_overlay(shelf, window, evidence)
            values = expected_rr(bags, result, ("legacy_2q",)).sort("qid")
            scored = slots(actions, result, values).rename({"score": name})
            per = per.join(scored, on="qid", validate="1:1")
            del result
        per.sort("qid").write_parquet(out / "per-query.parquet")
        config = {"analysis": "frozen C3 actions and within-formula incumbent key score-slot permutation",
                  "source_parent_rows": 1371319, "guarded_finite_parent_key_rows": len(shelf),
                  "prefix_routes": len(prefix), "suffix_routes": len(suffix),
                  "db_standardized_weight": .75, "kin2_ll_standardized_weight": .25,
                  "movement": moved, "scopes": summarize(per)}
        proof = receipt.receipt(inputs, config)
        proof["outputs"] = {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}
    receipt.write(out / "report.json", proof | {"usage": scope.report()})
    print(config, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--amendments", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay(args.data, args.amendments, args.out)


if __name__ == "__main__":
    main()
