"""Read V7 catalogue nomination on the signed H1 legacy Stage-1 cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.specworld.union_metrics import paired_report
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_nominate import QUERY, prepare, unsealed_path

H1 = Path("data/tmp/iso_unified_20261124/eval/h1-k128")
H1_SHA = "272961fe9bb7f85f92e8a99678e2d33a8a75a16cbe70c0c749abdab8943a700e"
HELD = Path("data/tmp/specworld_substructure_v3_20261127/families/prep")
V7 = Path("data/tmp/specworld_substructure_v7_20261127")
LIMITS = (48, 128, 256, 512)


def archive(inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    manifest = json.loads(inputs.bind(H1 / "eval.json", H1_SHA).read_text())
    bags = pl.read_parquet(inputs.bind(H1 / "bags.parquet", manifest["outputs"]["bags.parquet"]),
                           columns=["qid", "bag_id", "family", "truth_key", "truth_formula", "variant"])
    queries = bags.filter(variant="primary").with_columns(panel=pl.lit("h1-k128")).drop("variant")
    rows = pl.read_parquet(inputs.bind(H1 / "lists_s3.parquet", manifest["outputs"]["lists_s3.parquet"]),
                           columns=["qid", "bag_id", "rank", "ok", "formula", "key"])
    legacy = rows.with_columns(panel=pl.lit("h1-k128")).join(queries.select(QUERY), on=QUERY, how="semi")
    if queries.height != 154 or legacy.height != 19703:
        raise ValueError("signed H1 primary cohort or legacy nomination changed")
    return queries, legacy


def prepare_h1(out: Path) -> None:
    inputs = Inputs()
    queries, legacy = archive(inputs)
    out.mkdir(parents=True, exist_ok=False)
    queries.select(QUERY).write_parquet(out / "queries.parquet")
    legacy.select(*QUERY, "rank", "ok", "formula").write_parquet(out / "legacy.parquet")
    queries.select(QUERY).head(0).with_columns(metric_key=pl.lit(None, dtype=pl.String)).write_parquet(
        out / "c3-mask.parquet",
    )
    result = prepare(HELD, out / "legacy.parquet", out / "queries.parquet", V7, out / "prep")
    report = {"archive": inputs.digests, "inputs": result["inputs"],
              "c3_mask": receipt.file_digest(out / "c3-mask.parquet"), "queries": result["queries"]}
    (out / "inputs.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def read_h1(prep: Path, nomination: Path) -> None:
    inputs = Inputs()
    queries, legacy = archive(inputs)
    archive_digests = inputs.digests.copy()
    scope = json.loads(inputs.bind(prep / "inputs.json").read_text())
    if scope["archive"] != archive_digests:
        raise ValueError("nomination preparation uses a different H1 archive")
    mask = inputs.bind(prep / "c3-mask.parquet", scope["c3_mask"])
    encoded_roles = json.loads(inputs.bind(prep / "prep/prep.json").read_text())
    formula = pl.read_parquet(inputs.bind(prep / "prep/queries.parquet", encoded_roles["outputs"]["queries.parquet"]))
    matches = formula.join(queries.select(*QUERY, "truth_formula"), on=QUERY, validate="1:1")
    signed = json.loads(inputs.bind(nomination / "nomination.json").read_text())
    if signed["mask_queries"] or signed["inputs"][str(mask)] != scope["c3_mask"] or signed["limit"] < max(LIMITS):
        raise ValueError("expected an unmasked K512 H1 catalogue slate")
    role_path = str((prep / "prep/queries.parquet").resolve())
    if signed["inputs"].get(role_path) != encoded_roles["outputs"]["queries.parquet"]:
        raise ValueError("nomination score does not bind the prepared legacy formulas")
    table = pl.read_parquet(inputs.bind(nomination / "nominations.parquet", signed["nominations"]))
    if table.join(queries.select(QUERY), on=QUERY, how="anti").height or matches.height != len(queries):
        raise ValueError("nomination does not match the signed H1 cohort")
    table = table.with_columns(pl.col("qid").cast(queries.schema["qid"]))
    keys = ["qid", "metric_key"]
    legacy = (legacy.filter("ok").select("qid", metric_key=pl.col("key"), rank=pl.col("rank") + 1)
              .sort("rank").unique(keys, keep="first", maintain_order=True))
    reports = {}
    for k in LIMITS:
        retrieved = table.filter(pl.col("source_rank") <= k).select(*keys, rank=pl.col("source_rank").cast(pl.UInt32))
        added = retrieved.join(legacy, on=keys, how="anti").with_columns(rank=pl.col("rank") + 128)
        union = pl.concat((legacy, added))
        reports[str(k)] = {}
        for name, candidate in (("v7", retrieved), ("union", union)):
            report = paired_report(queries, candidate, {"legacy": legacy},
                                   rank_columns={"candidate": "rank", "legacy": "rank"}, draws=5000)
            keep = ("candidate_recall", "legacy_recall", "legacy_delta_recall",
                    "legacy_gained_truth", "legacy_lost_truth")
            reports[str(k)][name] = {key: report["plain"]["metrics"][key] for key in keep}
    result = {"queries": len(queries), "families": queries["family"].n_unique(),
              "formula_matches": matches.select((pl.col("formula") == pl.col("truth_formula")).sum()).item(),
              "archive_nomination": "frozen Omni-total Stage-1 K128", "scope": "catalogue proposal only",
              "recall": reports, "inputs": inputs.digests}
    (nomination / "h1-recall.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--out", required=True, type=unsealed_path)
    read = stages.add_parser("read")
    read.add_argument("--prep", required=True, type=unsealed_path)
    read.add_argument("--nomination", required=True, type=unsealed_path)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    (prepare_h1 if stage == "prepare" else read_h1)(**args)


if __name__ == "__main__":
    main()
