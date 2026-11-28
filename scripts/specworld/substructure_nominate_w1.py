"""Prepare and read the signed donor-disjoint W1 archived union diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt
from casmi.specworld.union_metrics import paired_report
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_nominate import QUERY, first_formula, prepare, unsealed_path

ARCHIVE = Path("data/tmp/iso_unified_20261124/eval/w1")
ARCHIVE_SHA = "06e5dd72d282365f91e18fdd7489b26c11f33f82d8765e64a092373ef356a395"
LEDGER = Path("data/tmp/lead_ideas_20261126/error_budget_w1.parquet")
LEDGER_SHA = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"
POOL = Path("data/eval_v2g/pool.parquet")
CHEMISTRY = Path("data/tmp/kaggle_v8_20261128/board_query_weights.parquet")
CHEMISTRY_SHA = "d134d8338bdc7dbfcdfa229f70a2965a2a4080dd41e8432d532a278b8cbe045a"
HELD = Path("data/tmp/specworld_substructure_v3_20261127/families/prep")
V7 = Path("data/tmp/specworld_substructure_v7_20261127")
LIMITS = (128, 256, 512)
EXPECTED_CLASSES = {"C1": 67, "C2": 907, "C3": 739}
EXPECTED_GENERATED_HITS = 301
DRAW = ("qid", "ik14")
CATALOGUE = ("in_pubchem", "in_coconut", "in_lotus", "in_library")
GENERATION = ("generated", "guided")


def archive(inputs: Inputs) -> tuple[pl.DataFrame, pl.DataFrame]:
    manifest = json.loads(inputs.bind(ARCHIVE / "eval.json", ARCHIVE_SHA).read_text())
    ledger_fields = ["qid", "bag_id", "truth_key", "cls", "pool", "family"]
    flags = pl.read_parquet(inputs.bind(LEDGER, LEDGER_SHA),
                            columns=[*ledger_fields, "guarded", "any_candidate_identity_donor"])
    roster = flags.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor")).select(ledger_fields)
    bags = pl.read_parquet(inputs.bind(ARCHIVE / "bags.parquet", manifest["outputs"]["bags.parquet"]),
                           columns=[*ledger_fields, "truth_formula"])
    queries = (bags.join(roster, on=ledger_fields, validate="1:1")
               .with_columns(pl.lit("w1").alias("panel"), pl.col("qid", "bag_id").cast(pl.Int64))
               .sort("qid"))
    if queries.height != roster.height or dict(queries.group_by("cls").len().iter_rows()) != EXPECTED_CLASSES:
        raise ValueError("the signed W1 donor-disjoint roster changed")
    rows = pl.read_parquet(inputs.bind(ARCHIVE / "lists_s3.parquet", manifest["outputs"]["lists_s3.parquet"]),
                           columns=["qid", "bag_id", "ik14", "key", "formula", "ok", "rank", "source"])
    rows = (rows.with_columns(pl.lit("w1").alias("panel"), pl.col("qid", "bag_id").cast(pl.Int64))
            .join(queries.select(QUERY), on=QUERY, how="semi", maintain_order="left")
            .rename({"source": "archive_source", "key": "metric_key"}))
    return queries, rows


def pool_provenance(path: Path, rows: pl.DataFrame) -> pl.DataFrame:
    """Recover physical provenance with a bounded Parquet row group scan."""
    addresses = rows.select(DRAW).unique().sort("qid")
    qids = addresses["qid"].to_numpy()
    pool = pq.ParquetFile(path)
    qid_column = pool.schema.names.index("qid")
    columns = [*DRAW, "is_true", *CATALOGUE, *GENERATION]
    matches = []
    for i in range(pool.num_row_groups):
        stats = pool.metadata.row_group(i).column(qid_column).statistics
        wanted = addresses
        if stats is not None and stats.has_min_max:
            lo = int(np.searchsorted(qids, stats.min))
            hi = int(np.searchsorted(qids, stats.max, side="right"))
            if hi == lo:
                continue
            wanted = addresses.slice(lo, hi - lo)
        part = pl.from_arrow(pool.read_row_group(i, columns=columns, use_threads=False))
        part = part.with_columns(pl.col("qid").cast(addresses.schema["qid"]))
        # Keep the small archived key buffers on the left of the join.
        matches.append(wanted.join(part, on=DRAW, how="inner"))
    if not matches:
        raise ValueError("no legacy physical drawings matched the original guided pool")
    provenance = pl.concat(matches).rename({"is_true": "pool_truth"})
    if (provenance.height != addresses.height or provenance.select(DRAW).is_duplicated().any()
            or any(provenance.null_count().row(0))):
        raise ValueError("legacy drawing provenance is missing, duplicated, or unresolved")
    return provenance


def c3_mask(queries: pl.DataFrame) -> pl.DataFrame:
    return queries.filter(cls="C3").select(*QUERY, pl.col("truth_key").alias("metric_key"))


def guard_legacy(
    rows: pl.DataFrame, provenance: pl.DataFrame, mask: pl.DataFrame,
) -> tuple[pl.DataFrame, int]:
    legacy = (rows.join(provenance, on=DRAW, how="left", validate="m:1", maintain_order="left")
              .with_columns(catalogue=pl.any_horizontal(CATALOGUE), generated_offer=pl.any_horizontal(GENERATION)))
    if legacy.select(pl.col("pool_truth").is_null().any() | (~pl.col("catalogue") & ~pl.col("generated_offer")).any()).item():
        raise ValueError("legacy physical drawing has no verified source")
    hit = legacy.filter("ok").join(mask, on=[*QUERY, "metric_key"], how="semi")
    if hit.filter(pl.col("catalogue") | ~pl.col("generated_offer") | ~pl.col("pool_truth")).height:
        raise ValueError("C3 exact legacy hit is not an independently generated physical drawing")
    return legacy, hit.select(QUERY).unique().height


def prepare_w1(out: Path) -> dict:
    inputs = Inputs()
    queries, rows = archive(inputs)
    archive_digests = inputs.digests.copy()
    mask = c3_mask(queries)
    pool = inputs.bind(POOL)
    legacy, generated_hits = guard_legacy(rows, pool_provenance(pool, rows), mask)
    if generated_hits != EXPECTED_GENERATED_HITS:
        raise ValueError("the signed W1 legacy C3 generated truth support changed")
    out.mkdir(parents=True, exist_ok=False)
    queries.select(QUERY).write_parquet(out / "queries.parquet")
    legacy.write_parquet(out / "legacy.parquet")
    mask.write_parquet(out / "c3-mask.parquet")
    result = prepare(HELD, out / "legacy.parquet", out / "queries.parquet", V7, out / "prep")
    if result["queries_encoded"] != queries.height - 1:
        raise ValueError("expected precisely one W1 query without a readable first formula")
    report = {
        "archive": archive_digests, "pool": inputs.digests[str(pool)],
        "queries": len(queries), "queries_encoded": result["queries_encoded"], "legacy_c3_generated_hits": generated_hits,
        "outputs": {name: receipt.file_digest(out / name)
                    for name in ("legacy.parquet", "c3-mask.parquet", "prep/prep.json")},
    }
    receipt.write(out / "inputs.json", report)
    return report


def validate_v7(
    table: pl.DataFrame, prepared: pl.DataFrame, mask: pl.DataFrame, limit: int,
) -> None:
    keys = [*QUERY, "metric_key"]
    if (table.select(keys).is_duplicated().any()
            or not table.select(pl.col("metric_key").str.contains(r"^[A-Z]{14}$").fill_null(False).all()).item()
            or not table.join(prepared.drop_nulls("formula"), on=[*QUERY, "formula"], how="anti").is_empty()):
        raise ValueError("V7 nomination contains invalid keys or uses a different physical query/formula")
    if not table.join(mask, on=keys, how="semi").is_empty():
        raise ValueError("V7 nomination contains a masked C3 catalogue truth")
    ranks = table.group_by(QUERY).agg(
        n=pl.len(), distinct=pl.col("source_rank").n_unique(), lo=pl.col("source_rank").min(),
        hi=pl.col("source_rank").max(), null=pl.col("source_rank").null_count(),
    )
    if ranks.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("hi") > limit)
                    | (pl.col("distinct") != pl.col("n")) | (pl.col("null") > 0)).height:
        raise ValueError("V7 nomination does not emit contiguous capped source ranks")


def truth_rows(rows: pl.DataFrame, queries: pl.DataFrame, rank: pl.Expr) -> pl.DataFrame:
    """Project the truth ranks of an already checked slate for the recall-only read."""
    labels = queries.select("qid", pl.col("truth_key").alias("metric_key"))
    return (rows.join(labels, on=["qid", "metric_key"], how="semi")
            .group_by("qid", "metric_key").agg(rank.cast(pl.UInt32).min().alias("rank")))


def archived_writer(queries: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    """Read the existing blind Writer V5 prefix on the archived query support."""
    from scripts.specworld.w1_c3_seed_roles import V5_SHA, V5_TAPE

    path = inputs.bind(Path("data") / V5_TAPE, V5_SHA)
    rows = (pl.read_parquet(path, columns=["qid", "ik14", "gen_score"])
            .with_row_index("archive_row").with_columns(pl.col("qid").cast(queries.schema["qid"]))
            .join(queries.select("qid"), on="qid", how="semi")
            .filter(pl.col("gen_score").is_finite())
            .rename({"ik14": "metric_key"})
            .sort(["qid", "gen_score", "archive_row"], descending=[False, True, False])
            .unique(["qid", "metric_key"], keep="first", maintain_order=True)
            .with_columns(source_rank=pl.col("metric_key").cum_count().over("qid").cast(pl.UInt32))
            .filter(pl.col("source_rank") <= 16))
    if not rows.select(pl.col("metric_key").str.contains(r"^[A-Z]{14}$").fill_null(False).all()).item():
        raise ValueError("archived Writer V5 offer lacks a valid exact metric key")
    return rows.select("qid", "metric_key", "source_rank")


def proposal_reports(
    queries: pl.DataFrame, legacy: pl.DataFrame, v7: pl.DataFrame, weights: pl.DataFrame, draws: int = 5000,
    *, writer: pl.DataFrame | None = None,
) -> dict:
    legacy = legacy.filter("ok")
    archived = truth_rows(legacy, queries, pl.col("rank") + 1)
    catalogue = truth_rows(legacy.filter("catalogue"), queries, pl.col("rank") + 1)
    generated = truth_rows(legacy.filter("generated_offer"), queries, pl.col("rank") + 1)
    source_truth = truth_rows(v7, queries, pl.col("source_rank"))
    writer_truth = None if writer is None else truth_rows(writer, queries, pl.col("source_rank"))
    keys = ["qid", "metric_key"]
    results = {}
    for limit in LIMITS:
        nominated = source_truth.filter(pl.col("rank") <= limit)
        added = nominated.with_columns(pl.col("rank") + 128)
        catalogue_union = pl.concat((catalogue, added.join(catalogue, on=keys, how="anti")))
        union = pl.concat((archived, added.join(archived, on=keys, how="anti")))
        controls = {"legacy": archived, "v7": nominated, "catalogue_union": catalogue_union,
                    "legacy_catalogue": catalogue, "legacy_generated": generated}
        report = paired_report(queries, union, controls, chemistry_weights=weights, board_class_mix=True,
                               cohort="w1-disj", rank_columns={arm: "rank" for arm in ("candidate", *controls)},
                               draws=draws)
        for endpoint in ("plain", "board_class_mix", "board_chemistry"):
            metrics = report[endpoint]["metrics"]
            report[endpoint]["metrics"] = {
                key: value for key, value in metrics.items()
                if "mrr25" not in key
            }
        by_class = queries.select("qid", "cls").with_columns(
            **{arm: pl.col("qid").is_in(tape["qid"].implode()) for arm, tape in {"union": union, **controls}.items()}
        )
        report["class_recall"] = by_class.group_by("cls").agg(
            pl.len().alias("queries"), *(pl.col(arm).sum().alias(f"{arm}_hits") for arm in ("union", *controls)),
        ).sort("cls").to_dicts()
        if writer_truth is not None:
            additions = writer_truth.join(union, on=keys, how="anti").with_columns(pl.col("rank") + limit + 128)
            combined = pl.concat((union, additions))
            overlay = paired_report(queries, combined, {"without_writer": union}, chemistry_weights=weights,
                                    board_class_mix=True, cohort="w1-disj", draws=draws,
                                    rank_columns={"candidate": "rank", "without_writer": "rank"})
            report["writer_v5_archive_overlay"] = {
                "covered_queries": writer["qid"].n_unique(), "offers": len(writer),
                "incremental_truths": additions.join(queries.select("qid", "cls"), on="qid", validate="1:1")
                .group_by("cls").len().sort("cls").to_dicts(),
                **{endpoint: {k: v for k, v in overlay[endpoint]["metrics"].items() if "recall" in k}
                   for endpoint in ("plain", "board_class_mix", "board_chemistry")},
            }
        results[str(limit)] = report
    return results


def read_w1(prep: Path, nomination: Path, *, writer_archive: bool = False) -> dict:
    inputs = Inputs()
    queries, archive_rows = archive(inputs)
    archive_digests = inputs.digests.copy()
    scope = json.loads(inputs.bind(prep / "inputs.json").read_text())
    if scope["archive"] != archive_digests or scope["queries"] != queries.height:
        raise ValueError("nomination preparation uses a different W1 archive")
    outputs = {name: inputs.bind(prep / name, digest) for name, digest in scope["outputs"].items()}
    legacy = pl.read_parquet(outputs["legacy.parquet"])
    if not legacy.select(archive_rows.columns).equals(archive_rows):
        raise ValueError("prepared legacy provenance changed the physical archived rows")
    provenance = legacy.select(*DRAW, "pool_truth", *CATALOGUE, *GENERATION).unique()
    mask = pl.read_parquet(outputs["c3-mask.parquet"])
    if not mask.equals(c3_mask(queries)):
        raise ValueError("C3 mask differs from the signed W1 catalogue exclusions")
    legal, hits = guard_legacy(archive_rows, provenance, mask)
    if hits != EXPECTED_GENERATED_HITS or hits != scope["legacy_c3_generated_hits"]:
        raise ValueError("prepared legacy C3 provenance differs from the signed proof")
    encoded_roles = json.loads(outputs["prep/prep.json"].read_text())
    roles_path = inputs.bind(prep / "prep/queries.parquet", encoded_roles["outputs"]["queries.parquet"])
    prepared = pl.read_parquet(roles_path)
    if (not prepared.sort("qid").equals(first_formula(queries, legal).sort("qid"))
            or prepared["formula"].null_count() != 1):
        raise ValueError("the signed W1 formula preparation changed")
    seal = json.loads(inputs.bind(nomination / "nomination.json").read_text())
    bound = (outputs["c3-mask.parquet"], outputs["prep/prep.json"], roles_path)
    if (any(seal["inputs"].get(str(path)) != inputs.digests[str(path)] for path in bound)
            or seal["mask_queries"] != mask.height or seal["queries"] != queries.height or seal["limit"] != max(LIMITS)):
        raise ValueError("expected the signed C3-masked W1 K512 nomination")
    v7 = pl.read_parquet(inputs.bind(nomination / "nominations.parquet", seal["nominations"]))
    missing = prepared["formula"].null_count()
    with_offers = v7.select(QUERY).n_unique()
    absent = seal["formula_absent_from_catalogue"]
    if (len(v7) != seal["offers"] or with_offers != seal["queries_with_offers"]
            or missing != seal["missing_selected_formula"] or not 0 <= absent <= len(queries) - missing - with_offers):
        raise ValueError("W1 nomination offer tally differs from the score seal")
    validate_v7(v7, prepared, mask, seal["limit"])
    weights = pl.read_parquet(inputs.bind(CHEMISTRY, CHEMISTRY_SHA))
    writer = archived_writer(queries, inputs) if writer_archive else None
    matches = prepared.join(queries.select(*QUERY, "truth_formula"), on=QUERY, validate="1:1")
    result = {
        "archive_nomination": "frozen historical multi-reader W1 K128",
        "scope": "W1 donor-disjoint held proposal diagnostic",
        "queries": queries.height, "queries_without_v7_formula": prepared["formula"].null_count(),
        "formula_matches": matches.select((pl.col("formula") == pl.col("truth_formula")).sum()).item(),
        "legacy_c3_generated_hits": hits, "recall": proposal_reports(queries, legal, v7, weights, writer=writer),
        "inputs": inputs.digests,
    }
    receipt.write(nomination / "w1-recall.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--out", required=True, type=unsealed_path)
    read = stages.add_parser("read")
    read.add_argument("--prep", required=True, type=unsealed_path)
    read.add_argument("--nomination", required=True, type=unsealed_path)
    read.add_argument("--writer-archive", action="store_true", help="measure support of the historical blind V5 prefix")
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    report = (prepare_w1 if stage == "prepare" else read_w1)(**args)
    print(json.dumps({key: value for key, value in report.items() if key != "inputs"}), flush=True)


if __name__ == "__main__":
    main()
