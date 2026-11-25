"""Read the guarded W1 analog similarity without opening the exact-library lane."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.queries import read_queries
from scripts.bayes_posterior.beam_inputs import LIVE

ANALOG = Path("tmp/analog_ctx_20261124")
GUARD = Path("tmp/simdata_20261124/guard-v2/manifest.json")
W1_QUERIES = Path("splits/queries.parquet")
W1_ROSTER = Path("tmp/inverse2_20261121/shortlist/roster.parquet")
W1_KEYS = Path("tmp/ranker_20261121/rows_full.parquet")
PROCESSED_COPIES = Path("tmp/mirror_20261120/c1_rows.parquet")


def _live_roster(data: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Path]]:
    stage = data / LIVE / "score-stage/live.json"
    live = read_json(stage)
    config, inputs = live["config"], live["inputs"]
    if config["format"] != "c3-w1-live-score-v1":
        raise ValueError("expected the original signed W1 live stage")
    paths = {name: require_digest(Path(config["paths"][name]), inputs[name])
             for name in ("physical_queries", "baseline_build", "native_bags", "old_stage")}
    source = read_json(paths["baseline_build"])
    if source["outputs"]["queries.parquet"] != inputs["physical_queries"]:
        raise ValueError("W1 acquisitions differ from the original baseline build")
    native = pl.read_parquet(paths["native_bags"]).rename({"bag_id": "qid"}).sort("qid")
    physical = pl.read_parquet(paths["physical_queries"], columns=["qid", "spectra"]).sort("qid")
    if not physical.equals(native) or physical["qid"].null_count() or physical["qid"].is_duplicated().any():
        raise ValueError("W1 physical acquisitions differ from the original live-score bags")

    previous = read_json(paths["old_stage"])
    labels = require_digest(Path(previous["config"]["paths"]["eval_bags"]), previous["inputs"]["eval_bags"])
    signed = pl.read_parquet(labels, columns=["qid", "spectra", "truth_key"]).sort("qid")
    if (not signed.select(physical.columns).equals(physical)
            or not signed.select("qid", "truth_key").equals(queries.select("qid", "truth_key").sort("qid"))):
        raise ValueError("the supplied W1 queries differ from the signed truth and acquisition roster")
    return physical, {"donor_live_stage": stage, "donor_label_roster": labels,
                      **{f"donor_{name}": path for name, path in paths.items()}}


def load(data: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Path]]:
    """Return nullable max guarded similarity per W1 query and its signed input paths."""
    physical, sources = _live_roster(data, queries)
    archive = data / ANALOG / "eval/w1/eval-pack.json"
    coverage = data / ANALOG / "coverage/coverage.json"
    proof = read_json(archive)
    inputs = proof["inputs"]
    atlas = read_json(coverage)
    if proof["panel"] != "w1" or inputs["guard"] != atlas["guard"] or inputs["index_generation"] != atlas["index_generation"]:
        raise ValueError("archived donors differ from the signed W1 analog guard")
    lineage = inputs["guard"]
    guard_path = require_digest(data / GUARD, lineage["guard"])
    guard = read_json(guard_path)
    raw_queries = require_digest(data / W1_QUERIES, guard["inputs"][str(W1_QUERIES)])
    roster = require_digest(data / W1_ROSTER, inputs["roster"])
    keys = require_digest(data / W1_KEYS, inputs["keys"])
    processed = require_digest(data / PROCESSED_COPIES, lineage["processed_copy_input"])
    held_path = require_digest(guard_path.with_name("outer-keys.parquet"), guard["outputs"]["outer-keys.parquet"])
    donors_path = require_digest(archive.with_name("donors.parquet"), proof["donors"])
    raw = read_queries(raw_queries).select("qid", "spectra").sort("qid")
    if not raw.equals(physical):
        raise ValueError("archived analog search used different W1 acquisitions")

    donors = pl.read_parquet(donors_path, columns=["qid", "query_row", "lib_row", "metric_key", "sim"])
    matched = donors.join(physical, on="qid", how="left", validate="m:1")
    valid = (
        pl.col("spectra").list.contains(pl.col("query_row"))
        & pl.col("lib_row").is_between(0, lineage["reference_rows"], closed="left")
        & pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
        & pl.col("sim").is_between(0, 1)
    )
    if not matched.select(valid.fill_null(False).all()).item() or donors.select("qid", "metric_key").is_duplicated().any():
        raise ValueError("a donor has an invalid score or no matching signed W1 acquisition")

    held = pl.read_parquet(held_path, columns=["metric_key"])
    if (len(held) != lineage["outer_keys"] or held["metric_key"].n_unique() != len(held)
            or queries.join(held, left_on="truth_key", right_on="metric_key", how="anti").height
            or donors.join(held, on="metric_key", how="semi").height):
        raise ValueError("the independent outer metric-key guard fails for these W1 donors")

    pooled = donors.group_by("qid").agg(pl.col("sim").max().cast(pl.Float64).alias("donor_sim"))
    feature = queries.select("qid").join(pooled, on="qid", how="left", validate="1:1", maintain_order="left")
    return feature, sources | {
        "donor_archive": archive, "donor_coverage": coverage, "donor_guard": guard_path, "donor_raw_queries": raw_queries,
        "donor_search_roster": roster, "donor_search_keys": keys, "donor_processed_copies": processed,
        "donor_outer_keys": held_path, "donor_scores": donors_path,
    }
