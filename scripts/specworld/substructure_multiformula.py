"""Compare fixed-budget H1 V7 nomination across up to five blind formula lanes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt
from casmi.specworld.union_metrics import paired_report
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_nominate import QUERY, unsealed_path
from scripts.specworld.substructure_nominate_h1 import H1, H1_SHA

FORMAT = "casmi-h1-v7-multiformula-v1"
PANEL = "h1-k128"
LANE = [*QUERY, "formula"]
LIMITS = (128, 256, 512)
POLICIES = {
    "round_robin": "posterior rank order, skip duplicate keys before yielding the lane turn",
    "posterior_rank": "descending formula probability / (lane rank × (lane rank + 1))",
}
SCORE_POLICIES = {
    "conditional_prefix": "log formula probability plus log softmax of served V7 score / 8 over its issued prefix",
    "unnormalized_diagnostic": "log formula probability plus served V7 score / 8, without a lane normalizer",
}
V7_LISTWISE_TEMPERATURE = 8.
RAW_FILES = ("meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy")


def _read(inputs: Inputs, path: Path, expected: dict | str | None = None) -> dict:
    return json.loads(inputs.bind(path, expected).read_text())


def lane_requests(physical: pl.DataFrame, ranks: pl.DataFrame) -> pl.DataFrame:
    """Take a blind posterior prefix while retaining original physical identities."""
    physical = physical.select(QUERY).with_row_index("query_row")
    ranks = ranks.select("qid", "formula", "rank", "posterior")
    if (any(physical.null_count().row(0)) or physical["qid"].is_duplicated().any()
            or any(ranks.null_count().row(0)) or not ranks.schema["rank"].is_integer()
            or ranks.select("qid", "rank").is_duplicated().any()
            or ranks.select("qid", "formula").is_duplicated().any()
            or not ranks.select(
                (pl.col("rank") > 0) & (pl.col("formula").str.len_chars() > 0)
                & pl.col("posterior").is_between(0, 1, closed="both") & pl.col("posterior").is_finite(),
            ).to_series().all() or ranks.join(physical.select("qid"), on="qid", how="anti").height):
        raise ValueError("formula ranks do not bind unique, valid blind hypotheses to H1 queries")
    ranks = ranks.sort("qid", "rank")
    if (ranks.filter(pl.col("rank") != pl.col("formula").cum_count().over("qid")).height
            or ranks.filter(pl.col("posterior").diff().over("qid") > 1e-12).height):
        raise ValueError("expected contiguous, nonincreasing posterior ranks")
    return (
        physical.join(
            ranks.filter(pl.col("rank") <= 5).rename({"rank": "formula_rank", "posterior": "formula_posterior"}),
            on="qid", validate="1:m",
        ).sort("query_row", "formula_rank")
    )


def prepare(reference: Path, panels: Path, formula: Path, out: Path) -> dict:
    """Reuse the exact physical donor/spectrum pack with a separate hypothesis map."""
    inputs = Inputs()
    archive = _read(inputs, reference / "inputs.json")
    base = _read(inputs, reference / "prep/prep.json")
    if (not any(digest["sha256"] == H1_SHA for digest in archive["archive"].values())
            or base["queries"] != 154 or base["queries_encoded"] != 154):
        raise ValueError("expected the signed, complete H1 first-formula source")
    physical = pl.read_parquet(
        inputs.bind(reference / "prep/queries.parquet", base["outputs"]["queries.parquet"]), columns=QUERY,
    )
    observations = _read(inputs, panels / "manifest.json")["panels"][PANEL]
    score_roster = panels / PANEL / "queries.parquet"
    predictor = _read(inputs, formula / "prediction.json")
    if (observations["counts"]["queries"] != len(physical) or predictor["config"]["queries"] != len(physical)
            or predictor["inputs"]["query_roster"] != observations["outputs"]["queries.parquet"]
            or any(predictor["config"]["physical"][name] != observations["physical"][name] for name in RAW_FILES)):
        raise ValueError("formula posterior does not bind the signed H1 measured spectra")
    paired = pl.read_parquet(inputs.bind(score_roster, observations["outputs"]["queries.parquet"]),
                             columns=["qid", "bag_id"]).cast(physical.select("qid", "bag_id").schema)
    if not paired.sort("qid").equals(physical.select("qid", "bag_id").sort("qid")):
        raise ValueError("formula and V7 paths do not share exact H1 physical queries")
    ranks = pl.read_parquet(inputs.bind(formula / "ranks.parquet", predictor["outputs"]["ranks.parquet"]))
    requests = lane_requests(physical, ranks)
    spectra = inputs.bind(reference / "prep/spectral-inputs.npz", base["outputs"]["spectral-inputs.npz"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        folder = Path(scratch) / "prep"
        folder.mkdir()
        (folder / "spectral-inputs.npz").symlink_to(spectra)
        requests.write_parquet(folder / "queries.parquet")
        info = {
            "format": FORMAT, "checkpoint": base["checkpoint"], "whole_fp_stamp": base["whole_fp_stamp"],
            "queries": len(physical), "queries_encoded": len(physical), "formula_lanes": len(requests),
            "data_scope": "H1 frozen V7 donor inputs, published formula posterior, no labels",
            "inputs": inputs.digests,
            "outputs": {name: receipt.file_digest(folder / name) for name in ("spectral-inputs.npz", "queries.parquet")},
        }
        receipt.write(folder / "prep.json", info)
        folder.rename(out)
    return info


def _allocation_rows(lanes: pl.DataFrame, offers: pl.DataFrame, limit: int) -> pl.DataFrame:
    if (not 1 <= limit <= 512 or lanes.select(LANE).is_duplicated().any()
            or lanes.select(*QUERY, "formula_rank").is_duplicated().any()):
        raise ValueError("formula lanes require unique IDs and a positive shared budget up to 512")
    if (offers.select(*LANE, "metric_key").is_duplicated().any()
            or offers.select(*LANE, "source_rank").is_duplicated().any()
            or not offers.schema["source_rank"].is_integer() or offers["source_rank"].null_count()
            or not offers["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or offers.join(lanes.select(LANE), on=LANE, how="anti").height):
        raise ValueError("offer rows must be distinct exact-key ranks on the signed formula lanes")
    rows = (
        offers.rename({"source_rank": "lane_rank"})
        .join(lanes.select(*LANE, "formula_rank", "formula_posterior"), on=LANE, validate="m:1")
        .sort(*QUERY, "formula_rank", "lane_rank")
        .with_row_index("_row")
    )
    if rows.filter(pl.col("lane_rank") != pl.col("metric_key").cum_count().over(LANE)).height:
        raise ValueError("each formula source must supply a contiguous within-lane prefix")
    return rows


def _issue(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.with_columns(source_rank=pl.col("metric_key").cum_count().over(QUERY)).drop("_row")


def _pick_score(rows: pl.DataFrame, score: str, limit: int) -> pl.DataFrame:
    return (
        rows.sort(*QUERY, score, "formula_rank", "lane_rank", "metric_key",
                  descending=[False] * len(QUERY) + [True, False, False, False])
        .unique([*QUERY, "metric_key"], keep="first", maintain_order=True)
        .group_by(QUERY, maintain_order=True).head(limit)
    )


def allocate(lanes: pl.DataFrame, offers: pl.DataFrame, *, limit: int = 512) -> dict[str, pl.DataFrame]:
    """Issue fixed-size unique-key prefixes under two label-free lane policies."""
    rows = _allocation_rows(lanes, offers, limit)
    picked = []
    for group in rows.partition_by(QUERY, maintain_order=True):
        queues = [
            iter(lane.select("_row", "metric_key").iter_rows())
            for lane in group.partition_by("formula_rank", maintain_order=True)
        ]
        seen = set()
        while queues and len(seen) < limit:
            live = []
            for stream in queues:
                for row, key in stream:
                    if key not in seen:
                        seen.add(key)
                        picked.append(row)
                        live.append(stream)
                        break
                if len(seen) == limit:
                    break
            queues = live

    ordinal = rows.with_columns(
        _utility=pl.col("formula_posterior") / (pl.col("lane_rank").cast(pl.Float64) * (pl.col("lane_rank") + 1)),
    )
    return {
        "round_robin": _issue(rows[np.asarray(picked, dtype=np.int64)]),
        "posterior_rank": _issue(_pick_score(ordinal, "_utility", limit).drop("_utility")),
    }


def allocate_scores(lanes: pl.DataFrame, offers: pl.DataFrame, *, limit: int = 512) -> dict[str, pl.DataFrame]:
    """Merge source-adjusted scores, normalizing on each full issued lane prefix.

    Conditional probabilities give all issued candidates in a lane its formula
    probability mass regardless of unissued candidates. The raw diagnostic
    retains the served score's cross-formula offsets.
    """
    rows = _allocation_rows(lanes, offers, limit)
    if not rows.select(
        pl.col("substructure_score").is_finite() & pl.col("formula_posterior").is_between(0., 1.),
    ).to_series().fill_null(False).all():
        raise ValueError("score allocation requires finite served scores and valid formula probabilities")
    served = pl.col("substructure_score").cast(pl.Float64) / V7_LISTWISE_TEMPERATURE
    centered = served - served.max().over(LANE)
    log_p = pl.col("formula_posterior").cast(pl.Float64).log()
    selected = rows.with_columns(
        _centered=centered, _raw=log_p + served,
    ).with_columns(
        _conditional=log_p + pl.col("_centered") - pl.col("_centered").exp().sum().over(LANE).log(),
    )
    return {
        name: _issue(_pick_score(selected, score, limit)
                     .with_columns(joint_score=pl.col(score)).drop("_centered", "_raw", "_conditional"))
        for name, score in (("conditional_prefix", "_conditional"), ("unnormalized_diagnostic", "_raw"))
    }


def _nomination(inputs: Inputs, root: Path, expected_prep: Path, exact_lanes: dict):
    info = _read(inputs, root / "nomination.json")
    prep_stamp = inputs.bind(expected_prep / "prep.json")
    if (info["limit"] != max(LIMITS) or info["mask_queries"] != 0
            or info["inputs"].get(str(prep_stamp)) != receipt.file_digest(prep_stamp)
            or info["inputs"].get(str((expected_prep / "queries.parquet").resolve())) != exact_lanes):
        raise ValueError("nomination does not bind the exact unmasked H1 lane prefix")
    frame = pl.read_parquet(inputs.bind(root / "nominations.parquet", info["nominations"]))
    return frame, info


def _slope_parity(inputs, reference, base_prep, prep, requests, encoded, score_info):
    reference_encode = _read(inputs, reference / "encoded/encode.json")
    encode = _read(inputs, encoded / "encode.json", score_info["inputs"][str((encoded / "encode.json").resolve())])
    if (encode["checkpoint"] != reference_encode["checkpoint"]
            or encode["formula_requests"] != prep["outputs"]["queries.parquet"]
            or encode["spectra"] != reference_encode["spectra"] or encode["queries"] != prep["queries"]
            or encode["formula_lanes"] != len(requests) or encode["bits"] != reference_encode["bits"]
            or encode.get("precision") != reference_encode.get("precision")):
        raise ValueError("shared encoder lost checkpoint, precision, input or formula-lane binding")
    original = pl.read_parquet(inputs.bind(reference / "prep/queries.parquet", base_prep["outputs"]["queries.parquet"]))
    common = requests.with_row_index("lane_row").join(
        original.with_row_index("original_row"), on=LANE, validate="1:1",
    )
    if common.is_empty():
        raise ValueError("no same-formula query for the shared-encoding parity read")
    new = np.load(inputs.bind(encoded / "query-weights.npy", encode["weights"]), mmap_mode="r", allow_pickle=False)
    old = np.load(inputs.bind(reference / "encoded/query-weights.npy", reference_encode["weights"]),
                  mmap_mode="r", allow_pickle=False)
    a, b = new[common["lane_row"].to_numpy()], old[common["original_row"].to_numpy()]
    return {"matched_query_lanes": len(common), "max_abs_slope_delta": float(np.abs(a - b).max()),
            "mean_abs_slope_delta": float(np.abs(a - b).mean()), "different_bits": int((a != b).sum())}


def read(data: Path, reference: Path, prep: Path, encoded: Path, score: Path, out: Path,
         *, score_merge: bool = False) -> dict:
    """Open truth only after both fixed-budget candidate policies have issued."""
    inputs = Inputs()
    base = _read(inputs, reference / "prep/prep.json")
    prepared = _read(inputs, prep / "prep.json")
    requests = pl.read_parquet(inputs.bind(prep / "queries.parquet", prepared["outputs"]["queries.parquet"]))
    offers, score_info = _nomination(inputs, score, prep, prepared["outputs"]["queries.parquet"])
    single, control = _nomination(inputs, reference / "score", reference / "prep", base["outputs"]["queries.parquet"])
    frozen_inputs = {name: digest for name, digest in control["inputs"].items()
                     if not Path(name).is_relative_to(reference)}
    if (prepared["format"] != FORMAT or prepared["checkpoint"] != base["checkpoint"]
            or prepared["outputs"]["spectral-inputs.npz"] != base["outputs"]["spectral-inputs.npz"]
            or any(score_info["inputs"].get(name) != digest for name, digest in frozen_inputs.items())):
        raise ValueError("fixed-budget arms bind different physical or catalogue scoring inputs")
    arms = (allocate_scores if score_merge else allocate)(requests, offers)
    policies = SCORE_POLICIES if score_merge else POLICIES
    if score_merge:
        inputs.bind(Path(__file__))
    parity = _slope_parity(inputs, reference, base, prepared, requests, encoded, score_info)

    archive = data / H1.relative_to("data")
    h1 = _read(inputs, archive / "eval.json", H1_SHA)
    labels = pl.read_parquet(inputs.bind(archive / "bags.parquet", h1["outputs"]["bags.parquet"]),
                             columns=["qid", "bag_id", "family", "truth_key", "truth_formula", "variant"])
    labels = labels.filter(variant="primary").with_columns(panel=pl.lit(PANEL)).cast({"qid": pl.Int64, "bag_id": pl.Int64})
    if (len(labels) != 154 or any(frame.join(labels.select(QUERY), on=QUERY, how="anti").height
                                  for frame in (requests, single))):
        raise ValueError("late truth roster does not match the exact H1 candidate queries")
    legacy_rows = pl.read_parquet(
        inputs.bind(archive / "lists_s3.parquet", h1["outputs"]["lists_s3.parquet"]),
        columns=["qid", "bag_id", "rank", "ok", "key"],
    ).cast({"qid": pl.Int64, "bag_id": pl.Int64}).join(
        labels.select("qid", "bag_id"), on=["qid", "bag_id"], how="semi",
    )
    if len(legacy_rows) != 19_703:
        raise ValueError("archived H1 legacy Stage-1 K128 changed")
    legacy = (
        legacy_rows.filter("ok").select("qid", metric_key="key", source_rank=pl.col("rank") + 1)
        .sort("source_rank").unique(["qid", "metric_key"], keep="first", maintain_order=True)
    )
    first = pl.read_parquet(inputs.bind(reference / "prep/queries.parquet", base["outputs"]["queries.parquet"]))
    true_formulas = labels.select(*QUERY, formula="truth_formula")
    formula_qids = {name: true_formulas.join(frame.select(LANE), on=LANE, how="semi").select("qid")
                    for name, frame in (("top_five", requests), ("single", first))}
    true_keys = labels.select("qid", metric_key="truth_key")

    def prefix(frame: pl.DataFrame, k: int):
        return frame.filter(pl.col("source_rank") <= k).select("qid", "metric_key", "source_rank")

    common_lanes = first.select(LANE).join(requests.select(LANE), on=LANE, how="semi")
    matched_fused = single.join(common_lanes, on=LANE, how="semi")
    matched_shared = offers.join(common_lanes, on=LANE, how="semi")
    parity["same_lane_prefixes"] = {}
    for k in LIMITS:
        old, new = prefix(matched_fused, k), prefix(matched_shared, k)
        overlapping = old.join(new, on=["qid", "metric_key"], validate="1:1", suffix="_shared")
        parity["same_lane_prefixes"][str(k)] = {
            "fused_offers": len(old), "shared_offers": len(new), "matched_keys": len(overlapping),
            "matched_key_ranks": overlapping.filter(pl.col("source_rank") == pl.col("source_rank_shared")).height,
            "fused_truth_hits": true_keys.join(old, on=["qid", "metric_key"], how="semi").height,
            "shared_truth_hits": true_keys.join(new, on=["qid", "metric_key"], how="semi").height,
        }

    reports = {}
    for arm, table in arms.items():
        reports[arm] = {}
        for k in LIMITS:
            candidate, control_rows = prefix(table, k), prefix(single, k)
            report = paired_report(
                labels, candidate, {"single": control_rows, "legacy_k128": legacy}, draws=5000,
                rank_columns={"candidate": "source_rank", "single": "source_rank", "legacy_k128": "source_rank"},
            )
            metrics = report["plain"]["metrics"]
            keep = ("candidate_recall", "single_recall", "single_delta_recall", "single_gained_truth",
                    "single_lost_truth", "legacy_k128_recall", "legacy_k128_delta_recall")
            missed = {}
            for name, rows in (("top_five", candidate), ("single", control_rows)):
                hits = true_keys.join(rows, on=["qid", "metric_key"], how="semi").select("qid")
                reached = formula_qids[name]
                missed[f"{name}_formula_reached_key_missed"] = reached.join(hits, on="qid", how="anti").height
                missed[f"{name}_formula_missed_key_reached"] = hits.join(reached, on="qid", how="anti").height
            reports[arm][str(k)] = (
                {key: metrics[key] for key in keep} | missed
                | {"candidate_rows": len(candidate), "single_rows": len(control_rows)}
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        folder = Path(scratch) / "read"
        folder.mkdir()
        for arm, table in arms.items():
            table.write_parquet(folder / f"{arm}.parquet")
        result = {
            "format": FORMAT, "scope": "catalogue proposal only at fixed total K on frozen H1",
            "queried_families": labels["family"].n_unique(), "queries": len(labels),
            "formula_lanes": len(requests), "lane_offers": len(offers), "shared_encoder_parity": parity,
            "formula_coverage": {name: len(frame) for name, frame in formula_qids.items()},
            "policies": policies,
            "recall": reports, "inputs": inputs.digests,
            "outputs": {f"{name}.parquet": receipt.file_digest(folder / f"{name}.parquet") for name in policies},
        }
        if score_merge:
            result["score_merge"] = {
                "temperature": V7_LISTWISE_TEMPERATURE, "lane_prefix_cap": score_info["limit"],
                "score": "source-adjusted V7; temperature borrowed from the V7 residual loss",
                "normalizer_scope": "all issued distinct keys in each lane before the shared cutoff",
            }
        receipt.write(folder / "manifest.json", result)
        folder.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prep = commands.add_parser("prepare")
    late = commands.add_parser("read")
    late.add_argument("--score-merge", action="store_true", help="replay the fixed temperature-8 score policies")
    for command, names in (
        (prep, ("reference", "panels", "formula", "out")),
        (late, ("data", "reference", "prep", "encoded", "score", "out")),
    ):
        for name in names:
            command.add_argument(f"--{name}", type=unsealed_path, required=True)
    args = vars(parser.parse_args())
    stage = args.pop("stage")
    result = (prepare if stage == "prepare" else read)(**args)
    print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "outputs")}), flush=True)


if __name__ == "__main__":
    main()
