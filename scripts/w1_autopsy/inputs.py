"""Validate the frozen K128 W1 score tapes and exact donor coverage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest
from scripts.bayes_posterior.beam_inputs import guard_w1
from scripts.bayes_posterior.prior_inputs import IDENTITY, SLOT, _open
from scripts.iso_unified.evaluate import apply_2q

RANKER = Path("tmp/ranker_20261121")
WRITER = Path("tmp/omnifull_20261120/readout/cands_base.parquet")
WIDE_GUARD = Path("tmp/iso_rag_20261125/wide-donors/fit-impact")
R4 = Path("tmp/iso_rag_20261124/eval-w1-sidecar")
V3 = Path("tmp/gemini_20261125/stage3_v3/eval")
V3_CHECKPOINT = Path("runs/isoformer/stage3-v3-v2clean-rag/ema_fixed.pt")
FOLDS_SHA = "53565bcb62c98de552c945a233563fecc7730ee07a25508344494b2d2cf0c194"
# The nopop OOF files were published separately from the held-slate receipt.
NOPOP = {
    "fit": {"bytes": 1926, "sha256": "d28c8c547065ae536592ab7cd30adb9ba4f38c18ffa910136840aa95bd96cd69"},
    "predictions": {"bytes": 27426508, "sha256": "b4b81bdabb38aa108aa62307d21544d695f0befaa7b8126fa02d75193d5a032e"},
}
MODELS = (
    ("full", "e-m1:mk", "all", "w1_e_m1"),
    ("nopop", "e-m1-nopop-r300:mk", "nopop", None),
    ("noprov", "e-m1-noprov:mk", "noprov", "w1_e_m1_noprov"),
)
GUARD_ID = ("qid", "bag_id", "pool", "cls", "truth_key")
STAGE_INPUTS = ("backbone", "bags", "candidates", "default/table")


@dataclass(frozen=True)
class AutopsyInputs:
    queries: pl.DataFrame
    rows: pl.DataFrame
    row_index: np.ndarray
    sources: dict[str, Path]
    eligibility: dict[str, str]


def _guards(data: Path, queries: pl.DataFrame, paths: dict[str, Path]) -> pl.DataFrame:
    original, old_sources = guard_w1(data, queries, paths["backbone"])
    latest = data / WIDE_GUARD / "manifest.json"
    proof = read_json(latest)
    filename = "w1-query-flags.parquet"
    flags_path = require_digest(latest.with_name(filename), proof["outputs"][filename])
    flags = pl.read_parquet(flags_path, columns=[*GUARD_ID, "exclude_from_strict_w1"]).sort("qid")
    if (proof["format"] != "iso-rag-fit-impact-v1"
            or proof["inputs"]["w1_bags"] != receipt.file_digest(paths["bags"])
            or not flags.select(GUARD_ID).equals(queries.select(GUARD_ID).sort("qid"))
            or flags["exclude_from_strict_w1"].null_count()
            or flags.filter("exclude_from_strict_w1")["qid"].to_list()
            != sorted(proof["counts"]["w1_source_copy_qids"])):
        raise ValueError("wide donor copy guard does not bind the original W1 truth-key and acquisition ledger")
    latest_guard = flags.select("qid", guarded=~pl.col("exclude_from_strict_w1"))
    guards = latest_guard.join(original.rename({"guarded": "guarded_original"}), on="qid", validate="1:1")
    if (guards["guarded"].sum() != 2736 or guards["guarded_original"].sum() != 2740
            or guards.filter(pl.col("guarded") & ~pl.col("guarded_original")).height):
        raise ValueError("expected the new 14-query copy guard to contain all ten historical exclusions")
    paths.update(old_sources, wider_guard=latest, wider_query_flags=flags_path)
    return queries.join(guards, on="qid", how="left", validate="1:1", maintain_order="left")


def _exact_coverage(queries: pl.DataFrame, candidates: pl.DataFrame, same_key: np.ndarray) -> pl.DataFrame:
    """Aggregate same-key donor exposure across live rows and the exact truth candidate."""
    matched = candidates.select("bag_id", "qid", "key", "ok").with_columns(
        has_exact=pl.Series(same_key.any(axis=1)),
    )
    counts = (matched.join(queries.select("bag_id", "qid", "truth_key"), on=["bag_id", "qid"], validate="m:1")
              .group_by("bag_id", "qid").agg(
                  any_candidate_exact=(pl.col("ok") & pl.col("has_exact")).any(),
                  truth_same_key=(pl.col("ok") & pl.col("has_exact") & (pl.col("key") == pl.col("truth_key"))).any(),
              ))
    return (queries.join(counts, on=["bag_id", "qid"], how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("truth_same_key", "any_candidate_exact").fill_null(False)))


def _donor_identity(queries: pl.DataFrame, candidates: pl.DataFrame, donors: pl.DataFrame) -> pl.DataFrame:
    """Audit candidate-donor metric identity across slots, including cross-ion analog slots."""
    keys = ["bag_id", "key"]
    matches = (candidates.filter("ok").select("bag_id", "key").join(donors.select(keys), on=keys, how="semi")
               .join(queries.select("bag_id", "truth_key"), on="bag_id", validate="m:1")
               .group_by("bag_id").agg(any_candidate_identity_donor=pl.lit(True),
                                       truth_identity_donor=(pl.col("key") == pl.col("truth_key")).any()))
    q = (queries.join(matches, on="bag_id", how="left", validate="1:1", maintain_order="left")
         .with_columns(pl.col("any_candidate_identity_donor", "truth_identity_donor").fill_null(False)))
    if q.filter((pl.col("any_candidate_exact") & ~pl.col("any_candidate_identity_donor"))
                | (pl.col("truth_same_key") & ~pl.col("truth_identity_donor"))).height:
        raise ValueError("R4 exact-channel flags disagree with the signed donor metric keys")
    return q


def _donor_flags(
    queries: pl.DataFrame, rows: pl.DataFrame, path: Path, paths: dict[str, Path],
) -> pl.DataFrame:
    manifest, graph = read_json(path), paths["physical_table"].parent / "packed/packed.json"
    native = paths["native_bags"].parent
    sources = {"bags.parquet": paths["native_bags"], "lists_s3.parquet": paths["native_candidates"],
               "drawings.parquet": paths["native_drawings"], "donors.parquet": native / "donors.parquet",
               "graph/packed.json": graph, "origin": native / "input.json"}
    if manifest["format"] != "iso-rag-sidecar-v1" or manifest["width"] != 4:
        raise ValueError("expected the signed v1 four-donor sidecar")
    for role, source in sources.items():
        require_digest(source, manifest["inputs"][role])
    arrays = {}
    for k in ("candidate_keys", "same_key", "bag_ids", "scan_keys"):
        filename = k + ".npy"
        arrays[k] = require_digest(path.with_name(filename), manifest["outputs"][filename])
    candidate_keys, same_key, bag_ids, scan_keys = (
        np.load(p, mmap_mode="r", allow_pickle=False) for p in arrays.values()
    )
    candidates = rows.sort("bag_id", "row")
    expected = candidates.select("bag_id", "row").to_numpy().astype(np.int64, copy=False)
    query_bags = pl.read_parquet(paths["native_bags"], columns=["bag_id", "spectra"]).sort("bag_id")
    # The native producer retains candidate-empty bags in bag_ids but never projects their scans.
    bearing_bags = query_bags.join(candidates.select("bag_id").unique(), on="bag_id", how="semi")
    expected_scans = (bearing_bags.explode("spectra", empty_as_null=False).select("bag_id", "spectra")
                      .sort("bag_id", "spectra").to_numpy().astype(np.int64, copy=False))
    if (candidate_keys.dtype != np.int64 or not np.array_equal(candidate_keys, expected)
            or candidates.select("bag_id", "row").is_duplicated().any()
            or bag_ids.dtype != np.int64 or not np.array_equal(bag_ids, query_bags["bag_id"].to_numpy())
            or scan_keys.dtype != np.int64 or not np.array_equal(scan_keys, expected_scans)
            or same_key.dtype != np.bool_ or same_key.shape != (len(candidates), 4)):
        raise ValueError("R4 same-key evidence does not align to the signed W1 graph/candidate/scan keys")
    paths.update(r4_manifest=path, r4_graph=graph, r4_donors=sources["donors.parquet"], r4_input=sources["origin"],
                 **{f"r4_{k}": v for k, v in arrays.items()})
    return _donor_identity(_exact_coverage(queries, candidates, same_key), candidates,
                           pl.read_parquet(sources["donors.parquet"], columns=["bag_id", "key"]))


def _scorer(
    path: Path, rows: pl.DataFrame, anchor: dict, checkpoint: dict, library: Path | None,
) -> tuple[pl.Series, dict, dict[str, Path]]:
    score_receipt = path.with_suffix(".receipt.json")
    proof = read_json(score_receipt)
    config, binding = proof["config"], proof["inputs"]
    if (config["library_ablated"] is not (library is None) or config["candidates"] != 128
            or config["ctx_k"] != 32 or config["bag_lane"] is not None
            or binding["checkpoint"] != checkpoint
            or any(binding[name] != anchor["inputs"][name] for name in STAGE_INPUTS)
            or binding.get("default/library") != (receipt.file_digest(library) if library else None)):
        raise ValueError(f"{path} uses a different model, sidecar, or W1 physical slate")
    scored = pl.read_parquet(require_digest(path, proof["output"]), columns=[*SLOT, "score"])
    if (not scored.select(SLOT).equals(rows.select(SLOT))
            or not rows["ok"].equals(scored["score"].is_finite().fill_null(False).alias("ok"))):
        raise ValueError(f"{path} differs from the exact ordered W1 candidate and readable coverage")
    return scored["score"], proof, {path.stem: path, f"{path.stem}_receipt": score_receipt}


def _rankers(
    data: Path, rows: pl.DataFrame, slate: dict, paths: dict[str, Path],
) -> tuple[pl.DataFrame, np.ndarray]:
    ledger = slate["inputs"]
    ranker = data / RANKER
    native = require_digest(ranker / "rows_full.parquet", ledger["oof_rows"])
    host = (pl.read_parquet(native, columns=["qid", "ik14", "mkey", "formula"])
            .with_columns(key=pl.col("mkey").cast(pl.String)).drop("mkey"))
    identity = ("qid", "ik14", "formula", "key")
    projected = rows.select(identity).join(host.with_row_index("row_index"), on=list(identity), how="left",
                                           validate="1:1", maintain_order="left")
    if projected["row_index"].null_count():
        raise ValueError("K128 scorer rows do not match the archived LightGBM drawing, metric key and formula")
    index = projected["row_index"].to_numpy()
    paths["ranker_rows"] = native
    signatures = []
    for score, name, view, archived in MODELS:
        base = ranker / "arms" / name
        checks = NOPOP if archived is None else {
            role: ledger[f"{archived}_{role}"] for role in ("fit", "predictions")
        }
        fit_path = require_digest(base / "fit.json", checks["fit"])
        predict_path = require_digest(base / "oof.npy", checks["predictions"])
        fit = read_json(fit_path)
        spec = fit["spec"]
        if (fit["arm"] != name or fit.get("release", False) or fit["folds_sha256"] != FOLDS_SHA
                or spec["variant"] != "mk" or spec["features"] != view or spec["folds"] != "family"
                or spec["learner"] != "gbdt" or fit["trained_queries"] != 1927 or fit["copies"] != 865):
            raise ValueError(f"{fit_path} does not bind the shared archived W1 family folds and scope")
        signatures.append(({k: v for k, v in spec.items() if k not in ("features", "rounds")},
                           fit["variant_inputs"], fit["trained_per_fold"]))
        prediction = np.load(predict_path, mmap_mode="r", allow_pickle=False)
        ladder = fit["ladder"]
        if prediction.shape != (len(ladder), len(host)) or prediction.dtype != np.float32:
            raise ValueError(f"{predict_path} does not match its native W1 parent and round ladder")
        at_300 = prediction[ladder.index(300)]
        rows = rows.with_columns(pl.Series(score, at_300[index]))
        if archived is None:
            writer_path = require_digest(data / WRITER, ledger["writer_q"])
            writer = pl.read_parquet(writer_path, columns=["qid", "ik14", "c2_q"])
            if not host.select("qid", "ik14").equals(writer.select("qid", "ik14")):
                raise ValueError("archived writer scores are not in native W1 parent candidate order")
            full = host.select("qid", "formula").with_columns(pl.Series("nopop", at_300.astype(np.float64)), writer["c2_q"])
            reordered = apply_2q(full, "nopop", "c2_q", "nopop_2q")
            rows = rows.with_columns(pl.Series("nopop_2q", reordered.to_numpy()[index]))
            paths["writer_scores"] = writer_path
        else:
            rows = rows.with_columns(pl.col(f"{archived}_2q").alias(f"{score}_2q"))
            if score == "noprov" and not rows["noprov"].cast(pl.Float64).equals(rows["w1_e_m1_noprov"]):
                raise ValueError("noprov round 300 raw scores do not reproduce the frozen Stage 3 evaluator baseline")
        paths.update({f"{score}_fit": fit_path, f"{score}_oof": predict_path})
    if signatures[0] != signatures[1] or signatures[0] != signatures[2]:
        raise ValueError("archived rankers do not share training parameters, held-fold counts and feature generation")
    return rows, index


def load(data: Path, *, include_v3: bool = False) -> AutopsyInputs:
    """Open the common W1 lists before attaching archive scores and exposure labels."""
    data = data.resolve()
    queries, rows, slate, paths = _open(data, "w1")
    queries = _guards(data, queries, paths)
    library = data / R4 / "manifest.json"
    without = read_json(paths["score_receipt"])
    rag_path = paths["score"].with_name("w1_rag.parquet")
    rag, proof, rag_sources = _scorer(rag_path, rows, without, without["inputs"]["checkpoint"], library)
    if proof["config"] != (without["config"] | {"library_ablated": False}):
        raise ValueError("v2 library/no-library scores differ outside the intended R4 sidecar treatment")
    paths.update(rag_sources)
    queries = _donor_flags(queries, rows, library, paths)
    rows = rows.with_columns(pl.col("score").alias("v2_norag"), rag.alias("v2_rag"))
    rows, row_index = _rankers(data, rows, slate, paths)
    columns = [*IDENTITY, "is_true", "full", "nopop", "noprov", "full_2q", "nopop_2q", "noprov_2q",
               "v2_norag", "v2_rag"]
    eligible = {
        "strict": "2,736 copy-guarded W1 queries on the frozen K128 slate",
        "historical": "2,740 original copy-guarded W1 queries for the bayes-posterior bridge",
        "ranker": "archival family-OOF heads on the frozen parent, including historical upstream feature ancestry",
        "v2_norag": "corrected NP500 permutation-admitted checkpoint; no library sidecar",
        "v2_rag": "diagnostic when a C2/C3 truth has any identity donor; pure analog excludes all candidate identities",
        "v3": "job 25997 score pair has not been requested",
    }
    if include_v3:
        v3_path = [data / V3 / f"w1_{lane}.parquet" for lane in ("norag", "rag")]
        model = data.parent / V3_CHECKPOINT
        done = all(p.is_file() and p.with_suffix(".receipt.json").is_file() for p in v3_path)
        eligible["v3"] = "waiting for job 25997 to publish the paired W1 scores and receipts"
        if done:
            if not model.is_file():
                raise ValueError("v3 W1 score pair has no checkpoint artifact")
            endpoint = model.with_name("result.json")
            result = read_json(endpoint)
            if result["step"] != 9576 or result["selection"] != "fixed_steps" or result["checkpoint"] != model.name:
                raise ValueError("expected the preregistered fixed Stage 3 v3 endpoint")
            checkpoint = receipt.file_digest(model)
            if checkpoint == without["inputs"]["checkpoint"]:
                raise ValueError("v3 W1 scores cannot reuse the v2 checkpoint")
            paths["v3_endpoint"] = endpoint
            v3_cols, settings = [], []
            for path, sidecar, lane in zip(v3_path, (None, library), ("norag", "rag"), strict=True):
                series, proof, v3_paths = _scorer(path, rows, without, checkpoint, sidecar)
                settings.append({k: v for k, v in proof["config"].items() if k != "library_ablated"})
                paths.update({f"v3_{k}": p for k, p in v3_paths.items()})
                v3_cols.append(series.alias(f"v3_{lane}"))
            if settings[0] != settings[1]:
                raise ValueError("v3 R4 library/no-library scoring settings differ")
            rows = rows.with_columns(v3_cols)
            columns += [s.name for s in v3_cols]
            paths["v3_checkpoint"] = model
            eligible["v3"] = "archival R4 intervention, diagnostic pending corrected v3 permutation admission"
    return AutopsyInputs(queries, rows.select(columns), row_index, paths, eligible)
