"""Evaluate a K16 append with missing reader evidence under the frozen W1 noprov folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import paired_report, query_outcomes
from casmi.stage2_v5.serve import Stage2V5Ranker
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.stage_clean_v5 import CHECKPOINT_SHA256
from scripts.modifinder_align.read import family_folds
from scripts.specworld.clean_writer_guard_preflight import CLEAN_ROOT, SHELF_SHA
from scripts.specworld.clean_writer_noprov_parent import FORMAT as PARENT_FORMAT
from scripts.specworld.clean_writer_noprov_parent import PREDICT, _w1_native
from scripts.specworld.evaluate_clean_writer import ISSUE_FORMAT
from scripts.specworld.fit_clean_writer_incumbent import CAP, ISSUE, ISSUE_SHA
from scripts.specworld.fit_union_incumbent_plus import _bound_archive, _key_scores
from scripts.specworld.read_union_incumbent import DRAW, KEY, _artifact, _read
from scripts.specworld.score_clean_writer_incumbent import issued_prefix

FORMAT = "casmi-clean-writer-noprov-sparse-v1"


def append_sparse(native: pl.DataFrame, queries: pl.DataFrame, offers: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Append only identity and formula to a signed historical candidate frame."""
    phys = queries.select("qid", "bag_id")
    offers = offers.select(*KEY, "formula").cast(native.select(*KEY, "formula").schema)
    if (offers.select(KEY).is_duplicated().any()
            or offers.join(phys.select("qid"), on="qid", how="anti").height):
        raise ValueError("invalid exact-key offer or physical query")
    novel = offers.join(native.select(KEY).unique(), on=KEY, how="anti")
    if novel.is_empty():
        raise ValueError("no novel K16 offers on the signed native parent")
    # Only identity and formula enter the appended frame. All reader values
    # stay null and the historical Writer columns retain their original meaning.
    append = novel.with_columns(
        ik14=pl.concat_str(pl.lit("~clean-writer:"), "metric_key"),
        key=pl.col("metric_key"),
    ).join(phys.cast({"bag_id": native.schema["bag_id"]}), on="qid", validate="m:1")
    rows = pl.concat(
        (native.with_columns(from_clean_writer=pl.lit(False)), append.with_columns(from_clean_writer=pl.lit(True))),
        how="diagonal_relaxed",
    ).sort(DRAW)
    if rows.select(DRAW).is_duplicated().any() or rows.filter(~pl.col("from_clean_writer")).height != native.height:
        raise ValueError("append collided with an original drawing coordinate")
    return rows, novel.height


def _offers(data: Path, queries: pl.DataFrame, inputs: Inputs) -> pl.DataFrame:
    issue = _read(inputs, data / ISSUE / "issue.json", ISSUE_SHA)
    if issue["format"] != ISSUE_FORMAT or issue["checkpoint"]["sha256"] != CHECKPOINT_SHA256:
        raise ValueError("append must use the signed clean Writer issue and plateau checkpoint")
    owners = pl.read_parquet(_artifact(inputs, data / ISSUE, issue, "w1/queries.parquet")).sort("qid")
    phys = queries.select("qid", "bag_id")
    if not owners.select(phys.columns).cast(phys.schema).equals(phys):
        raise ValueError("Writer issue and native W1 physical owners differ")
    tape = pl.read_parquet(_artifact(inputs, data / ISSUE, issue, "w1/offers.parquet"))
    return issued_prefix(tape, owners)


def _score(parent: Path, stamp: dict, native: pl.DataFrame, rows: pl.DataFrame, queries: pl.DataFrame,
           control: pl.DataFrame, inputs: Inputs) -> tuple[pl.DataFrame, list[int]]:
    folds, source = family_folds(queries)
    signed_folds = pl.read_parquet(_artifact(inputs, parent, stamp, "w1-folds.parquet"))
    if source != "archived" or not signed_folds.equals(queries.select("qid", "fold_family")):
        raise ValueError("prediction must restore the exact archived family partition")
    shards = []
    counts = []
    for fold in range(5):
        for name in ("model.txt", "stage2_v5.json"):
            _artifact(inputs, parent, stamp, f"fold-{fold}/{name}")
        ranker = Stage2V5Ranker(parent / f"fold-{fold}")
        if (ranker.feature_extension is not None or ranker.uses_graph
                or list(ranker.spec.names) != stamp["feature_names"]
                or any(getattr(ranker.spec, key) != value for key, value in PREDICT.items())):
            raise ValueError("expected the unchanged noprov swap-clean native ranker")
        q = queries.filter(pl.Series(folds == fold))
        owners = q.select("qid")
        base = native.join(owners, on="qid", how="semi", maintain_order="left")
        ref = control.join(owners, on="qid", how="semi", maintain_order="left")
        if not np.array_equal(ranker.score_frame(base, q), ref["score"].to_numpy()):
            raise ValueError(f"fold {fold} failed parent OOF score parity")
        slate = rows.join(owners, on="qid", how="semi", maintain_order="left")
        score = ranker.score_frame(slate, q)
        if not np.isfinite(score).all():
            raise ValueError(f"fold {fold} returned nonfinite scores")
        counts.append(q.height)
        shards.append(slate.select(*DRAW, "metric_key", "from_clean_writer").with_columns(score=pl.Series(score)))
    return pl.concat(shards).sort(DRAW), counts


def _preserve_order_ceiling(
    queries: pl.DataFrame, base: pl.DataFrame, candidates: pl.DataFrame, archived: pl.DataFrame, weights: pl.DataFrame,
) -> tuple[dict, int]:
    truth = queries.select("qid", pl.col("truth_key").alias("metric_key"))
    gained = candidates.select(KEY).join(truth, on=KEY, how="semi").join(base.select(KEY), on=KEY, how="anti")
    # A newly reachable truth leads its query while every existing score stays
    # untouched, including tied parent scores. Other new rows cannot help.
    maxima = base.group_by("qid").agg((pl.col("score").max() + 1).alias("score"))
    perfect = gained.join(maxima, on="qid", how="left", validate="m:1").with_columns(pl.col("score").fill_null(0.0))
    oracle = pl.concat((base, perfect.select(base.columns)), how="vertical")
    report = paired_report(
        queries, oracle, {"native": base, "archived_capped_prior_shelf": archived},
        chemistry_weights=weights, board_class_mix=True, cohort="w1-disj", draws=5000,
    )
    return report, gained.height


def run(data: Path, parent: Path, out: Path) -> dict:
    data, parent, out = map(check_unsealed, (data, parent, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        stamp = _read(inputs, parent / "manifest.json")
        if stamp["format"] != PARENT_FORMAT or stamp["historical_parity"] is not True:
            raise ValueError("an exact historical noprov parent export is required")
        native, queries = _w1_native(data, inputs, {"queries": stamp["w1_queries"], "rows": stamp["w1_rows"]})
        control = pl.read_parquet(_artifact(inputs, parent, stamp, "w1-oof.parquet"))
        if not control.select(*DRAW, "key").equals(native.select(*DRAW, "key")):
            raise ValueError("signed OOF control does not cover the same native drawings")
        offers = _offers(data, queries, inputs)
        rows, added = append_sparse(native, queries, offers)
        scored, fold_counts = _score(parent, stamp, native, rows, queries, control, inputs)
        candidates = _key_scores(scored)
        base = _key_scores(control.rename({"key": "metric_key"}))
        _, weights_path, baseline, _ = _bound_archive(data, inputs)
        weights = pl.read_parquet(weights_path)
        archived = _key_scores(pl.read_parquet(baseline, columns=[*KEY, "score"]))
        if not np.array_equal(query_outcomes(queries, archived)["rr"].to_numpy(), queries["incumbent_rr"].to_numpy()):
            raise ValueError("archived capped-prior shelf score tape changed")
        paired = paired_report(
            queries, candidates, {"native": base}, chemistry_weights=weights,
            board_class_mix=True, cohort="w1-disj", draws=5000,
        )
        ceiling, newly_reachable = _preserve_order_ceiling(queries, base, candidates, archived, weights)
        shelf = _read(inputs, data / CLEAN_ROOT / "shelf/manifest.json", SHELF_SHA)
        native_rr = query_outcomes(queries, base)
        candidate_rr = query_outcomes(queries, candidates)
        queries.select("qid", "fold_family").hstack(native_rr.select(
            pl.col("found").alias("control_found"), pl.col("rr").alias("control_rr"),
        )).hstack(candidate_rr.select(
            pl.col("found").alias("candidate_found"), pl.col("rr").alias("candidate_rr"),
        )).write_parquet(stage / "paired-rr.parquet")
        scored.write_parquet(stage / "candidate-drawings.parquet")
        result = {
            "format": FORMAT,
            "scope": "native W1 K128 plus independently issued clean K16 with missing candidate reader features",
            "release_qualification": False,
            "retraining": False,
            "cap": CAP,
            "reader_evidence": "null on appended rows",
            "duplicate_scope": "remove exact metric keys already in the native K128 slate",
            "queries": queries.height,
            "parent_drawings": native.height,
            "writer_offers": offers.height,
            "added_drawings": added,
            "original_full_shelf_novel_drawings": shelf["added"],
            "fold_queries": fold_counts,
            "paired": paired,
            "preserve_order_ceiling": {
                "qualifier": "set RR=1 for newly reachable truths, retain parent ranks, and omit new distractors",
                "newly_reachable_truths": newly_reachable,
                "paired": ceiling,
            },
            "inputs": inputs.digests,
            "source": receipt.file_digest(Path(__file__)),
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())},
            "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    metrics = ("native_mrr25", "candidate_mrr25", "native_delta_mrr25")
    print(json.dumps({
        group: {name: result["paired"][group]["metrics"][name] for name in metrics}
        for group in ("plain", "board_chemistry", "board_class_mix")
    }), flush=True)


if __name__ == "__main__":
    main()
