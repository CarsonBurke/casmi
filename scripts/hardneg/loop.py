"""Publish mined training candidates and feed newly scored search errors back into the judge.

The scored search pool may include alternatives outside every previous round. Training
bag IDs and their labels always come from the existing, split-checked registry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import hardneg
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg.binding import validate_producers

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "data/aligned/hardneg/v1"
DRAWING = ["bag_id", "metric_key", "smiles"]


def select_errors(
    bags: pl.DataFrame,
    pool: pl.DataFrame,
    scores: pl.DataFrame,
    *,
    judge: str,
    per_bag: int,
) -> tuple[pl.DataFrame, dict]:
    """Keep the best competing identities that the named judge ranks at least as high as the truth."""
    if not judge.strip() or per_bag < 1:
        raise ValueError("a judge identity and a positive per-bag limit are required")
    if pool.is_empty() or scores.is_empty():
        raise ValueError("empty candidate pool or judge read")
    identities = [name for name in ("model_id", "checkpoint") if name in scores.columns]
    if not identities:
        raise ValueError("score rows must name the model_id or checkpoint that produced them")
    if any(not scores[name].eq(judge).fill_null(False).all() for name in identities):
        raise ValueError("score table contains a different judge")
    shape = pl.Schema(
        {"candidate_formula": pl.String, "native_hypothesis_formula": pl.String, "graph_sid": pl.UInt64}
    )
    pool = pool.select(
        *DRAWING,
        *[
            pl.col(k).cast(t) if k in pool.columns else pl.lit(None, dtype=t).alias(k)
            for k, t in shape.items()
        ],
    ).unique()
    measured = scores.select(*DRAWING, pl.col("score").cast(pl.Float64))
    if measured.select(pl.struct(DRAWING).n_unique()).item() != measured.height:
        raise ValueError("duplicate score for a physical candidate in a training bag")
    if not measured["score"].is_finite().fill_null(False).all():
        raise ValueError("every candidate in the scored search pool must have a finite judge score")
    rows = pool.join(measured, on=DRAWING, how="inner", validate="1:1")
    if rows.height != pool.height or rows.height != measured.height:
        raise ValueError("the scored drawings do not cover the declared candidate pool exactly")
    rows = rows.join(bags.select("bag_id", "truth_key"), on="bag_id", how="left", validate="m:1")
    if rows["truth_key"].null_count():
        raise ValueError("a scored candidate references an unknown training bag")
    # Distinct drawings can be aliases. The best actual score for the competition
    # identity wins, including when several drawings realize the true identity.
    ordered = rows.sort(["bag_id", "score", "metric_key", "smiles"], descending=[False, True, False, False])
    identities = ordered.unique(["bag_id", "metric_key"], keep="first", maintain_order=True)
    positives = identities.filter(pl.col("metric_key") == pl.col("truth_key")).select(
        "bag_id", positive_score="score"
    )
    active_bags = identities["bag_id"].n_unique()
    if positives.height != active_bags:
        raise ValueError("every scored bag needs a truth anchor to establish a judge error")
    rivals = (
        identities.filter(pl.col("metric_key") != pl.col("truth_key"))
        .join(positives, on="bag_id", validate="m:1", maintain_order="left")
        .with_columns(score_margin=pl.col("score") - pl.col("positive_score"))
        .filter(pl.col("score_margin") >= 0)
        .with_columns(rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("bag_id"))
    )
    selected = (
        rivals.filter(pl.col("rank") <= per_bag)
        .with_columns(source=pl.lit("judge_search"), producer=pl.lit(judge))
        .select(*hardneg.NEGATIVE_SCHEMA)
    )
    return selected, {
        "scored_bags": active_bags,
        "scored_drawings": rows.height,
        "candidate_identities": identities.height,
        "rivals_at_or_above_truth": rivals.height,
        "bags_with_errors": rivals["bag_id"].n_unique(),
        "selected": selected.height,
    }


def bootstrap(args):
    paths = [args.bags, *args.observations, *args.binding, args.excluded_keys, args.excluded_spectra]

    def signatures():
        return [(s.st_ino, s.st_size, s.st_ctime_ns) for s in (p.stat() for p in paths)]

    before = signatures()
    sources = validate_producers(
        args.bags, args.observations, args.binding, args.excluded_keys, args.excluded_spectra
    )
    bags = pl.read_parquet(args.bags)
    observations = pl.concat([pl.read_parquet(path) for path in args.observations], how="diagonal_relaxed")
    inputs = {
        "action": "bootstrap",
        "bags": file_digest(args.bags),
        "observations": [file_digest(p) for p in args.observations],
        "producers": sources,
    }
    keys = pl.read_parquet(args.excluded_keys)["metric_key"]
    spectra = pl.read_parquet(args.excluded_spectra)["spectrum_row"]
    if before != signatures():
        raise ValueError("producer artifacts changed while loading round zero")
    return hardneg.publish_round(
        args.store,
        0,
        bags,
        observations,
        excluded_keys=keys,
        excluded_spectra=spectra,
        inputs=inputs,
    )


def score_binding(
    *, store: Path, trained_through: int, judge: str, model: Path, pool: Path, scores: Path
) -> dict:
    """The scoring producer records this receipt after flushing its frozen weights and both output files."""
    return {
        "format": "casmi.hardneg.scored_pool.v1",
        "judge": judge,
        "trained_through": trained_through,
        "parent_round": file_digest(store / "rounds" / f"{trained_through:08d}" / "manifest.json"),
        "model": file_digest(model),
        "search_pool": file_digest(pool),
        "scores": file_digest(scores),
    }


def proposal_binding(
    *, store: Path, based_on: int, producer: str, model: Path, proposals: Path, source: str
) -> dict:
    """Bind a new writer/search batch to its generator and the roster that supplied its training bags."""
    if source not in {"own_write", "search_pool", "formula_isomer"} or not producer.strip() or based_on < 0:
        raise ValueError(
            "expected a writer, retrieval search, or formula-isomer producer on a published round"
        )
    return {
        "format": "casmi.hardneg.proposals.v1",
        "source": source,
        "producer": producer,
        "based_on": based_on,
        "parent_round": file_digest(store / "rounds" / f"{based_on:08d}" / "manifest.json"),
        "producer_artifact": file_digest(model),
        "observations": file_digest(proposals),
    }


def propose(args):
    if not 0 <= args.based_on < args.iteration:
        raise ValueError("proposals must follow their source roster")
    bound = proposal_binding(
        store=args.store,
        based_on=args.based_on,
        producer=args.producer,
        model=args.artifact,
        proposals=args.proposals,
        source=args.source,
    )
    if json.loads(args.binding.read_text()) != bound:
        raise ValueError("new proposals do not match their producer receipt")
    found = pl.read_parquet(args.proposals)
    if (
        found.is_empty()
        or found.filter(
            (~pl.col("source").eq(args.source) | ~pl.col("producer").eq(args.producer)).fill_null(True)
        ).height
    ):
        raise ValueError("proposal rows must name the bound source and producer")
    owners = found["bag_id"].unique().to_list()
    bags = hardneg.training_bags(
        args.store, iterations=list(range(args.based_on + 1)), bag_ids=owners
    ).collect()
    if bags.height != len(owners):
        raise ValueError("new proposals refer to a bag outside the source training roster")
    keys, spectra = hardneg.training_exclusions(args.store)
    return hardneg.publish_round(
        args.store,
        args.iteration,
        bags,
        found,
        excluded_keys=keys,
        excluded_spectra=spectra,
        inputs=bound | {"action": "new_proposals", "binding": file_digest(args.binding)},
    )


def refresh(args):
    if args.iteration <= 0 or not 0 <= args.trained_through < args.iteration:
        raise ValueError("a refresh must follow its judge's training snapshot")
    bound = score_binding(
        store=args.store,
        trained_through=args.trained_through,
        judge=args.judge,
        model=args.model,
        pool=args.pool,
        scores=args.scores,
    )
    if json.loads(args.score_binding.read_text()) != bound:
        raise ValueError(
            "frozen model, scored search pool or training snapshot differs from its producer receipt"
        )
    previous = list(range(args.trained_through + 1))
    bags = hardneg.training_bags(args.store, iterations=previous).collect()
    pool = pl.read_parquet(args.pool)
    scores = pl.read_parquet(args.scores)
    found, audit = select_errors(bags, pool, scores, judge=args.judge, per_bag=args.per_bag)
    used_bags = pool.select("bag_id").unique()
    impacted = bags.join(used_bags, on="bag_id", how="semi")
    # This is an observation of an actual judge error even when an earlier model
    # nominated the same key; the training projection keeps one identity per list.
    prior = hardneg.training_pairs(args.store, iterations=previous, bag_ids=used_bags["bag_id"].to_list())
    already = prior.filter(~pl.col("is_true")).select("bag_id", "metric_key")
    audit["selected_outside_training_roster"] = (
        found.lazy().join(already, on=["bag_id", "metric_key"], how="anti").select(pl.len()).collect().item()
    )
    keys, spectra = hardneg.training_exclusions(args.store)
    inputs = bound | {
        "action": "judge_feedback",
        "binding": file_digest(args.score_binding),
        "per_bag": args.per_bag,
        "selection": audit,
    }
    return hardneg.publish_round(
        args.store,
        args.iteration,
        impacted,
        found,
        excluded_keys=keys,
        excluded_spectra=spectra,
        inputs=inputs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    commands = parser.add_subparsers(required=True)
    init = commands.add_parser(
        "bootstrap", help="publish actual measured training bags and initial negatives"
    )
    init.add_argument("--bags", required=True, type=Path)
    init.add_argument("--observations", required=True, type=Path, nargs="+")
    init.add_argument("--binding", required=True, type=Path, nargs="+")
    init.add_argument("--excluded-keys", required=True, type=Path)
    init.add_argument("--excluded-spectra", required=True, type=Path)
    init.set_defaults(run=bootstrap)
    add = commands.add_parser("propose", help="add a new batch of real writes or retrieved alternatives")
    add.add_argument("--iteration", required=True, type=int)
    add.add_argument("--based-on", required=True, type=int)
    add.add_argument("--producer", required=True)
    add.add_argument("--source", required=True, choices=["own_write", "search_pool", "formula_isomer"])
    add.add_argument(
        "--artifact", required=True, type=Path, help="exact generator checkpoint or search index receipt"
    )
    add.add_argument("--proposals", required=True, type=Path)
    add.add_argument("--binding", required=True, type=Path, help="content receipt written by the proposer")
    add.set_defaults(run=propose)
    step = commands.add_parser(
        "refresh", help="publish new errors mined by a frozen judge from a scored search pool"
    )
    step.add_argument("--iteration", required=True, type=int)
    step.add_argument("--trained-through", required=True, type=int)
    step.add_argument("--judge", required=True)
    step.add_argument("--model", required=True, type=Path)
    step.add_argument("--pool", required=True, type=Path)
    step.add_argument("--scores", required=True, type=Path)
    step.add_argument(
        "--score-binding", required=True, type=Path, help="content receipt made by the scoring producer"
    )
    step.add_argument("--per-bag", type=int, default=8)
    step.set_defaults(run=refresh)
    args = parser.parse_args()
    with Scope(interval=0.05) as scope:
        receipt = args.run(args)
    print(json.dumps({"receipt": receipt, "usage": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
