"""Bounded edits from native candidates, routed by an external independent judge."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import polars as pl
from rdkit import RDLogger

from casmi.cache import CACHE, cached_values, locked
from casmi.eval.candidates import metric_keys
from casmi.generate.cuts import couple
from casmi.generate.products import Generator, SeedGraphs
from casmi.generate.reach import seed_graphs
from casmi.usage import Scope, process
from scripts.denovo.writer_benchmark import ORDER, PANEL, TRUTH

ROWS = Path("eval_lists/v1/rows.parquet")
GRAPHS = Path("decoys/reach/splits/graphs")
TABLES = Path("tmp/reach_20261111/generator")
WIDTH = 16
DRAWINGS = 24
EXCHANGES = 768
KEY = ["qid", "metric_key"]
DRAWING = ["qid", "drawing"]
CANDIDATE = {
    "qid": pl.UInt32, "formula": pl.String, "metric_key": pl.String, "smiles": pl.String,
    "drawing": pl.String, "parent_key": pl.String, "parent_drawing": pl.String,
    "depth": pl.UInt8, "rate": pl.Float64, "proposal_order": pl.UInt16,
}


def drawing_id(smiles):
    return sha256(smiles.encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def bind(data, n):
    ids = pl.read_parquet(data / PANEL, columns=["qid"])
    if ids.height != 2750 or ids["qid"].n_unique() != ids.height:
        raise ValueError("Unexpected signed native panel roster")
    if not 0 < n <= ids.height:
        raise ValueError("Invalid query count for the frozen panel")
    picked = sorted(ids["qid"], key=lambda q: sha256(f"edit-search-v1:{q}".encode()).digest())[:n]
    return bind_queries(data, picked)


def bind_queries(data, picked):
    """Replay D14's blind formula, stock and parent selection on a fixed dev roster."""
    n = len(picked)
    queries = pl.read_parquet(data / TRUTH, columns=["qid", "w1_formula", "spectra", "q_spectra"]).filter(
        pl.col("qid").is_in(picked),
    ).rename({"w1_formula": "formula"}).sort("qid")
    order = pl.scan_parquet(data / ORDER).filter(pl.col("qid").is_in(picked)).collect()
    if queries.height != n or order.select(KEY).n_unique() != order.height:
        raise ValueError("Invalid frozen query or release order binding")
    join = ["qid", "ik14", "source", "metric_key"]
    matched = (
        pl.scan_parquet(data / ROWS).select(*join, "issued_sid", "issued_smiles", "formula", "in_library")
        .join(order.lazy(), on=join, how="inner")
        .join(queries.lazy(), on=["qid", "formula"], how="semi").collect(engine="streaming")
    )
    if matched.select(join).n_unique() != matched.height or matched.filter(
        pl.col("issued_smiles").is_null() | pl.col("issued_sid").is_null(),
    ).height:
        raise ValueError("Ambiguous or missing physical release drawing")
    ranked = matched.sort("qid", "old_rank").with_columns(
        source_rank=pl.col("old_rank").cum_count().over("qid", "source"),
        anchor_rank=pl.col("old_rank").cum_count().over("qid"),
    )
    # Reserve space for writer parents even when the release head is all catalogue.
    parents = pl.col("source_rank") <= 4
    anchors = ranked.filter(parents | (pl.col("anchor_rank") <= WIDTH)).with_columns(
        parent=parents,
        smiles=pl.col("issued_smiles"),
    ).with_columns(
        reserve=(~pl.col("parent")).cast(pl.UInt8),
    ).sort("qid", "reserve", "old_rank").group_by("qid", maintain_order=True).head(WIDTH)
    anchors = anchors.with_columns(
        drawing=pl.Series([drawing_id(s) for s in anchors["smiles"]], dtype=pl.String),
    ).select("qid", "formula", "metric_key", "smiles", "drawing", "issued_sid", "old_rank", "parent", "in_library")
    return queries, order, anchors


def make_drawings(operations):
    return [(couple(core, (sub,)),) for core, sub in map(json.loads, operations)]


def shortlist(rows, blocked, width=WIDTH):
    """One deterministic physical representative for each novel competition key."""
    return (
        rows.filter(pl.col("metric_key").is_not_null())
        .join(blocked.select(KEY), on=KEY, how="anti")
        .sort("qid", "proposal_order").unique(KEY, keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True).head(width)
        .select(list(CANDIDATE))
    )


class EditProposer:
    def __init__(self, data, out, parents, seed_stage):
        self.generator = Generator.load(data / TABLES)
        self.graphs = SeedGraphs(data / GRAPHS)
        self.cache = data / "cache" / CACHE.name / "judge_edit_drawings"
        smiles = parents["smiles"].unique().to_list()
        indices = {s: self.graphs.find(s) for s in smiles}
        missing = sorted(s for s, at in indices.items() if at < 0)
        self.seeds = {s: self.graphs.seed(at) for s, at in indices.items() if at >= 0}
        if missing:
            identity = sha256(json.dumps(missing).encode()).hexdigest()
            supplement = out / seed_stage / identity
            with locked(supplement / "lock"):
                if not (supplement / "structures.arrow").exists():
                    seed_graphs(supplement, missing)
            extra = SeedGraphs(supplement)
            self.seeds.update({s: extra.seed(extra.find(s)) for s in missing})
        self.missing_seeds = len(missing)

    def expand(self, parents, blocked, depth, *, width=WIDTH, drawings=DRAWINGS, exchanges=EXCHANGES, key_workers=0):
        rows = []
        counters = dict(exchange_menu=0, construction_checks=0, fallback_products=0, shortlisted_drawings=0,
                        missing_seed_graphs=self.missing_seeds, seed_queries=0)
        for (qid, formula), group in parents.group_by("qid", "formula", maintain_order=True):
            seeds = [self.seeds[row] for row in group["smiles"]]
            if not any(s is not None for s in seeds):
                continue
            counters["seed_queries"] += 1
            products = self.generator.products(seeds, formula, drawings, exchanges=exchanges,
                                               library=group["in_library"].fill_null(False).to_list())
            counters["exchange_menu"] += products.menu
            counters["construction_checks"] += products.examined
            counters["fallback_products"] += products.rdkit
            for order, product in enumerate(products):
                rows.append((qid, formula, group["metric_key"][product.seed], group["drawing"][product.seed],
                             depth, product.rate, order, json.dumps([product.core, product.sub])))
        counters["shortlisted_drawings"] = len(rows)
        if not rows:
            return pl.DataFrame(schema=CANDIDATE), counters
        schema = {k: CANDIDATE[k] for k in ("qid", "formula", "parent_key", "parent_drawing", "depth",
                                             "rate", "proposal_order")}
        edits = pl.DataFrame(rows, schema={**schema, "operation": pl.String}, orient="row")
        drawings = cached_values(self.cache, edits["operation"].to_list(), make_drawings,
                                 {"smiles": pl.String}, workers=0, key="operation").drop_nulls("smiles")
        ids = metric_keys(drawings["smiles"].unique().to_list(), workers=key_workers).rename({"key": "metric_key"})
        ids = ids.with_columns(drawing=pl.Series([drawing_id(s) for s in ids["smiles"]], dtype=pl.String))
        parsed = edits.join(drawings, on="operation", validate="m:1").join(ids, on="smiles", validate="m:1")
        return shortlist(parsed, blocked, width=width), counters


def request(anchors, candidates):
    columns = ["qid", "formula", "metric_key", "smiles", "drawing", "issued_sid"]
    rows = pl.concat([
        anchors.select(columns).with_columns(anchor=pl.lit(True)),
        candidates.with_columns(issued_sid=pl.lit(None, dtype=anchors.schema["issued_sid"]))
        .select(columns).with_columns(anchor=pl.lit(False)),
    ]).sort(DRAWING)
    if rows.select(DRAWING).n_unique() != rows.height:
        raise ValueError("Judge request contains duplicate physical query/drawing pairs")
    return rows


def frontier(requested, scores):
    """Use each judge member's fraction of fixed native anchors beaten."""
    schema = {"qid", "drawing", "member", "score"}
    if set(scores.columns) != schema or not scores.height:
        raise ValueError("Expected physical scores from at least one judge member")
    if scores.null_count().row(0) != (0,) * 4 or not scores["score"].is_finite().all():
        raise ValueError("Incomplete judge score grid")
    if scores.select(*DRAWING, "member").n_unique() != scores.height:
        raise ValueError("Duplicate judge score for a physical row and member")
    grid = requested.join(scores, on=DRAWING, how="inner", validate="1:m")
    if grid.height != requested.height * scores["member"].n_unique() or grid.height != scores.height:
        raise ValueError("Scores must cover exactly the frozen physical rows for every judge member")
    anchors = grid.filter("anchor").select("qid", "member", reference=pl.col("score"))
    proposals = grid.filter(~pl.col("anchor"))
    if proposals.join(anchors, on=["qid", "member"], how="anti").height:
        raise ValueError("Every proposal needs a fixed native anchor slate")
    return (
        proposals.join(anchors, on=["qid", "member"], how="inner")
        .with_columns(beat=(pl.col("score") > pl.col("reference")).cast(pl.Float64)
                      + .5 * (pl.col("score") == pl.col("reference")).cast(pl.Float64))
        .group_by(*DRAWING, "member").agg(pl.col("beat").mean())
        .group_by(DRAWING).agg(mean=pl.col("beat").mean(), spread=pl.col("beat").std(ddof=0))
        .with_columns(robust=pl.col("mean") - .5 * pl.col("spread"))
        .sort(["qid", "robust", "mean", "drawing"], descending=[False, True, True, False])
    )


def next_parents(candidates, rankings=None):
    cols = ["qid", "formula", "metric_key", "smiles", "drawing"]
    if rankings is None:
        ordered = candidates.sort("qid", "proposal_order")
    else:
        ordered = rankings.join(candidates, on=DRAWING, validate="1:1", maintain_order="left")
    return ordered.group_by("qid", maintain_order=True).head(2).select(cols).with_columns(in_library=pl.lit(False))


def prepare(data, out, n):
    start = perf_counter()
    queries, order, anchors = bind(data, n)
    binding = perf_counter() - start
    parents = anchors.filter("parent")
    proposer = EditProposer(data, out, parents, "initial_graphs")
    loaded = perf_counter() - start - binding
    candidates, counts = proposer.expand(parents, order, 1)
    order.write_parquet(out / "release_order.parquet")
    queries.write_parquet(out / "queries.parquet")
    anchors.write_parquet(out / "anchors.parquet")
    candidates.write_parquet(out / "wave1.parquet")
    request(anchors, candidates).write_parquet(out / "judge_wave1.parquet")
    return {
        "inputs": {name: file_hash(out / name) for name in (
            "release_order.parquet", "queries.parquet", "anchors.parquet", "wave1.parquet", "judge_wave1.parquet",
        )},
        **counts, "queries": queries.height, "anchors": anchors.height, "parents": parents.height,
        "candidates": candidates.height, "candidate_queries": candidates["qid"].n_unique(),
        "judge_request_sha256": file_hash(out / "judge_wave1.parquet"),
        "binding_wall_s": binding, "load_and_seed_wall_s": loaded, "wall_s": perf_counter() - start,
    }


def read_scores(out, stage, request_name, score_path, provenance_path):
    receipt = json.loads((out / f"{stage}.json").read_text())
    for name, digest in receipt["inputs"].items():
        if file_hash(out / name) != digest:
            raise ValueError(f"Changed frozen search artifact {name}")
    manifest = json.loads(provenance_path.read_text())
    if (manifest["request_sha256"] != file_hash(out / request_name)
            or manifest["queries_sha256"] != file_hash(out / "queries.parquet")
            or manifest["scores_sha256"] != file_hash(score_path)
            or manifest["writer_independent"] is not True):
        raise ValueError("Expected independent judge provenance for these exact drawings and acquisitions")
    scores = pl.read_parquet(score_path)
    owners = manifest["checkpoints"]
    if set(scores["member"]) != set(owners):
        raise ValueError("Score members must match their checkpoint receipts")
    exposure_file = provenance_path.parent / manifest["exposure"]["file"]
    if file_hash(exposure_file) != manifest["exposure"]["sha256"]:
        raise ValueError("Changed out-of-fit assignments")
    exposure = pl.read_parquet(exposure_file).select("qid", "member", "checkpoint", "out_of_fit")
    unique = exposure.select("qid", "member")
    requests = pl.read_parquet(out / request_name)
    wanted = requests.select("qid").unique().join(scores.select("member").unique(), how="cross")
    if (unique.n_unique() != exposure.height or exposure.height != wanted.height
            or unique.join(wanted, on=["qid", "member"], how="anti").height
            or not exposure["out_of_fit"].fill_null(False).all()):
        raise ValueError("Every scored query/member needs an audited out-of-fit assignment")
    checkpoint_paths = {}
    for member, paths in owners.items():
        for digest, path in paths.items():
            path = provenance_path.parent / path
            if digest in checkpoint_paths and checkpoint_paths[digest][0] != member:
                raise ValueError("Judge members cannot share a checkpoint")
            if file_hash(path) != digest:
                raise ValueError("Judge checkpoint changed")
            checkpoint_paths[digest] = (member, path)
    if any(checkpoint_paths.get(row["checkpoint"], (None,))[0] != row["member"]
           for row in exposure.iter_rows(named=True)):
        raise ValueError("Exposure assignments do not cite the declared member checkpoint")
    return requests, scores


def advance(data, out, score_path, provenance_path):
    requested, scores = read_scores(out, "prepare", "judge_wave1.parquet", score_path, provenance_path)
    wave1 = pl.read_parquet(out / "wave1.parquet")
    anchors = pl.read_parquet(out / "anchors.parquet")
    rankings = frontier(requested, scores)
    arms = {"rate": next_parents(wave1), "judge": next_parents(wave1, rankings)}
    proposer = EditProposer(data, out, pl.concat(list(arms.values())), "continuation_graphs")
    blocked = pl.concat([pl.read_parquet(out / "release_order.parquet").select(KEY), wave1.select(KEY)])
    counts = {}
    combined = []
    for arm, parents in arms.items():
        candidates, counters = proposer.expand(parents, blocked, 2)
        counts[arm] = {**counters, "parents": parents.height, "candidates": candidates.height}
        combined.append(candidates)
        candidates.write_parquet(out / f"wave2_{arm}.parquet")
    # Score on one shared union to keep context identical across the two arms.
    wave2 = pl.concat(combined).unique(DRAWING, maintain_order=True)
    full = pl.concat([wave1, wave2]).unique(DRAWING, maintain_order=True)
    request(anchors, full).write_parquet(out / "judge_union.parquet")
    return {"arms": counts, "inputs": {name: file_hash(out / name) for name in (
        "queries.parquet", "wave1.parquet", "wave2_rate.parquet", "wave2_judge.parquet", "judge_union.parquet",
    )}}


def rank(out, score_path, provenance_path):
    requested, scores = read_scores(out, "advance", "judge_union.parquet", score_path, provenance_path)
    verified = frontier(requested, scores)
    wave1 = pl.read_parquet(out / "wave1.parquet")
    counts = {}
    for arm in ("rate", "judge"):
        candidates = pl.concat([wave1, pl.read_parquet(out / f"wave2_{arm}.parquet")])
        order = verified.join(candidates, on=DRAWING, how="inner", validate="1:1", maintain_order="left")
        if order.height != candidates.height:
            raise ValueError("Incomplete verification of an arm's candidate drawings")
        order.write_parquet(out / f"verified_{arm}.parquet")
        counts[arm] = order.height
    return {"verified_candidates": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "advance", "rank"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    with Scope() as usage:
        if args.mode == "prepare":
            result = prepare(args.data, args.out, args.queries)
        else:
            if args.scores is None or args.provenance is None:
                parser.error("judge-scored stages require --scores and --provenance")
            result = (advance(args.data, args.out, args.scores, args.provenance) if args.mode == "advance"
                      else rank(args.out, args.scores, args.provenance))
    result.update(usage=usage.report(), process=process())
    (args.out / f"{args.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
