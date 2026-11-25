"""Build and rank bounded formula-complement offspring on the frozen C3 query bags."""

from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import morgan_cache, pack_morgan, tanimoto
from casmi.compile_cache import grant
from scripts.editsearch.c3_beam import (
    CANDIDATE_SCHEMA,
    _certify,
    _group,
    _init_worker,
    _observations,
    _parent_keys,
    _write,
)
from scripts.editsearch.c3_evolve_inputs import load_seed_pools
from scripts.editsearch.c3_evolve_iso import APPROVED
from scripts.editsearch.c3_inputs import PANELS, ROOT, _best_allowed
from scripts.editsearch.c3_read import KEY, QUERY, _calibrate, choose_rewrites

DIRECT = ("db", "writer", "writer_guided")
PHYSICAL = [*KEY, "smiles", "formula", "source", "depth"]
HEADS = ("spectral_judge", "writer_pmi", "fwd_ll")
BASE_SOURCE = ROOT / "data/tmp/c3_search_20261124/benchmark"
CUT_SHA = "a2cff5bf2f0d326c0e12e022c8b1a3215b8d3e7bb55b46d6581bb8cc89288169"
SWITCH_SHA = "3a622517522256b6a05ed14999a6fee80a138c83e2665636fcf3976e90de64ba"
WRITER_SHA = "ecceb49e549c16bc2f3dc5894e2f1a541a003efaf0cad7e6d8e019ee25751bea"


def _terminal(rows: pl.DataFrame, queries: pl.DataFrame) -> pl.DataFrame:
    target = queries.select(*QUERY, target="formula")
    return rows.join(target, on=QUERY, validate="m:1").filter(pl.col("formula") == pl.col("target")).drop("target")


def _signed_score(path: Path, inputs: Path, sha: str) -> dict:
    manifest = json.loads(path.with_suffix(".json").read_text())["inputs"]
    if manifest["queries"] != receipt.file_digest(inputs / "queries.parquet") or manifest["checkpoint"]["sha256"] != sha:
        raise ValueError(f"score uses different queries or checkpoint: {path}")
    return manifest


def _pointwise_score(path: Path, inputs: Path, sha: str, head: str, rounds: list[dict], reference: dict) -> None:
    stage = path.parent
    signed = _signed_score(path, inputs, sha)
    inverse = head == "joint_mean"
    source = "clean_z.parquet" if inverse else "new.parquet"
    prep = stage / ("inverse-pack" if inverse else "verifier") / "prepare.json"
    preparation = json.loads(prep.read_text())["inputs"]
    source_read = preparation["candidates"] if inverse else preparation["rounds"][0]
    sealed = json.loads((stage / "inputs.json").read_text())
    locked = sealed["config"]["outputs"][source]
    if (signed["preparation"] != receipt.file_digest(prep) or source_read != locked
            or receipt.file_digest(stage / source) != locked or sealed["inputs"]["round"] not in rounds
            or sealed["inputs"]["reference"] != reference):
        raise ValueError(f"pointwise score does not bind its sealed candidate stage: {path}")


def _archive_scores(src: Path, inputs: Path) -> dict[str, pl.DataFrame]:
    inv = []
    for name in ("base", "round1", "round2", "rewrite"):
        p = src / f"{name}_inv.parquet"
        _signed_score(p, inputs, SWITCH_SHA)
        inv.append(pl.read_parquet(p, columns=[*KEY, "joint_mean"]))
    scores = {"joint_mean": pl.concat(inv).unique(KEY, maintain_order=True)}
    for name, column, sha in (("forward", "fwd_ll", CUT_SHA), ("writer", "writer_pmi", WRITER_SHA)):
        path = src / f"{name}.parquet"
        _signed_score(path, inputs, sha)
        scores[column] = pl.read_parquet(path, columns=[*KEY, column])
    return scores


def _reference_rows(root: Path) -> pl.DataFrame:
    manifest = json.loads((root / "reference.json").read_text())["config"]
    for name, digest in manifest["outputs"].items():
        if receipt.file_digest(root / name) != digest:
            raise ValueError(f"changed frozen reference: {name}")
    return pl.read_parquet(root / "rows.parquet")


@contextmanager
def _sealed_directory(out: Path):
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as staging:
        work = Path(staging) / "payload"
        work.mkdir()
        yield work
        work.rename(out)


def reference(a) -> None:
    """Freeze the direct controls and the previous registered beam without using truth labels."""
    roots = load_seed_pools(a.inputs)
    seeds, queries = roots.seeds, roots.queries
    base = pl.read_parquet(a.archive / "base.parquet").select(PHYSICAL)
    guided = seeds.filter(source="writer_guided").select(*QUERY, ik14="mkey")
    anchor = seeds.filter(pl.col("source").is_in(DIRECT[:2])).select(*QUERY, ik14="mkey")
    anchors = anchor.unique().with_columns(anchor=pl.lit(True))
    direct = pl.concat([anchor, guided]).unique().with_columns(direct=pl.lit(True))
    rounds = [_terminal(pl.read_parquet(a.archive / f"round{i}.parquet").select(PHYSICAL), queries) for i in (1, 2)]
    rewrites = pl.read_parquet(a.archive / "rewrite.parquet").select(PHYSICAL)
    picked = choose_rewrites(rewrites, pl.read_parquet(a.archive / "writer.parquet"))
    rewrites = rewrites.join(picked, on=KEY, how="semi")
    incumbent = pl.concat([f.select(KEY) for f in (*rounds, rewrites)]).unique().with_columns(incumbent=pl.lit(True))
    table = pl.concat([base, *rounds, rewrites]).unique(KEY, maintain_order=True)
    for flag in (anchors, direct, incumbent):
        table = table.join(flag, on=KEY, how="left", validate="1:1")
    table = table.with_columns(pl.col("anchor", "direct", "incumbent").fill_null(False))
    if table.join(anchors, on=KEY, how="semi").height != anchors.height:
        raise ValueError("archived baseline lost a registered anchor")
    arch = _archive_scores(a.archive, a.inputs)
    base_scores = table.select(*KEY, "anchor", "direct")
    for score in arch.values():
        base_scores = base_scores.join(score, on=KEY, how="left", validate="1:1")
    old_heads = ("joint_mean", "writer_pmi", "fwd_ll")
    fixed = (_calibrate(base_scores.rename({"anchor": "base"}), old_heads)
             .filter(pl.col("base") & (pl.col("panel") == "np500") & pl.col("score").is_finite())
             .select(*KEY, "score").sort(*QUERY, "score", "ik14", descending=[False, False, True, False])
             .group_by(QUERY, maintain_order=True).head(32))
    files = [a.archive / f"{part}.parquet" for part in ("base", "round1", "round2", "rewrite", "forward", "writer",
                                                                  "base_inv", "round1_inv", "round2_inv", "rewrite_inv")]
    with _sealed_directory(a.out) as dest:
        _write(dest / "rows.parquet", table.sort(KEY))
        _write(dest / "old_scores.parquet", base_scores.select(*KEY, *old_heads))
        _write(dest / "iso_anchors.parquet", fixed)
        receipt.write(dest / "reference.json", receipt.receipt(
            {"archives": files, "queries": a.inputs / "queries.parquet", "seeds": a.inputs / "seeds.parquet"},
            {"outputs": {p.name: receipt.file_digest(p) for p in dest.glob("*.parquet")}, "rows": table.height}))


def _seed_parents(seeds: pl.DataFrame, cap: int) -> pl.DataFrame:
    """Use within-source rank for the donor prior, keeping the strongest rank for a shared exact key."""
    return (seeds.filter(pl.col("seed_ok") & (pl.col("rank") <= cap))
            .sort(*QUERY, "rank", "source", "mkey").unique([*QUERY, "mkey"], maintain_order=True)
            .select(*QUERY, "smiles", "mkey", "source", prior=1 / (1 + .15 * (pl.col("rank") - 1))))


def _diverse(fp: np.ndarray, n: int) -> list[int]:
    """Greedy top-score selection with a bounded dissimilarity bonus on the ordered shortlist."""
    n = min(n, len(fp))
    if not n:
        return []
    similarity = tanimoto(fp, fp)
    quality = np.linspace(1, 0, len(fp))
    closeness = np.zeros(len(fp))
    selected = []
    for _ in range(n):
        row = int(np.argmax(quality - .45 * closeness))
        selected.append(row)
        closeness = np.maximum(closeness, similarity[row])
        quality[row] = -np.inf
    return selected


def _elites(previous: pl.DataFrame, scores: pl.DataFrame, guard: pl.DataFrame, width: int) -> pl.DataFrame:
    ranked = (previous.join(scores.select(*KEY, "score"), on=KEY, validate="1:1")
              .filter(pl.col("score").is_finite()).sort(*QUERY, "score", "ik14",
                                                       descending=[False, False, True, False]))
    if ranked.is_empty():
        return pl.DataFrame(schema={**{c: ranked.schema[c] for c in [*QUERY, "smiles", "source"]},
                                    "mkey": pl.String, "prior": pl.Float64})
    short = pl.concat([_best_allowed(part, _parent_keys, 2 * width, guard["mkey"])
                       for part in ranked.partition_by("panel", maintain_order=True)])
    if short.is_empty():
        return short.select(*QUERY, "smiles", "mkey", "source", pl.lit(0., pl.Float64).alias("prior"))
    cache = morgan_cache()
    fp_rows = cache.rows(short["smiles"], workers=grant())
    bits, _, offsets = cache.arrays()
    fp = pack_morgan(bits, offsets, fp_rows)
    selected = []
    for part in short.with_row_index("_row").partition_by(QUERY, maintain_order=True):
        choose = _diverse(fp[part["_row"].to_numpy()], width)
        selected.append(part[choose].with_columns(prior=pl.Series(1 - .35 * np.asarray(choose) / max(len(part), 1))))
    return pl.concat(selected).select(*QUERY, "smiles", "mkey", "source", "prior")


def _proposal(task):
    from casmi.absent.evolve import propose as cross

    query, parents, seen, data, depth, limit, three_parent = task
    if len(parents) < 2 or not query["spectra"]:
        return [], usage.process()
    options = cross(parents, query["formula"], _observations(query, data), limit=limit,
                    three_parent=three_parent, seen=seen)
    return [{"panel": query["panel"], "qid": query["qid"], "formula": query["formula"],
             "smiles": row.smiles, "source": "evolve", "proxy": row.score, "depth": depth, "move": row.kind,
             "donor_keys": list(row.parents)}
            for row in options], usage.process()


def generate(a) -> None:
    """Issue a beam of exact-formula offspring and certify competition identity collisions."""
    from casmi.absent.evolve import Parent, prepare_parents

    pools = load_seed_pools(a.inputs)
    qs, seeds = pools.queries, pools.seeds
    if a.panel is not None:
        qs, seeds = qs.filter(panel=a.panel), seeds.filter(panel=a.panel)
    parents = _seed_parents(seeds, a.seed_cap if a.depth == 1 else max(4, a.seed_cap // 2))
    reference_path = a.reference / "rows.parquet"
    ref = _reference_rows(a.reference)
    if a.panel is not None:
        ref = ref.filter(panel=a.panel)
    direct = ref.filter("direct").select(*KEY, "smiles")
    seen = [direct]
    files = [reference_path, a.inputs / "queries.parquet", a.inputs / "guard_keys.parquet", a.inputs / "seeds.parquet"]
    workers = usage.Workers()
    with usage.Scope() as scope:
        if a.depth > 1:
            ranked = json.loads(a.scores.with_suffix(".json").read_text())
            if (ranked["inputs"]["rounds"] != [receipt.file_digest(p) for p in a.previous]
                    or ranked["inputs"]["reference"] != receipt.file_digest(a.reference / "reference.json")
                    or ranked["inputs"]["queries"] != receipt.file_digest(a.inputs / "queries.parquet")
                    or ranked["config"]["output"] != receipt.file_digest(a.scores)
                    or ranked["config"].get("panel") not in (None, a.panel)):
                raise ValueError("continuation scores do not bind the frozen earlier rounds")
            prev = pl.concat([pl.read_parquet(p) for p in a.previous])
            if a.panel is not None:
                prev = prev.filter(panel=a.panel)
            parents = pl.concat([_elites(prev, pl.read_parquet(a.scores), pools.guard_keys, a.elites), parents])
            parents = parents.unique([*QUERY, "mkey"], maintain_order=True)
            seen.append(prev.select(*KEY, "smiles"))
            files += [*a.previous, a.scores]
        drawings = pl.concat(seen)
        blocked = _group(drawings.select(*QUERY, "smiles"))
        packed = prepare_parents(parents["smiles"].to_list(), grant())
        by_q = {q: [Parent(row["smiles"], row["mkey"], row["prior"], packed[row["smiles"]])
                    for row in part if packed[row["smiles"]] is not None] for q, part in _group(parents).items()}
        tasks = ((row, by_q.get(q, []), {d["smiles"] for d in blocked.get(q, [])},
                  a.data, a.depth, a.cap, a.three_parent)
                 for q, row in zip(qs.select(QUERY).iter_rows(), qs.iter_rows(named=True), strict=True))
        out = []
        with mp.get_context("forkserver").Pool(grant(), initializer=_init_worker) as pool:
            for rows, work in pool.imap_unordered(_proposal, tasks, chunksize=1):
                out.extend(rows)
                workers.add(work)
        raw = pl.DataFrame(out, schema={**CANDIDATE_SCHEMA, "donor_keys": pl.List(pl.String)})
        if raw.height:
            raw = raw.sort(*QUERY, "proxy", "smiles", descending=[False, False, True, False])
        certified = _certify(raw, drawings, direct.clear(), grant()).sort(KEY)
        _write(a.out, certified)
    report = {"depth": a.depth, "nomination_cap": a.cap, "seed_cap": a.seed_cap, "elites": a.elites,
              "three_parent": a.three_parent, "panel": a.panel, "rows": certified.height,
              "output": receipt.file_digest(a.out), "workers": workers.report(),
              "scope": scope.report(), "seeds": pools.audit}
    receipt.write(a.out.with_suffix(".json"), receipt.receipt({"files": files}, report))
    print(json.dumps(report, default=str), flush=True)


def merge_round(a) -> None:
    """Join independently selected panels with identical cutoffs and parent references."""
    fields = ("depth", "nomination_cap", "seed_cap", "elites", "three_parent")
    panels, frames, manifests = set(), [], []
    fixed = None
    for path in a.parts:
        manifest = path.with_suffix(".json")
        saved = json.loads(manifest.read_text())
        conf, prior = saved["config"], saved["inputs"]["files"][:-1]
        panel = conf["panel"]
        binding = {name: conf[name] for name in fields}, prior
        if (panel not in PANELS or panel in panels or conf["depth"] < 2
                or conf["output"] != receipt.file_digest(path) or (fixed is not None and binding != fixed)):
            raise ValueError("round shards differ in panel, candidate bytes or registered inputs")
        frame = pl.read_parquet(path)
        if (frame.filter((pl.col("panel") != panel).fill_null(True)).height or frame.height != conf["rows"]
                or frame.select(KEY).is_duplicated().any()
                or frame.group_by(QUERY).len().filter(pl.col("len") > conf["nomination_cap"]).height):
            raise ValueError("round shard violates its sealed panel, identity or count bounds")
        panels.add(panel)
        frames.append(frame)
        manifests.append(manifest)
        fixed = binding
    if panels != set(PANELS):
        raise ValueError("round is missing a guarded panel")
    rows = pl.concat(frames).sort(KEY)
    _write(a.out, rows)
    receipt.write(a.out.with_suffix(".json"), receipt.receipt({"parts": a.parts, "manifests": manifests},
                  {**fixed[0], "rows": rows.height, "output": receipt.file_digest(a.out)}))


def _heads(table: pl.DataFrame, tables: list[pl.DataFrame]) -> pl.DataFrame:
    for scores in tables:
        table = table.join(scores, on=KEY, how="left", validate="1:1")
    table = table.with_columns(
        spectral_judge=pl.when(pl.col("panel") == "np500").then("iso").otherwise("joint_mean"),
        base=pl.col("anchor").fill_null(False))
    return _calibrate(table, HEADS, panel_fallback=True)


def _score_columns(a, table: pl.DataFrame) -> list[pl.DataFrame]:
    old = pl.read_parquet(a.reference / "old_scores.parquet")
    reference = receipt.file_digest(a.reference / "reference.json")
    rounds = []
    for path in a.rounds:
        digest = receipt.file_digest(path)
        rounds.append(digest)
        manifest = json.loads(path.with_suffix(".json").read_text())
        if "parts" in manifest.get("inputs", {}):
            if manifest["config"]["output"] != digest:
                raise ValueError(f"candidate round changed after its panel shards were merged: {path}")
            rounds.extend(manifest["inputs"]["parts"])
    values = []
    for name, paths, sha in (("joint_mean", a.inverse, SWITCH_SHA), ("writer_pmi", a.writer, WRITER_SHA),
                             ("fwd_ll", a.forward, CUT_SHA)):
        picked = old.select(*KEY, name)
        if paths:
            for path in paths:
                _pointwise_score(path, a.inputs, sha, name, rounds, reference)
            additions = [pl.read_parquet(p, columns=[*KEY, name]) for p in paths]
            picked = pl.concat([picked, *additions], how="vertical_relaxed").unique(KEY, maintain_order=True)
        values.append(picked)
    anchor_digest = receipt.file_digest(a.reference / "iso_anchors.parquet")
    for path in a.iso:
        saved = json.loads(path.with_suffix(".json").read_text())
        if (saved["config"]["panel"] != "np500" or saved["config"]["context"] != "fixed baseline anchors"
                or saved["config"]["anchor_source"] != anchor_digest
                or saved["inputs"]["scores"] != receipt.file_digest(path)
                or any(saved["inputs"][role]["sha256"] != sha for role, sha in APPROVED.items())):
            raise ValueError(f"score is outside the np500 frozen-context binding: {path}")
    iso = (pl.concat([pl.read_parquet(p, columns=[*KEY, "iso"]) for p in a.iso]).unique(KEY, maintain_order=True)
           if a.iso else table.select(KEY).clear().with_columns(iso=pl.lit(None, pl.Float64)))
    if iso.filter(pl.col("panel") != "np500").height:
        raise ValueError("IsoFormer scores are only eligible on np500")
    if table.filter(panel="np500").join(iso, on=KEY, how="anti").height:
        raise ValueError("missing fixed-context IsoFormer score rows for the np500 slate")
    return [*values, iso]


def build_slates(ref: pl.DataFrame, rounds: pl.DataFrame) -> pl.DataFrame:
    offspring = rounds.select(PHYSICAL).rename({"depth": "evolve_depth"})
    # The reference and treatment can emit the same drawing. Keep both arm memberships under one ID.
    return (pl.concat([ref.select(PHYSICAL), rounds.select(PHYSICAL)]).unique(KEY, maintain_order=True)
            .join(ref.select(*KEY, "anchor", "direct", "incumbent"), on=KEY, how="left", validate="1:1")
            .join(offspring.select(*KEY, "evolve_depth"), on=KEY, how="left", validate="1:1")
            .with_columns(pl.col("anchor", "direct", "incumbent").fill_null(False)))


def _shard_queries(rows: pl.DataFrame, queries: pl.DataFrame, shards: int) -> list[list[int]]:
    costs = (rows.group_by("qid").len().join(queries.select("qid", "spectra"), on="qid", validate="1:1")
             .select("qid", pairs=pl.col("len") * pl.col("spectra").list.len()).sort("pairs", "qid", descending=[True, False]))
    ready = [(0, shard) for shard in range(shards)]
    pieces = [[] for _ in ready]
    for qid, cost in costs.iter_rows():
        load, shard = heapq.heappop(ready)
        pieces[shard].append(qid)
        heapq.heappush(ready, (load + cost, shard))
    return pieces


def scoring_inputs(a) -> None:
    """Reuse pointwise scores on the prior physical slate. Bind IsoFormer's same context in every shard."""
    reference_path = a.reference / "reference.json"
    ref = _reference_rows(a.reference)
    query_path = a.inputs / "queries.parquet"
    sources = {"reference": reference_path, "queries": query_path, "round": a.round}
    if a.out.exists():
        saved = json.loads((a.out / "inputs.json").read_text())
        if (saved["inputs"] != {name: receipt.file_digest(path) for name, path in sources.items()}
                or saved["config"].get("incumbent", a.incumbent) != a.incumbent
                or saved["config"].get("pointwise_panel") != a.pointwise_panel
                or saved["config"].get("shards", a.shards) != a.shards):
            raise ValueError("scoring stage binds different inputs or sharding")
        for name, digest in saved["config"]["outputs"].items():
            if receipt.file_digest(a.out / name) != digest:
                raise ValueError(f"changed verifier input: {name}")
        return
    queries = pl.read_parquet(query_path)
    generated = _terminal(pl.read_parquet(a.round).select(PHYSICAL), queries)
    new = generated.join(ref.select(KEY), on=KEY, how="anti")
    if a.pointwise_panel is not None:
        new = new.filter(panel=a.pointwise_panel)
    anchors = pl.read_parquet(a.reference / "iso_anchors.parquet")
    np_reference = ref.filter(panel="np500").select(PHYSICAL)
    if not a.incumbent:
        np_reference = np_reference.join(anchors.select(KEY), on=KEY, how="semi")
    iso_rows = pl.concat([np_reference, generated.filter(panel="np500")]).unique(KEY, maintain_order=True).sort(KEY)
    if a.pointwise_panel == "clean_z":
        iso_rows = iso_rows.clear()
    parts = {}
    with _sealed_directory(a.out) as dest:
        _write(dest / "new.parquet", new)
        _write(dest / "clean_z.parquet", new.filter(panel="clean_z"))
        for i, qids in enumerate(_shard_queries(iso_rows, queries.filter(panel="np500"), a.shards)):
            if qids:
                path = dest / f"iso-{i}.parquet"
                frame = iso_rows.filter(pl.col("qid").is_in(qids))
                _write(path, frame)
                parts[path.name] = frame.height
        receipt.write(dest / "inputs.json", receipt.receipt(sources,
            {"iso_parts": parts, "pointwise_rows": new.height, "iso_rows": iso_rows.height,
             "shards": a.shards, "incumbent": a.incumbent, "pointwise_panel": a.pointwise_panel,
             "outputs": {p.name: receipt.file_digest(p) for p in dest.glob("*.parquet")}}))
    print({"iso_parts": parts, "pointwise_rows": new.height}, flush=True)


def score_union(a) -> None:
    """Join the frozen verifier heads in a common baseline gauge for each query."""
    ref = _reference_rows(a.reference)
    rounds = pl.concat([pl.read_parquet(path) for path in a.rounds])
    if a.panel is not None:
        ref, rounds = ref.filter(panel=a.panel), rounds.filter(panel=a.panel)
    table = build_slates(ref, rounds)
    verified = _heads(table, _score_columns(a, table))
    _write(a.out, verified.select(*PHYSICAL, "anchor", "direct", "incumbent", "evolve_depth", "score"))
    receipt.write(a.out.with_suffix(".json"), receipt.receipt(
        {"reference": a.reference / "reference.json", "rounds": a.rounds, "inverse": a.inverse,
         "guarded_forward": a.forward, "guarded_writer": a.writer, "np500_iso": a.iso,
         "queries": a.inputs / "queries.parquet"},
        {"head_names": HEADS, "rows": verified.height, "panel": a.panel, "output": receipt.file_digest(a.out)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    ref = sub.add_parser("reference")
    ref.set_defaults(run=reference)
    ref.add_argument("--inputs", required=True, type=Path)
    ref.add_argument("--archive", default=BASE_SOURCE, type=Path)
    gen = sub.add_parser("propose")
    gen.set_defaults(run=generate)
    gen.add_argument("--inputs", required=True, type=Path)
    gen.add_argument("--reference", required=True, type=Path)
    gen.add_argument("--data", default=ROOT / "data", type=Path)
    gen.add_argument("--depth", required=True, choices=(1, 2, 3, 4), type=int)
    gen.add_argument("--panel", choices=PANELS)
    gen.add_argument("--seed-cap", default=24, type=int)
    gen.add_argument("--cap", default=96, type=int)
    gen.add_argument("--elites", default=12, type=int)
    gen.add_argument("--no-three-parent", action="store_false", dest="three_parent")
    gen.add_argument("--previous", nargs="+", type=Path)
    gen.add_argument("--scores", type=Path)
    merge = sub.add_parser("merge-round")
    merge.set_defaults(run=merge_round)
    merge.add_argument("--parts", required=True, nargs=2, type=Path)
    pack = sub.add_parser("scoring-inputs")
    pack.set_defaults(run=scoring_inputs)
    pack.add_argument("--inputs", required=True, type=Path)
    pack.add_argument("--reference", required=True, type=Path)
    pack.add_argument("--pointwise-panel", choices=PANELS)
    pack.add_argument("--round", required=True, type=Path)
    pack.add_argument("--incumbent", action="store_true")
    pack.add_argument("--shards", default=4, type=int, choices=(1, 2, 3, 4))
    score = sub.add_parser("scores")
    score.set_defaults(run=score_union)
    score.add_argument("--inputs", required=True, type=Path)
    score.add_argument("--reference", required=True, type=Path)
    score.add_argument("--panel", choices=PANELS)
    score.add_argument("--rounds", required=True, nargs="+", type=Path)
    for name in ("inverse", "writer", "forward", "iso"):
        score.add_argument(f"--{name}", nargs="+", type=Path, default=[])
    for p in (ref, gen, merge, pack, score):
        p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.run is generate and (not 1 <= args.cap <= 128 or min(args.seed_cap, args.elites) < 1):
        parser.error("proposal cap must be in [1,128] and other widths must be positive")
    if args.run is generate and args.depth > 1 and not (args.previous and args.scores):
        parser.error("later rounds require the previous outputs and guarded scores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
