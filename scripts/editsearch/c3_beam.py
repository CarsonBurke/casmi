"""Staged C3 edit search. Alternate CPU propose/prepare and GPU inverse scoring, then evaluate the frozen union."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES, ELEMENTS, hill, key_duplicates, keys_sharing, metric_keys
from casmi.compile_cache import grant
from casmi.generate.delta import counts, formula_delta, graph_counts
from casmi.generate.edit_beam import graph_refs, masked_neighbours, neighbours, parent_graph, shift_sites
from casmi.generate.switch import to_smiles
from scripts.editsearch.c3_inputs import PANELS, ROOT, _best_allowed, paths, spectra_path

BASELINE = ("db", "writer")
GUIDED = "writer_guided"
ANALOGS = ("analog_any", "analog_delta")
CANDIDATE_SCHEMA = {
    "panel": pl.String, "qid": pl.Int64, "smiles": pl.String, "formula": pl.String,
    "source": pl.String, "depth": pl.Int64, "proxy": pl.Float64, "move": pl.String,
}


@cache
def _stores(data: Path, panel: str):
    from casmi.data.library import reference_store
    from casmi.spectra import SpectrumStore

    p = paths(data)
    return SpectrumStore(spectra_path(p, panel)), reference_store(p.library)


def _sites(row: dict, query: dict, graph, data: Path) -> np.ndarray:
    if row["source"] not in ANALOGS or row["query_row"] is None or row["lib_row"] is None:
        return np.zeros(0)
    from casmi.analogs import TOL_DA, _clean

    qstore, donors = _stores(data, query["panel"])
    qi, di = int(row["query_row"]), int(row["lib_row"])
    qprec, dprec = qstore.precursor_mz[qi], donors.precursor_mz[di]
    delta = float(np.asarray(formula_delta(row["formula"], query["formula"])) @ ELEMENT_MASSES)
    if abs(qprec - dprec - delta) > TOL_DA:
        return np.zeros(0)
    qa, da = qstore.meta["adduct"][qi], donors.meta["adduct"][di]
    if qa is None or da is None:
        return np.zeros(0)
    return shift_sites(graph, _clean(*qstore.peaks(qi), qprec), _clean(*donors.peaks(di), dprec), qprec, delta, qa, da)


def _observations(query: dict, data: Path) -> list[tuple[str, np.ndarray]]:
    from casmi.analogs import _clean

    store, _ = _stores(data, query["panel"])
    return [(name, _clean(*store.peaks(row), store.precursor_mz[row]))
            for row in query["spectra"] if (name := store.meta["adduct"][row]) is not None]


def _from_graph(query, proposal, source: str, depth: int) -> dict | None:
    smiles = to_smiles(proposal.graph)
    if smiles is None:
        return None
    formula = hill(dict(zip(ELEMENTS, graph_counts(proposal.graph), strict=True)))
    return {"panel": query["panel"], "qid": query["qid"], "smiles": smiles, "formula": formula,
            "source": source, "depth": depth, "proxy": proposal.proxy, "move": proposal.move}


def _propose(task: tuple) -> tuple[list[dict], dict]:
    query, parents, references, forbidden_drawings, data, depth, rounds, child_cap, slate, localize, rewrite = task
    target = counts(query["formula"])
    refs = graph_refs(references)
    observations = _observations(query, data) if rewrite else []
    lanes = []
    for parent in parents:
        graph = parent_graph(parent["smiles"])
        if graph is None or len(graph) > 96:
            continue
        if rewrite:
            if graph_counts(graph) != target:
                continue
            options = list(masked_neighbours(graph, observations, child_cap))
            lanes.append(("rewrite", options))
        else:
            sites = _sites(parent, query, graph, data) if localize else np.zeros(0)
            options = list(neighbours(graph, target, rounds - depth + 1, refs, sites, child_cap))
            lanes.append((parent["source"], options))
    # Spend nominations across parents in seed order before returning to any parent. Two
    # interchangeable parents or products do not receive extra slots.
    rows = []
    seen = set(forbidden_drawings)
    for i in range(child_cap):
        for source, options in lanes:
            if i < len(options):
                row = _from_graph(query, options[i], source, depth)
                if row is not None and row["smiles"] not in seen:
                    seen.add(row["smiles"])
                    rows.append(row)
                    if len(rows) == slate:
                        return rows, usage.process()
    return rows, usage.process()


def _init_worker() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _group(frame: pl.DataFrame) -> dict:
    return {key: sub.to_dicts() for key, sub in frame.partition_by("panel", "qid", as_dict=True).items()}


def _initial_parents(seeds: pl.DataFrame, cap: int) -> pl.DataFrame:
    return (seeds.filter(pl.col("seed_ok") & (pl.col("rank") <= cap) & (pl.col("source") != GUIDED))
            .sort("panel", "qid", "rank", "source")
            .unique(["panel", "qid", "mkey"], keep="first", maintain_order=True))


def _top_parents(previous: pl.DataFrame, score: pl.DataFrame, width: int, guard: pl.DataFrame,
                 queries: pl.DataFrame) -> pl.DataFrame:
    targets = queries.select("panel", "qid", target="formula")
    ranked = (previous.join(score, on=["panel", "qid", "ik14"], validate="1:1")
              .join(targets, on=["panel", "qid"], validate="m:1")
              .with_columns(terminal=pl.col("formula") == pl.col("target"))
              .with_columns(beam_score=pl.when("terminal").then("joint_mean").otherwise("inv_mean"))
              .filter(pl.col("beam_score").is_finite())
              .sort(["panel", "qid", "beam_score", "ik14"], descending=[False, False, True, False]))
    # The cross-head annotates peaks under the candidate formula. It is not comparable when
    # some states still have to close an elemental gap. Hold a small separate frontier for them.
    selections = []
    for panel in ranked["panel"].unique().sort():
        rows = ranked.filter(pl.col("panel") == panel).rename({"beam_score": "score"})
        cut = []
        for terminal, n in ((False, max(1, width // 4)), (True, width)):
            sub = rows.filter(pl.col("terminal") == terminal)
            if len(sub):
                cut.append(_best_allowed(sub, _parent_keys, n, guard["mkey"]))
        if cut:
            selections.append(pl.concat(cut).group_by("panel", "qid", maintain_order=True).head(width))
    kept = pl.concat(selections) if selections else ranked.clear()
    return kept.with_columns(lib_row=pl.lit(None, pl.Int64), query_row=pl.lit(None, pl.Int64))


def _parent_keys(batch: pl.DataFrame) -> pl.DataFrame:
    """Certify shortlisted parents against the same full held identity guard as the initial seeds."""
    resolved = batch["ik14"].to_numpy().copy()
    unknown = np.char.startswith(resolved.astype(str), "@")
    if unknown.any():
        resolved[unknown] = metric_keys(batch["smiles"].filter(pl.Series(unknown)), workers=grant()).astype(str)
    return batch.with_columns(mkey=pl.Series(resolved.tolist(), dtype=pl.String))


def bag_index(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select("panel", "qid").unique(maintain_order=True).with_row_index("bag")


def _certify(rows: pl.DataFrame, seen: pl.DataFrame, guided: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Prove required metric identity comparisons; keep immutable drawing IDs for isolated rows."""
    ledger = pl.concat([seen.select("panel", "qid", "smiles").with_columns(new=pl.lit(False)),
                        rows.with_columns(new=pl.lit(True))], how="diagonal")
    groups = bag_index(ledger)
    ledger = ledger.join(groups, on=["panel", "qid"], validate="m:1", maintain_order="left")
    duplicate = key_duplicates(ledger["smiles"], ledger["bag"].to_numpy(), workers)
    retained = ledger.filter(pl.col("new") & ~pl.Series(duplicate)).drop("new")
    if guided.height:
        guides = guided.select("panel", "qid", "smiles").join(groups, on=["panel", "qid"], how="inner", validate="m:1")
        known = keys_sharing(retained["smiles"], guides["smiles"], workers, groups=retained["bag"].to_numpy(),
                             target_groups=guides["bag"].to_numpy()).astype(str)
    else:
        known = np.full(retained.height, "", dtype="U14")
    return (retained.drop("bag").with_columns(key=pl.Series(known))
            .with_columns(ik14=pl.when(pl.col("key") == "").then(pl.lit("@") + pl.col("smiles")).otherwise(pl.col("key")))
            .drop("key"))


def _write(path: Path, frame: pl.DataFrame) -> None:
    temp = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temp)
    temp.replace(path)


def propose(a) -> None:
    q = pl.read_parquet(a.inputs / "queries.parquet").sort("panel", "qid")
    seed_paths = a.seed_parts or [a.inputs / "seeds.parquet"]
    seeds = pl.concat([pl.read_parquet(path) for path in seed_paths])
    if a.panel is not None:
        q = q.filter(panel=a.panel)
        seeds = seeds.filter(panel=a.panel)
    guard = pl.read_parquet(a.inputs / "guard_keys.parquet")
    inputs = [a.inputs / "queries.parquet", a.inputs / "guard_keys.parquet", *seed_paths]
    initial = (seeds.filter(pl.col("source").is_in([*BASELINE, GUIDED]))
               .rename({"mkey": "ik14"}).with_columns(depth=pl.lit(0, pl.Int64), proxy=pl.col("score"),
                                                        move=pl.lit("seed")))
    seen = pl.concat([initial.filter(pl.col("source") != GUIDED).select("panel", "qid", "smiles", "ik14"),
                      *(pl.read_parquet(path, columns=["panel", "qid", "smiles", "ik14"]) for path in a.seen)])
    inputs.extend(a.seen)
    if a.depth <= 1:
        parents = _initial_parents(seeds, a.seed_cap)
    else:
        if a.previous is None or a.scores is None:
            raise ValueError("later rounds require both the previous candidates and inverse scores")
        previous, scores = pl.read_parquet(a.previous), pl.read_parquet(a.scores)
        parents = _top_parents(previous, scores.select("panel", "qid", "ik14", "joint_mean", "inv_mean"), a.beam, guard, q)
        if a.depth == 3:
            if a.prior_scores is None:
                raise ValueError("round three requires round-one scores for the improvement check")
            initial_top = (pl.read_parquet(a.prior_scores)
                           .join(q.select("panel", "qid", target="formula"), on=["panel", "qid"], validate="m:1")
                           .filter(pl.col("formula") == pl.col("target")).group_by("panel", "qid")
                           .agg(pl.col("joint_mean").max().alias("previous_best")))
            improved = (parents.filter("terminal").group_by("panel", "qid")
                        .agg(pl.col("joint_mean").max().alias("current_best"))
                        .join(initial_top, on=["panel", "qid"], how="left", validate="1:1")
                        .filter(pl.col("previous_best").is_null() | (pl.col("current_best") > pl.col("previous_best"))))
            parents = parents.join(improved.select("panel", "qid"), on=["panel", "qid"], how="semi")
        inputs += [a.previous, a.scores, *([a.prior_scores] if a.depth == 3 else [])]
    parent_groups, seen_groups = _group(parents), _group(seen)
    refs = (seeds.filter((pl.col("source") == "writer") & pl.col("seed_ok"))
            .sort("panel", "qid", "rank", "source").unique(["panel", "qid", "mkey"], maintain_order=True)
            .group_by("panel", "qid", maintain_order=True).head(4))
    ref_groups = _group(refs.select("panel", "qid", "smiles"))
    workers = usage.Workers()
    with usage.Scope() as scope:
        if a.depth == 0:
            rows = initial.sort("panel", "qid", "rank", "source").unique(
                ["panel", "qid", "ik14", "source"], maintain_order=True)
            membership = rows.select("panel", "qid", "ik14", "source", "rank")
            _write(a.out.with_suffix(".sources.parquet"), membership)
            rows = (rows.with_columns(guided=pl.col("source") == GUIDED).sort("guided", maintain_order=True)
                    .unique(["panel", "qid", "ik14"], maintain_order=True).drop("guided"))
        else:
            tasks = ((item, parent_groups.get(key, []), [row["smiles"] for row in ref_groups.get(key, [])],
                      [row["smiles"] for row in seen_groups.get(key, [])], a.data,
                      a.depth, a.rounds, a.child_cap, a.slate, a.localize, a.rewrite)
                     for key, item in zip(q.select("panel", "qid").iter_rows(), q.iter_rows(named=True), strict=True))
            with mp.get_context("forkserver").Pool(grant(), initializer=_init_worker) as pool:
                results = []
                for part, work in pool.imap_unordered(_propose, tasks, chunksize=1):
                    results.extend(part)
                    workers.add(work)
            rows = pl.DataFrame(results, schema=CANDIDATE_SCHEMA)
            rows = _certify(rows, seen, initial.filter(source=GUIDED), grant())
        rows = rows.sort("panel", "qid", "ik14")
        _write(a.out, rows)
    report = {"rows": rows.height, "queries_with_candidates": rows.select("panel", "qid").unique().height,
              "parents_by_formula": parents.join(q.select("panel", "qid", target="formula"), on=["panel", "qid"],
                                                validate="m:1").with_columns(terminal=pl.col("formula") == pl.col("target"))
              .group_by("panel", "terminal").len().to_dicts(),
              "workers": workers.report(), "scope": scope.report()}
    receipt.write(a.out.with_suffix(".json"), receipt.receipt({p.name: p for p in inputs}, {
        "depth": a.depth, "rounds": a.rounds, "seed_cap": a.seed_cap, "beam": a.beam, "child_cap": a.child_cap,
        "panel": a.panel,
        "slate": a.slate, "localize": a.localize, "rewrite": a.rewrite, "result": report,
        "output": receipt.file_digest(a.out)}))
    print(report, flush=True)


def prepare(a) -> None:
    import tempfile

    import torch

    from casmi.structure import featurise
    from scripts.bench.refit_inverse_scores import prepare as pack

    cands = pl.read_parquet(a.candidates)
    qpath = a.inputs / "queries.parquet"
    queries = pl.read_parquet(qpath)
    config = torch.load(a.ckpt, mmap=True, weights_only=False, map_location="cpu")["config"]
    p = paths(a.data)
    checkpoint = receipt.file_digest(a.ckpt)
    if a.out.exists():
        raise FileExistsError(a.out)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as scratch:
        stage = Path(scratch)
        with usage.Scope() as scope:
            # One pass over every new drawing for the inverse and later forward readers.
            featurise.ensure(cands["smiles"], ("fp", "molgraph", "molstore"), workers=grant())
            for panel in PANELS:
                rows = cands.filter(panel=panel)
                if not len(rows):
                    continue
                from casmi.spectra import SpectrumStore

                store = SpectrumStore(spectra_path(p, panel))
                q = queries.filter(panel=panel).select("qid", "spectra")
                q = q.with_columns(spectra=pl.Series([[r for r in bag if store.adduct_id[r] >= 0] for bag in q["spectra"]],
                                                     dtype=pl.List(pl.Int64))).filter(pl.col("spectra").list.len() > 0)
                rows = rows.join(q.select("qid"), on="qid", how="semi", maintain_order="left")
                if not len(rows):
                    continue
                target = stage / panel
                target.mkdir()
                bag_path = target / "queries.parquet"
                q.write_parquet(bag_path)
                pairs = rows.group_by("qid").len().join(q, on="qid").select(
                    (pl.col("len").cast(pl.Int64) * pl.col("spectra").list.len()).sum()).item()
                specs = {"start": 0, "stop": len(rows), "pairs": pairs}
                res = pack(bag_path, a.candidates, store, config, specs, target, grant(), candidates=rows,
                           maximum_block_pairs=16384, random_cache_reads=True, compact_cache_reads=True)
                res.update(roster=receipt.file_digest(a.candidates), donors=receipt.file_digest(qpath),
                           corpus_meta=receipt.file_digest(store.path / "meta.parquet"), checkpoint=checkpoint,
                           outputs={f.name: receipt.file_digest(f) for f in target.iterdir() if f.is_file()})
                receipt.write(target / "manifest.json", res)
        receipt.write(stage / "prepare.json", receipt.receipt({"candidates": a.candidates, "queries": qpath, "checkpoint": a.ckpt},
                      {"rows": len(cands), "scope": scope.report(),
                       "panels": {f.name: receipt.file_digest(f / "manifest.json") for f in stage.iterdir() if f.is_dir()}}))
        stage.rename(a.out)


def score(a) -> None:
    from casmi.cuda_graph import use_blocking_sync
    from casmi.spectra import SpectrumStore
    from scripts.bench.refit_inverse_scores import load_reader, read

    use_blocking_sync()
    prepared = json.loads((a.prepared / "prepare.json").read_text())
    qpath = a.inputs / "queries.parquet"
    checkpoint = receipt.file_digest(a.ckpt)
    if prepared["inputs"] != {"candidates": receipt.file_digest(a.candidates), "checkpoint": checkpoint,
                              "queries": receipt.file_digest(qpath)}:
        raise ValueError("packed inverse rows belong to different inputs")
    p = paths(a.data)
    all_cands = pl.read_parquet(a.candidates)
    frames, timings = [], {}
    with usage.Scope() as scope:
        reader = load_reader(a.ckpt, "cuda")
        for panel, digest in prepared["config"]["panels"].items():
            store = SpectrumStore(spectra_path(p, panel))
            source = a.prepared / panel
            manifest = source / "manifest.json"
            saved = json.loads(manifest.read_text())
            if (digest != receipt.file_digest(manifest) or saved["checkpoint"] != checkpoint or
                    saved["corpus_meta"] != receipt.file_digest(store.path / "meta.parquet")):
                raise ValueError(f"{panel}: packed inverse source changed")
            timings[panel] = read(source, store, checkpoint, source, reader, saved, pin_inputs=True, capture=a.capture)
            original = all_cands.filter(panel=panel).select("qid", "ik14", "smiles", "source", "depth", "formula")
            scored = pl.read_parquet(source / "inverse.parquet").join(original, on=["qid", "ik14", "smiles"], validate="1:1")
            if scored.height != saved["rows"]:
                raise ValueError(f"{panel}: inverse scores do not bind all prepared drawings")
            frames.append(scored.drop("smiles").with_columns(panel=pl.lit(panel)))
    if not frames:
        raise ValueError("no supported inverse scores")
    _write(a.out, pl.concat(frames))
    receipt.write(a.out.with_suffix(".json"), receipt.receipt({"candidates": a.candidates, "checkpoint": a.ckpt,
                  "preparation": a.prepared / "prepare.json", "queries": qpath},
                  {"scope": scope.report(), "scored": sum(t.height for t in frames), "panels": timings}))


def main() -> None:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(required=True)
    gen = sub.add_parser("propose")
    gen.set_defaults(run=propose)
    gen.add_argument("--inputs", type=Path, required=True)
    gen.add_argument("--data", type=Path, default=ROOT / "data")
    gen.add_argument("--depth", type=int, required=True)
    gen.add_argument("--rounds", type=int, choices=(1, 2, 3), default=2)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--panel", choices=PANELS)
    gen.add_argument("--seed-parts", type=Path, nargs="+")
    gen.add_argument("--seed-cap", type=int, default=8)
    gen.add_argument("--beam", type=int, default=16)
    gen.add_argument("--child-cap", type=int, default=12)
    gen.add_argument("--slate", type=int, default=96)
    gen.add_argument("--previous", type=Path)
    gen.add_argument("--scores", type=Path)
    gen.add_argument("--prior-scores", type=Path)
    gen.add_argument("--seen", type=Path, nargs="*", default=[])
    gen.add_argument("--rewrite", action="store_true")
    gen.add_argument("--no-localize", action="store_false", dest="localize")
    prep = sub.add_parser("prepare")
    prep.set_defaults(run=prepare)
    prep.add_argument("--inputs", type=Path, required=True)
    prep.add_argument("--data", type=Path, default=ROOT / "data")
    prep.add_argument("--ckpt", type=Path, required=True)
    prep.add_argument("--candidates", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    gpu = sub.add_parser("inverse")
    gpu.set_defaults(run=score)
    gpu.add_argument("--inputs", type=Path, required=True)
    gpu.add_argument("--data", type=Path, default=ROOT / "data")
    gpu.add_argument("--candidates", type=Path, required=True)
    gpu.add_argument("--prepared", type=Path, required=True)
    gpu.add_argument("--ckpt", type=Path, required=True)
    gpu.add_argument("--capture", action="store_true", help="capture fixed-shape forwards in CUDA graphs")
    gpu.add_argument("--out", type=Path, required=True)
    args = root.parse_args()
    if args.run is propose and (not 0 <= args.depth <= args.rounds or
                                min(args.seed_cap, args.slate, args.beam, args.child_cap) < 1):
        root.error("require nonnegative depth within rounds and positive nomination limits")
    if args.run is propose and args.rewrite and args.depth < 2:
        root.error("local rewrite requires previously scored beam candidates")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()
