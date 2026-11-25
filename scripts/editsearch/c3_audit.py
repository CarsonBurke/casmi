"""Bidirectional audit of exact one- and two-edit paths on frozen C3 seeds.

Truth access is confined to this command. Array graph hashes propose witnesses. A truth-shaped
product is confirmed by metric key and an intermediate must agree in canonical drawing.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import metric_key
from casmi.compile_cache import grant
from casmi.generate.delta import COMPOSED, DIRECT, ZERO, bridges, graph_counts, planned, subtract, tailor
from casmi.generate.edit_beam import parent_graph
from casmi.generate.switch import FP_WORDS, Graph, apply_switch, expand, skeleton_hash, to_smiles, wl_hash
from scripts.editsearch.c3_beam import _group, _init_worker

NO_REFS = np.empty((0, FP_WORDS), np.uint64)


@dataclass
class Menu:
    parent: Graph
    tailoring: list[Graph]
    switches: np.ndarray
    keys: np.ndarray
    skeletons: np.ndarray

    def graph(self, row: int) -> Graph:
        if row < len(self.tailoring):
            return self.tailoring[row]
        ok, bonds, hs = apply_switch(self.parent.bonds, self.parent.hs, *self.switches[row - len(self.tailoring), 3:])
        if not ok:
            raise ValueError("cached switch failed its own legality check")
        return Graph(self.parent.element, hs, bonds)

    def on_skeleton(self, skeleton: int) -> Iterator[Graph]:
        for row in np.flatnonzero(self.skeletons == skeleton):
            yield self.graph(row)


def _options(graph: Graph, target, depth: int) -> Menu:
    delta = subtract(target, graph_counts(graph))
    moves = tuple(planned(delta, depth))
    cuts = tuple(bridges(graph)) if any(m.kind in ("detach", "move", "exchange") for m in moves) else ()
    tailoring = [child for move in moves for child, _ in tailor(graph, cuts, move)]
    if delta == ZERO or (depth > 1 and delta in DIRECT):
        switches, hashes, _, skeletons = expand(graph.element, graph.hs, graph.bonds, NO_REFS)
    else:
        switches = np.empty((0, 7), np.int32)
        hashes = skeletons = np.empty(0, np.uint64)
    tk = np.fromiter((wl_hash(g.element, g.hs, g.bonds) for g in tailoring), np.uint64, len(tailoring))
    ts = np.fromiter((skeleton_hash(g.element, g.hs, g.bonds) for g in tailoring), np.uint64, len(tailoring))
    return Menu(graph, tailoring, switches, np.concatenate((tk, hashes)), np.concatenate((ts, skeletons)))


def _hit(menu: Menu, target_formula, target_skel, truth_key: str) -> bool:
    for graph in menu.on_skeleton(target_skel):
        if (graph_counts(graph) == target_formula and (drawn := to_smiles(graph)) is not None
                and metric_key(drawn) == truth_key):
            return True
    return False


def _audit(task: tuple) -> tuple[list[dict], dict]:
    truth, rows = task
    target = parent_graph(truth["smiles"])
    if target is None or len(target) > 96:
        return [], usage.process()
    target_formula = graph_counts(target)
    target_skel = skeleton_hash(target.element, target.hs, target.bonds)
    evaluated = []
    reverse: dict[tuple, Menu] = {}
    for seed in rows:
        start = parent_graph(seed["smiles"])
        if start is None or len(start) > 96:
            continue
        source_formula = graph_counts(start)
        residual = subtract(target_formula, source_formula)
        if residual != ZERO and residual not in DIRECT and residual not in COMPOSED:
            continue
        forward = _options(start, target_formula, 2)
        if _hit(forward, target_formula, target_skel, truth["mkey"]):
            distance = 1
        else:
            if source_formula not in reverse:
                reverse[source_formula] = _options(target, source_formula, 2)
            back = reverse[source_formula]
            distance = 0
            for match in np.intersect1d(forward.keys, back.keys):
                back_drawings = {to_smiles(back.graph(r)) for r in np.flatnonzero(back.keys == match)}
                for row in np.flatnonzero(forward.keys == match):
                    graph = forward.graph(row)
                    drawn = to_smiles(graph)
                    if drawn is None or drawn not in back_drawings:
                        continue
                    # Confirm the legal second move from this actual forward intermediate.
                    if _hit(_options(graph, target_formula, 1), target_formula, target_skel, truth["mkey"]):
                        distance = 2
                        break
                if distance:
                    break
        evaluated.append({"panel": truth["panel"], "qid": truth["qid"], "source": seed["source"],
                          "rank": seed["rank"], "seed_key": seed["mkey"], "distance": distance})
    return evaluated, usage.process()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed-parts", type=Path, nargs="+")
    args = ap.parse_args()
    truths = pl.read_parquet(args.inputs / "truths.parquet")
    seed_paths = args.seed_parts or [args.inputs / "seeds.parquet"]
    seed_rows = pl.concat([pl.read_parquet(path) for path in seed_paths])
    seeds = _group(seed_rows.filter(pl.col("seed_ok") & (pl.col("rank") <= args.k)))
    tasks = ((truth, seeds.get((truth["panel"], truth["qid"]), [])) for truth in truths.iter_rows(named=True))
    workers = usage.Workers()
    with usage.Scope() as scope:
        rows = []
        with mp.get_context("forkserver").Pool(grant(), initializer=_init_worker) as pool:
            for batch, stats in pool.imap_unordered(_audit, tasks, chunksize=1):
                rows.extend(batch)
                workers.add(stats)
        schema = {"panel": pl.String, "qid": pl.Int64, "source": pl.String, "rank": pl.Int64,
                  "seed_key": pl.String, "distance": pl.Int64}
        witnessed = pl.DataFrame(rows, schema=schema).sort("panel", "qid", "source", "rank")
        args.out.mkdir(parents=True, exist_ok=True)
        witnessed.write_parquet(args.out / "audit.parquet")
    per_query = (witnessed.filter(pl.col("distance") > 0).group_by("panel", "qid", "source")
                 .agg(pl.col("distance").min())
                 .join(truths.select("panel", "qid", "pool"), on=["panel", "qid"], validate="m:1"))
    union = per_query.group_by("pool", "qid").agg(pl.col("distance").min()).with_columns(source=pl.lit("union"))
    grid = truths.group_by("pool").len().rename({"len": "n"}).join(
        pl.concat([seed_rows.select("source").unique(), pl.DataFrame({"source": ["union"]})]), how="cross")
    hits = (pl.concat([per_query, union], how="diagonal").group_by("pool", "source")
            .agg(reach_1=(pl.col("distance") == 1).sum(), reach_2=pl.len()))
    summary = grid.join(hits, on=["pool", "source"], how="left", validate="1:1").with_columns(
        pl.col("reach_1", "reach_2").fill_null(0)).sort("pool", "source")
    report = {"k": args.k, "outcomes": summary.to_dicts(), "scope": scope.report(), "workers": workers.report()}
    receipt.write(args.out / "audit.json", receipt.receipt({"truths": args.inputs / "truths.parquet", "seeds": seed_paths}, report))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
