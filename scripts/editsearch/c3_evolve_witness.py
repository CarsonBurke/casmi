"""Audit same-drawing two-parent bridge reach after the C3 round-one slate is sealed.

The truth's rooted cut signatures are lookup targets for an exact join. Only a
complement from two distinct allowed parents is assembled and metric-keyed.
The observed truth is never written to the parent fragment cache or used by the
proposer. Alternate tautomer and Kekulé drawings are outside this lower bound.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import (
    Parent,
    _assemble,
    _build_wire,
    _certificate,
    _Cut,
    _members,
    _Piece,
    _Record,
    _unpack,
    prepare_parents,
)
from casmi.chem import metric_key
from casmi.compile_cache import grant
from casmi.generate.delta import graph_counts
from casmi.generate.switch import Graph, to_smiles
from scripts.editsearch.c3_beam import _group, _init_worker, _write
from scripts.editsearch.c3_evolve import _seed_parents
from scripts.editsearch.c3_evolve_inputs import _verified_output, load_seed_pools
from scripts.editsearch.c3_evolve_read import _label
from scripts.editsearch.c3_read import QUERY

Signature = tuple[int, bytes]


@dataclass(frozen=True, slots=True)
class _Audit:
    supported_truth: bool = False
    truth_bridges: int = 0
    certified_bridges: int = 0
    both_pieces: bool = False
    distinct_parents: bool = False
    confirmations_failed: int = 0
    donor_keys: tuple[str, ...] = ()


def _signature(record: _Record, cut: _Cut) -> Signature | None:
    rooted = cut.rooted
    if not rooted:
        source = record.graph
        side = _members(cut.mask)
        piece = Graph(source.element[side], source.hs[side], source.bonds[np.ix_(side, side)])
        rooted = _certificate(piece, side.index(cut.root))
    return (cut.formula, rooted) if rooted else None


def _target_bridges(target: _Record) -> list[tuple[Signature, Signature]]:
    signatures = {(cut.outside, cut.root): _signature(target, cut) for cut in target.cuts}
    return [(sig, other) for (outside, root), sig in signatures.items()
            if outside < root and sig is not None and (other := signatures[root, outside]) is not None]


def _donor_sides(targets: list[tuple[Signature, Signature]], records: list[_Record], keys: list[str]
                 ) -> dict[Signature, list[_Piece]]:
    slots: dict[Signature, list[_Piece]] = {sig: [] for bridge in targets for sig in bridge}
    forms = {formula for formula, _ in slots}
    for owner, record in enumerate(records):
        for cut in record.cuts:
            if cut.formula not in forms:
                continue
            hits = slots.get(_signature(record, cut))
            if hits is None or len(hits) == 2 or any(keys[piece.owner] == keys[owner] for piece in hits):
                continue
            # Two keys per exact piece suffice to answer distinct-parent
            # existence for a single join, including two copies of one piece.
            outside = int(record.graph.element[cut.outside])
            hits.append(_Piece(owner, cut.mask, (cut.root,), (outside,), 0.0))
    return slots


@lru_cache(maxsize=32)
def _truth_bridge_target(truth: str) -> tuple[_Record, list[tuple[Signature, Signature]]] | None:
    # A query can be audited against several fixed parent lanes. Keep its
    # truth-side bridge decomposition local to the evaluation process.
    wire = _build_wire(truth)
    if wire is None:
        return None
    target = _unpack(wire)
    return target, _target_bridges(target)


def _witness(parents: Sequence[Parent], truth: str, key: str) -> _Audit:
    cached = _truth_bridge_target(truth)
    if cached is None:
        return _Audit()
    target, targets = cached
    if not targets:
        return _Audit(supported_truth=True, truth_bridges=len(target.cuts) // 2)
    viable = [p for p in parents if p.wire is not None]
    records = [_unpack(p.wire) for p in viable]
    keys = [p.key for p in viable]
    pieces = _donor_sides(targets, records, keys)
    both_pieces = distinct = False
    failures = 0
    target_formula = graph_counts(target.graph)
    for left, right in targets:
        if not pieces[left] or not pieces[right]:
            continue
        both_pieces = True
        for a in pieces[left]:
            for b in pieces[right]:
                if keys[a.owner] == keys[b.owner]:
                    continue
                distinct = True
                graph, _ = _assemble(records, (a, b))
                if graph_counts(graph) != target_formula:
                    raise AssertionError("rooted component match changed the truth's formula")
                drawing = to_smiles(graph)
                if drawing is not None and metric_key(drawing) == key:
                    return _Audit(True, len(target.cuts) // 2, len(targets), True, True, failures,
                                  (keys[a.owner], keys[b.owner]))
                failures += 1
    return _Audit(True, len(target.cuts) // 2, len(targets), both_pieces, distinct, failures)


def _task(task: tuple[dict, Sequence[Parent]]) -> tuple[dict, dict]:
    query, parents = task
    read = _witness(parents, query["smiles"], query["mkey"]) if query["has_spectra"] else _Audit()
    result = {"panel": query["panel"], "qid": query["qid"], "n_supported_parents": len(parents), **asdict(read)}
    return result, usage.process()


def _load_reads(inputs: Path, round1: Path, support: Path) -> tuple[int, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    round_receipt = json.loads(round1.with_suffix(".json").read_text())
    read_receipt = json.loads((support / "read.json").read_text())
    round_config, round_files = round_receipt["config"], round_receipt["inputs"]["files"]
    inputs_digests = [receipt.file_digest(inputs / name) for name in ("queries.parquet", "guard_keys.parquet", "seeds.parquet")]
    if round_config["depth"] != 1 or round_config["seed_cap"] < 1 or round_files[1:] != inputs_digests:
        raise ValueError("round one does not bind the same seed pool, guard and query bags")
    panels = json.loads((inputs / "panels.json").read_text())
    truth_path = _verified_output(inputs, panels, "truths.parquet")
    read_inputs = read_receipt["inputs"]
    if (read_inputs["rounds"] != [receipt.file_digest(round1)] or read_inputs["reference"] != round_files[0]
            or read_inputs["truths"] != receipt.file_digest(truth_path)):
        raise ValueError("the nomination read is not bound to the fixed round-one slate")
    trials = pl.read_parquet(round1, columns=[*QUERY, "ik14", "smiles", "move", "depth"])
    if trials.height != round_config["rows"] or trials.filter(pl.col("depth") != 1).height:
        raise ValueError("round-one nomination table disagrees with its receipt")
    flags = pl.read_parquet(support / "support.parquet", columns=[*QUERY, "pool", "direct", "nominated", "one_edit_witness"])
    truth = pl.read_parquet(truth_path, columns=[*QUERY, "pool", "formula", "smiles", "mkey"])
    return round_config["seed_cap"], truth, trials, flags


def _summary(rows: pl.DataFrame) -> list[dict]:
    return rows.group_by("pool").agg(
        n=pl.len(), supported_truth=pl.col("supported_truth").sum(),
        n_with_certified_bridge=(pl.col("certified_bridges") > 0).sum(), both_pieces=pl.col("both_pieces").sum(),
        distinct_parents=pl.col("distinct_parents").sum(), confirmed=pl.col("confirmed").sum(),
        confirmed_new=(pl.col("confirmed") & ~pl.col("direct")).sum(),
        confirmed_new_nominated=(pl.col("confirmed") & ~pl.col("direct") & pl.col("nominated")).sum(),
        confirmed_new_nominated_cross2=(pl.col("confirmed") & ~pl.col("direct") & pl.col("nominated_cross2")).sum(),
        confirmed_one_edit=(pl.col("confirmed") & pl.col("one_edit_witness")).sum(),
        confirmed_one_edit_nominated=(pl.col("confirmed") & pl.col("one_edit_witness") & pl.col("nominated")).sum(),
        nominated_cross2_outside_bound=(pl.col("nominated_cross2") & ~pl.col("confirmed")).sum(),
        confirmation_failures=pl.col("confirmations_failed").sum(),
    ).sort("pool").to_dicts()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--round1", type=Path, required=True)
    ap.add_argument("--support", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    workers = usage.Workers()
    with usage.Scope() as scope:
        pools = load_seed_pools(a.inputs)
        cap, truth, trials, flags = _load_reads(a.inputs, a.round1, a.support)
        roster = truth.select(*QUERY, "pool", "formula").sort(QUERY)
        if not roster.equals(pools.queries.select(roster.columns).sort(QUERY)):
            raise ValueError("truths differ from the sealed panel roster or formulas")
        if not truth["mkey"].is_in(pools.guard_keys["mkey"].implode()).all():
            raise ValueError("truth metric keys are missing from the embargo")
        if not flags.select(*QUERY, "pool").sort(QUERY).equals(roster.drop("formula")):
            raise ValueError("nomination flags differ from the sealed panel roster")
        founders = _seed_parents(pools.seeds, cap)
        packed = prepare_parents(founders["smiles"].to_list(), grant())
        by_query = {q: [Parent(row["smiles"], row["mkey"], row["prior"], packed[row["smiles"]]) for row in part
                        if packed[row["smiles"]] is not None] for q, part in _group(founders).items()}
        sizes = pools.queries.select(*QUERY, has_spectra=pl.col("spectra").list.len() > 0)
        audit_roster = truth.join(sizes, on=QUERY, validate="1:1")
        tasks = ((q, by_query.get((q["panel"], q["qid"]), ())) for q in audit_roster.iter_rows(named=True))
        rows = []
        with mp.get_context("forkserver").Pool(grant(), initializer=_init_worker) as pool:
            for row, measured in pool.imap_unordered(_task, tasks, chunksize=1):
                rows.append(row)
                workers.add(measured)
        cross2 = _label(trials.filter(move="cross2"), truth).group_by(QUERY).agg(nominated_cross2=pl.col("is_true").any())
        query_report = (pl.DataFrame(rows, schema_overrides={"donor_keys": pl.List(pl.String)})
                        .join(flags, on=QUERY, validate="1:1").join(sizes, on=QUERY, validate="1:1")
                        .join(cross2, on=QUERY, how="left", validate="1:1")
                        .with_columns(confirmed=pl.col("donor_keys").list.len() == 2,
                                      nominated_cross2=pl.col("nominated_cross2").fill_null(False)).sort(QUERY))
        a.out.mkdir(parents=True, exist_ok=False)
        _write(a.out / "per_query.parquet", query_report)
    report = {"scope_kind": "same stereo-free Kekule drawing, single bridge, exact rooted certificates",
              "seed_cap": cap, "summary": _summary(query_report), "scope": scope.report(), "workers": workers.report()}
    receipt.write(a.out / "audit.json", receipt.receipt({"seeds": a.inputs / "seeds.parquet",
                  "queries": a.inputs / "queries.parquet", "truths": a.inputs / "truths.parquet",
                  "guard_keys": a.inputs / "guard_keys.parquet", "guard_rows": a.inputs / "guard_rows.npy",
                  "round1": a.round1, "round1_receipt": a.round1.with_suffix(".json"),
                  "nomination_flags": a.support / "support.parquet", "nomination_receipt": a.support / "read.json"},
                  report))
    print(pl.DataFrame(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
