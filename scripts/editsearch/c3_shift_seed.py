"""Propose from exact-delta Iso-RAG pairs, then export a sealed C3 verifier lane."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import _unpack, prepare_parents
from casmi.absent.shift_seed import (
    annotate,
    assemble,
    fragment_adduct,
    fragment_table,
    motif_index,
    routes,
    site_scores,
)
from casmi.analogs import TOL_DA
from casmi.chem import metric_keys
from casmi.generate.delta import counts, graph_counts
from casmi.generate.switch import to_smiles
from scripts.editsearch.c3_inputs import ROOT

ARMS = ("formula", "shift", "shuffle")
POOLS = ("z_np", "z_other")
CAP = 96
PANEL = "clean_z"
CANDIDATES = {
    "panel": pl.String, "qid": pl.Int64, "arm": pl.String, "rank": pl.Int64, "ik14": pl.String,
    "smiles": pl.String, "score": pl.Float64, "donor_key": pl.String, "formula": pl.String,
}
DIAGNOSTICS = {
    "panel": pl.String, "qid": pl.Int64, "pool": pl.String, "n_donors": pl.Int64,
    "n_exact_donors": pl.Int64, "n_aligned_donors": pl.Int64, "n_annotated_donors": pl.Int64,
    "n_sites": pl.Int64, "n_routes": pl.Int64, "n_drawings": pl.Int64, "n_same_site_routes": pl.Int64, "n_variable_site_donors": pl.Int64,
    "n_fragment_overflows": pl.Int64, "n_generic_loss_donors": pl.Int64,
}


@lru_cache(maxsize=128)
def _table(wire: bytes):
    return fragment_table(_unpack(wire).graph)


def _task(task):
    query, donors, wires = task
    usable = [(donor, _unpack(wire), wire) for donor, wire in zip(donors, wires, strict=True) if wire]
    motifs = motif_index([record for _, record, _ in usable])
    target = counts(query.formula)
    geometry = {}
    n_exact = sum(donor.compatible and abs(donor.formula_delta) > 2 * TOL_DA for donor in donors)
    n_aligned = sum(bool(len(donor.direct.donor_mz) and len(donor.shifted.donor_mz)) for donor in donors)
    n_generic = sum(donor.generic_loss_only_count > 0 for donor in donors)
    n_annotated = n_variable = n_sites = n_routes = n_tied = n_overflow = 0
    for donor, record, wire in usable:
        direct, shifted = donor.direct, donor.shifted
        n_direct, n_shifted = len(direct.donor_mz), len(shifted.donor_mz)
        menu = routes(record, target, motifs)
        if not menu:
            continue
        sites = list(dict.fromkeys(route.site for route in menu))
        n_sites += len(sites)
        n_routes += len(menu)
        n_tied += len(menu) - len(sites)
        real, null = np.zeros(len(sites)), np.zeros(len(sites))
        if n_direct and n_shifted and fragment_adduct(donor.ref_adduct) is not None:
            table = _table(wire)
            n_overflow += int(table.overflow)
            masses = np.concatenate((direct.donor_mz, shifted.donor_mz))
            masks = annotate(table, donor.ref_adduct, masses)
            if any(masks[:n_direct]) and any(masks[n_direct:]):
                n_annotated += 1
                order = np.argsort(masses, kind="stable")
                # Shift atom-mask groups in m/z order by a nonzero offset. Each
                # channel keeps exactly the same original weights and row count.
                offset = 1 + (int(donor.query_row) + int(donor.ref_row)) % (len(masses) - 1)
                scramble = np.empty(len(masses), dtype=np.int64)
                scramble[order] = np.roll(order, offset)
                weights = np.concatenate((direct.weight, shifted.weight))
                real, null = site_scores(sites, masks, weights, n_direct, scramble)
                n_variable += int(np.ptp(real) > 1e-8)
        site_rank = dict(zip(sites, zip(real, null, strict=True), strict=True))
        for route in menu:
            graph = assemble(record, route)
            if graph_counts(graph) != target:
                raise ValueError("motif complement produced a non-exact formula")
            smiles = to_smiles(graph)
            if smiles is None:
                continue
            prior = 0.18 / (1 + donor.rank) - 0.004 * route.site.removed.bit_count()
            localized, shuffled = site_rank[route.site]
            scores = (prior, prior + localized, prior + shuffled)
            previous = geometry.get(smiles)
            if previous is None:
                geometry[smiles] = tuple((float(score), donor.metric_key) for score in scores)
            else:
                geometry[smiles] = tuple(max(row, (float(score), donor.metric_key))
                                         for row, score in zip(previous, scores, strict=True))
    stats = (PANEL, query.qid, query.pool, len(donors), n_exact, n_aligned, n_annotated, n_sites, n_routes,
             len(geometry), n_tied, n_variable, n_overflow, n_generic)
    return stats, geometry


def _rank(results: list, keys: dict[str, str], formulas: dict[int, str]) -> pl.DataFrame:
    rows = []
    for stats, drawings in results:
        _, qid, *_ = stats
        for i, arm in enumerate(ARMS):
            seen = set()
            entries = sorted(drawings, key=lambda smiles: (-drawings[smiles][i][0], keys[smiles], smiles))
            for smiles in entries:
                key = keys[smiles]
                if not key or key in seen:
                    continue
                seen.add(key)
                score, donor = drawings[smiles][i]
                rows.append((PANEL, qid, arm, len(seen), key, smiles, score, donor, formulas[qid]))
                if len(seen) == CAP:
                    break
    return pl.DataFrame(rows, schema=CANDIDATES, orient="row").sort("qid", "arm", "rank")


def propose(a: argparse.Namespace) -> None:
    from scripts.editsearch.c3_beam import _init_worker, _write
    from scripts.editsearch.c3_evolve import _sealed_directory
    from scripts.editsearch.c3_shift_inputs import read_shift_inputs

    pools = tuple(a.pools)
    with usage.Scope() as scope:
        incoming = read_shift_inputs(a.data, a.inputs, a.iso, pools=pools)
        drawings = sorted({donor.smiles for donors in incoming.donors.values() for donor in donors})
        _init_worker()
        wires = prepare_parents(drawings, workers=1)
        tasks = ((query, incoming.donors[query.qid], [wires[donor.smiles] for donor in incoming.donors[query.qid]])
                 for query in incoming.queries)
        results = [_task(task) for task in tasks]
        all_drawings = sorted({smiles for _, geometry in results for smiles in geometry})
        print(f"{len(drawings)} donor graphs requested; {len(all_drawings)} distinct formula-exact drawings", flush=True)
        keys = dict(zip(all_drawings, metric_keys(all_drawings).astype(str), strict=True)) if all_drawings else {}
        proposals = _rank(results, keys, {query.qid: query.formula for query in incoming.queries})
        diagnostics = pl.DataFrame([stats for stats, _ in results], schema=DIAGNOSTICS, orient="row").sort("qid")
    manifest = a.inputs / "manifest.json"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(a.out) as output:
        _write(output / "proposals.parquet", proposals)
        _write(output / "diagnostics.parquet", diagnostics)
        # The existing pointwise verifier reads only these columns. A proposal's
        # exact key may be a terminal answer; the feedback loop vetoes guard keys
        # before using any of the verifier's winners as new reference parents.
        lane = (proposals.filter(arm="shift").select("panel", "qid", "formula", "smiles", "ik14",
                                                     mkey=pl.col("ik14")))
        _write(output / "candidates.parquet", lane)
        info = receipt.receipt({"c3": manifest, "queries": a.inputs / "queries.parquet",
                                "adapter": Path(__file__).with_name("c3_shift_inputs.py")},
                               {"pools": pools, "cap": CAP, "arms": ARMS, "binding": incoming.binding,
                                "scope": scope.report()})
        info["format"] = "c3-shift-motif-proposals-v1"
        info["outputs"] = {path.name: receipt.file_digest(path) for path in output.glob("*.parquet")}
        receipt.write(output / "draws.json", info)
    print(diagnostics.group_by("pool").agg(pl.len(), pl.col("n_donors", "n_exact_donors", "n_aligned_donors",
                                                           "n_annotated_donors", "n_routes").sum()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    build = sub.add_parser("propose")
    build.add_argument("--data", type=Path, default=ROOT / "data")
    build.add_argument("--inputs", type=Path, required=True)
    build.add_argument("--iso", type=Path, required=True)
    build.add_argument("--pools", choices=POOLS, nargs="+", default=POOLS)
    build.add_argument("--out", type=Path, required=True)
    read = sub.add_parser("read")
    read.add_argument("--inputs", type=Path, required=True)
    read.add_argument("--slate", type=Path, required=True)
    read.add_argument("--reference", type=Path)
    read.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.step == "propose":
        propose(a)
    else:
        from scripts.editsearch.c3_shift_read import read as read_reach

        seal = a.slate / "draws.json"
        meta = json.loads(seal.read_text())
        files = {name: a.slate / name for name in ("proposals.parquet", "diagnostics.parquet")}
        if (meta["format"] != "c3-shift-motif-proposals-v1"
                or receipt.file_digest(a.inputs / "manifest.json") != meta["inputs"]["c3"]
                or any(receipt.file_digest(path) != meta["outputs"][name] for name, path in files.items())):
            raise ValueError("C3 shift slate does not match its admission or outputs")
        report = read_reach(a.inputs, *files.values(), a.reference)
        receipt.write(a.out, receipt.receipt({"draws": seal, "reader": Path(__file__).with_name("c3_shift_read.py")},
                                             report))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
