"""Enumerate neutral formula changes supported by actual survey acquisitions."""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_routes as kernel
from casmi.inverse import analog_memory_sites as sites
from casmi.inverse import local_transduction as grammar
from casmi.inverse import observed_search as precursor
from scripts.discovery import analog_memory_sites as anchors
from scripts.discovery import observed_search
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def edits(reference, search):
    """Return all parent × rule possibilities, in raw order, before topology.

    .owner is the uncompressed owner ordinal, .column the exact slot in
    reference.sid, and .rule the row of local_transduction.RULES. Ordering
    is owner, column, rule. No scoring or filtering against a catalogue.
    """
    require(
        search.sha256 == anchors.contract(reference.role)["search"]
        and np.array_equal(reference.ids, search.ids)
        and np.array_equal(search.banned, observed_search.exclusions(reference.role)),
        "different raw donor or owner support",
    )
    live = np.flatnonzero(search.observed)
    batch = search.batch
    require(np.array_equal(np.diff(batch.owner_offsets), search.observed[live]), "different scan axis")
    return kernel.from_observations(reference, live, precursor.measurements(batch), batch._vocab)


def represented(reference, search, inventory, limit=16384):
    """Match the wide single-edit condition in bounded slices of formula branches."""
    require(
        len(search) == len(reference.ids)
        and np.array_equal(reference.ids, search.ids)
        and search.sha256 == anchors.contract(reference.role)["search"],
        "different raw formula support",
    )
    r = search.routes
    active = np.flatnonzero(r.active)
    out = []
    for start in range(0, len(active), limit):
        idx = active[start : start + limit]
        result = reference.proposals(r.owner[idx], inventory[r.group[idx]])
        branch = idx[result.branch]
        out.append(sites.Edges(result.owner, result.column, r.group[branch], branch, result.delta))
    if out:
        return sites.Edges(*(np.concatenate(columns) for columns in zip(*out, strict=True)))
    return reference.proposals(np.empty(0, np.int32), np.empty((0, 16), np.int16))


def rows(x):
    return len(np.unique(x))


def verify(role, inventory):
    reference = anchors.load(role)
    search = observed_search.load(role, anchors.contract(role)["search"])
    start = perf_counter()
    moves = edits(reference, search)
    warm = perf_counter()
    proof = reference.proposals(moves.owner, moves.formula)
    exact = proof.column == moves.column[proof.branch]
    require(
        np.array_equal(proof.branch[exact], np.arange(len(moves.owner)))
        and np.array_equal(proof.delta[exact], grammar.DELTA[moves.rule])
        and np.array_equal(grammar.ALL[moves.rule], moves.rule),
        "missed or changed displacement",
    )
    full = represented(reference, search, inventory)
    baseline = json.loads((anchors.ROOT / role / "receipt.json").read_bytes())["report"]
    require(
        len(full.owner) == baseline["edges"] and rows(full.owner) == baseline["with_parent"],
        "broad calculation mismatch",
    )
    # Compare explicit composition vectors. Multiple valid isotope branches
    # and duplicate rule masses may map to the same physical composition.
    formula = inventory[full.group]
    seen = {(q, j, f.tobytes()) for q, j, f in zip(full.owner, full.column, formula, strict=True)}
    indexed = np.asarray(
        [
            (q, j, f.tobytes()) in seen
            for q, j, f in zip(moves.owner, moves.column, moves.formula, strict=True)
        ],
        bool,
    )
    oriented = reference.contrast[moves.owner, moves.column] > 1e-6
    legal = oriented & moves.narrow
    report = dict(
        role=role,
        sha256=reference.sha256,
        owners=len(search),
        opportunities=len(moves.owner),
        covered=rows(moves.owner),
        oriented=rows(moves.owner[oriented]),
        narrow=rows(moves.owner[moves.narrow]),
        oriented_narrow=rows(moves.owner[legal]),
        represented=rows(moves.owner[indexed]),
        unrepresented=rows(moves.owner[~indexed]),
        unrepresented_narrow=rows(moves.owner[legal & ~indexed]),
        unrepresented_only=rows(moves.owner) - rows(moves.owner[indexed]),
        declared_s=warm - start,
        verify_s=perf_counter() - warm,
        strong_contrast_01=rows(moves.owner[legal & (reference.contrast[moves.owner, moves.column] > 0.01)]),
    )
    print(role, report, flush=True)
    return report


if __name__ == "__main__":
    with usage.Scope() as scope:
        grid = anchors.inventory()
        results = [verify(r, grid) for r in ("history", "prospective")]
        doc = dict(
            results=results,
            code={m.__name__: data.digest(m.__file__) for m in (kernel, grammar, anchors, precursor)},
            producer=data.digest(__file__),
            process=usage.process(),
            scope=scope.report(),
        )
        with (anchors.ROOT / "grammar.json").open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    print(usage.process(), scope.report())
