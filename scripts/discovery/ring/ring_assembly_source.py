"""Post-lock source removal sensitivity of canonical support. Never re-rank the outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.far_panel_replay import RELEASE, bound, check_binding, inputs, load
from scripts.discovery.far_proposer import INDEX_SHA, centroids, product
from scripts.discovery.far_proposer_grammar import BASE, FIT, OWNER_SHA, drawings, load_index, require, sha
from scripts.discovery.far_proposer_stress import DOMAINS, eligible
from scripts.discovery.ring_assembly import ring_product
from scripts.discovery.ring_assembly_bound import RingBound, legal
from scripts.discovery.ring_assembly_judge import ISSUED, lock
from scripts.discovery.ring_assembly_run import DEST

GRADE = "b37af160e3621e8d0a69bca31b1e8f4d5feac0a1d249ba89d65cc26eb807aa7d"


def roles(masks, owners, q, a, b):
    """A legal pair needs at least one surviving owner on each side, possibly the same one."""
    return [True] + [bool(keep[q, owners[a]].any() and keep[q, owners[b]].any()) for keep in masks.values()]


def audit(panel, grouped, table, masks):
    closure = RingBound(table)
    owners = table["owners"].to_list()
    paths = []
    for q, (scans, graph) in enumerate(zip(grouped, drawings(panel["smiles"]), strict=True)):
        if graph is None:
            continue
        centres = centroids(scans)
        for a, b in closure.bridge(graph):
            if legal(closure.mass, a, b, centres):
                smi = product(closure.parts[a], closure.parts[b])
                paths.append((q, 0, roles(masks, owners, q, a, b), smi))
        for (a, x), (b, y) in closure.ring(graph):
            if legal(closure.ring_mass, a, b, centres):
                smi = ring_product(closure.parts[a], x, closure.parts[b], y)
                paths.append((q, 1, roles(masks, owners, q, a, b), smi))
    counts = {}
    keys = MetricKeys().keys([v[-1] for v in paths], workers=grant(), counts=counts)
    truth = panel["truth_key"].to_numpy().astype("S14")
    matched = np.zeros((1 + len(masks), 2, len(panel)), bool)
    for (q, route, allowed, _), key in zip(paths, keys, strict=True):
        if key and key == truth[q]:
            matched[:, route, q] |= allowed
    require(np.all(matched[1:] <= matched[:-1]), "non-nested source support")
    return matched, counts


def main():
    scope = usage.Scope()
    offers = lock(DEST)
    require(sha(DEST.parent / "grade.json") == GRADE, "grade drift")
    require(sha(FIT / "owners.parquet") == OWNER_SHA, "changed roster")
    release = bound(RELEASE)
    for arm, path in offers.items():
        check_binding(path, arm, release["outputs"])
    _, panel, _ = inputs(release["population"])
    refs = pl.read_parquet(FIT / "owners.parquet", columns=["molecule_id"])
    query = load("query/test.parquet")
    roster = query["molecule_id"].unique(maintain_order=True)
    require(roster.equals(panel["opaque"]), "query order")
    masks, _ = eligible(roster, refs["molecule_id"])
    require(tuple(masks) == ("matched", "strict"), "unexpected source policies")
    groups = query.partition_by("molecule_id", maintain_order=True)
    matched, counts = audit(panel, groups, load_index(BASE, INDEX_SHA), masks)
    require(matched[0].sum(axis=1).tolist() == [234, 44], "baseline drift")
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    labels = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }
    results = {}
    for arm, (bridge, ring) in zip(["all", *masks], matched, strict=True):
        results[arm] = {
            name: {
                "bridge": int(bridge[sel].sum()),
                "ring": int(ring[sel].sum()),
                "union": int((bridge & sel | ring & sel).sum()),
                "additional": int((ring & ~bridge & sel).sum()),
                "retained_novel": int((ring & ~matched[0, 0] & sel).sum()),
            }
            for name, sel in labels.items()
        }
    report = {
        "lock": ISSUED,
        "grade": GRADE,
        "domains": DOMAINS,
        "counts": counts,
        "coverage": results,
        "script": sha(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    target = DEST.parent / "source.json"
    receipt.write(target, report)
    print(results, report["usage"], report["process"], sha(target))


if __name__ == "__main__":
    main()
