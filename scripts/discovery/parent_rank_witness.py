"""Fit-only truth joins. Never imported by the independent issuer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.far_proposer import INDEX_SHA, centroids, owner_index, product
from scripts.discovery.far_proposer_grammar import (
    BASE,
    FIT,
    OWNER_SHA,
    SCAN_SHA,
    drawings,
    load_index,
    require,
    sha,
)
from scripts.discovery.far_proposer_stress import DOMAINS, SOURCE
from scripts.discovery.ring_assembly import ring_product
from scripts.discovery.ring_assembly_bound import RingBound, legal

ROOT = Path("data/tmp/discovery_parent_rank_20261211")
COUNT = 4492


def cohorts():
    """Read only the signed compact supervision. Source IDs enter eligibility only."""
    require(sha(FIT / "owners.parquet") == OWNER_SHA and sha(FIT / "scans.parquet") == SCAN_SHA, "fit drift")
    owners = pl.read_parquet(FIT / "owners.parquet")
    scans = pl.read_parquet(FIT / "scans.parquet")
    require(owner_index(scans)[0].equals(owners["molecule_id"]), "owner axes")
    require(len(owners) == owners["truth_key"].n_unique() == COUNT, "owner aliases")
    path = SOURCE / "roles.json"
    require(sha(path) == DOMAINS, "unsigned source plan")
    doc = json.loads(path.read_bytes())
    for name, key in (("roles.npz", "masks"), ("domains.parquet", "labels")):
        require(sha(SOURCE / name) == doc[key], "modified source assignment")
    profile = (
        pl.scan_parquet(SOURCE / "domains.parquet").select("molecule_id", "source").tail(COUNT).collect()
    )
    require(profile["molecule_id"].equals(owners["molecule_id"]), "source ownership")
    families = [frozenset(x) for x in profile["source"]]
    require(all(families), "unknown contributors")
    sets = list(dict.fromkeys(families))
    idx = np.asarray([sets.index(x) for x in families])
    disjoint = np.asarray([[a.isdisjoint(b) for b in families] for a in sets])
    with np.load(SOURCE / "roles.npz") as z:
        deployment = z["roles"]
    expected = np.asarray([[set(a).isdisjoint(b) for b in families] for a in doc["levels"]])
    require(np.array_equal(expected, deployment), "unremoved source")
    train = np.arange(COUNT) % 5 != 2
    return owners, scans, idx, disjoint, train, deployment


def witnesses(owners, scans, table, idx, disjoint, train):
    bound = RingBound(table)
    contributors = table["owners"].to_list()
    grouped = scans.partition_by("molecule_id", maintain_order=True)
    rows = []
    for q, (graph, group) in enumerate(zip(drawings(owners["smiles"]), grouped, strict=True)):
        if graph is None:
            continue
        allowed = train & disjoint[idx[q]]
        centres = centroids(group)
        for i, j in bound.bridge(graph):
            if (
                legal(bound.mass, i, j, centres)
                and allowed[contributors[i]].any()
                and allowed[contributors[j]].any()
            ):
                rows.append((q, 0, i, j, product(bound.parts[i], bound.parts[j])))
        for (i, x), (j, y) in bound.ring(graph):
            if (
                legal(bound.ring_mass, i, j, centres)
                and allowed[contributors[i]].any()
                and allowed[contributors[j]].any()
            ):
                rows.append((q, 1, i, j, ring_product(bound.parts[i], x, bound.parts[j], y)))
    counts = {}
    keys = MetricKeys().keys([s for *_, s in rows], workers=grant(), counts=counts)
    truth = owners["truth_key"].to_numpy().astype("S14")
    hits = {(q, r, i, j) for (q, r, i, j, _), key in zip(rows, keys, strict=True) if key and key == truth[q]}
    return np.asarray(sorted(hits), dtype=np.int64).reshape(-1, 4), counts, len(rows)


def usable(rows, contributors, idx, disjoint, train, deployment):
    """Both roles must survive, and every excluded owner must be absent in every role."""
    use = np.zeros((len(deployment), len(rows)), bool)
    for k, (q, _, i, j) in enumerate(rows):
        keep = deployment & train & disjoint[idx[q]]
        use[:, k] = (
            deployment[:, q] & keep[:, contributors[i]].any(axis=1) & keep[:, contributors[j]].any(axis=1)
        )
    return use


def main():
    scope = usage.Scope()
    owners, scans, idx, disjoint, train, deployment = cohorts()
    table = load_index(BASE, INDEX_SHA)
    positive, counts, n = witnesses(owners, scans, table, idx, disjoint, train)
    uses = usable(positive, table["owners"].to_list(), idx, disjoint, train, deployment)
    q, r = positive[:, :2].T
    support = {}
    for name, keep in (("training", train), ("control", ~train)):
        for label, route in (("bridge", 0), ("ring", 1)):
            selected = keep[q] & (r == route)
            sizes = [len(np.unique(q[selected & mask])) for mask in uses]
            support[name + "_" + label] = {
                "owners": len(np.unique(q[selected])),
                "pairs": int(selected.sum()),
                "deploy_min_median_max": np.quantile(sizes, [0, 0.5, 1]).tolist(),
            }
    print("support", support, "raw", n, "contributors", len(disjoint), "masks", len(deployment))
    ROOT.mkdir(parents=True, exist_ok=True)
    dst = ROOT / "witness.npz"
    require(not dst.exists(), "fresh output required")
    np.savez(dst, positive=positive, use=uses)
    result = {
        "owners": OWNER_SHA,
        "scans": SCAN_SHA,
        "index": INDEX_SHA,
        "domains": DOMAINS,
        "data": sha(dst),
        "script": sha(Path(__file__)),
        "summary": support,
        "counts": counts,
        "compatible": n,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "witness.json", result)
    print("witness", sha(ROOT / "witness.json"), result["usage"], result["process"])


if __name__ == "__main__":
    main()
