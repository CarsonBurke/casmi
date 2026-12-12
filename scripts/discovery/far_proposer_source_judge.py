"""Compare source exclusion to the locked baseline and to analytical size controls."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.far_panel_replay import (
    RELEASE,
    aggregates,
    bound,
    check_binding,
    grade_rows,
    inputs,
    load,
)
from scripts.discovery.far_proposer import INDEX_SHA
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_judge import ISSUED, Closure, lock
from scripts.discovery.far_proposer_run import ARMS, ISSUER
from scripts.discovery.far_proposer_source import SOURCE
from scripts.discovery.far_proposer_stress import DOMAINS, OUT, PARTNER, WORKER, eligible

STRESS = "f15643168219fcc10c188942f6223e9ea7194146c09f0623f4f4d0c6a163222b"


def sealed():
    original, counts = lock()
    listings = {"original": original}
    sizes = {"original": counts}
    proof = OUT / "issue.json"
    require(sha(proof) == STRESS, "unlocked stress listings")
    doc = json.loads(proof.read_bytes())
    require(
        doc["original"] == ISSUED and doc["partner"] == PARTNER and doc["profiles"] == DOMAINS,
        "changed policy",
    )
    require(doc["worker"] == sha(WORKER) and doc["issuer"] == sha(ISSUER), "issuer change")
    for name in ("matched", "strict"):
        paths = {}
        spec = doc["variants"][name]
        for arm in ARMS:
            path = OUT / f"{name}-{arm}.parquet"
            require(sha(path) == spec["proofs"][arm], "listing drift")
            metadata = pl.read_parquet_metadata(path)
            require(metadata["policy"] == name and metadata["projected_fit"] == DOMAINS, "wrong subset")
            paths[arm] = path
        listings[name] = paths
        sizes[name] = np.asarray(spec["routes"])
    require(
        np.all(sizes["matched"] <= counts) and np.all(sizes["strict"] <= sizes["matched"]),
        "unsupported treatment routes",
    )
    return listings, sizes


@lru_cache(maxsize=8192)
def miss(n, d, k):
    """Chance that a uniform d-subset of n owners excludes all k specified owners."""
    if k > n - d:
        return 0.0
    return float(np.prod((n - d - np.arange(k)) / (n - np.arange(k))))


def survive(n, d, left, right):
    return np.clip(
        1 - miss(n, d, len(left)) - miss(n, d, len(right)) + miss(n, d, len(left | right)), 0.0, 1.0
    )


def coverage(table, winners, variants, sources):
    """Restrict frozen witnesses. Every projection removes or retains parts, never adds."""
    n = len(sources)
    base = {name: np.array([name in record for record in sources]) for name in ("gnps", "enveda")}
    aux = {**base, "other": ~base["gnps"] & ~base["enveda"], "non_enveda": ~base["enveda"]}
    size = len(next(iter(variants.values())))
    support = {k: np.zeros(size, bool) for k in (*variants, *aux, "original", "large_bridge")}
    bounds = {k: np.zeros((size, 2)) for k in variants}
    owners = table["owners"]
    drawings = table["drawing"]
    for q, ids in winners.items():
        support["original"][q] = True
        for x in ids:
            a, b = divmod(x, len(table))
            if min(np.frombuffer(drawings[i], np.uint32)[0] for i in (a, b)) >= 4:
                support["large_bridge"][q] = True
            left, right = (owners[i].to_list() for i in (a, b))
            for name, mask in aux.items():
                support[name][q] |= mask[left].any() and mask[right].any()
            for name, masks in variants.items():
                allow = masks[q]
                support[name][q] |= allow[left].any() and allow[right].any()
                p = survive(n, int(allow.sum()), set(left), set(right))
                bounds[name][q, 0] = max(bounds[name][q, 0], p)
                bounds[name][q, 1] = min(1.0, bounds[name][q, 1] + p)
    require(not (support["strict"] & ~support["matched"]).any(), "veto grew support")
    return support, bounds


def difference(panel, family, a, b):
    result = aggregates(panel, family, a - b)
    return {k: [v["mrr25"], *v["mrr_ci95"]] for k, v in result.items()}


def audit():
    scope = usage.Scope()
    listings, sizes = sealed()
    meta = bound(RELEASE)
    for spec in listings.values():
        for arm, path in spec.items():
            check_binding(path, arm, meta["outputs"])
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    raw = load("query/test.parquet")
    refs = load("fit/owners.parquet")["molecule_id"]
    variants, profile = eligible(panel["opaque"], refs)
    rr = {
        name: {arm: grade_rows(pl.read_parquet(path), panel) for arm, path in spec.items()}
        for name, spec in listings.items()
    }
    table = load_index(BASE, INDEX_SHA)
    _, winners, _ = Closure(table).audit(raw.partition_by("molecule_id", maintain_order=True), panel)
    n = len(panel)
    supported, bounds = coverage(table, winners, variants, profile["source"].to_list()[n:])
    require(supported["original"].sum() == 234, "original changed")
    base = rr["original"]["query"]
    contrasts = {}
    for name, pair in rr.items():
        for arm, value in pair.items():
            require(np.all((value == 0) | supported[name]), f"unexpected match {name} {arm}")
        contrasts[name] = {
            "query": aggregates(panel, family, pair["query"]),
            "placebo": aggregates(panel, family, pair["placebo"]),
            "intensity": difference(panel, family, pair["query"], pair["placebo"]),
            "change": difference(panel, family, pair["query"], base),
        }
    natural = panel["naturally_absent"].to_numpy()
    deleted = (panel["regime"] == "C3").to_numpy() & ~natural
    domains = profile.head(n)
    extended = domains["lib"].list.contains("gnps-multiplex_ext").to_numpy()
    gnps = domains["source"].list.contains("gnps").to_numpy()
    instruments = domains["instrument_type"].to_list()
    with np.load(SOURCE / "roles.npz") as z:
        prox = z["closest"]
    masks = {
        "all": np.ones(n, bool),
        "natural": natural,
        "deleted": deleted,
        "controls": ~(natural | deleted),
        "natural_multiplex": natural & extended,
        "natural_other_gnps": natural & ~extended,
        "gnps": gnps,
        "other_sources": ~gnps,
        "natural_orbitrap": natural & np.array(["orbitrap" in v for v in instruments]),
        "natural_qtof": natural & np.array(["qtof" in v for v in instruments]),
        "natural_far": natural & (prox < 0.5),
        "natural_near": natural & (prox >= 0.5),
    }
    summaries = {}
    for name, sel in masks.items():
        if not sel.any():
            continue
        entry = {
            "n": int(sel.sum()),
            "families": len(np.unique(family[sel])),
            "closure": {k: int(v[sel].sum()) for k, v in supported.items()},
            "size_control": {k: v[sel].sum(axis=0).tolist() for k, v in bounds.items()},
            "n_fit": {k: np.quantile(v[sel].sum(axis=1), [0, 0.5, 1]).tolist() for k, v in variants.items()},
            "arms": {
                k: {
                    arm: [int((value[sel] > 0).sum()), float(value[sel].mean())]
                    for arm, value in pair.items()
                }
                for k, pair in rr.items()
            },
            "mass_supported": {k: int((routes[sel] > 0).sum()) for k, routes in sizes.items()},
        }
        summaries[name] = entry
        print(name, entry["n"], entry["closure"], entry["size_control"], entry["arms"])
    print("changes", {name: v["change"]["natural"] for name, v in contrasts.items()})
    report = {
        "original": ISSUED,
        "stress": STRESS,
        "judge": sha(Path(__file__)),
        "contrasts": contrasts,
        "summary": summaries,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(SOURCE / "grade.json", report)
    print(sha(SOURCE / "grade.json"), report["usage"], report["process"])


if __name__ == "__main__":
    audit()
