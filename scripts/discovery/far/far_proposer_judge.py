"""Post-lock scorer and full closure audit. No table or score here is a proposer input."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import product as cartesian
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.far_panel_replay import (
    RELEASE,
    aggregates,
    bound,
    check_binding,
    grade_rows,
    inputs,
    load,
)
from scripts.discovery.far_proposer import (
    INDEX_SHA,
    SIGNAL,
    Search,
    _pair_ranges,
    _score,
    centroids,
    donor_cosines,
    ordered,
    product,
    support,
    windows,
)
from scripts.discovery.far_proposer_grammar import BASE, cuts, drawings, load_index, require, sha
from scripts.discovery.far_proposer_run import ARMS, DEST, ISSUER

ISSUED = "a77b08efa0e0ef4dfab6367b2cb46646a4c02e787d002bbb1e3580cb54fdaf32"


def lock():
    """Check both listings before reading grading data."""
    path = DEST / "issue.json"
    require(sha(path) == ISSUED, "unsigned issue")
    doc = json.loads(path.read_bytes())
    require(doc["release"] == RELEASE and doc["index"] == INDEX_SHA, "changed release")
    archive, proof = (DEST / f for f in SIGNAL)
    require(
        sha(proof) == doc["signal"] and json.loads(proof.read_bytes())["signal"] == sha(archive), "fit drift"
    )
    offers = {}
    for arm in ARMS:
        offer = DEST / f"{arm}.parquet"
        summary = doc["arms"][arm]
        require(sha(offer) == summary["proposal"] and summary["issuer"] == sha(ISSUER), "proposal drift")
        require(summary["signal"] == doc["signal"] and summary["index"] == INDEX_SHA, "unverified features")
        offers[arm] = offer
    routes = doc["arms"]["query"]["routes"]
    require(routes == doc["arms"]["placebo"]["routes"], "mass mismatch")
    return offers, np.asarray(routes)


def legal(a, b, centres):
    """The same floating-point boundaries and left-right orientation as the issuer."""
    tol = windows(centres)
    return bool(np.any((centres - tol - a <= b) & (b <= centres + tol - a))) and bool(
        2 * a <= (centres + tol)[-1]
    )


class Closure:
    def __init__(self, table):
        self.lookup = defaultdict(list)
        for i, key in enumerate(table["skeleton"]):
            self.lookup[key].append(i)
        self.mass = table["mass"].to_numpy()
        self.drawings = table["drawing"].to_list()

    def candidates(self, graph, centres):
        """Every emitted graph has a bridge. Try each bridge of the answer, irrespective of its bond order."""
        witnesses = set()
        bridges = 0
        for pair in cuts(graph, judge=True):
            bridges += 1
            a, b = (part[1].tobytes() for part, _ in pair)
            require(len(a) and len(b), "unsupported answer certificate")
            for i, j in cartesian(self.lookup.get(a, ()), self.lookup.get(b, ())):
                witnesses.add((min(i, j), max(i, j)))
        matched = [(a, b) for a, b in sorted(witnesses) if legal(self.mass[a], self.mass[b], centres)]
        return bridges, len(witnesses), matched

    def audit(self, grouped, answers):
        rows, proofs = [], []
        for q, (graph, scans) in enumerate(zip(drawings(answers["smiles"]), grouped, strict=True)):
            if graph is None:
                rows.append((False, False, 0, 0, 0))
                continue
            bridges, n, matched = self.candidates(graph, centroids(scans))
            rows.append((True, bool(graph[0][:, 5].any()), bridges, n, len(matched)))
            for a, b in matched:
                proofs.append((q, a, b, product(self.drawings[a], self.drawings[b])))
        counts = {}
        keys = MetricKeys().keys([p[3] for p in proofs], workers=grant(), counts=counts) if proofs else []
        truth = answers["truth_key"].to_numpy().astype("S14")
        winners = defaultdict(list)
        for (q, a, b, _), key in zip(proofs, keys, strict=True):
            if key and key == truth[q]:
                winners[q].append(a * len(self.mass) + b)
        return np.asarray(rows, dtype=np.int64).T, winners, counts


def ranks(winners, table, raw, answers, sizes):
    """Post-lock explanation only. The raw inputs are rescored by the original policy."""
    result = np.zeros(len(answers), dtype=np.int64)
    if not winners:
        return result
    selected = sorted(winners)
    subset = raw.filter(pl.col("molecule_id").is_in(answers["molecule_id"].gather(selected).implode()))
    cosine = donor_cosines(subset, DEST / SIGNAL[0])
    spec = Search(table)
    grouped = subset.partition_by("molecule_id", maintain_order=True)
    for q, scans, sim in zip(selected, grouped, cosine, strict=True):
        require(scans["molecule_id"][0] == answers["molecule_id"][q], "rank order")
        centres = centroids(scans)
        donor = np.maximum.reduceat(sim[spec.idx], spec.off)
        side = spec.prior + support(scans, spec.grid)[spec.rep]
        ranges, size = _pair_ranges(spec.mass, centres)
        require(size == sizes[q], "route count drift")
        score, pairs = _score(ranges, size, spec.mass, centres, spec.atom, spec.allowed, side, donor)
        routes = ordered(score, pairs, spec.drawings)
        replay = [product(spec.drawings[a], spec.drawings[b]) for a, b in routes]
        require(replay == answers["smiles"][q].to_list(), "inconsistent replay")
        exact = np.flatnonzero(np.isin(pairs, winners[q]))
        require(len(exact) == len(winners[q]), "missing witness")
        k = exact[np.lexsort((pairs[exact], -score[exact]))[0]]
        result[q] = 1 + int(np.sum((score > score[k]) | ((score == score[k]) & (pairs < pairs[k]))))
    return result


def grade():
    scope = usage.Scope()
    offers, size = lock()
    meta = bound(RELEASE)
    for k, v in offers.items():
        check_binding(v, k, meta["outputs"])
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    truth = panel["truth_key"]
    require(truth.equals(load("judge/targets.parquet")["truth_key"]), "target order")
    raw = {k: load(k + "/test.parquet") for k in ARMS}
    responses = {k: pl.read_parquet(v) for k, v in offers.items()}
    rr = {k: grade_rows(v, panel) for k, v in responses.items()}
    report = {k: aggregates(panel, family, v) for k, v in rr.items()}
    print("issued", report, flush=True)
    delta = aggregates(panel, family, rr["query"] - rr["placebo"])
    query = raw["query"]
    require(query["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "query order")
    table = load_index(BASE, INDEX_SHA)
    measurements, winners, counts = Closure(table).audit(
        query.partition_by("molecule_id", maintain_order=True), panel
    )
    known, ring, cut, skeleton, gated = measurements
    oracle = np.array([i in winners for i in range(len(size))])
    for arm in ARMS:
        require(np.all((rr[arm] == 0) | oracle | (known == 0)), "unexplained hit")
    route_ranks = {k: ranks(winners, table, raw[k], responses[k], size) for k in ARMS}
    for arm in ARMS:
        require(np.all(~oracle | (route_ranks[arm] > 25) | (rr[arm] > 0)), "lost top-25 witness")
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    coverage = {}
    for label, sel in {
        "all": np.ones(len(size), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
        "cyclic": (known == 1) & (ring == 1),
        "acyclic": (known == 1) & (ring == 0),
    }.items():
        locked = sel & oracle
        coverage[label] = {
            "n": int(sel.sum()),
            "unsupported": int((known[sel] == 0).sum()),
            "has_bridge": int((cut[sel] > 0).sum()),
            "skeleton": int((skeleton[sel] > 0).sum()),
            "mass": int((gated[sel] > 0).sum()),
            "canonical": int(locked.sum()),
            "families": int(len(np.unique(family[locked]))),
            "offers": int((size[sel] > 0).sum()),
            "routes": int(size[sel].sum()),
            "median_routes": float(np.median(size[sel])),
            "reachable_median_routes": float(np.median(size[locked])) if locked.any() else None,
            "query": int((rr["query"][sel] > 0).sum()),
            "placebo": int((rr["placebo"][sel] > 0).sum()),
            "route_ranks": {k: np.sort(v[locked]).tolist() for k, v in route_ranks.items()},
        }
        if label in delta:
            coverage[label]["delta_mrr"] = delta[label]["mrr25"]
            coverage[label]["delta_ci"] = delta[label]["mrr_ci95"]
    print("coverage", coverage)
    lists = {k: responses[k]["smiles"].to_list() for k in ARMS}
    outputs = {
        "issuer": ISSUED,
        "judge": sha(Path(__file__)),
        "graded": report,
        "coverage": coverage,
        "mass_witnesses": int(gated.sum()),
        "exact_witnesses": int(sum(map(len, winners.values()))),
        "counts": counts,
        "different_lists": sum(a != b for a, b in zip(*lists.values(), strict=True)),
        "slots": {k: sum(map(len, v)) for k, v in lists.items()},
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(BASE / "grade.json", outputs)
    print("grade", sha(BASE / "grade.json"), outputs["process"], outputs["usage"])


if __name__ == "__main__":
    grade()
