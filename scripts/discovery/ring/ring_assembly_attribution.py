"""Post-lock factor attribution using only frozen ranking functions and legal witnesses."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.far_panel_replay import RELEASE, bound, check_binding, grade_rows, inputs, load
from scripts.discovery.far_proposer import (
    INDEX_SHA,
    SIGNAL,
    _pair_ranges,
    _score,
    centroids,
    donor_cosines,
    support,
)
from scripts.discovery.far_proposer_grammar import BASE, drawings, load_index, require, sha
from scripts.discovery.ring_assembly import ring_identity, ring_product
from scripts.discovery.ring_assembly_bound import RingBound, legal
from scripts.discovery.ring_assembly_judge import ISSUED, lock
from scripts.discovery.ring_assembly_run import ARMS, DEST
from scripts.discovery.ring_assembly_search import RingSearch, _by_bound, ordered_rings, secondary


def witnesses(oracle, panel, grouped):
    proofs = []
    for i, (graph, scans) in enumerate(zip(drawings(panel["smiles"]), grouped, strict=True)):
        if graph is None:
            continue
        centres = centroids(scans)
        for (a, x), (b, y) in oracle.ring(graph):
            if legal(oracle.ring_mass, a, b, centres):
                raw = ring_product(oracle.parts[a], x, oracle.parts[b], y)
                proofs.append((i, a, b, x, y, raw))
    keys = MetricKeys().keys([p[-1] for p in proofs], workers=grant())
    truth = panel["truth_key"].to_numpy().astype("S14")
    winners = defaultdict(dict)
    for (i, a, b, x, y, _), key in zip(proofs, keys, strict=True):
        if key and key == truth[i]:
            pair = a * len(oracle.parts) + b
            winners[i].setdefault(pair, set()).add((x, y))
    require(len(winners) == 44, "ring witness drift")
    return winners


def site_rank(a, b, valid):
    """Best distinct drawing position under the unchanged site ranking given this parent."""
    identities = set()
    for x, y, _ in sorted(secondary(a, b), key=lambda t: (t[2], t[0], t[1])):
        identities.add(ring_identity(a, x, b, y))
        if (x, y) in valid:
            return len(identities)
    raise ValueError("missing ring route")


def parent_ranks(drawings, scores, pairs, limit=25):
    """Exclude parents with no valid cross-join from the denominator."""
    found = {}
    for _, pair in _by_bound(scores, pairs):
        a, b = divmod(pair, len(drawings))
        if next(secondary(drawings[a], drawings[b]), None) is not None:
            found[pair] = len(found) + 1
            if len(found) == limit:
                break
    return found


def attribute(search, scans, cosine, issued, routes):
    centres = centroids(scans)
    donor = np.maximum.reduceat(cosine[search.idx], search.off)
    side = search.prior + support(scans, search.grid)[search.rep]
    ranges, n = _pair_ranges(search.ring_mass, centres)
    scores, pairs = _score(ranges, n, search.ring_mass, centres, search.atom, search.allowed, side, donor)
    replay, _ = ordered_rings(scores, pairs, search.drawings)
    require(replay == issued, "rank or product changed")
    ranks = parent_ranks(search.drawings, scores, pairs)
    positions = []
    for pair, valid in routes.items():
        a, b = divmod(pair, len(search.drawings))
        site = site_rank(search.drawings[a], search.drawings[b], valid)
        positions.append((ranks.get(pair, 26), site))
    p, s = np.asarray(positions).T
    return [p.min() == 1, p.min() <= 25, s.min() == 1, s.min() <= 25, np.any((p <= 25) & (s <= 25))]


def main():
    scope = usage.Scope()
    proposals = lock(DEST)
    release = bound(RELEASE)
    for k, offer in proposals.items():
        check_binding(offer, k, release["outputs"])
    _, panel, _ = inputs(release["population"])
    table = load_index(BASE, INDEX_SHA)
    search = RingSearch(table)
    data = {k: load(k + "/test.parquet") for k in ARMS}
    grouped = data["query"].partition_by("molecule_id", maintain_order=True)
    wins = witnesses(RingBound(table), panel, grouped)
    report = {}
    for arm, raw in data.items():
        require(raw["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "roster drift")
        output = pl.read_parquet(proposals[arm])
        hit = grade_rows(output, panel) > 0
        lists = output["smiles"].to_list()
        groups = raw.partition_by("molecule_id", maintain_order=True)
        cosine = donor_cosines(raw, BASE / "issued" / SIGNAL[0])
        results = np.asarray(
            [attribute(search, groups[i], cosine[i], lists[i], winners) for i, winners in wins.items()]
        )
        values = {}
        for group, mask in {"all": np.ones(len(wins), bool), "lost": ~hit[list(wins)]}.items():
            labels = ("parent1", "parent25", "site1", "site25", "both25")
            values[group] = {
                "n": int(mask.sum()),
                **dict(zip(labels, results[mask].sum(axis=0).tolist(), strict=True)),
            }
        report[arm] = values
    dst = DEST.parent / "attribution.json"
    receipt.write(
        dst,
        {
            "issuer": ISSUED,
            "script": sha(Path(__file__)),
            "results": report,
            "process": usage.process(),
            "usage": scope.report(),
        },
    )
    print(report, usage.process(), scope.report(), sha(dst))


if __name__ == "__main__":
    main()
