"""Blind ring writer. One staged physical input, signed fit measurements, no panel imports."""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from casmi import receipt, usage
from scripts.discovery.far_proposer import (
    HYDROGEN,
    INDEX_SHA,
    SIGNAL,
    Search,
    _pair_ranges,
    _score,
    centroids,
    decode,
    donor_cosines,
    owner_index,
    spelling,
    support,
)
from scripts.discovery.far_proposer_grammar import OWNER_SHA, PAIR, SCAN_SHA, load_index, require, sha
from scripts.discovery.ring_assembly import ring_identity, sites

SIGNAL_SHA = "f34dd6a9f8ae006e5c486096a25a662dd100b6b2461b57f0b23b512b2fe7406f"


@lru_cache(maxsize=8192)
def _positions(raw):
    """Return secondary attachment and distance to primary. No loss of site isomers."""
    root, labels, ends, _ = decode(raw)
    adjacent = [[] for _ in labels]
    for a, b in ends.tolist():
        adjacent[a].append(b)
        adjacent[b].append(a)
    distance = [-1] * len(labels)
    distance[root] = 0
    queue = [root]
    for v in queue:
        for w in adjacent[v]:
            if distance[w] == -1:
                distance[w] = distance[v] + 1
                queue.append(w)
    return [(site, distance[site], int(labels[site]) & 15) for site in sites(raw)]


def secondary(a, b):
    for x, left, atom in _positions(a):
        for y, right, other in _positions(b):
            if left + right:
                length = left + right + 2
                penalty = 0.75 * max(5 - length, length - 6, 0) + 2 * (atom != 0 and other != 0)
                yield x, y, penalty


def _by_bound(scores, pairs, batch=64):
    """Descending score then ascending route id, sorting only necessary prefixes and ties."""
    start = 0
    while start < len(scores):
        if start + batch >= len(scores):
            subset = np.arange(len(scores))
        else:
            cutoff = np.partition(scores, -start - batch)[-start - batch]
            subset = np.flatnonzero(scores >= cutoff)
        order = subset[np.lexsort((pairs[subset], -scores[subset]))]
        for i in order[start:]:
            yield -float(scores[i]), int(pairs[i])
        start = len(order)
        batch *= 2


def ordered_rings(scores, pairs, drawings, limit=25):
    """Exact best-first search. A completed route never exceeds its primary pair's score."""
    pending, unique = [], {}
    n = len(drawings)
    expanded = 0
    parents = iter(_by_bound(scores, pairs))
    current = next(parents, None)
    while len(unique) < limit and (pending or current is not None):
        if current is not None and (not pending or current <= pending[0][:2]):
            bound, pair = current
            left, right = divmod(pair, n)
            for x, y, penalty in secondary(drawings[left], drawings[right]):
                heapq.heappush(pending, (bound + penalty, pair, x, y))
            expanded += 1
            current = next(parents, None)
        else:
            _, pair, x, y = heapq.heappop(pending)
            left, right = divmod(pair, n)
            key = ring_identity(drawings[left], x, drawings[right], y)
            unique.setdefault(key, None)
    return [spelling(key) for key in unique], expanded


class RingSearch(Search):
    def __init__(self, table):
        super().__init__(table)
        self.ring_mass = self.mass - HYDROGEN

    def propose(self, scans, cosine):
        centres = centroids(scans)
        if not len(centres):
            return [], 0, 0
        donor = np.maximum.reduceat(cosine[self.idx], self.off)
        side = self.prior + support(scans, self.grid)[self.rep]
        ranges, size = _pair_ranges(self.ring_mass, centres)
        scores, pairs = _score(ranges, size, self.ring_mass, centres, self.atom, self.allowed, side, donor)
        proposals, expanded = ordered_rings(scores, pairs, self.drawings)
        return proposals, size, expanded


def check_fit(root):
    files = {"test.parquet", *("fit/" + name for name in (*PAIR, *SIGNAL, "owners.parquet", "scans.parquet"))}
    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} == files
        and not any(p.is_symlink() for p in root.rglob("*")),
        "unapproved inputs",
    )
    fit = root / "fit"
    archive, proof = (fit / name for name in SIGNAL)
    require(sha(proof) == SIGNAL_SHA, "unbound fit signal")
    require(
        json.loads(proof.read_bytes())
        == {
            "owners": OWNER_SHA,
            "scans": SCAN_SHA,
            "signal": sha(archive),
            "builder": sha(Path(__file__).parents[1].joinpath("far/far_proposer.py")),
        },
        "signal drift",
    )
    require(sha(fit / "owners.parquet") == OWNER_SHA and sha(fit / "scans.parquet") == SCAN_SHA, "fit drift")
    return archive


def binding(query):
    return {
        "casmi.raw": sha(query),
        "casmi.fit_scans": SCAN_SHA,
        "casmi.fit_owners": OWNER_SHA,
        "index": INDEX_SHA,
        "signal": SIGNAL_SHA,
        "issuer": sha(Path(__file__)),
        "chemistry": sha(Path(__file__).with_name("ring_assembly.py")),
    }


def issue(root, output):
    archive = check_fit(root)
    raw = pl.read_parquet(root / "test.parquet")
    names, _ = owner_index(raw)
    search = RingSearch(load_index(root / "fit", INDEX_SHA))
    donors = donor_cosines(raw, archive)
    proposals, counts, expanded = [], [], []
    for group, cosine in zip(raw.partition_by("molecule_id", maintain_order=True), donors, strict=True):
        row, n, visits = search.propose(group, cosine)
        proposals.append(row)
        counts.append(n)
        expanded.append(visits)
    frame = pl.DataFrame(
        {"molecule_id": names, "smiles": proposals},
        schema={"molecule_id": pl.String, "smiles": pl.List(pl.String)},
    )
    require(len(frame) == 739 and not output.exists(), "proposal contract")
    metadata = binding(root / "test.parquet")
    frame.write_parquet(output, metadata=metadata)
    report = {
        **metadata,
        "proposal": sha(output),
        "pairs": counts,
        "expanded": expanded,
        "slots": sum(map(len, proposals)),
        "process": usage.process(),
    }
    receipt.write(output.with_suffix(".json"), report)
    print(report["process"], "pairs", sum(counts), "expanded", sum(expanded), "slots", report["slots"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    issue(args.root, args.output)
