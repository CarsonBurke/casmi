"""Extract positive decomposition labels from compact fit owners alone."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from casmi.structure.certify import certificate, csr_of
from scripts.discovery.complement_grammar import END
from scripts.discovery.complement_grammar import ROOT as BASE
from scripts.discovery.complement_search import LINKS, connectors
from scripts.discovery.cross_source_index import LOCK
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.far_proposer import centroids, windows
from scripts.discovery.far_proposer_grammar import (
    OWNER_SHA,
    SCAN_SHA,
    SITE,
    _part,
    _side,
    drawings,
    require,
    sha,
)
from scripts.discovery.far_proposer_stress import DOMAINS, eligible
from scripts.discovery.parent_rank_witness import cohorts

ROOT = Path("data/tmp/discovery_complement_learn_20261211")


def mask_for(ids):
    return sum(1 << int(i) for i in ids)


@dataclass
class Terminal:
    mask: int
    port: int
    g: int
    element: int


def terminals(graph, generated, max_g):
    atom, bonds, features = graph
    kinds = features[:, 0].copy()
    off, nbr, _ = csr_of(len(atom), bonds, kinds)
    for (a, b), (order, _, ring) in zip(bonds, features, strict=True):
        if ring or order != 1:
            continue
        for x, y in ((a, b), (b, a)):
            if atom[x, 0] not in (0, 2, 3, 4, 5):
                continue
            ids = _side(x, y, off, nbr)
            if atom[ids, 3].sum():
                continue
            g = -1
            if len(ids) <= max_g and atom[x, 0] in (0, 2, 3):
                code, _, _, _ = _part(atom, bonds, kinds, ids, False, False)
                require(len(code), "failed terminal")
                g = generated.get(code.tobytes(), -1)
            yield Terminal(mask_for(ids), int(y), g, int(atom[x, 0]))


def linker(graph, outside, first, last):
    atoms, edges, features = graph
    keep = [j for j in range(len(atoms)) if not ((1 << j) & outside)]
    place = np.full(len(atoms), -1, np.int64)
    place[keep] = np.arange(len(keep))
    require(place[first] >= 0 and place[last] >= 0, "lost port")
    sub = atoms[keep]
    labels = sub[:, 0] | sub[:, 2] << 4 | (sub[:, 3] + 16) << 8 | sub[:, 4] << 14
    labels[place[first]] |= SITE
    labels[place[last]] |= END
    ends = place[edges]
    ok = (ends >= 0).all(axis=1)
    sig = certificate(labels, *csr_of(len(keep), ends[ok], features[ok, 0]))
    require(len(sig), "missing bridge")
    return sig.astype(np.uint32).tobytes()


class Label:
    def __init__(self, tables, links):
        generated = pl.concat(tables[:2])
        self.gen = {k: i for i, k in enumerate(generated["drawing"])}
        self.link = {(a, d): k for k, (a, d) in enumerate(links.select("acid", "drawing").iter_rows())}
        self.max_g = max(int(np.frombuffer(k, np.uint32)[0]) for k in self.gen)
        self.max_link = max(int(np.frombuffer(k, np.uint32)[0]) for _, k in self.link)
        self.acid = len(tables[0])
        self.last = links["last"].to_numpy()

    def cuts(self, graph):
        choices = list(terminals(graph, self.gen, self.max_g))
        possible = set()
        for left in choices:
            if left.g < 0:
                continue
            for right in choices:
                if left.mask & right.mask:
                    continue
                outside = left.mask | right.mask
                size = len(graph[0]) - outside.bit_count()
                if size <= 0 or size > self.max_link:
                    continue
                code = linker(graph, outside, left.port, right.port)
                k = self.link.get((left.g < self.acid, code), -1)
                if k >= 0 and (right.element == 0 or self.last[k] == 0):
                    possible.add((left.g, k, right.element))
        return sorted(possible)


def main():
    scope = usage.Scope()
    owners, scans, _, _, train, _ = cohorts()
    from scripts.discovery.far_proposer_stress import SOURCE

    roster = pl.read_parquet(SOURCE / "domains.parquet", columns=["molecule_id"])["molecule_id"].head(739)
    deployments, _ = eligible(roster, owners["molecule_id"])
    _, tables = policy()
    links = connectors(BASE)
    label = Label(tables, links)
    responses = []
    supported = 0
    for q, (graph, raw) in enumerate(
        zip(drawings(owners["smiles"]), scans.partition_by("molecule_id", maintain_order=True), strict=True)
    ):
        if graph is None:
            continue
        atom = graph[0]
        mass = (ELEMENT_MASSES[atom[:, 0]] + atom[:, 2] * ELEMENT_MASSES[1]).sum()
        centres = centroids(raw)
        if not (abs(centres - mass) <= windows(centres)).any():
            continue
        supported += 1
        for i, k, z in label.cuts(graph):
            responses.append((q, i, k, z))
    rows = np.array(responses, np.int64).reshape(-1, 4)
    questions = np.unique(rows[:, 0])
    summary = {
        "mass": supported,
        "owners": len(questions),
        "train": int(train[questions].sum()),
        "control": int((~train[questions]).sum()),
        "paths": len(rows),
        "primitives": len(np.unique(rows[:, 1])),
        "links": len(np.unique(rows[:, 2])),
    }
    for name, masks in deployments.items():
        n = np.unique(masks, axis=0)[:, questions].sum(axis=1)
        summary[name] = np.quantile(n, [0, 0.5, 1]).tolist()
    print(summary)
    ROOT.mkdir(exist_ok=True)
    out = ROOT / "positive.npy"
    require(not out.exists(), "fresh location")
    np.save(out, rows)
    proof = {
        "index": LOCK,
        "links": LINKS,
        "owners": OWNER_SHA,
        "scans": SCAN_SHA,
        "source": DOMAINS,
        "script": sha(Path(__file__)),
        "data": sha(out),
        "summary": summary,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "positive.json", proof)
    print(sha(ROOT / "positive.json"), proof["usage"], proof["process"])


if __name__ == "__main__":
    main()
