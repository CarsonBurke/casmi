"""After-lock graph factorization and paired grading. This module never enters the issuer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.structure.certify import certificate, csr_of
from scripts.discovery.complement_grammar import END, ROOT
from scripts.discovery.complement_run import ARMS, DOMAINS, RESULT, SIDES, WORKER
from scripts.discovery.complement_search import LINKS, composed, connectors
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed_judge import MIXED, Witness, audit, by_topology, projection
from scripts.discovery.cross_source_mixed_judge import validate as baseline
from scripts.discovery.cross_source_mixed_run import RESULT as PRIOR
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.far_panel_replay import RELEASE, aggregates, bound, grade_rows, inputs, load
from scripts.discovery.far_proposer import centroids, spelling, windows
from scripts.discovery.far_proposer_grammar import SITE, _part, _side, drawings, require, sha
from scripts.discovery.far_proposer_source_judge import difference
from scripts.discovery.far_proposer_stress import eligible

PROOF = "915727cdc3e2f9066a39d99ed03a6d8da8462761600c4f64630c98082b0a7a0c"


def verify():
    path = RESULT / "issue.json"
    require(sha(path) == PROOF, "open listings")
    spec = json.loads(path.read_bytes())
    direct = baseline()
    old = json.loads((PRIOR / "issue.json").read_bytes())
    require(
        spec["expanded"] == SIDES
        and spec["domains"] == DOMAINS
        and spec["links"] == LINKS
        and spec["cohort"] == RELEASE
        and spec["worker"] == sha(WORKER)
        and spec["runner"] == sha(WORKER.with_name("complement_run.py")),
        "changed policy",
    )
    offers = {}
    for name in ("matched", "strict"):
        views = spec["outputs"][name]
        require(views["views"] == old["outputs"][name]["views"], "changed donor projection")
        frames = {}
        for arm in ARMS:
            listing = RESULT / f"{name}-{arm}.parquet"
            require(sha(listing) == views[arm], "changed response")
            row = pl.read_parquet(listing)
            require(
                row["routes"].sum() == views["routes"] and row["families"].sum() == views["families"],
                "search drift",
            )
            prior = row.select("molecule_id", pl.col("direct").alias("smiles"))
            require(prior.equals(direct[name][arm]), "direct replay drift")
            for option in ("smiles", "direct", "extended"):
                frames[arm + "_" + option] = row.select("molecule_id", pl.col(option).alias("smiles"))
        offers[name] = frames
    return offers


def bitset(indices):
    return sum(1 << int(i) for i in indices)


@dataclass(frozen=True)
class Side:
    """An oriented bridge, outside atom mask and rooted heavy certificate."""

    outside: int
    inside: int
    skeleton: bytes


def sides(graph):
    atoms, ends, features = graph
    kinds = features[:, 0].copy()
    off, nbr, _ = csr_of(len(atoms), ends, kinds)
    for (a, b), (_, _, ring) in zip(ends, features, strict=True):
        if ring:
            continue
        for i, j in ((a, b), (b, a)):
            ids = _side(i, j, off, nbr)
            _, sk, _, _ = _part(atoms, ends, kinds, ids, False, True)
            require(len(sk), "uncertified terminal")
            yield Side(bitset(ids), int(j), sk.tobytes())


def center(graph, left, right):
    """Any positive gap between disjoint terminals of two bridges induces one connected subgraph."""
    atom, bonds, _ = graph
    keep = [i for i in range(len(atom)) if not (left.outside | right.outside) & (1 << i)]
    place = np.full(len(atom), -1, np.int64)
    place[keep] = np.arange(len(keep))
    require(place[left.inside] >= 0 and place[right.inside] >= 0, "missing connection port")
    label = atom[keep, 0].copy()
    label[place[left.inside]] |= SITE
    label[place[right.inside]] |= END
    edges = place[bonds]
    edges = edges[(edges >= 0).all(axis=1)]
    heavy = certificate(label, *csr_of(len(label), edges, np.ones(len(edges), np.int64)))
    require(len(heavy), "uncertified gap")
    return heavy.astype(np.uint32).tobytes()


@dataclass
class Gap:
    # Distances in heavy atoms. Direct neighbors count as zero. -1 is outside support.
    generated: bool = False
    measured: bool = False
    smallest: int = -1
    acyclic: int = -1
    cyclic: int = -1

    def include(self, n, cyclic):
        if self.smallest < 0 or n < self.smallest:
            self.smallest = n
        if cyclic:
            if self.cyclic < 0 or n < self.cyclic:
                self.cyclic = n
        elif self.acyclic < 0 or n < self.acyclic:
            self.acyclic = n


@dataclass
class Entry:
    any: Gap = field(default_factory=Gap)
    substantive: Gap = field(default_factory=Gap)
    typed: bool = False
    positive_mass: bool = False
    full_key: bool = False


class Finder:
    def __init__(self, table, tables, links):
        self.terms = Witness(table, tables)
        self.atom = table["atom"].to_numpy()
        self.links = by_topology(links["skeleton"])
        self.mass = links["mass"].to_numpy()
        self.acid = links["acid"].to_numpy()
        self.last = links["last"].to_numpy()
        self.drawn = links["drawing"].to_list()
        self.text = links["text"].to_list()
        self.max_n = max(np.frombuffer(k, np.uint32)[0] for k in self.links)

    def possible(self, graph, flags, centres):
        state = Entry()
        generated, measured = [], []
        for side in sides(graph):
            g = self.terms.s.get(side.skeleton, ())
            m = [i for i in self.terms.m.get(side.skeleton, ()) if flags[i]]
            if g:
                generated.append((side, g))
            if m:
                measured.append((side, m))
            state.any.generated |= bool(g)
            state.any.measured |= bool(m)
            if side.outside.bit_count() >= 4:
                state.substantive.generated |= bool(g)
                state.substantive.measured |= bool(m)
        ring = bitset(np.flatnonzero(graph[0][:, 5]))
        all_atoms = (1 << len(graph[0])) - 1
        low, high = centres - windows(centres), centres + windows(centres)
        parts = set()
        for L, g in generated:
            for R, m in measured:
                if L.outside & R.outside:
                    continue
                gap = all_atoms ^ (L.outside | R.outside)
                n = gap.bit_count()
                state.any.include(n, bool(gap & ring))
                if min(L.outside.bit_count(), R.outside.bit_count()) >= 4:
                    state.substantive.include(n, bool(gap & ring))
                if n == 0 or n > self.max_n:
                    continue
                for k in self.links.get(center(graph, L, R), ()):
                    for j in g:
                        if (j < self.terms.a) != self.acid[k]:
                            continue
                        front = self.terms.offset[j] + self.mass[k]
                        for i in m:
                            if self.atom[i] not in (0, 2, 3, 4, 5) or (self.last[k] and self.atom[i]):
                                continue
                            state.typed = True
                            mass = self.terms.mass[i]
                            if ((low - mass <= front) & (front <= high - mass)).any():
                                parts.add((j, k, i))
        state.positive_mass = bool(parts)
        return state, parts

    def examples(self, parts):
        for j, k, i in sorted(parts):
            a, b = self.terms.synthetic[j], self.terms.opened[i]
            key = composed(a, self.drawn[k], b)
            yield key, spelling(a) + "-" + self.text[k] + "-" + spelling(b)


def audit_links(table, bits, tables, masks, panel, groups):
    flags = {name: projection(table, bits, m) for name, m in masks.items()}
    finder = Finder(table, tables, connectors(ROOT))
    rows = {name: [] for name in masks}
    products = {}
    checks = []
    nroutes = 0
    for q, (graph, scans) in enumerate(zip(drawings(panel["smiles"]), groups, strict=True)):
        require(graph is not None, "missing graph")
        centres = centroids(scans)
        for name, (active, fold) in flags.items():
            entry, parts = finder.possible(graph, active[fold[q]], centres)
            nroutes += len(parts)
            rows[name].append(entry)
            for key, smiles in finder.examples(parts):
                ix, _ = products.setdefault(key, (len(products), smiles))
                checks.append((q, entry, ix))
    names = [v[1] for v in products.values()]
    keys = MetricKeys().keys(names, workers=grant()) if names else []
    truth = panel["truth_key"].to_numpy().astype("S14")
    for q, entry, ix in checks:
        entry.full_key |= bool(keys[ix] and keys[ix] == truth[q])
    return rows, {"route_count": nroutes, "unique_drawings": len(products)}


def minimum(rows):
    """All counts include the unsupported. The gap bins partition the same denominator."""
    d = np.array([g.smallest for g in rows], np.int64)
    return {
        "n": len(rows),
        "lacking_generated": sum(not g.generated for g in rows),
        "lacking_measured": sum(not g.measured for g in rows),
        "only_overlap": sum(g.generated and g.measured and g.smallest < 0 for g in rows),
        "acyclic_available": sum(g.acyclic >= 0 for g in rows),
        "requires_ring": sum(g.acyclic < 0 and g.cyclic >= 0 for g in rows),
        "distance": {
            "none": int((d < 0).sum()),
            **{str(i): int((d == i).sum()) for i in range(4)},
            "4-6": int(((d >= 4) & (d <= 6)).sum()),
            "7+": int((d >= 7).sum()),
        },
    }


def describe(index, entries, trials, old, votes):
    def count(val):
        return int(np.sum(index & val))

    linked = np.array([e.typed for e in entries])
    mass = np.array([e.positive_mass for e in entries])
    support = np.array([e.full_key for e in entries])
    either = linked | trials[:, 3]
    no_key = ~(support | old)
    before = votes["query_direct"] > 0
    after = votes["query_smiles"] > 0
    solo = votes["query_extended"] > 0
    summary = {
        "n": int(index.sum()),
        "prior_paired": count(trials[:, 3]),
        "prior_key": count(old),
        "extended_paired": count(linked),
        "extended_mass": count(mass),
        "extended_key": count(support),
        "either_paired": count(either),
        "either_key": count(~no_key),
        "new_key": count(support & ~old),
        "new_hits": count(after & ~old),
        "new_hits_separate": count(solo & ~old),
        "hits_direct": count(before),
        "hits_extended": count(solo),
        "hits_merged": count(after),
        "added": count(after & ~before),
        "lost": count(before & ~after),
        "visible": count(votes["visible_smiles"] > 0),
        "rr": float(votes["query_smiles"][index].mean()),
    }
    report = {"totals": summary}
    for kind in ("any", "substantive"):
        report[kind] = minimum([getattr(entries[i], kind) for i in np.flatnonzero(index)])
        report["outside_both_" + kind] = minimum(
            [getattr(entries[i], kind) for i in np.flatnonzero(index & no_key)]
        )
    # Exactly one reason for every original miss, including failures beyond connector scope.
    categories = {}
    for i in np.flatnonzero(index & ~old):
        entry = entries[i]
        gap = entry.any
        if support[i]:
            reason = "new"
        elif entry.positive_mass:
            reason = "canonical_key"
        elif entry.typed:
            reason = "exact_mass"
        elif gap.smallest == 0:
            reason = "direct_heavy_only"
        elif gap.acyclic > 0:
            reason = "uncovered_acyclic"
        elif gap.cyclic > 0:
            reason = "ring_only"
        elif gap.generated and gap.measured:
            reason = "overlap"
        elif not gap.generated:
            reason = "no_generated"
        else:
            reason = "no_measured"
        categories[reason] = categories.get(reason, 0) + 1
    report["prior_unreachable"] = categories
    return report


def run():
    scope = usage.Scope()
    listings = verify()
    print("Verified all direct replays and donor projections", flush=True)
    meta = bound(RELEASE)
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    raw = load("query/test.parquet")
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(roster.equals(panel["opaque"]), "unaligned IDs")
    masks, _ = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    groups = raw.partition_by("molecule_id", maintain_order=True)
    _, tables = policy()
    inventory = expanded()
    tests, old, _, n = audit(*inventory, tables, masks, panel, groups)
    records, counts = audit_links(*inventory, tables, masks, panel, groups)
    print("Witnesses", n, counts, flush=True)
    natural = panel["naturally_absent"].to_numpy()
    deleted = (panel["regime"] == "C3").to_numpy() & ~natural
    strata = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": deleted,
        "controls": ~natural & ~deleted,
    }
    result = {}
    for name, offers in listings.items():
        entries = records[name]
        support = np.array([e.full_key for e in entries])
        votes = {k: grade_rows(v, panel) for k, v in offers.items()}
        for key, scores in votes.items():
            option = key.split("_")[-1]
            bounds = {"extended": support, "direct": old[name], "smiles": old[name] | support}
            require(not np.any((scores > 0) & ~bounds[option]), "offer outside verified coverage")
        summary = {}
        for k, mask in strata.items():
            report = describe(mask, entries, tests[name], old[name], votes)
            summary[k] = report
            print(name, k, report["totals"], flush=True)
            if k == "natural":
                print(report["prior_unreachable"], report["any"], report["substantive"])
        contrasts = {}
        for target, control in [
            ("query_smiles", "visible_smiles"),
            ("query_extended", "visible_extended"),
            ("query_direct", "visible_direct"),
            ("query_smiles", "query_direct"),
        ]:
            contrasts[target + "-vs-" + control] = difference(panel, family, votes[target], votes[control])
        result[name] = {
            "summary": summary,
            "arms": {k: aggregates(panel, family, v) for k, v in votes.items()},
            "changes": contrasts,
        }
    grade = {
        "offers": PROOF,
        "prior": MIXED,
        "judge": sha(Path(__file__)),
        "prior_witnesses": n,
        "extended_witnesses": counts,
        "grades": result,
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = ROOT / "grade.json"
    require(not path.exists(), "refusing to overwrite grade")
    receipt.write(path, grade)
    print(sha(path), grade["usage"], grade["process"])


if __name__ == "__main__":
    run()
