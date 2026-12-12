"""Exact structural witnesses before truncation for the frozen compact 304 release.

Only the compact training split is admitted. The caller obtains no ranked proposals.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.certify import csr_of
from scripts.discovery import generated_competition_read as grade
from scripts.discovery import generated_search as generator
from scripts.discovery import generated_search_lock as search
from scripts.discovery.complement_judge import Side, bitset, center
from scripts.discovery.cross_source_judge import policy, postings
from scripts.discovery.cross_source_mixed_judge import LEVELS, Witness
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.far_proposer import INDEX_SHA, centroids, product
from scripts.discovery.far_proposer_grammar import (
    BASE,
    FIT,
    OWNER_SHA,
    _part,
    _side,
    drawings,
    load_index,
    require,
    sha,
)
from scripts.discovery.far_proposer_stress import partner
from scripts.discovery.ring_assembly import ring_product
from scripts.discovery.ring_assembly_bound import RingBound, legal

ROOT = Path("data/tmp/discovery_compact_reach_20261211")
GRADE = "0ad5d74f06d057cf993f022c0965ffb202c4221ab96b2e2f7f17c9b38badb86e"
BUDGET = 300
FAMILIES = ("bridge", "ring", "mixed", "pure")


def responsibility():
    """Verify the raw read and projection, before any post-lock target access."""
    summary = json.loads(checked(grade.OUT, GRADE).read_bytes())
    require(
        summary["issue"] == grade.ISSUE
        and summary["support"]["available"] == 0
        and summary["support"]["formula_available"] == 288,
        "raw outcome mismatch",
    )
    views, scans, _, _, plans, r = grade.run.lock(grade.ISSUE)
    require(sum(views["real"]["names"].list.len()) == 22470, "nomination drift")
    held = np.flatnonzero(plans["held"])
    train = plans["train_keep"]
    require(
        len(held) == 304
        and (held % 5 != 2).all()
        and int(train.sum()) == 1124
        and len(np.unique(r.family[held])) == 232
        and len(np.unique(r.source_ids[held])) == 1,
        "unknown compact role",
    )
    require(all(np.array_equal(r.donors(int(i), train), train) for i in held), "heterogeneous observations")
    require(
        np.array_equal(scans["molecule_id"].unique(maintain_order=True).to_numpy(), r.owner[held]),
        "changed scans",
    )
    _, registration = search.lock()
    history = registration["search"]["groups"]
    cohort = [entry for entry in history if entry["mask"] == generator.digest(train)]
    require(len(cohort) == 1 and np.array_equal(cohort[0]["ordinals"], held), "wrong held group")
    require(
        np.array_equal(
            np.unique(np.vstack([r.donors(q, train) for q in plans["ordinals"]]), axis=0).any(axis=0), train
        ),
        "projection changed",
    )
    return pl.Series("molecule_id", r.owner[held]), scans, train, cohort[0]["input"]


def projected(table, labels, keep, expected, root):
    # The held group contributes the entire legal donor set. Apply both filtering stages
    # as in generated_search.prepare, and require a byte-exact input match without skeletons.
    first, local = generator.bank(table, labels, keep)
    second, _ = generator.bank(first, local, np.ones(int(keep.sum()), bool))
    path = root / "replay.arrow"
    second.drop("skeleton").write_ipc(path)
    require(sha(path) == expected, "projected dictionary drift")
    return second


def bridges(graph):
    """Retain all orientations and ignore bond order in the necessary heavy test."""
    atoms, edges, feat = graph
    kind = feat[:, 0].copy()
    off, nbr, _ = csr_of(len(atoms), edges, kind)
    terminals = []
    splits = []
    for (a, b), is_ring in zip(edges, feat[:, 2], strict=True):
        if is_ring:
            continue
        pair = []
        for u, v in ((a, b), (b, a)):
            vertices = _side(u, v, off, nbr)
            part = _part(atoms, edges, kind, vertices, False, True)
            require(len(part[1]), "uncertified heavy terminal")
            terminals.append(Side(bitset(vertices), int(v), part[1].tobytes()))
            pair.append((part, atoms[v, 0]))
        splits.append(pair)
    return splits, terminals


def middle(graph):
    """Remove the terminal OH of a primitive parent and mark both external bonds."""
    atoms, ends, _ = graph
    terminal = len(atoms) - 1
    (bond,) = np.flatnonzero((ends == terminal).any(axis=1))
    last = int(ends[bond].sum() - terminal)
    require(
        atoms[terminal, 0] == 3 and atoms[terminal, 2] == 1 and atoms[0, 0] in (2, 3), "linker port mismatch"
    )
    return center(graph, Side(0, 0, b""), Side(1 << terminal, last, b""))


class Pure:
    """Invert Policy.write on terminal roles and the optional oriented residue."""

    def __init__(self, spec, tables, parents):
        self.left, self.right = postings(tables)
        self.spec = spec
        self.by_center = defaultdict(list)
        self.max_size = 0
        for k, graph in enumerate(parents, 1):
            require(graph is not None, "missing fixed linker graph")
            self.max_size = max(self.max_size, len(graph[0]) - 1)
            self.by_center[middle(graph)].append(k)
        require(sum(map(len, self.by_center.values())) == len(tables[2]), "incomplete link dictionary")

    def paths(self, graph, terminals):
        left = [(a, self.left[a.skeleton]) for a in terminals if a.skeleton in self.left]
        right = [(b, self.right[b.skeleton]) for b in terminals if b.skeleton in self.right]
        paths = set()
        nonoverlap = False
        for a, xs in left:
            for b, ys in right:
                if a.outside & b.outside:
                    continue
                nonoverlap = True
                size = len(graph[0]) - (a.outside | b.outside).bit_count()
                if size > self.max_size:
                    continue
                links = (0,) if not size else self.by_center.get(center(graph, a, b), ())
                for k in links:
                    for x in xs:
                        for y in ys:
                            paths.add((k * len(self.spec.acid) + x) * len(self.spec.base) + y)
        return paths, {"any_acid": bool(left), "any_base": bool(right), "nonoverlap": nonoverlap}

    def filter(self, paths, centres):
        if not paths or not len(centres):
            return []
        # The forward code uses searchsorted on left mass around centre minus
        # right mass. Reproduce its exact floating-point endpoint convention.
        codes = np.asarray(sorted(paths), np.int64)
        left, right, k = self.spec.parts(codes)
        front = self.spec.acid[left] + self.spec.link[k]
        end = self.spec.base[right]
        valid = np.zeros(len(codes), bool)
        for v in centres:
            tol = max(0.005, 15e-6 * v)
            valid |= (v - tol - end <= front) & (front <= v + tol - end)
        return list(map(int, codes[valid]))


def parent_paths(bound, splits, graph, centres):
    pairs = set()
    for split in splits:
        left, right = (bound.keys.get(x[1].tobytes(), ()) for x, _ in split)
        for i in left:
            for j in right:
                pairs.add((min(i, j), max(i, j)))
    rings = bound.ring(graph)
    bridge_terms = [
        product(bound.parts[i], bound.parts[j]) for i, j in sorted(pairs) if legal(bound.mass, i, j, centres)
    ]
    ring_terms = [
        ring_product(bound.parts[i], x, bound.parts[j], y)
        for (i, x), (j, y) in rings
        if legal(bound.ring_mass, i, j, centres)
    ]
    return bridge_terms, ring_terms, bool(pairs), bool(rings)


class Grammar:
    def __init__(self, base, mixed, spec, tables, parents):
        self.measured = RingBound(base)
        self.mixed = Witness(mixed, tables)
        self.flags = mixed["partners"].to_numpy()
        require(self.flags.min() > 0 and self.flags.max() <= 3, "incorrect projected site flags")
        self.pure = Pure(spec, tables, parents)

    def invert(self, graph, centres):
        splits, terminals = bridges(graph)
        bridge, rings, b, r = parent_paths(self.measured, splits, graph, centres)
        states, routes = self.mixed.check(self.flags, splits, centres)
        combo = [product(self.mixed.opened[i], self.mixed.synthetic[j]) for i, j in routes]
        unfiltered, details = self.pure.paths(graph, terminals)
        active = self.pure.filter(unfiltered, centres)
        pure = [self.pure.spec.write(code) for code in active]
        match = {"bridge": b, "ring": r, "mixed": bool(states[3]), "pure": bool(unfiltered)}
        diagnostics = {"mixed_" + k: bool(v) for k, v in zip(LEVELS, states, strict=True)}
        diagnostics.update({"pure_" + k: v for k, v in details.items()})
        diagnostics["bridge_present"] = bool(splits)
        diagnostics["cycle_present"] = bool(graph[0][:, 5].any())
        return match, dict(bridge=bridge, ring=rings, mixed=combo, pure=pure), diagnostics


def cached_keys(candidates, store, cap):
    """At most cap new spellings, one batched shared-store call across all owners."""
    spells = sorted(set(candidates))
    if not spells:
        return {}, {"distinct": 0, "new": 0, "unresolved": 0}
    resolved = dict(store.held(pl.Series("smiles", spells)).iter_rows())
    todo = [x for x in spells if x not in resolved][:cap]
    if todo:
        resolved.update(zip(todo, store.keys(todo, workers=grant(), chunk=16), strict=True))
    return resolved, {"distinct": len(spells), "new": len(todo), "unresolved": len(spells) - len(resolved)}


def audit(grammar, panel, groups):
    n = len(panel)
    details = Counter()
    cases = []
    known = np.zeros(n, bool)
    measured = np.zeros(n, bool)
    structural = np.zeros((len(FAMILIES), n), bool)
    legal_count = np.zeros_like(structural, dtype=np.int64)
    for q, (graph, raw) in enumerate(zip(drawings(panel["smiles"]), groups, strict=True)):
        centres = centroids(raw)
        measured[q] = bool(len(centres))
        if graph is None:
            continue
        known[q] = True
        match, offers, trace = grammar.invert(graph, centres)
        details.update(trace)
        for j, name in enumerate(FAMILIES):
            structural[j, q] = match[name]
            legal_count[j, q] = len(offers[name])
            cases.extend((j, q, spelling) for spelling in offers[name])
    keys, usage_stats = cached_keys((item[2] for item in cases), MetricKeys(), BUDGET)
    truth = panel["truth_key"].to_numpy().astype("S14")
    exact = np.zeros_like(structural)
    unknown = np.zeros_like(structural)
    for j, q, s in cases:
        if s not in keys:
            unknown[j, q] = True
        elif keys[s] and keys[s] == truth[q]:
            exact[j, q] = True
    unknown |= (~known & measured)[None, :]
    legal_ = legal_count > 0
    require(np.all(exact <= legal_) and np.all(legal_ <= structural), "inconsistent screens")

    def stats(indices):
        slots = legal_count[indices]
        hit = exact[indices].any(axis=0)
        possible = (exact[indices] | unknown[indices]).any(axis=0)
        return dict(
            structural=int(structural[indices].any(axis=0).sum()),
            mass=int((slots > 0).any(axis=0).sum()),
            witnesses=int(slots.sum()),
            confirmed=int(hit.sum()),
            upper=int(possible.sum()),
            one_leg_only=int((hit & (exact.sum(axis=0) == 1)).sum()),
        )

    arms = {name: stats([j]) for j, name in enumerate(FAMILIES)}
    arms["parent"] = stats([0, 1])
    arms["any"] = stats([0, 1, 2, 3])
    return {
        "n": n,
        "scorable": int(known.sum()),
        "with_mass": int(measured.sum()),
        "details": dict(details),
        "arms": arms,
        "outside_all": n - arms["any"]["upper"],
        "pruned": arms["any"]["confirmed"],
        "key_counts": usage_stats,
    }


def main():
    scope = usage.Scope()
    require(not ROOT.exists(), "immutable output")
    roster, scans, train, proof = responsibility()
    print("validated 304 controls, 1124 eligible contributors", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as folder:
        path = Path(folder)
        base = projected(load_index(BASE, INDEX_SHA), partner(), train, proof["base.arrow"], path)
        mixed = projected(*expanded(), train, proof["mixed.arrow"], path)
    spec, tables = policy()
    parents = drawings(pl.Series("smiles", [s + "O" for s in tables[2]["text"]]))
    grammar = Grammar(base, mixed, spec, tables, parents)
    panel = (
        pl.scan_parquet(checked(FIT / "owners.parquet", OWNER_SHA))
        .filter(pl.col("molecule_id").is_in(roster.implode()))
        .select("molecule_id", "smiles", "truth_key")
        .collect()
    )
    require(
        panel["molecule_id"].equals(roster)
        and panel["truth_key"].n_unique() == 304
        and (panel["truth_key"].str.len_chars() == 14).all(),
        "held truth role",
    )
    result = audit(grammar, panel, scans.partition_by("molecule_id", maintain_order=True))
    report = {
        "grade": GRADE,
        "issue": grade.ISSUE,
        "search": search.ISSUED,
        "code": sha(Path(__file__)),
        "inventory": {"measured": len(base), "mixed": len(mixed), "primitives": list(map(len, tables))},
        "role": generator.digest(train),
        "result": result,
        "usage": scope.report(),
        "process": usage.process(),
    }
    ROOT.mkdir()
    receipt.write(ROOT / "support.json", report)
    print(sha(ROOT / "support.json"), report)


if __name__ == "__main__":
    main()
