"""After-lock endpoint support, independent exact grading and novelty accounting."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.cross_source_judge import SIGNATURE, exact, locked, policy, read
from scripts.discovery.cross_source_mixed_index import DIRECT, MIX
from scripts.discovery.cross_source_mixed_run import ARMS, DOMAINS, RESULT, SIDES, WORKER, expanded
from scripts.discovery.far_panel_replay import RELEASE, aggregates, bound, grade_rows, inputs, load
from scripts.discovery.far_proposer import INDEX_SHA, centroids, product, windows
from scripts.discovery.far_proposer_contacts import incidences
from scripts.discovery.far_proposer_grammar import BASE, cuts, drawings, load_index, require, sha
from scripts.discovery.far_proposer_judge import Closure
from scripts.discovery.far_proposer_source_judge import STRESS, coverage, difference, sealed
from scripts.discovery.far_proposer_stress import eligible

MIXED = "434528a90c19988514d5cd74ffbd823b43f5af309b5ffbd9109be225d47b41c6"
LEVELS = ("junction", "generated", "measured", "paired", "new", "mass")


def projection(table, bits, masks):
    """One exact role byte per open site and distinct mask, with no removed-owner bits."""
    unique, fold = np.unique(masks, axis=0, return_inverse=True)
    owner, part = incidences(table)
    boundaries = np.flatnonzero(np.r_[True, np.diff(part) != 0])
    flags = np.array([np.bitwise_or.reduceat(bits * mask[owner], boundaries) for mask in unique], np.uint8)
    return flags, fold


def by_topology(skeletons):
    lookup = defaultdict(list)
    for i, x in enumerate(skeletons):
        lookup[x].append(i)
    return lookup


class Witness:
    """An exact mixed hit requires complementary rooted heavy sides of the same bridge."""

    def __init__(self, table, tables):
        existing = dict(zip(table["drawing"], range(len(table)), strict=True))
        synthetic = pl.concat(tables[:2])
        self.a = len(tables[0])
        self.s = by_topology(synthetic["skeleton"])
        self.m = by_topology(table["skeleton"])
        self.opened = table["drawing"].to_list()
        self.synthetic = synthetic["drawing"].to_list()
        self.seen = [existing.get(x, -1) for x in self.synthetic]
        self.mass = table["mass"].to_numpy()
        self.offset = synthetic["mass"].to_numpy()

    def check(self, flags, bridges, centres):
        states = np.zeros(len(LEVELS), bool)
        routes = set()
        lo = centres - windows(centres)
        hi = centres + windows(centres)
        for split in bridges:
            for k in (0, 1):
                (left, other), (right, partner) = split[k], split[1 - k]
                base = partner in (2, 3) and other in (0, 4, 5)
                acid = partner == 0 and other in (2, 3)
                if not (base or acid):
                    continue
                states[0] = True
                require(len(left[1]) and len(right[1]), "missing rooted graph")
                new = self.s.get(left[1].tobytes(), ())
                retained = [i for i in self.m.get(right[1].tobytes(), ()) if flags[i]]
                states[1] |= bool(new)
                states[2] |= bool(retained)
                for j in new:
                    require((j < self.a) == acid, "wrong reactive role")
                    near = self.seen[j]
                    already = near >= 0 and flags[near] & DIRECT
                    for i in retained:
                        states[3] = True
                        if already and flags[i] & DIRECT:
                            continue
                        states[4] = True
                        inside = (self.mass[i] >= lo - self.offset[j]) & (self.mass[i] <= hi - self.offset[j])
                        if inside.any():
                            states[5] = True
                            routes.add((i, j))
        return states, sorted(routes)


def audit(table, bits, tables, variants, panel, groups):
    fit = {k: projection(table, bits, masks) for k, masks in variants.items()}
    witness = Witness(table, tables)
    n = len(panel)
    tests = {k: np.zeros((n, len(LEVELS)), bool) for k in fit}
    candidates = {}
    for q, (scans, graph) in enumerate(zip(groups, drawings(panel["smiles"]), strict=True)):
        require(graph is not None, "no graph")
        bridges = list(cuts(graph, judge=True))
        centre = centroids(scans)
        for k, (states, fold) in fit.items():
            flags = states[fold[q]]
            tests[k][q], possible = witness.check(flags, bridges, centre)
            for i, j in possible:
                candidates.setdefault((q, i, j), []).append((k, bool(flags[i] & DIRECT)))
    smiles = [product(witness.opened[i], witness.synthetic[j]) for _, i, j in candidates]
    keys = MetricKeys().keys(smiles, workers=grant()) if smiles else []
    truth = panel["truth_key"].to_numpy().astype("S14")
    support = {k: np.zeros(n, bool) for k in fit}
    direct = {k: np.zeros(n, bool) for k in fit}
    for ((q, _, _), roles), key in zip(candidates.items(), keys, strict=True):
        if key and key == truth[q]:
            for k, native in roles:
                support[k][q] = True
                direct[k][q] |= native
    return tests, support, direct, len(candidates)


def validate():
    proof = RESULT / "issue.json"
    require(sha(proof) == MIXED, "unlocked source replay")
    doc = json.loads(proof.read_bytes())
    require(
        doc["expanded"] == SIDES
        and doc["domains"] == DOMAINS
        and doc["cohort"] == RELEASE
        and doc["worker"] == sha(WORKER),
        "changed mixed policy",
    )
    responses = {}
    for name in ("matched", "strict"):
        responses[name] = {}
        for arm in ARMS:
            path = RESULT / f"{name}-{arm}.parquet"
            require(sha(path) == doc["outputs"][name][arm], "unknown mixed listing")
            v = pl.read_parquet(path)
            require(v["routes"].sum() == doc["outputs"][name]["routes"], "wrong search")
            responses[name][arm] = v.select("molecule_id", "smiles")
            if arm == "query":
                responses[name]["direct"] = v.select("molecule_id", pl.col("direct").alias("smiles"))
    return responses


def main():
    scope = usage.Scope()
    listings = validate()
    pure = locked()
    controls, _ = sealed()
    meta = bound(RELEASE)
    _, panel, _ = inputs(meta["population"])
    family = load("judge/targets.parquet")["family"].to_numpy()
    masks, domains = eligible(panel["opaque"], load("fit/owners.parquet")["molecule_id"])
    raw = load("query/test.parquet")
    require(raw["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "unexpected population")
    groups = raw.partition_by("molecule_id", maintain_order=True)
    spec, tables = policy()
    trials, support, direct, count = audit(*expanded(), tables, masks, panel, groups)
    pure_winners, _ = exact(groups, panel, spec, tables, pure["query"]["legal"], read(pure, len(panel)))
    generated = np.array([bool(row) for row in pure_winners])
    old = load_index(BASE, INDEX_SHA)
    _, old_wins, _ = Closure(old).audit(groups, panel)
    prior, _ = coverage(old, old_wins, masks, domains["source"].to_list()[len(panel) :])
    require(
        generated.sum() == 36 and prior["matched"].sum() == 89 and prior["strict"].sum() == 61,
        "other coverage drift",
    )
    natural = panel["naturally_absent"].to_numpy()
    deleted = (panel["regime"] == "C3").to_numpy() & ~natural
    strata = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": deleted,
        "controls": ~natural & ~deleted,
    }
    reports = {}
    for k, arms in listings.items():
        votes = {name: grade_rows(rows, panel) for name, rows in arms.items()}
        for name, v in votes.items():
            admitted = direct[k] if name == "direct" else support[k]
            require(not ((v > 0) & ~admitted).any(), "canonical hit outside legal support")
        votes["measured"] = grade_rows(pl.read_parquet(controls[k]["query"]), panel)
        summaries = {}
        for label, sel in strata.items():

            def size(a, sel=sel):
                return int(np.sum(a & sel))

            hit = votes["query"] > 0
            outside = ~(generated | prior[k])
            screening = dict(zip(LEVELS, map(int, trials[k][sel].sum(axis=0)), strict=True))
            details = {
                "n": int(sel.sum()),
                "factors": screening,
                "key": size(support[k]),
                "only_shift": size(support[k] & ~direct[k]),
                "new_support": size(support[k] & outside),
                "new_hits": size(hit & outside),
                "hit_only_shift": size(hit & ~direct[k]),
                "outside_baseline": size(hit & ~prior[k]),
                "overlap": size(hit & (votes["measured"] > 0)),
                "query": size(hit),
                "direct": size(votes["direct"] > 0),
                "visible": size(votes["visible"] > 0),
                "best": size(votes["query"] == 1),
                "mrr": float(votes["query"][sel].mean()),
            }
            print(k, label, details, flush=True)
            summaries[label] = details
        reports[k] = {
            "summary": summaries,
            "arms": {arm: aggregates(panel, family, v) for arm, v in votes.items()},
            "changes": {
                arm: difference(panel, family, votes["query"], v)
                for arm, v in votes.items()
                if arm != "query"
            },
        }
    report = {
        "mixed": MIXED,
        "pure": SIGNATURE,
        "source": STRESS,
        "judge": sha(Path(__file__)),
        "witnesses": count,
        "grades": reports,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(MIX / "grade.json", report)
    print(sha(MIX / "grade.json"), report["usage"], report["process"])


if __name__ == "__main__":
    main()
