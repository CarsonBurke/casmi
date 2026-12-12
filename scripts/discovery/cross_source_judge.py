"""After all four runs are frozen, evaluate exact ranks and structural coverage over all legal routes."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from scripts.discovery.bridge_checks import merged_groups, paired
from scripts.discovery.bridge_checks_issue import POLICIES
from scripts.discovery.cross_source_grammar import INDEX, ROOT
from scripts.discovery.cross_source_index import LOCK
from scripts.discovery.cross_source_run import ISSUED, ISSUER, physical
from scripts.discovery.cross_source_search import DEPTH, SITE_PROOF, Policy
from scripts.discovery.far_panel_replay import (
    RELEASE,
    SCHEMA,
    aggregates,
    bound,
    check_binding,
    grade_rows,
    inputs,
    load,
)
from scripts.discovery.far_proposer import INDEX_SHA, centroids
from scripts.discovery.far_proposer_grammar import BASE, cuts, drawings, load_index, require, sha
from scripts.discovery.far_proposer_judge import Closure
from scripts.discovery.far_proposer_source_judge import STRESS, coverage, difference, sealed
from scripts.discovery.far_proposer_stress import DOMAINS, eligible

SIGNATURE = "fcffbb78b688a449a66c96535e3ca2cd7e0eb931c09245c955545b868b385cd7"


def locked():
    path = ISSUED / "issue.json"
    require(sha(path) == SIGNATURE, "unsealed challenge")
    doc = json.loads(path.read_bytes())
    require(
        (doc["release"], doc["domains"], doc["primitives"], doc["sites"])
        == (RELEASE, DOMAINS, LOCK, SITE_PROOF),
        "wrong cohort or chemistry",
    )
    require(
        doc["admitted_fit"] == 0 and doc["projections"] == {"matched": 32, "strict": 25},
        "nonempty or wrong training projections",
    )
    arms = doc["arms"]
    require(
        set(arms) == set(POLICIES) and len({v["legal"] for v in arms.values()}) == 1, "changed route support"
    )
    for arm, v in arms.items():
        require(
            v["policy"] == sha(ISSUER)
            and v["offers"] == sha(ISSUED / f"{arm}.parquet")
            and v["actions"] == sha(ISSUED / f"{arm}.npz"),
            "changed emission",
        )
    return arms


def policy():
    # The primitive snapshots and site transform have separate provenance folders.
    import tempfile

    from casmi.disk import clone
    from scripts.discovery.cross_source_index import TABLES, verify
    from scripts.discovery.cross_source_search import checked_tables

    verify(INDEX)
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        root = Path(scratch)
        for p in [
            *(INDEX / name for name in (*TABLES, "index.json")),
            ROOT / "sites.json",
            ROOT / "sites.npz",
        ]:
            clone(p, root / p.name)
        tables, sites = checked_tables(root)
    return Policy(tables, sites), tables


def postings(tables):
    sides = []
    for t in tables[:2]:
        mapping = defaultdict(list)
        for i, b in enumerate(t["skeleton"]):
            mapping[b].append(i)
        sides.append(mapping)
    return sides


def compatible(policy, index, graph, ids):
    """On a successful graph each terminal is a rooted side of a heavy bridge."""
    ends = set()
    for split in cuts(graph, judge=True):
        for part, _ in split:
            require(len(part[1]), "uncertified answer side")
            ends.add(part[1].tobytes())
    a, b, _ = policy.parts(ids)
    keep = np.ones(len(ids), bool)
    for x, lookup in zip((a, b), index, strict=True):
        supported = [i for code in ends for i in lookup.get(code, ())]
        keep &= np.isin(x, supported)
    return ids[keep]


def exact(groups, panel, policy, tables, digest, actions):
    index = postings(tables)
    proofs = []
    h = hashlib.sha256()
    for q, (scans, graph) in enumerate(zip(groups, drawings(panel["smiles"]), strict=True)):
        require(graph is not None, "missing answer graph")
        ids = policy.legal(centroids(scans))
        h.update(len(ids).to_bytes(8, "little"))
        h.update(ids.tobytes())
        for spec in actions.values():
            require(len(ids) == spec["count"][q], "changed search")
            for field in ("ids", "direct"):
                values = spec[field][q]
                active = values[values >= 0]
                require(
                    len(np.unique(active)) == len(active) and np.isin(active, ids, assume_unique=True).all(),
                    "invalid route",
                )
        candidates = compatible(policy, index, graph, ids)
        proofs.extend((q, int(code), policy.write(code)) for code in candidates)
    require(h.hexdigest() == digest, "closure is not the original search")
    truth = panel["truth_key"].to_numpy().astype("S14")
    keys = keys_sharing(
        [p[2] for p in proofs],
        panel["smiles"].to_list(),
        workers=grant(),
        groups=np.array([p[0] for p in proofs]),
        target_groups=np.arange(len(panel)),
    )
    winners = [set() for _ in range(len(groups))]
    for (q, code, _), key in zip(proofs, keys, strict=True):
        if key and key == truth[q]:
            winners[q].add(code)
    return winners, len(proofs)


def project(ids, policy, roster):
    return pl.DataFrame(
        {"molecule_id": roster, "smiles": [[policy.write(x) for x in row[:25] if x >= 0] for row in ids]},
        schema=SCHEMA,
    )


def first(ids, winners):
    return np.array(
        [
            next((i + 1 for i, code in enumerate(row) if code in win), 0)
            for row, win in zip(ids, winners, strict=True)
        ]
    )


def reciprocal(ranks):
    return np.where((ranks > 0) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0)


def read(arms, n):
    out = {}
    for name, doc in arms.items():
        observed = load(("placebo" if name == "placebo" else "query") + "/test.parquet")
        memory = io.BytesIO()
        physical(observed, name).write_parquet(memory)
        require(hashlib.sha256(memory.getvalue()).hexdigest() == doc["physical"], "wrong physical arm")
        with np.load(ISSUED / f"{name}.npz") as z:
            values = {k: z[k] for k in z}
        ids = values["ids"]
        require(ids.shape == (n, DEPTH) and values["direct"].shape == (n, 25), "bad shape")
        require(np.all((ids >= 0).sum(axis=1) == np.minimum(DEPTH, values["count"])), "missing positions")
        for field in ("ids", "direct"):
            require(not ((values[field][:, :-1] < 0) & (values[field][:, 1:] >= 0)).any(), "gapped slots")
        out[name] = values
    return out


def repeated(policy, winners):
    return [
        {
            key
            for code in matches
            for a, b, _ in [policy.parts(code)]
            for key in [policy.left[a], policy.right[b]]
            if np.frombuffer(key, np.uint32)[0] >= 5
        }
        for matches in winners
    ]


def main():
    scope = usage.Scope()
    arms = locked()
    baseline, _ = sealed()
    meta = bound(RELEASE)
    for entry in baseline.values():
        check_binding(entry["query"], "query", meta["outputs"])
    actions = read(arms, 739)
    spec, tables = policy()
    _, panel, _ = inputs(meta["population"])
    query = load("query/test.parquet")
    family = load("judge/targets.parquet")["family"].to_numpy()
    roster = panel["opaque"]
    require(roster.equals(query["molecule_id"].unique(maintain_order=True)), "wrong roster")
    groups = query.partition_by("molecule_id", maintain_order=True)
    wins, proofs = exact(groups, panel, spec, tables, arms["query"]["legal"], actions)
    ranks = {}
    rr = {}
    for name, values in actions.items():
        response = pl.read_parquet(ISSUED / f"{name}.parquet")
        require(project(values["ids"], spec, roster).equals(response), "spelling mismatch")
        rank = first(values["ids"], wins)
        rr[name] = grade_rows(response, panel)
        require(np.array_equal(reciprocal(rank), rr[name]), "canonical rank mismatch")
        ranks[name] = rank
    direct = actions["query"]["direct"]
    require((direct < len(spec.acid) * len(spec.base)).all(), "invalid direct path")
    ranks["direct"] = first(direct, wins)
    rr["direct"] = grade_rows(project(direct, spec, roster), panel)
    require(np.array_equal(reciprocal(ranks["direct"]), rr["direct"]), "direct rank mismatch")
    for name, entry in baseline.items():
        rr[name] = grade_rows(pl.read_parquet(entry["query"]), panel)
    family_report = {k: aggregates(panel, family, v) for k, v in rr.items()}
    changes = {k: difference(panel, family, rr["query"], v) for k, v in rr.items() if k != "query"}
    print("scored", {k: (v["all"]["hit"], v["natural"]["hit"]) for k, v in family_report.items()}, flush=True)
    # The old closure is evaluated only inside the judge.
    old = load_index(BASE, INDEX_SHA)
    variants, profile = eligible(roster, load("fit/owners.parquet")["molecule_id"])
    _, old_winners, _ = Closure(old).audit(groups, panel)
    supported, _ = coverage(old, old_winners, variants, profile["source"].to_list()[len(panel) :])
    require(
        [supported[k].sum() for k in ("original", "matched", "strict")] == [234, 89, 61], "old closure drift"
    )
    natural = panel["naturally_absent"].to_numpy()
    deleted = (panel["regime"] == "C3").to_numpy() & ~natural
    available = np.array([bool(v) for v in wins])
    single = np.array([any(not spec.parts(c)[2] for c in v) for v in wins])
    extended = profile.head(len(panel))["lib"].list.contains("gnps-multiplex_ext").to_numpy()
    gnps = profile.head(len(panel))["source"].list.contains("gnps").to_numpy()
    fused = merged_groups(family, repeated(spec, wins))
    hits = rr["query"] > 0
    assigned = np.where(hits, ranks["query"] - 1, 0)
    top = actions["query"]["ids"][np.arange(len(panel)), assigned]
    a, b, link = spec.parts(top)
    summaries = {}
    sensitivity = {}
    for label, sel in {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": deleted,
        "controls": ~natural & ~deleted,
        "natural_multiplex": natural & extended,
        "natural_other": natural & ~extended,
        "outside_gnps": ~gnps,
    }.items():

        def number(mask, sel=sel):
            return int((mask & sel).sum())

        summary = {
            "n": int(sel.sum()),
            "offered": number(actions["query"]["count"] > 0),
            "exact": number(available),
            "direct_supported": number(single),
            "only_two": number(available & ~single),
            "hit": number(hits),
            "hit_two": number(hits & (link > 0)),
            "hit_only_two": number(hits & ~single),
            "best": number(ranks["query"] == 1),
            "direct_hit": number(rr["direct"] > 0),
            "placebo": number(rr["placebo"] > 0),
            "visible": number(rr["visible"] > 0),
            "precursor": number(rr["precursor"] > 0),
            "k128": number((ranks["query"] > 0) & (ranks["query"] <= 128)),
            "k512": number(ranks["query"] > 0),
            "new": {k: number(hits & ~supported[k]) for k in ("original", "matched", "strict")},
            "new_support": {k: number(available & ~supported[k]) for k in ("original", "matched", "strict")},
            "overlap": {k: number(hits & (rr[k] > 0)) for k in ("direct", "original", "matched", "strict")},
            "arms": {k: [int((v[sel] > 0).sum()), float(v[sel].mean())] for k, v in rr.items()},
            "acid": dict(Counter(tables[0]["kind"].gather(a[sel & hits]))),
            "base": dict(Counter(tables[1]["kind"].gather(b[sel & hits]))),
        }
        summaries[label] = summary
        print(label, summary, flush=True)
        if label in ("all", "natural"):
            sensitivity[label] = {
                k: paired(
                    np.where(ranks["query"] <= 25, ranks["query"], 0)[sel],
                    np.where(ranks[k] <= 25, ranks[k], 0)[sel],
                    fused[sel],
                )
                for k in ("visible", "precursor")
            }
    result = {
        "issuance": SIGNATURE,
        "baseline": STRESS,
        "proofs": proofs,
        "exact_routes": sum(map(len, wins)),
        "summaries": summaries,
        "family": family_report,
        "changes": changes,
        "joined": sensitivity,
        "source": sha(Path(__file__)),
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(ROOT / "grade.json", result)
    print(sha(ROOT / "grade.json"), result["usage"], result["process"])


if __name__ == "__main__":
    main()
