"""Independent two-owner exchange judge for the frozen V5 development proposals.

The directed score table contains one row per (original slot, peer owner at
that composition). Its two columns are always own then peer, so the second
answer's columns must be reversed for a single bundle comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.chem import ELEMENTS, formula_vector, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked

SPELLINGS = ("original", "uniform")
SOURCES = ("prior", "free", "native")
HEADS = (*SOURCES, "free_lift", "native_lift")
ARMS = [f"{spell}_{head}" for spell in SPELLINGS for head in HEADS]
PRIMARY = "uniform_native"
CONTRASTS = [(f"uniform_{h}", f"original_{h}") for h in HEADS] + [
    (f"{s}_{a}", f"{s}_{b}")
    for s in SPELLINGS
    for a, b in (("native", "free"), ("native_lift", "native"), ("free_lift", "free"))
]
RIVALS = ("local", "neither_answer", "shared")
DRAWS = 8192


@dataclass(frozen=True)
class Edge:
    owners: tuple[int, int]
    formula: bytes
    sides: tuple[np.ndarray, np.ndarray]  # directed row addresses by origin


@dataclass(frozen=True)
class Panel:
    owner: np.ndarray
    keys: np.ndarray
    formula: np.ndarray
    slot: np.ndarray
    live: np.ndarray
    edges: list[Edge]
    score: np.ndarray  # [directed row, arm, own or peer]


def prepare(owner, keys, tape):
    """Authenticate the complete swap graph without querying any outcome."""
    require(set(tape) == {"slot", "peer", "formula", "length", *SOURCES}, "unexpected tape")
    slot, peer, f, length = (tape[k] for k in ("slot", "peer", "formula", "length"))
    n, m = len(owner), len(slot)
    require(
        owner.shape == keys.shape == (n,)
        and owner.dtype == np.int64
        and np.array_equal(np.unique(owner), np.arange(len(np.unique(owner))))
        and len(set(zip(owner, keys, strict=True))) == n
        and all(keys),
        "ambiguous owner-key axis",
    )
    require(
        f.shape == (n, len(ELEMENTS))
        and f.dtype == np.int16
        and (f >= 0).all()
        and slot.shape == peer.shape == (m,)
        and slot.dtype == peer.dtype == np.int64
        and length.shape == (m, 2)
        and length.dtype == np.int64,
        "invalid reciprocal axes",
    )
    # The issuer enumerates hypotheses by opaque addresses. Rebuild instead
    # from original Direct owners, including peers with no matched traversal.
    grouped = defaultdict(lambda: defaultdict(list))
    for k in np.flatnonzero(f.any(1)):
        grouped[f[k].tobytes()][int(owner[k])].append(k)
    positions = {(s, p): i for i, (s, p) in enumerate(zip(slot, peer, strict=True))}
    require(len(positions) == m, "duplicate swap")
    edges = []
    for formula, owners in grouped.items():
        for a, b in combinations(sorted(owners), 2):
            left = [positions.pop((s, owners[b][0]), -1) for s in owners[a]]
            right = [positions.pop((s, owners[a][0]), -1) for s in owners[b]]
            require(min(left) >= 0 and min(right) >= 0, "incomplete or incorrect swap graph")
            edges.append(Edge((a, b), formula, (np.asarray(left), np.asarray(right))))
    require(not positions, "unplanned swap")
    live = length[:, 0] > 0
    require(
        (length[~live] == 0).all() and ((length[live] >= 2) & (length[live] <= 161)).all(),
        "asymmetric spelling support",
    )
    order = slot.argsort()
    require(
        np.all(length[order][1:][np.diff(slot[order]) == 0] == length[order][:-1][np.diff(slot[order]) == 0]),
        "peer-dependent length",
    )
    for k in SOURCES:
        a = tape[k]
        require(
            a.shape == (m, 2, 2)
            and a.dtype == np.float32
            and np.isnan(a[~live]).all()
            and np.isfinite(a[live]).all()
            and (a[live] <= 0).all(),
            "invalid log probabilities",
        )
    prior = tape["prior"][live]
    require(np.array_equal(prior[:, :, 0], prior[:, :, 1]), "bundle-dependent prior")
    raw = {k: tape[k].astype(np.float64) for k in SOURCES}
    for k in ("native", "free"):
        raw[f"{k}_lift"] = raw[k] - raw["prior"]
    score = np.stack([raw[h][:, j, :] for j in range(2) for h in HEADS], axis=1)
    return Panel(owner, keys, f, slot, live, edges, score)


def formula_ids(formulas):
    """Use recorded neutral counts, including H. Unreadable records cannot form an edge."""
    lookup = {}
    for s in set(formulas):
        try:
            counts = parse_formula(s or "")
            require(counts and 0 < min(counts.values()) <= max(counts.values()) < 32768, "invalid counts")
            lookup[s] = formula_vector(counts).tobytes()
        except (KeyError, ValueError):
            lookup[s] = None
    return [lookup[s] for s in formulas]


@dataclass(frozen=True)
class Match:
    edge: Edge
    answers: tuple[int, int]  # positions on the directed score table


def qualify(panel, truth, formulas, active):
    """Keep distinct owner and opportunity denominators through the entire support funnel."""
    owner = panel.owner
    n = len(truth)
    require(
        n == len(np.unique(owner)) == len(set(truth)) == len(formulas)
        and active.shape == (n,)
        and active.dtype == bool
        and all(truth),
        "ambiguous answer roster",
    )
    actual = formula_ids(formulas)
    target = np.full(n, -1, np.int64)
    hit = np.flatnonzero(panel.keys == truth[owner])
    target[owner[hit]] = hit
    present = target >= 0
    readable = np.zeros(n, bool)
    exact = np.zeros(n, bool)
    readable[owner[hit]] = panel.formula[hit].any(1)
    for k in hit:
        exact[owner[k]] = panel.formula[k].tobytes() == actual[owner[k]]
    by_formula = defaultdict(list)
    for i in np.flatnonzero(active):
        if actual[i] is not None:
            by_formula[actual[i]].append(i)
    opportunities = [pair for group in by_formula.values() for pair in combinations(group, 2)]
    offered = [e for e in panel.edges if all(active[i] for i in e.owners)]
    opportunities_offered = 0
    both_original = 0
    matched_sides = [0, 0, 0]
    matches = []
    for e in offered:
        if any(actual[i] != e.formula for i in e.owners):
            continue
        opportunities_offered += 1
        both_original += int(all(exact[i] for i in e.owners))
        rows = [
            side[(panel.slot[side] == target[i]) & panel.live[side]]
            for i, side in zip(e.owners, e.sides, strict=True)
        ]
        count = sum(len(r) for r in rows)
        matched_sides[count] += 1
        if count == 2:
            matches.append(Match(e, (int(rows[0][0]), int(rows[1][0]))))
    support = dict(
        owners=int(active.sum()),
        formula_unknown=sum(actual[i] is None for i in np.flatnonzero(active)),
        missing_answer=int((active & ~present).sum()),
        retained=int((active & present).sum()),
        original_unreadable=int((active & present & ~readable).sum()),
        wrong_or_unknown_composition=int((active & readable & ~exact).sum()),
        exact_original=int((active & exact).sum()),
        same_formula_opportunities=len(opportunities),
        both_retained=sum(bool(present[i] and present[j]) for i, j in opportunities),
        proposed=len(offered),
        proposed_at_truth=opportunities_offered,
        both_exact_original=both_original,
        at_truth_by_matched_sides=matched_sides,
        lost_to_serialization=both_original - len(matches),
        qualified=len(matches),
        participating_owners=len({i for m in matches for i in m.edge.owners}),
    )
    require(
        support["both_exact_original"] == sum(bool(exact[i] and exact[j]) for i, j in opportunities)
        and len(matches) <= both_original <= support["both_retained"],
        "opportunity accounting mismatch",
    )
    return support, matches


def components(endpoints):
    """Merge all edges linked through a family at either end, even transitively."""
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in endpoints:
        parent[root(b)] = root(a)
    ids = {}
    return np.asarray([ids.setdefault(root(a), len(ids)) for a, _ in endpoints], dtype=np.int64)


def estimates(columns, group):
    """One set of family-component draws across arms, weighting each pair equally."""
    _, idx, count = np.unique(group, return_inverse=True, return_counts=True)
    doc = dict(pairs=len(group), components=len(count), largest=int(count.max(initial=0)))
    if not len(group):
        return doc
    x = np.column_stack(list(columns.values()))
    require(x.shape == (len(group), len(columns)) and np.isfinite(x).all(), "invalid estimands")
    doc["mean"] = dict(zip(columns, x.mean(0).tolist(), strict=True))
    if len(count) >= 20:
        sums = np.zeros((len(count), x.shape[1]))
        np.add.at(sums, idx, x)
        k = len(count)
        weights = np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=DRAWS)
        draws = (weights @ sums) / (weights @ count)[:, None]
        ci = np.quantile(draws, [0.025, 0.975], axis=0).T
        doc["ci95"] = dict(zip(columns, ci.tolist(), strict=True))
    return doc


def credit(value):
    return (value > 0).astype(float) + 0.5 * (value == 0)


def margins(panel, matches):
    """Compare the two answers under A, then under B, always orienting toward the own answer."""
    a, b = panel.score[np.asarray([m.answers for m in matches])].transpose(1, 0, 2, 3)
    return a[:, :, 0] - b[:, :, 1], b[:, :, 0] - a[:, :, 1]


def reciprocal(panel, matches, group, masked):
    u, v = margins(panel, matches)
    interaction = (u + v) / 2
    intercept = np.abs(u - v) / 2
    both, reverse = (u > 0) & (v > 0), (u < 0) & (v < 0)
    fixed = u * v < 0
    tie = (u == 0) | (v == 0)
    joint = credit(interaction)
    for s in SPELLINGS:
        require((interaction[:, ARMS.index(s + "_prior")] == 0).all(), "prior did not cancel")
        for h in ("native", "free"):
            a, b = (ARMS.index(s + "_" + name) for name in (h, h + "_lift"))
            require(
                np.array_equal(interaction[:, a], interaction[:, b]),
                "exchange changed under prior subtraction",
            )
    _, freq, counts = np.unique(
        [m.edge.formula.hex() for m in matches], return_counts=True, return_inverse=True
    )
    formula_wt = 1 / counts[freq]
    columns, counts_by_arm, changes = {}, {}, {}
    for j, key in enumerate(ARMS):
        columns[key + "_assignment"] = joint[:, j]
        columns[key + "_both"] = both[:, j]
        columns[key + "_direction"] = (credit(u[:, j]) + credit(v[:, j])) / 2
        counts_by_arm[key] = dict(
            correct=int((interaction[:, j] > 0).sum()),
            tied=int((interaction[:, j] == 0).sum()),
            both=int(both[:, j].sum()),
            both_wrong=int(reverse[:, j].sum()),
            same_winner=int(fixed[:, j].sum()),
            directional_tie=int(tie[:, j].sum()),
            same_winner_correct_assignment=int((fixed[:, j] & (interaction[:, j] > 0)).sum()),
            median_exchange=float(np.median(interaction[:, j])),
            median_absolute_intercept=float(np.median(intercept[:, j])),
            equal_formula_assignment=float(np.average(joint[:, j], weights=formula_wt)),
        )
    for a, b in CONTRASTS:
        delta = {}
        for name in ("assignment", "both", "direction"):
            change = columns[a + "_" + name].astype(float) - columns[b + "_" + name]
            delta[name] = dict(gains=int((change > 0).sum()), losses=int((change < 0).sum()))
            columns[f"{a} - {b}/{name}"] = change
        changes[f"{a} - {b}"] = delta
    columns["primary_over_chance"] = columns[PRIMARY + "_assignment"] - 0.5
    columns["primary_assignment_minus_both"] = columns[PRIMARY + "_assignment"] - columns[PRIMARY + "_both"]
    strata = {}
    for c, key in enumerate(("members", "mixed", "masked")):
        keep = masked.sum(1) == c
        strata[key] = dict(pairs=int(keep.sum()), components=len(set(group[keep])))
        if keep.any():
            strata[key].update(
                {
                    arm: dict(assignment=float(joint[keep, i].mean()), both=float(both[keep, i].mean()))
                    for i, arm in enumerate(ARMS)
                }
            )
    return dict(
        **estimates(columns, group),
        counts=counts_by_arm,
        changes=changes,
        strata=strata,
        formulas=len(counts),
    )


def directional(panel, matches, group):
    """Keep identity, origin, spelling and offered rivals fixed when swapping the bundle."""
    rows = {name: [] for name in RIVALS}
    for m in matches:
        rivals = [s[panel.live[s] & (s != answer)] for s, answer in zip(m.edge.sides, m.answers, strict=True)]
        keys = panel.keys[panel.slot[list(m.answers)]]
        clean = [r[~np.isin(panel.keys[panel.slot[r]], keys)] for r in rivals]
        common = np.intersect1d(*(panel.keys[panel.slot[r]] for r in clean))
        shared = [r[np.isin(panel.keys[panel.slot[r]], common)] for r in clean]
        for name, pair in zip(RIVALS, (rivals, clean, shared), strict=True):
            rows[name].append(pair)
    result = {}
    for name, pairs in rows.items():
        sizes = np.asarray([[len(a), len(b)] for a, b in pairs])
        included = np.flatnonzero(sizes.min(1) > 0)
        auc = []
        for i in included:
            both = [
                credit(panel.score[answer] - panel.score[rivals]).mean(0)
                for answer, rivals in zip(matches[i].answers, pairs[i], strict=True)
            ]
            auc.append(np.mean(both, axis=0))
        out = {}
        if auc:
            own, swap = np.asarray(auc).transpose(2, 0, 1)
            for j, arm in enumerate(ARMS):
                out[arm + "_own"] = own[:, j]
                out[arm + "_swap"] = swap[:, j]
                out[arm + "_drop"] = own[:, j] - swap[:, j]
                if arm.endswith("_prior"):
                    require(np.array_equal(own[:, j], swap[:, j]), "prior changed on swap")
            out["uniform_native_minus_free_drop"] = out["uniform_native_drop"] - out["uniform_free_drop"]
        result[name] = dict(
            **estimates(out, group[included]),
            empty_directions=int((sizes == 0).sum()),
            excluded_pairs=len(pairs) - len(included),
            rivals=int(sizes[included].sum()),
        )
    return result


def evaluate(panel, truth, formulas, family, masked, active):
    require(
        family.shape == active.shape == masked.shape
        and masked.dtype == bool
        and not np.intersect1d(family[active], family[~active]).size,
        "split family or role mismatch",
    )
    support, matches = qualify(panel, truth, formulas, active)
    if not matches:
        return dict(support=support)
    endpoints = np.asarray([m.edge.owners for m in matches])
    group = components(family[endpoints])
    return dict(
        support=support,
        families=int(np.unique(family[endpoints]).size),
        joint=reciprocal(panel, matches, group, masked[endpoints]),
        auc=directional(panel, matches, group),
    )


RELEASE = "778d004f8a4b7cf0d7754b64cb96008fcbebba2dd11710b82267db16ba6cf6ff"
UNIFORM = "f5fac7d74c7af97d65100ec5e306edfad50f1833feab610f8df05a2b0355aaad"


def load_panel(sha):
    """Only the public Direct axis and the predeclared signed prediction are admitted."""
    import polars as pl

    from scripts.discovery import density, system_grade, system_reach
    from scripts.discovery import reciprocal as issuer
    from scripts.v33.masked_policy import opaque

    require(sha == RELEASE, "unregistered receipt")
    bound = json.loads(
        system_grade.verified_bytes(issuer.ROOT / "receipt.json", sha), object_pairs_hook=system_grade.unique
    )
    require(bound["uniform"] == UNIFORM and bound["allow_promotion"] is False, "uniform receipt drift")
    tape = issuer.load(sha)
    union = pl.read_parquet(
        checked(system_reach.DATA / "wide_rank_20261211/full_held.parquet", system_reach.UNION),
        columns=["uid", "mk", "retain"],
    )
    slots = union.filter("retain")
    uid, owner = np.unique(slots["uid"].to_numpy(), return_inverse=True)
    owner = owner.reshape(-1)
    opaque_order = np.asarray([opaque(u) for u in uid])
    address = opaque_order.argsort().argsort()[owner]
    require(
        len(uid) == 845
        and len(slots) == 34615
        and len(union) == 429665
        and system_grade.sha("\n".join(uid).encode()) == system_grade.OWNERS
        and system_reach.slot_digest(union) == system_reach.KEYS
        and system_reach.slot_digest(slots) == system_grade.SLOTS == density.SLOTS
        and system_grade.sha("\n".join(sorted(opaque_order)).encode()) == density.ROSTER
        and system_grade.sha(address.tobytes()) == density.PROJECTION["owner"]
        and system_grade.sha(tape["formula"].tobytes()) == density.PROJECTION["formula"],
        "changed Direct layout, V5 owner addresses or exact formulas",
    )
    panel = prepare(owner, slots["mk"].to_numpy(), tape)
    require(
        len(panel.edges) == 82
        and len(panel.slot) == 2891
        and np.unique(panel.slot).size == 2775
        and panel.live.sum() == bound["matched"]
        and 5 * tape["length"].sum() == bound["targets"],
        "changed reciprocal support",
    )
    return uid, panel


def run(sha):
    from scripts.discovery import (
        arbitrate_sensitivity as contact,
    )
    from scripts.discovery import (
        free_grade,
        system_reach,
    )
    from scripts.discovery import (
        reciprocal as issuer,
    )

    checked(Path(free_grade.__file__), "e080c9a72e8ecfb480f60eb2ae6eff06794fabcafea207698f3f884bef317051")
    checked(Path(contact.__file__), "7041bc6bee5dd4e4c3ceaee632184f0b27b2e2057918731fe8d8d7707a248502")
    uid, panel = load_panel(sha)
    truth, formulas, family, cells = free_grade.ledger(uid)
    excluded = contact.exclusion(uid, family)
    require(excluded.sum() == 6 and np.unique(family[excluded]).size == 3, "exposure boundary changed")
    args = panel, truth, formulas, family, cells["c3"]
    return dict(
        schema="casmi.discovery.reciprocal-grade.v1",
        allow_promotion=False,
        primary=PRIMARY,
        receipt=sha,
        uniform=UNIFORM,
        draws=DRAWS,
        sources=dict(
            judge=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            issuer=hashlib.sha256(Path(issuer.__file__).read_bytes()).hexdigest(),
            union=system_reach.UNION,
            ledger=free_grade.history.SHA,
            formulas=free_grade.PINS[free_grade.W1],
            exclusions=contact.MASK,
        ),
        axis=dict(edges=len(panel.edges), directed=len(panel.slot), matched=int(panel.live.sum())),
        refit=evaluate(*args, ~excluded),
        full=evaluate(*args, np.ones(len(uid), bool)),
    )


def main():
    from scripts.discovery import reciprocal as issuer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True)
    sha = parser.parse_args().sha
    require(re.fullmatch("[a-f0-9]{64}", sha) and sha == RELEASE, "unregistered receipt")
    target = issuer.ROOT / f"grade_{sha}.json"
    require(not target.exists() and not target.is_symlink(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(sha)
    doc.update(scope=scope.report(), usage=usage.process())
    data = json.dumps(doc, allow_nan=False, indent=2) + "\n"
    with target.open("x") as stream:
        stream.write(data)
    print(target, hashlib.sha256(data.encode()).hexdigest(), len(data.encode()), doc["usage"])
    for key in ("refit", "full"):
        result = doc[key]
        print(key, result["support"])
        if "joint" not in result:
            continue
        stat = result["joint"]
        print(stat["components"], stat["formulas"], "components and formulas")
        for name in (
            "uniform_native",
            "uniform_free",
            "original_native",
            "original_free",
            "uniform_native_lift",
        ):
            print(name, stat["counts"][name])
        for name in (
            "uniform_native_assignment",
            "uniform_native_both",
            "primary_assignment_minus_both",
            "uniform_native - uniform_free/assignment",
            "uniform_native - original_native/assignment",
        ):
            print(name, stat["mean"][name], stat.get("ci95", {}).get(name))
        print(stat["changes"]["uniform_native_lift - uniform_native"])
        for name, block in result["auc"].items():
            print(
                name,
                block["pairs"],
                {
                    k: round(v, 4)
                    for k, v in block.get("mean", {}).items()
                    if k.startswith(("uniform_native_", "uniform_free_", "uniform_prior_"))
                },
            )
        if key == "refit":
            for cell, block in stat["strata"].items():
                print(cell, block["pairs"], block.get(PRIMARY))


if __name__ == "__main__":
    main()
