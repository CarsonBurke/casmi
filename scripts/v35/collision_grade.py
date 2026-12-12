"""Retrospective direction and reachable credit on the exact 36962 collision graph.

Every challenger can move only existing Direct scores between observed rivals.
The censored v13 archive supplies an order on shared keys, never a floor for
missing keys. The upper bound uses labels in the judge only. No model fits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.screen import ANCHOR_SHA
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import Scope, process
from scripts.discovery import choice
from scripts.discovery import choice_observations as observations
from scripts.discovery.incumbent_transfer import ISSUED, SLATES
from scripts.discovery.incumbent_transfer import ROOT as HISTORY
from scripts.v34 import slate_drawings, slate_judge, slate_judge_reference
from scripts.v34 import slate_judge_tapes as inputs

ROOT = Path("data/tmp/v35_collision_grade_20261211")
DRAWINGS = "9bc6b6707842c29894b10699f8c2f0df3322116d9d00956c2ea51bfa7c492804"
JUDGE = "a9fda4e9e0a427fe41f3eca1106e00b34359aae451f0fc8073501b3fb8a10eeb"


def cliques(owner, formula, left, right):
    """Identify each observed clique by its first slot. Never close missing edges."""
    n = len(owner)
    require(
        left.shape == right.shape
        and left.ndim == 1
        and np.all((left >= 0) & (left < right) & (right < n))
        and len(np.unique(left.astype(np.int64) * n + right)) == len(left),
        "invalid or duplicate edge",
    )
    require(
        np.array_equal(owner[left], owner[right]) and np.array_equal(formula[left], formula[right]),
        "cross-owner or cross-formula edge",
    )
    label = np.arange(n)
    np.minimum.at(label, right, left)
    sizes = np.bincount(label, minlength=n)
    require(
        np.array_equal(label[left], label[right])
        and np.array_equal(np.bincount(label[left], minlength=n), sizes * (sizes - 1) // 2),
        "incomplete collision group",
    )
    return label


def geometry(meta, d):
    old = json.loads(checked(ROOT.parent / "v34_slate_drawings_20261211/report.json", DRAWINGS).read_bytes())
    require(
        old["projection"] == inputs.PROJECTION
        and old["inverse"] == choice.OBSERVED
        and old["slots_sha256"] == meta["slots"]
        and old["collision_graphs"]["graph_equal"] == 0,
        "different 36962 geometry",
    )
    with np.load(checked(observations.TARGET, choice.OBSERVED), allow_pickle=False) as source:
        require(source["slots"].item() == meta["slots"], "fingerprint order changed")
        fid = d["formula_id"]
        groups, i, j = slate_drawings.neighborhoods(d["owner"], fid, fid, source, {})
    require(groups["tied_bits"] == dict(pairs=12403, owners=147, slots=2211), "different collision census")
    return cliques(d["owner"], fid, i, j), i, j


def order(raw_keys, issued):
    keys = dict.fromkeys(k for k in raw_keys if k)
    require(list(keys)[:25] == issued, "changed v13 top 25")
    return {k: i for i, k in enumerate(keys, 1)}


def archive(c):
    """Bind the v13 raw window to the identical Direct owner and metric key order."""
    panel, masks = roster(HISTORY.parents[1])
    ids = panel["uid"].filter(pl.Series(masks["v13_C1C2"] | masks["c3"]))
    rows = (
        pl.read_parquet(
            checked(HISTORY / "per_query.parquet", ANCHOR_SHA),
            columns=["uid", "qid", "truth_key", "rr_ship_raw"],
        )
        .filter(pl.col("uid").is_in(ids.implode()))
        .sort("uid")
    )
    require(
        len(c.start) == len(rows) == rows["qid"].n_unique()
        and observations.slot_hash(rows["uid"].gather(c.owner), c.key) == c.slots
        and np.array_equal(rows["truth_key"].to_numpy()[c.owner] == c.key, c.truth),
        "changed historical owner order",
    )
    selector = (pl.col("variant") == "ship_raw") & pl.col("qid").is_in(rows["qid"].implode())
    receipts = pl.read_parquet(
        checked(HISTORY / "v13_issued.parquet", ISSUED), columns=["qid", "variant", "issued"]
    ).filter(selector)
    require(receipts["qid"].n_unique() == len(receipts), "duplicate v13 issuance")
    issued = dict(receipts.select("qid", "issued").iter_rows())
    raw = (
        pl.scan_parquet(checked(HISTORY / "v13_slates.parquet", SLATES))
        .filter(selector)
        .select("qid", "mk", "score", "ik14")
        .collect()
        .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .agg("mk")
    )
    keys = dict(raw.iter_rows())
    ranks = np.full(len(c.key), np.nan)
    native = np.zeros(len(rows))
    reached = np.zeros(len(rows), bool)
    count = np.zeros(len(rows), int)
    for u, (qid, answer) in enumerate(rows.select("qid", "truth_key").iter_rows()):
        require(qid not in keys or qid in issued, "missing v13 receipt")
        table = order(keys.get(qid, []), issued.get(qid, []))
        count[u] = len(table)
        start = c.start[u]
        stop = c.start[u + 1] if u + 1 < len(rows) else len(c.key)
        ranks[start:stop] = [table.get(k, np.nan) for k in c.key[start:stop]]
        reached[u] = answer in table
        if reached[u] and table[answer] <= 25:
            native[u] = 1 / table[answer]
    np.testing.assert_allclose(native, rows["rr_ship_raw"].to_numpy(), atol=1e-12, rtol=0)
    return -ranks, native, reached, count


def direction(c, i, j, use, vectors):
    """Score every truth edge in either orientation with one total vote per owner."""
    eligible = use[i] & use[j]
    keep = eligible & (c.truth[i] | c.truth[j])
    a, b = i[keep], j[keep]
    require(np.all(c.truth[a] != c.truth[b]), "two answer keys")
    t, r = np.where(c.truth[a], a, b), np.where(c.truth[a], b, a)
    owners, index, sizes = np.unique(c.owner[t], return_inverse=True, return_counts=True)
    weight = 1 / sizes[index] / max(len(owners), 1)
    report = dict(
        pairs=int(eligible.sum()),
        owners=len(np.unique(c.owner[i[eligible]])),
        judged_pairs=len(a),
        judged_owners=len(owners),
        families=len(np.unique(c.family[owners])),
    )
    signs = {}
    for name, scores in vectors.items():
        require(np.isfinite(scores[use]).all(), "missing rival score")
        s = signs[name] = np.sign(scores[t] - scores[r])
        report[name] = dict(
            wins=int((s > 0).sum()),
            ties=int((s == 0).sum()),
            losses=int((s < 0).sum()),
            owner_mean=float(weight @ ((1 + s) / 2)) if len(t) else None,
        )
    if "v13" in signs:
        for winner, loser in (("direct", "v13"), ("v13", "direct")):
            mask = (signs[winner] > 0) & (signs[loser] < 0)
            report[winner + "_only"] = dict(
                pairs=int(mask.sum()),
                owners=len(np.unique(c.owner[t[mask]])),
                **{
                    name: int((s[mask] > 0).sum()) for name, s in signs.items() if name not in (winner, loser)
                },
            )
    return report


def competitors(label, use):
    """Singleton survivors have no rival and cannot exchange scores."""
    return use & (np.bincount(label[use], minlength=len(label))[label] >= 2)


def coverage(c, label, shared, native, reached, count, mask):
    keep = mask[c.owner]
    tied = competitors(label, keep)
    common = competitors(label, keep & shared)
    observed = np.logical_or.reduceat
    present = observed(c.truth, c.start)
    collision = observed(c.truth & tied, c.start)
    matched = observed(c.truth & common, c.start)
    direct = c.outcomes["direct"]
    gap = native - direct
    segments = {
        "joint_miss": ~present & ~reached,
        "only_v13": ~present & reached,
        "only_direct": present & ~reached,
        "both_noncollision": present & reached & ~collision,
        "both_no_shared_rival": collision & reached & ~matched,
        "both_shared_collision": matched,
    }
    require(np.all(sum(segments.values()) == 1), "overlapping coverage groups")
    values = {}
    for key, segment in segments.items():
        m = segment & mask
        values[key] = dict(
            n=int(m.sum()),
            direct_wins=int((gap[m] < -1e-12).sum()),
            v13_wins=int((gap[m] > 1e-12).sum()),
            sum_gap=float(gap[m].sum()),
            mixed_contribution=float(c.weight[m] @ gap[m]),
        )
    return dict(
        owners=int(mask.sum()),
        direct_keys=int(keep.sum()),
        v13_keys=int(count[mask].sum()),
        common_keys=int((shared & keep).sum()),
        collision_slots=int(tied.sum()),
        shared_collision_slots=int((tied & shared).sum()),
        movable_shared_slots=int(common.sum()),
        groups=len(np.unique(label[tied])),
        shared_groups=len(np.unique(label[common])),
        collision_truths=int(collision.sum()),
        exclusive_collision_truths=int((collision & ~reached).sum()),
        native_gap=values,
    )


def assess(c, fid, edges, gates, cells, physical, historical):
    label, i, j = edges
    historical_order, native, reached, count = historical
    shared = np.isfinite(historical_order)
    require(np.array_equal(c.truth & shared, c.truth & reached[c.owner]), "shared answer mismatch")
    strata = {
        k: cells[k]
        for k in (
            "v13_C1C2",
            "v13_C1",
            "v13_C2",
            "c3",
            "enveda-np-examples/c3",
            "enveda-180/c3",
            "strict/complete",
        )
    }
    scores = dict(direct=c.outcomes["direct"], v13_native=native)
    directions = {}
    for scope in ("technical", "strict"):
        for matched in (False, True):
            key = scope + ("/shared" if matched else "/full")
            use = competitors(label, gates[scope] & (shared if matched else True))
            vectors = dict(physical)
            if matched:
                vectors["v13"] = historical_order
            slots = slate_judge.Slots.build(c.score, c.owner, c.key, use, label)
            for name, challenger in vectors.items():
                scores[key + "/" + name] = c.grade(slots.apply(challenger))["rr"]
            # Bound only. The answer can inherit at best the highest occupied
            # score in this observed clique, including any original Direct ties.
            upper = scores[key + "/bound"] = c.grade(slots.apply(c.truth.astype(float)))["rr"]
            require(np.all(upper >= scores["direct"]), "invalid upper bound")
            for cell, mask in {"all": cells["all"], **strata}.items():
                directions[key + "/" + cell] = direction(
                    c, i, j, use & mask[c.owner], dict(direct=c.score, **vectors)
                )
    for name, group in (("shared_formula", fid), ("shared_all", None)):
        slots = slate_judge.Slots.build(c.score, c.owner, c.key, shared, group)
        scores[name] = c.grade(slots.apply(historical_order))["rr"]
    pairs = [(k, "direct") for k in scores if k != "direct"]
    pairs += [("shared_all", "technical/shared/v13"), ("shared_formula", "technical/shared/v13")]
    reports = {}
    for cell, mask in {"exact": cells["all"], **strata}.items():
        weight = c.weight if cell == "exact" else np.full(mask.sum(), 1 / mask.sum())
        reports[cell] = {
            k: slate_judge.changes(x[mask], scores["direct"][mask], weight, reached[mask])
            for k, x in scores.items()
            if k != "direct"
        }
    return dict(
        coverage={
            k: coverage(c, label, shared, native, reached, count, m)
            for k, m in {"all": cells["all"], **strata}.items()
        },
        direction=directions,
        changes=reports,
        paired=slate_judge.intervals(c.family, strata, scores, pairs),
    )


def run():
    checked(slate_judge.ROOT / "domains.json", JUDGE)
    meta, d = inputs.projection(inputs.PROJECTION)
    edges = geometry(meta, d)
    vectors, pins = inputs.read_all(inputs.registered("domains"), meta["slots"], d)
    physical = {k: vectors["model_domains/" + k] for k in ("raw", "conditional")}
    masks = inputs.ancestry(inputs.ANCESTRY)
    c = slate_judge_reference.reference()
    inputs.check_projection(c, meta, d)
    gates, cells, _ = slate_judge.supports(c, d, masks)
    require(gates["technical"].all() and cells["strict/complete"].sum() == 247, "support drift")
    result = assess(c, d["formula_id"], edges, gates, cells, physical, archive(c))
    return dict(
        **result,
        allow_promotion=False,
        projection=inputs.PROJECTION,
        slots=c.slots,
        drawings=DRAWINGS,
        observations=choice.OBSERVED,
        ancestry=inputs.ANCESTRY,
        model=pins["model_domains"],
        judge=JUDGE,
        v13_slates=SLATES,
        v13_issued=ISSUED,
        source=file_digest(Path(__file__)),
        note="Retrospective only. Bound uses answers. Strict limits exchange, not upstream context. "
        "Changes split losses by answer present in historical v13. No training or selection.",
    )


if __name__ == "__main__":
    path = ROOT / "report.json"
    require(not path.exists(), "already graded")
    with Scope() as scope:
        result = run()
    result.update(usage=process(), resources=scope.report())
    ROOT.mkdir(exist_ok=True)
    with path.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    print(path, file_digest(path), result["usage"], result["paired"]["scores"]["exact"])
