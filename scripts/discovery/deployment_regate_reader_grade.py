"""Post-issue, exposed-only ranking diagnostics for the new physical competition."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import deployment_regate_density as density
from scripts.discovery import deployment_regate_grade as previous
from scripts.discovery import deployment_regate_reader as reader
from scripts.discovery import observed_event_grade as judge
from scripts.discovery import observed_path_mass_grade as costs
from scripts.discovery import products_opportunity_grade as publication
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import digest, require, sha

PIN = "2b34a41c1e5984f3f9fe93e099396ab161f9a64a8ce5f9ce5fedf6082c765884"
D = "2fa957495010f877783619a5eae86c01984e4e5f70f14e2e87c9cea4bbf5237f"
REFERENCE = dict(
    history="1418b5c335dcb737e9712b6677adafdfac9f668f6e8df18afdb428487788b8b2",
    prospective="41ff1cdb6ccc0e90025c802073aa0c9faba5afcf88409537f22a235544ba56ff",
)
GRAPH = dict(
    history="1fdea6d0ca595aabd7ea19fbf2902b15d403c3a39efab7db7888081f659ef9fc",
    prospective="04dcfb01dcd282ac51d7ac726a15d1e595db525d4e7cbe73f43c392cab60be92",
)
ACQUISITION = "dd110d01dc194374209acc0a8a392accb47ca243e383bbd26f00f3a0cdcf1ffe"
ARMS = reader.ARMS
SUBJECTS = ("base", *reader.GRAPH, *reader.REPEAT, *(r + "_int" for r in reader.REPEAT))
PRIMARY = "balanced.products.like - structure.products.like"
CROSSES = (("mixed", "structure"), ("balanced", "structure"), ("balanced", "mixed"))
SHIFTS = {
    "raw": ("raw", "control"),
    "D": ("density", "control"),
    "compact": ("raw", "compact"),
    "both": ("density", "compact"),
}


def attach(role):
    require(role in reader.ROLES, "exposed answers only")
    orders, effects, doc = reader.load(PIN)
    changes, _ = density.load(D, orders)
    path = previous.gate.ROOT / role / "report.json"
    old = json.loads(rel_issue._read(path, REFERENCE[role], 8 << 20))
    path = reader.direct.event.ROOT / "cooperative_cleavage_issue" / f"{role}_grade.json"
    graph = json.loads(rel_issue._read(path, GRAPH[role], 16 << 20))
    path = density.source.ROOT.parent / "grade.json"
    acquisition = json.loads(rel_issue._read(path, ACQUISITION, 16 << 20))["results"][role]
    require(
        old["issuer"] == reader.support.ORDER
        and graph["pin"] == reader.CONTROL
        and graph["fit"] == reader.FIT
        and old["allow_evaluation"] is False
        and old["owners"] == doc["checks"][role]["owners"] == graph["owners"] == acquisition["roster"]
        and old["family"] == graph["family"] == acquisition["family"]
        and old["truth"] == graph["truth"],
        "different signed source populations",
    )
    bank, layout, prices, base = judge.rank.open_all(role, *judge.judge.closure()[role])
    del prices
    require(sha(bank.ids) == old["owners"], "wrong answer roster")
    labels = judge.judge.labels(bank, layout, base)
    require(sha(labels.truth_key) == old["truth"] and sha(labels.family) == old["family"], "changed answers")
    return orders[role], effects[role], changes[role], labels, old, graph, acquisition


def assess(m, slot, fields, *, prior=None):
    scores = reader.prices(m, fields, base=prior)
    out = judge.common.outcomes(scores, m, slot)
    losses = costs.costs(m, scores, slot, out)
    for name in reader.REPEAT:
        require(
            np.allclose(losses[name][0], losses[name + "_int"][0], atol=1e-10, rtol=0),
            "activity changed conditional odds",
        )
    return out, losses


def profile(row, cost, mask):
    hit = mask & row["match"]
    return dict(
        n=int(mask.sum()),
        matched=int(hit.sum()),
        rr=float(row["rr"][mask].mean()),
        first=float(row["first"][mask].mean()),
        within=float(row["within"][mask].mean()),
        paid=float(row["paid"][mask].mean()),
        oracle=float(row["oracle"][mask].mean()),
        structure=float(cost[0][hit].mean()) if hit.any() else None,
        formula=float(cost[1][hit].mean()) if hit.any() else None,
        first_group=int((hit & row["correct_group"]).sum()),
    )


def concentration(m, slot, rows, losses):
    idx = np.flatnonzero(slot < m.sid.shape[1])
    mask = m.groups[idx] == m.groups[idx, slot[idx], None]
    z = np.where(mask, m.scores[idx], -np.inf)
    p = np.exp(z.max(axis=1) - np.logaddexp.reduce(z, axis=1))
    competitor = mask.sum(1) > 1
    result = {}
    for name, select in (
        ("singleton", ~competitor),
        ("diffuse", competitor & (p <= 0.5)),
        ("concentrated", competitor & (p > 0.5)),
    ):
        if not select.any():
            continue
        active = np.zeros(len(m.sid), bool)
        active[idx[select]] = True
        result[name] = dict(
            n=int(select.sum()),
            top=float(p[select].mean()),
            rivals=float((mask.sum(1)[select] - 1).mean()),
            models={a: profile(r, losses[a], active) for a, r in rows.items()},
        )
    return result


def movement(role, labels, old, new, fixed, a, b):
    """Exact charge for price movement on retained originals and for changed candidate sets."""
    common = old["match"] & new["match"]
    gained = ~old["match"] & new["match"]
    lost = old["match"] & ~new["match"]
    require(np.array_equal(fixed["match"], old["match"]), "fixed offer drift")
    n = old["rr"]
    p = fixed["rr"]
    v = new["rr"]
    terms = np.stack([gained * v, lost * (-n), common * (p - n), common * (v - p)], axis=1)
    require(np.allclose(terms.sum(1), v - n, atol=1e-13, rtol=0), "unexplained movement")
    changed = old["rank"] != new["rank"]
    top = common & (new["rank"] == 1) & changed
    first = common & (old["rank"] == 1) & changed
    c = np.array([r[common].mean() for r in (*a, *b)])
    return dict(
        parts=previous.combine(role, labels, terms).tolist(),
        fixed=float(previous.combine(role, labels, p)),
        added=int(gained.sum()),
        lost=int(lost.sum()),
        common=int(common.sum()),
        nll=c.tolist(),
        first_added=int((gained & (new["rank"] == 1)).sum()),
        first_lost=int((lost & (old["rank"] == 1)).sum()),
        rescued_same=int((top & old["correct_group"]).sum()),
        rescued_other=int((top & ~old["correct_group"]).sum()),
        spoiled_same=int((first & new["correct_group"]).sum()),
        spoiled_other=int((first & ~new["correct_group"]).sum()),
    )


def measure(role, orders, effects, shifts, labels):
    rr, other, summary, concentrated, moves, old = {}, {}, {}, {}, {}, {}
    masks = previous.baseline.strata(labels)
    for arm in ARMS:
        for policy in reader.POLICIES:
            stem = arm + "." + policy
            m = orders[arm][0][policy]
            slot = judge.grade.target_slots(m, labels)
            fields = effects[arm][policy]
            rows, losses = assess(m, slot, fields)
            if arm == ARMS[0]:
                old[policy] = (rows, losses, slot)
            else:
                ref, prior, old_slot = old[policy]
                frame = orders[arm][1][policy][0]
                fixed = reader.prices(frame, effects[ARMS[0]][policy])
                moves[stem] = {
                    a: movement(
                        role,
                        labels,
                        ref[a],
                        row,
                        judge.grade.outcome(frame, old_slot, fixed[a]),
                        prior[a],
                        losses[a],
                    )
                    for a, row in rows.items()
                }
            for a, row in rows.items():
                rr[stem + "." + a] = row["rr"]
                summary[stem + "." + a] = {k: profile(row, losses[a], mask) for k, mask in masks.items()}
            if policy != "products":
                continue
            other.update({f"{arm}.raw.{a}": row["rr"] for a, row in rows.items()})
            if arm == ARMS[0]:
                response = orders[arm][1][policy][2][reader.repeat.READERS.index("repeat")]
                values = {"repeat": m.scores + response[0]}
                pure = judge.common.outcomes(values, m, slot)
                rows = {**rows, **pure}
                losses = {**losses, **costs.costs(m, values, slot, pure)}
            concentrated[arm] = concentration(m, slot, rows, losses)
            delta = shifts[arm]
            for suffix, base in (
                ("D", m.scores + delta["D"]),
                ("compact", m.scores + delta["compact"]),
                ("both", m.scores + delta["D"] + delta["compact"]),
            ):
                variants, cost = assess(m, slot, fields, prior=base)
                for a, row in variants.items():
                    require(
                        np.allclose(cost[a][0], losses[a][0], atol=1e-10, rtol=0),
                        "composition prior changed structure odds",
                    )
                    other[f"{arm}.{suffix}.{a}"] = row["rr"]
                    if a == "like":
                        summary[f"{arm}.{suffix}.{a}"] = {
                            k: profile(row, cost[a], mask) for k, mask in masks.items()
                        }
    return rr, other, summary, concentrated, moves


def intervals(role, labels, rr, extra):
    pairs = [(f"{a}.{p}.{k}", f"{b}.{p}.{k}") for a, b in CROSSES for p in reader.POLICIES for k in SUBJECTS]
    contrasts = [
        (f"{a}.{x}.{k}", f"{a}.{y}.{k}")
        for a in ARMS
        for k in SUBJECTS
        for x, y in (("D", "raw"), ("compact", "raw"), ("both", "D"))
    ]
    contrasts.extend(
        (f"{a}.{x}.{k}", f"{b}.{x}.{k}") for a, b in CROSSES for k in SUBJECTS for x in ("D", "both")
    )
    main = judge.common.intervals(role, labels.family, labels.cells, rr, pairs)
    late = judge.common.intervals(role, labels.family, labels.cells, extra, contrasts)
    return main, late


def check(points, offsets, old, graph, acquisition, moves):
    def same(a, b):
        require(abs(a - b) < 1e-11, f"changed original points {a} vs {b}")

    for arm in ARMS:
        for policy in reader.POLICIES:
            same(points[f"{arm}.{policy}.base"], old["prices"][f"{arm}.orders.{policy}"])
            for name in reader.REPEAT:
                for key, ver in (("native", name), ("integrated", name + "_int")):
                    target = old["prices"][f"{arm}.fixed.{policy}.joint.{name}.{key}"]
                    current = (
                        points[f"{arm}.{policy}.{ver}"]
                        if arm == ARMS[0]
                        else moves[f"{arm}.{policy}"][ver]["fixed"]
                    )
                    same(target, current)
            if arm == ARMS[0]:
                for name in reader.GRAPH:
                    same(points[f"{arm}.{policy}.{name}"], graph["prices"][f"{policy}.{name}"])
        for name in SUBJECTS:
            same(points[f"{arm}.products.{name}"], offsets[f"{arm}.raw.{name}"])
    for name in ("mixed", "mixed_int"):
        for post, (a, b) in SHIFTS.items():
            same(offsets[f"structure.{post}.{name}"], acquisition["points"][f"{name}.{a}.{b}"])


def run(role, scope):
    orders, effects, shifts, labels, old, graph, acquisition = attach(role)
    print("sealed releases opened", usage.process(), flush=True)
    rr, late, summary, concentration, moves = measure(role, orders, effects, shifts, labels)
    (points, bands), (offsets, conditional) = intervals(role, labels, rr, late)
    check(points, offsets, old, graph, acquisition, moves)
    result = dict(
        prices=points,
        shifts=offsets,
        contrasts=bands,
        post_only=conditional,
        primary=bands[PRIMARY],
        draws=8192,
        details=summary,
        concentration=concentration,
        movement=moves,
        parts=["new_reach", "lost_reach", "fixed_order_repricing_common", "different_menu_common"],
        loss=["old_structure_common", "old_formula_common", "new_structure_common", "new_formula_common"],
        issuer=PIN,
        density=D,
        reference=REFERENCE[role],
        control=GRAPH[role],
        acquisition=ACQUISITION,
        truth=old["truth"],
        family=old["family"],
        owners=old["owners"],
        grader=digest(__file__),
        caution="Production only. Exposed with uncontrolled additional contact possible. No predictive evaluation.",
        deployment_only=True,
        allow_evaluation=False,
    )
    print("primary", result["primary"], flush=True)
    publication.publish(reader.context.ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=reader.ROLES)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
