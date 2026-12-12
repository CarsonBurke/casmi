"""External readout of fixed-position permutations on the 37789 and 37803 controls."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import (
    anchor,
    choice_attribution,
    free_pricing,
    generated_order,
    system_grade,
    system_reach,
)
from scripts.discovery import origin_density_grade as grade
from scripts.discovery import origin_density_parts as parts

OUT = Path("data/tmp/discovery_generated_order_20261211/receipt.json")
PARTS = "684b2be439a66338b09ff88b7223f5562f17b36f48150b8279a4746be020ab48"
RUNNER = "649ee06d798f03e7ec199ff4245f16c87b1b3495c9fdfec00fedfdd1f82a8850"
PAIRS = [
    ("slots", "direct"),
    ("slots", "generated"),
    ("slots", "both"),
    ("generated", "direct"),
    ("both", "direct"),
]


def positions(menu, keys, generated, base, updated, active):
    """Assert exact support, identity, source sequence and inherited logit multiset."""
    start, owner = menu.start, menu.owner
    p = generated_order.assign(start, keys, generated, base, updated)
    before, after = p.direct, p.order
    flag = generated[before]
    keep = active[owner]
    require(
        np.array_equal(np.sort(after), np.arange(len(keys)))
        and np.array_equal(owner[after], owner)
        and np.array_equal(generated[after], flag)
        and np.array_equal(after[~flag], before[~flag])
        and np.array_equal(p.logits[after], base[before])
        and np.array_equal(p.logits[~generated], base[~generated]),
        "lost candidate, catalogue rank or original source score",
    )
    ordinal = np.arange(len(keys)) - start[owner]
    paid = ordinal < metric.MAX_RANK

    def issue(ix):
        out = np.full((len(start), metric.MAX_RANK), "", dtype="U14")
        out[owner[paid], ordinal[paid]] = keys[ix[paid]]
        return out

    require(
        np.array_equal(issue(before), system_grade.order(start, keys, base)), "wrong Direct tie convention"
    )
    naive = system_grade.order(start, keys, p.logits)
    same_owner = owner[1:] == owner[:-1]
    tied = same_owner & (base[before[1:]] == base[before[:-1]])
    crossing = tied & (flag[1:] != flag[:-1])
    changed = (before != after) & keep
    audit = dict(
        direct_tied_pairs=int((tied & keep[1:]).sum()),
        cross_source_tied_pairs=int((crossing & keep[1:]).sum()),
        naive_sort_owners_different=int((issue(after)[active] != naive[active]).any(axis=1).sum()),
        relabeled_positions=int(changed.sum()),
        relabeled_paid_positions=int((paid & changed).sum()),
        owners_reordered=int(np.logical_or.reduceat(changed, start).sum()),
    )
    return p, issue(after), audit


def probabilities(menu, route, z, axis, weights):
    """Source probability conditional on the slate, and with the fitted outside outcome."""
    mass = np.logaddexp.reduceat(z, menu.start)
    gen = np.logaddexp.reduceat(np.where(route, z, -np.inf), menu.start)
    outside = np.empty(len(menu.start))
    for label in np.unique(axis):
        held = axis == label
        beta = np.asarray(weights[str(label)]["weights"]["direct"])
        outside[held] = menu.outside["direct"][held] @ beta[menu.x["direct"].shape[1] :]
    zall = np.logaddexp(mass, outside)
    return dict(given_menu=np.exp(gen - mass), generated=np.exp(gen - zall), outside=np.exp(outside - zall))


def ceiling(menu, truth, route, direct, order):
    """Best attainable rank by arbitrary rearrangement of generated keys, oracle only."""
    owner, start = menu.owner, menu.start
    present = np.logical_or.reduceat(truth, start)
    requested = np.logical_or.reduceat(truth & route, start)
    # A larger scored slot cannot have a worse canonical expected RR because
    # both ends of the relative tie band are monotonic in the slot's score.
    peak = np.maximum.reduceat(np.where(route, direct, -np.inf), start)
    original = np.maximum.reduceat(np.where(truth, direct, -np.inf), start)
    target = np.where(requested, peak, original)
    above, tied = metric.place(direct, target[owner])
    better = np.add.reduceat(above.astype(int), start)
    width = np.add.reduceat(tied.astype(int), start)
    require((width[present] >= 1).all(), "unattainable oracle score")
    rr = metric.expected_rr(better, np.maximum(width - 1, 0)) * present
    rank = np.arange(1, len(owner) + 1) - start[owner]
    first_gen = np.minimum.reduceat(np.where(route[order], rank, len(owner) + 1), start)
    regular = np.minimum.reduceat(np.where(truth[order], rank, len(owner) + 1), start)
    best = np.where(requested, first_gen, regular)
    literal = np.where(best <= metric.MAX_RANK, best, 0)
    return rr, literal


def geometry(menu, route, assignment, prob, truth, active, views, rr, ranks):
    """Answer-independent availability and answer-dependent oracle are reported separately."""
    start, owner = menu.start, menu.owner
    source = route[assignment.direct]
    has_first = source[start][active]
    paid = (np.arange(len(owner)) - start[owner]) < metric.MAX_RANK
    paid_count = np.add.reduceat((paid & source).astype(int), start)[active]
    scored = np.isnan(menu.fallback[start])[active]
    hits = np.logical_or.reduceat(truth & route, start)[active]
    stats = {}
    for key, mask in views.items():
        n = mask.sum()
        use = mask & scored
        before = ranks["direct"][mask]
        after = ranks["slots"][mask]
        membership = Counter(zip(before.tolist(), after.tolist(), strict=True))
        stats[key] = dict(
            n=int(n),
            generated_truths=int((mask & hits).sum()),
            generated_first=int(has_first[mask].sum()),
            generated_paid=int(paid_count[mask].sum()),
            no_generated_paid=int((paid_count[mask] == 0).sum()),
            given_menu=float(prob["given_menu"][active][mask].mean()),
            learned_n=int(use.sum()),
            generated_probability=float(prob["generated"][active][use].mean()) if use.any() else None,
            outside_probability=float(prob["outside"][active][use].mean()) if use.any() else None,
            upper_rr=float(rr["upper"][mask].mean()),
            upper_first=int((ranks["upper"][mask] == 1).sum()),
            upper_paid=int((ranks["upper"][mask] > 0).sum()),
            generated_member_transitions=(
                {f"{a}->{b}": v for (a, b), v in membership.items()} if key == "generated_members" else None
            ),
        )
    return stats


def evaluate(menu, d, keys, target, truth, group, axis, active, views, historical, locked, original):
    base = choice_attribution.reconstruct(menu, axis, historical, "direct")
    scores = parts.project(menu, d, axis, group, active, base, locked["fits"])
    route = d.origins["route"] == 1
    p, paid, audit = positions(menu, keys, route, base, scores["both"], active)
    scores["slots"] = p.logits
    audit["mass_drift"] = parts.mass_errors(menu.owner, route, scores)
    prob = probabilities(menu, route, base, axis, historical)
    post = probabilities(menu, route, p.logits, axis, historical)
    audit["probability_drift"] = {k: float(np.max(np.abs(v - post[k]))) for k, v in prob.items()}
    require(max(audit["probability_drift"].values()) < 1e-12, "changed source posterior")
    rr, rank, hashes = {}, {}, {}
    for name, z in scores.items():
        raw = metric.grouped_rr(menu.start, truth, z)
        rr[name] = np.nan_to_num(raw, nan=0.0)[active]
        issued = (paid if name == "slots" else system_grade.order(menu.start, keys, z))[active]
        hashes[name] = system_grade.sha(issued.astype("S14").tobytes())
        if name != "slots":
            require(hashes[name] == original["orders"][name], "changed original order")
        match = issued == target[active, None]
        rank[name] = np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0)
    upper, literal = ceiling(menu, truth, route, base, p.direct)
    rr["upper"], rank["upper"] = upper[active], literal[active]
    catalogue = ~np.logical_or.reduceat(truth & route, menu.start)[active]
    require(
        np.array_equal(rr["slots"][catalogue], rr["direct"][catalogue])
        and np.array_equal(rank["slots"][catalogue], rank["direct"][catalogue])
        and (rr["slots"] <= rr["upper"] + 1e-12).all()
        and (rr["direct"] <= rr["upper"] + 1e-12).all(),
        "unchanged position invariant or upper bound failed",
    )
    points = free_pricing.summary(group[active], views, rr, rank)
    chart = geometry(menu, route, p, prob, truth, active, views, rr, rank)
    return rr, dict(changes=points, geometry=chart, audit=audit, orders=hashes)


def judge(menu, d, keys, target, truth, group, axes, active, cells, historical, frozen, previous):
    views = {k: v[active] for k, v in cells.items() if v[active].any()}
    scores, comparisons, details = {}, [], {}
    for split, axis in axes.items():
        rr, details[split] = evaluate(
            menu,
            d,
            keys,
            target,
            truth,
            group,
            axis,
            active,
            views,
            historical["fits"][split],
            frozen["splits"][split],
            previous["splits"][split],
        )
        scores.update({f"{split}/{k}": v for k, v in rr.items()})
        comparisons.extend((f"{split}/{a}", f"{split}/{b}") for a, b in PAIRS)
    paired = system_grade.intervals(group[active], views, scores, comparisons)
    for key, values in previous["paired"]["scores"].items():
        for name, value in values.items():
            require(abs(paired["scores"][key][name] - value) < 1e-12, "37803 score drift")
    return dict(paired=paired, splits=details)


def run():
    checked(Path(parts.__file__), RUNNER)
    previous = json.loads(
        system_grade.verified_bytes(parts.PATH, PARTS), object_pairs_hook=system_grade.unique
    )
    require(previous["source"] == parts.FROZEN and previous["allow_promotion"] is False, "wrong attribution")
    locked = json.loads(
        system_grade.verified_bytes(grade.OUT, parts.FROZEN), object_pairs_hook=system_grade.unique
    )
    source = locked["source"]
    checked(Path(grade.__file__), source["judge"]["sha256"])
    for name, entry in source["programs"].items():
        checked(
            Path(("src/" if name.startswith("casmi.") else "") + name.replace(".", "/") + ".py"),
            entry["sha256"],
        )
    require(
        source["tape"] == grade.TAPE
        and source["archive"] == choice_attribution.PRIMARY
        and source["controls"] == system_reach.POLICY
        and locked["allow_promotion"] is False,
        "wrong signed native inputs",
    )
    ids, keys, menu, d, support, proof, supported = grade.prepare(grade.TAPE)
    require(support == locked["support"] and proof["scores"] == source["scores"], "changed density inputs")
    old, _ = anchor.controls()
    target, truth, group, axes, variants, cells = free_pricing.population(ids, keys, menu)
    route = d.origins["route"] == 1
    truth_generated = np.logical_or.reduceat(truth & route, menu.start)
    cells.update(
        all_supported=np.logical_and.reduceat(supported, menu.start),
        all_eligible=np.logical_and.reduceat(d.valid, menu.start),
        eligible_answer=np.logical_or.reduceat(truth & d.valid, menu.start),
        unsupported_answer=np.logical_or.reduceat(truth & ~supported, menu.start),
        missing_answer=~np.logical_or.reduceat(truth, menu.start),
        generated_answer=truth_generated,
        catalogue_answer=np.logical_or.reduceat(truth & ~route, menu.start),
        generated_members=truth_generated & cells["v13_C1C2"],
    )
    reports = {
        name: judge(
            menu,
            d,
            keys,
            target,
            truth,
            group,
            axes,
            use,
            cells,
            old[name],
            locked["reports"][name],
            previous["reports"][name],
        )
        for name, use in variants.items()
    }
    return dict(
        schema="casmi.discovery.generated-order.v1",
        allow_promotion=False,
        scope="Frozen discovery ranking intervention on exposed development",
        source=dict(
            parts=PARTS,
            native=parts.FROZEN,
            scores=source["scores"],
            policy=receipt.file_digest(Path(generated_order.__file__)),
            judge=receipt.file_digest(Path(__file__)),
        ),
        reports=reports,
    )


if __name__ == "__main__":
    require(not OUT.parent.exists() and not OUT.parent.is_symlink(), "already measured")
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        result = run()
    result["usage"] = dict(process=usage.process(), scope=scope.report())
    json.dumps(result, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=False)
    receipt.write(OUT, result)
    print(json.dumps(dict(digest=receipt.file_digest(OUT), usage=result["usage"])))
    for roster, report in result["reports"].items():
        for name, contrast in report["paired"]["contrasts"].items():
            if name.endswith("/direct") and "/slots" in name:
                print(roster, name, contrast["exact"])
