"""Paired evaluation of a raw products trial after both decision archives close."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import observed_conditional_cleavage_grade as previous
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_product_event as issue
from scripts.discovery import observed_recurrence_phase as phase
from scripts.discovery import observed_scan_constant_grade as scan
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import recurrence_batch_segments as segments
from scripts.discovery import recurrence_routes_release as routes
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery import scan_constant_fit as constants
from scripts.discovery.refit_model_data import require


def controls(run, effects, doc):
    """Require bitwise parity on every issued position, including zero padding."""
    for name, checkpoint, pin, arms in issue.PARENTS:
        parent = event.trial(name)
        old, reports = direct.load(parent, checkpoint, pin)
        for role in event.ROLES:
            original, new = reports["reports"][role], doc["reports"][role]
            require(
                new["owners"] == original["owners"]
                and new["rows"]["products"] == original["rows"]["products"],
                "different quality control menu",
            )
            for arm in arms:
                a = effects[role]["products"][run.ARMS.index(arm)]
                b = old[role]["products"][event.arms(parent).index(arm)]
                require(
                    a.dtype == b.dtype == np.float32 and np.array_equal(a.view(np.uint32), b.view(np.uint32)),
                    f"different {name} {arm} product evidence",
                )


def ties(menu, scores, slot):
    """Count owners tied with an isomer at truth or first place using the metric tolerance."""
    hits = np.flatnonzero(slot < menu.sid.shape[1])
    ix = slot[hits]
    price = scores[hits]
    above, tied = metric.place(price, price[np.arange(len(ix)), ix, None])
    live = menu.sid[hits] >= 0
    same = live & (menu.groups[hits] == menu.groups[hits, ix, None])
    count = (tied & same).sum(1) - 1
    require((count >= 0).all(), "lost truth tie")
    return dict(
        retained=len(hits),
        any_owners=int(np.count_nonzero((tied & live).sum(1) > 1)),
        isomer_owners=int(np.count_nonzero(count)),
        isomer_pairs=int(count.sum()),
        isomer_first=int(np.count_nonzero((count > 0) & ~(above & same).any(1))),
        overall_first=int(np.count_nonzero((count > 0) & ~(above & live).any(1))),
    )


def preference(menu, scores, slot, family, pairs, *, draws=8192):
    """Measure physical and posterior preferences against all and strongest rivals."""
    result, axes, differences = {}, {}, {}
    for a, b in pairs:
        label = f"{a} - {b}"
        for level, (q, table) in rivals.pairings(menu, scores[b], scores[a], slot).items():
            if level not in result:
                result[level] = dict(owners=len(q.owner), pairs=len(q.other), contrasts={})
                axes[level] = q.owner
                differences[level] = {}
            require(np.array_equal(axes[level], q.owner), "different eligible rivals")
            chosen = {k: v for k, v in table.items() if k[1] in ("all", "symmetric", "original")}
            summary = rivals.summarize(chosen, np.ones(len(q.owner), bool))
            result[level]["contrasts"][label] = summary
            for signal in ("physical", "posterior"):
                for selector in ("all", "symmetric"):
                    x = chosen[signal, selector]
                    differences[level][label, signal, selector] = x[:, 1] - x[:, 0]
                    if selector == "symmetric":
                        summary[signal][selector].update(
                            old_ties=int((x[:, 0] == 0.5).sum()),
                            new_ties=int((x[:, 1] == 0.5).sum()),
                            won_count=int(x[:, 2].sum()),
                            lost_count=int(x[:, 3].sum()),
                        )
    for level, columns in differences.items():
        matrix = np.column_stack(list(columns.values()))
        ci, limits = round_grade.intervals(family[axes[level]], matrix[..., None], draws=draws)
        for i, (label, signal, selector) in enumerate(columns):
            result[level]["contrasts"][label][signal][selector].update(
                ci95=ci[i, 0].tolist(), simultaneous95=limits[i, 0].tolist()
            )
    return result


def reference(role, owner):
    path = event.ROOT / issue.PARENTS[0][0] / f"{role}_grade.json"
    require(data.digest(path) == previous.REFERENCE[role], "different signed quality grade")
    old = json.loads(path.read_bytes())
    require(
        old["owners"] == owner and (old["fit"], old["pin"]) == issue.PARENTS[0][1:3],
        "different reference exposure",
    )
    return old


def attribution(role, labels, rows, losses):
    """Average the effect of restoring one of two terms first or last."""
    rr = {k: rows[k]["rr"] for k in ("conditional", "erased", *phase.ARMS)}
    costs = {k: np.asarray(losses[k]) for k in rr}
    pairs = list(phase.PAIRS)
    for name, other in (phase.ARMS, phase.ARMS[::-1]):
        a, b = name + "_added", name + "_before"
        pairs.append((a, b))
        for values in (rr, costs):
            values[a] = (values[name] + values["conditional"]) / 2
            values[b] = (values["erased"] + values[other]) / 2
    _, intervals = common.intervals(role, labels.family, labels.cells, rr, pairs)
    retained = objective.intervals(labels.family, rows["quality"]["match"], costs, pairs)
    return dict(rr=intervals, nll=retained)


def assess(run, fit, pin, role, *, components=None):
    require(role in event.ROLES, "no test outcomes")
    require(run.name != "recurrence_contrast_issue" or components, "missing phase controls")
    decision = {}

    def verify(current, effects, doc):
        controls(current, effects, doc)
        if components:
            decision.update(phase.verify(run, fit, pin, effects, doc, components))

    prices, menus, doc = issue.prices(run, fit, pin, verify=verify)
    menu = menus[role]["products"]
    values = prices[role]["products"]
    del menus, prices
    owner = doc["reports"][role]["owners"]
    old = reference(role, owner)
    length, anchors = scan.lengths(role, owner)
    if components:
        terms, scans, support, n, direct_n = decision[role]
        for key, delta in terms.items():
            require(not delta[menu.sid < 0].any(), "nonzero padded decomposition")
            values[key] = menu.scores + delta
    else:
        axis, opportunities, scans = phase.projection(role, doc["reports"][role])
        support, n, direct_n = phase.exposure(axis, opportunities, scans)
    require(np.array_equal(length, scans), "different scan exposure")
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    require(
        owner == data.sha(bank.ids) and np.array_equal(length, bank.search.observed),
        "different acquisition order",
    )
    same = previous.shared_carrier(bank.search)
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["family"] == data.sha(labels.family) and old["truth"] == data.sha(labels.truth_key),
        "changed answers or families",
    )
    slot = ladder.target_slots(menu, labels)
    rows = common.outcomes(values, menu, slot)
    losses = audit.costs(menu, values, slot, rows)
    pairs = run.COMPARISONS
    tests = tuple((f"products.{a}", f"products.{b}") for a, b in pairs)
    rr = {f"products.{k}": row["rr"] for k, row in rows.items()}
    point, ci = common.intervals(role, labels.family, labels.cells, rr, tests)
    require(
        all(
            abs(point["products." + k] - old["prices"]["products." + k]) < 1e-12
            for k in ("quality", "cross", "paired")
        ),
        "changed control credit",
    )

    additional = None
    if components:
        additional = dict(
            pin=components,
            effects=attribution(role, labels, rows, losses),
            rivals=preference(menu, values, slot, labels.family, phase.PAIRS),
        )

    def describe(mask):
        more = phase.PAIRS if components else ()
        result = objective.describe(mask, rows, losses, pairs + more)
        result.update(
            scans=int(length[mask].sum()),
            anchors=int(anchors[mask].sum()),
            supported=int(n[mask].sum()),
            measured=int(direct_n[mask].sum()),
            concentration=scan.size(labels.family, mask),
        )
        return {"products": result}

    group = np.searchsorted(constants.LIMITS, length)
    strata = {k: (length > 0) & (group == i) for i, k in enumerate(constants.CELLS)}
    cells = dict(
        labels.cells,
        **support,
        **{"scans_" + k: v for k, v in strata.items()},
        empty=length == 0,
        same_carrier=same,
        other_multi=labels.cells["multi"] & ~same,
    )
    weights = np.ones(len(length))
    if role == "history":
        a, b = labels.cells["v13_C1C2"], labels.cells["c3"]
        weights = 0.85 * a / a.sum() + 0.15 * b / b.sum()
    dependencies = (
        phase,
        issue,
        event,
        direct,
        previous,
        common,
        judge,
        grade,
        rank,
        ladder,
        audit,
        objective,
        objective.earlier,
        objective.baseline,
        rivals,
        round_grade,
        scan,
        segments,
        routes,
        metric,
        constants,
    )
    return dict(
        owners=owner,
        family=old["family"],
        truth=old["truth"],
        role=role,
        policy=issue.POLICY,
        reference=previous.REFERENCE[role],
        opportunities=segments.PINS[role],
        phase=additional,
        primary=list(run.PRIMARY),
        draws=8192,
        prices=point,
        contrasts=ci,
        details={k: describe(mask) for k, mask in cells.items() if mask.any()},
        exact_concentration=scan.size(labels.family, weights),
        conditional_intervals={
            "products": objective.intervals(labels.family, rows["quality"]["match"], losses, pairs)
        },
        ties={k: ties(menu, z, slot) for k, z in values.items()},
        rivals=preference(menu, values, slot, labels.family, pairs),
        grader=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in dependencies},
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=event.ROLES)
    parser.add_argument("--components")
    args = parser.parse_args()
    trial = issue.trial(args.module)
    with usage.Scope() as scope:
        report = assess(trial, args.fit, args.pin, args.role, components=args.components)
    grade.report(trial, args.fit, args.pin, args.role, report, scope)
    a, b = trial.PRIMARY
    print(report["contrasts"][f"products.{a} - products.{b}"])
