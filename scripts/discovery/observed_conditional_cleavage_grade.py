"""Test activation feedback and its frozen direction controls on identical raw offers."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_cross_scale as controls
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_scan_marks_grade as marks
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_yield_grade as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

TRIAL = "conditional_cleavage_issue"
FIT = "e26ff494cc581d145b9c49cca6fcf9d608655fc7a374b18f9646a71efad4495d"
PIN = "629e99e3fe8573e783f63f12716e9f9b6c68d0ae4c7685030ff0ea1c3f7d1ef8"
REFERENCE = {
    "history": "f43dfa02b6410fcf07564a0a916d9f9850861c8433657da2a93735426ff9eba3",
    "prospective": "71cbea0705ae78cc92e210d706987a8b0a91594811039c25ad9021a74168d9cf",
}
ARMS = ("factor", "raw", "internal", "posterior", "rich", "quality", "cross", "reverse", "static", "erased")
PAIRS = (
    ("posterior", "quality"),
    ("factor", "quality"),
    ("raw", "quality"),
    ("internal", "quality"),
    *(
        ("posterior", k)
        for k in ("factor", "raw", "internal", "rich", "reverse", "static", "erased", "cross")
    ),
    ("raw", "factor"),
    ("quality", "cross"),
)
RIVALS = ("quality", "reverse", "static", "erased")


def comparisons(run):
    require(
        run.name == TRIAL and PAIRS[0] == run.PRIMARY and event.arms(run) == ARMS, "wrong activation trial"
    )
    tests = [(f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in PAIRS]
    tests.extend((f"products.{a}", f"full.{a}") for a in run.PRIMARY)
    require(len(tests) == len({frozenset(x) for x in tests}) == 30, "changed activation comparisons")
    return tuple(tests)


def replay(run):
    effects, issued = direct.load(run, FIT, PIN)
    for trial, fit, pin, arms in (
        (marks.TRIAL, marks.FIT, marks.PIN, ("quality", "cross")),
        (objective.cross.TRIAL, controls.FIT, controls.PIN, ("cross",)),
    ):
        previous = event.trial(trial)
        old, parent = direct.load(previous, fit, pin)
        for arm in arms:
            prior.references(
                effects,
                ARMS.index(arm),
                old,
                event.arms(previous).index(arm),
                parent["reports"],
                issued["reports"],
            )
        del old
    del effects
    values, menus, locked = direct.prices(run, FIT, PIN)
    require(locked == issued, "changed issue after replay")
    return values, menus, locked


def shared_carrier(projection):
    """Repeated acquisition at one declared adduct and precursor, before the 96-peak cap."""
    batch = projection.batch
    counts = projection.observed
    carriers = batch.adduct_id
    mz = np.asarray(batch.precursor_mz, np.float64)
    require(
        np.array_equal(counts[counts > 0], np.diff(batch.owner_offsets))
        and len(mz) == len(carriers) == counts.sum()
        and np.isfinite(mz).all()
        and (mz > 0).all(),
        "changed acquired scan layout",
    )
    owner = np.repeat(np.arange(len(counts)), counts)
    i = np.lexsort((mz, carriers, owner))
    a, b = i[:-1], i[1:]
    close = (owner[a] == owner[b]) & (carriers[a] == carriers[b]) & (mz[b] - mz[a] <= 1e-5 * mz[b])
    return np.bincount(owner[b[close]], minlength=len(counts)) > 0


def preference(menu, scores, slot, family, *, draws=8192):
    """One vote per eligible owner, including half-credit ties for each pair."""
    table, changes, axis = {}, {}, {}
    for arm in RIVALS:
        pairings = rivals.pairings(menu, scores[arm], scores["posterior"], slot)
        for level, (q, signals) in pairings.items():
            if level not in table:
                table[level] = dict(owners=len(q.owner), pairs=len(q.other), contrasts={})
                axis[level] = q.owner
                changes[level] = {}
            require(np.array_equal(axis[level], q.owner), "changed rival owners")
            keep = np.ones(len(q.owner), bool)
            selected = {
                (m, k): t
                for (m, k), t in signals.items()
                if k in ("all", "symmetric") and m in ("physical", "posterior")
            }
            table[level]["contrasts"][arm] = rivals.summarize(selected, keep)
            for m in ("physical", "posterior"):
                x = signals[m, "all"]
                changes[level][arm, m] = x[:, 1] - x[:, 0]
    for level, columns in changes.items():
        matrix = np.column_stack(list(columns.values()))
        ci, limits = round_grade.intervals(family[axis[level]], matrix[..., None], draws=draws)
        for i, (arm, m) in enumerate(columns):
            table[level]["contrasts"][arm][m]["all"].update(
                ci95=ci[i, 0].tolist(), simultaneous95=limits[i, 0].tolist()
            )
    return table


def assess(run, role):
    require(role in event.ROLES, "development only")
    tests = comparisons(run)
    prices, menus, doc = replay(run)
    raw = {p: menus[role][p] for p in direct.POLICIES}
    values = prices[role]
    del prices, menus
    path = event.ROOT / marks.TRIAL / f"{role}_grade.json"
    require(data.digest(path) == REFERENCE[role], "different 40002 grade")
    previous = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    owner = data.sha(bank.ids)
    require(
        owner == previous["owners"] == doc["reports"][role]["owners"]
        and previous["pin"] == marks.PIN
        and previous["fit"] == marks.FIT,
        "different quality issue",
    )
    same = shared_carrier(bank.search)
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        previous["family"] == data.sha(labels.family)
        and previous["truth"] == data.sha(labels.truth_key)
        and not (same & ~labels.cells["multi"]).any(),
        "changed acquisition roster",
    )
    rows, losses, slot = {}, {}, {}
    for p, menu in raw.items():
        slot[p] = ladder.target_slots(menu, labels)
        rows[p] = common.outcomes(values[p], menu, slot[p])
        losses[p] = audit.costs(menu, values[p], slot[p], rows[p])
    rr = {f"{p}.{a}": row["rr"] for p, results in rows.items() for a, row in results.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, tests)
    grade.reference(role, labels, points, owner)
    require(
        all(
            abs(points[f"{p}.{a}"] - previous["prices"][f"{p}.{a}"]) < 1e-12
            for p in direct.POLICIES
            for a in ("quality", "cross", "paired", "hazard")
        ),
        "changed reference credit",
    )
    cells = dict(labels.cells, same_carrier=same, other_multi=labels.cells["multi"] & ~same)
    sources = (
        common,
        controls,
        rivals,
        event,
        direct,
        anchored,
        grade,
        judge,
        rank,
        objective,
        objective.baseline,
        objective.earlier,
        audit,
        marks,
        ladder,
        prior,
        round_grade,
    )
    report = dict(
        owners=owner,
        family=previous["family"],
        truth=previous["truth"],
        role=role,
        reference=REFERENCE[role],
        prices=points,
        contrasts=ci,
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: objective.describe(mask, rows[p], losses[p], PAIRS) for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        conditional_intervals={
            p: objective.intervals(labels.family, rows[p]["quality"]["match"], losses[p], PAIRS)
            for p in direct.POLICIES
        },
        rivals=preference(raw["products"], values["products"], slot["products"], labels.family),
        grader=data.digest(__file__),
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        allow_promotion=False,
    )
    anchored.verify(role, report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.role)
    grade.report(run, FIT, PIN, args.role, result, scope)
    for p in direct.POLICIES:
        key = f"{p}.posterior - {p}.quality"
        print(key, result["contrasts"][key])
