"""Matched raw outcomes of independent, complementary and tied pair propensity models."""

from __future__ import annotations

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import observed_conditional_cleavage_grade as previous
from scripts.discovery import observed_cross as cross
from scripts.discovery import observed_cross_scale as origin
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_grade as output
from scripts.discovery import observed_internal_loss_grade as support
from scripts.discovery import observed_matched_grade as grade
from scripts.discovery import observed_physical_resolve as physical
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "cooperative_cleavage_issue"
FIT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
PIN = "062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913"
REFERENCE = {
    "history": "f0b49c2b8a2cbd553d0e5e405b10b4f29f6133337f8dabb4ccbce733cd7604ba",
    "prospective": "a4799ab516533a3663a8754c9bde527036bb6897fe3caba2281df1b5976d1cb1",
}
ANCHORS = (
    grade.Anchor(previous.TRIAL, previous.FIT, previous.PIN, ("factor", "cross")),
    grade.Anchor(cross.TRIAL, origin.FIT, origin.PIN, ("cross",)),
)
ARMS = ("geometry", "affinity", "like", "mark", "factor", "cross", "independent", "local", "no_span")
PAIRS = (
    ("affinity", "geometry"),
    ("geometry", "factor"),
    *(("affinity", x) for x in ("factor", "like", "mark", "independent", "local", "no_span", "cross")),
    ("mark", "geometry"),
    ("like", "geometry"),
)


def coverage(menu, scores, slot, k1, k2):
    n, k = menu.sid.shape
    require(k1.shape == k2.shape == (3, n, k), "wrong occupancy axes")
    hit = slot < k
    i, j = np.arange(n), np.where(hit, slot, 0)
    rival = (
        hit[:, None]
        & (menu.sid >= 0)
        & (menu.groups == menu.groups[i, j, None])
        & (np.arange(k) != j[:, None])
    )
    equal = rival & (k1 == k1[:, i, j, None]).all(0)
    same = equal & (k2 == k2[:, i, j, None]).all(0)
    result = {}
    for key, mask in (
        ("different_k1", rival & ~equal),
        ("same_k1_different_k2", equal & ~same),
        ("both", same),
    ):
        idx, c = np.nonzero(mask)
        owner, count = np.unique(idx, return_counts=True)
        out = {}
        if len(owner):
            prior = menu.scores[idx, j[idx]] - menu.scores[idx, c]
            for arm in ARMS:
                gap = scores[arm][idx, j[idx]] - scores[arm][idx, c]
                for term, x in (("physical", gap - prior), ("posterior", gap)):
                    totals = np.bincount(idx, rivals.preference(x), minlength=n)
                    out.setdefault(term, {})[arm] = float((totals[owner] / count).mean())
        result[key] = dict(owners=len(owner), pairs=len(c), preference=out)
    return result


def extra(role, menus, values, slot, rows, losses, owner):
    p = "products"
    v = physical.load(role)[p]
    require(
        data.sha(v.source.owners) == owner and np.array_equal(v.sid[v.source.index], menus[p].sid),
        "different chemical axes",
    )
    b = second.load(role, p, v)
    first = support.restore_words(v, v.hit_off, v.hits)
    two = support.restore_words(v, b.off, b.hits)
    return coverage(menus[p], values[p], slot[p], first, two)


def assess(run, role):
    require(run.name == TRIAL, "different trial")
    doc = grade.assess(
        run,
        role,
        FIT,
        PIN,
        ARMS,
        PAIRS,
        ANCHORS,
        REFERENCE,
        extra=extra,
        dependencies=(previous, cross, support, physical, second),
    )
    require(
        len(doc["contrasts"]) == 24
        and sum(v["pairs"] for v in doc["extra"].values()) == doc["rivals"]["structure"]["pairs"],
        "incomplete comparisons",
    )
    doc["grader"] = data.digest(__file__)
    return doc


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.role)
    output.report(run, FIT, PIN, args.role, result, scope)
    for p in ("products", "full"):
        key = f"{p}.affinity - {p}.geometry"
        print(key, result["contrasts"][key])
