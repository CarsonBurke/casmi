"""Grade internal neutral steps on frozen raw menus with exact peak coverage controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
from numba import njit

from casmi import metric, usage
from scripts.discovery import observed_context_grade as common
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_direct_grade as anchored
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_path_mass_grade as audit
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery import observed_withheld_grade as previous
from scripts.discovery import path_ladder_issue, path_ladder_release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TRIAL = "internal_loss_issue"
FIT = "d0b630e9f00c8b49e6bcb35b3ee2bdd49b482b46ee63df8e26cb4f5902045140"
PIN = "430e5a8d448bfc64a659e57a38ac71d125f0e542e607b2c44e8ee1d31446b020"
ARMS = (
    "paired",
    "hazard",
    "condition",
    "detection",
    "complete",
    "public",
    "repeat",
    "erased",
    "reverse",
    "internal",
)


def comparisons(keys):
    require(tuple(keys) == ARMS, "wrong internal loss arm order")
    pairs = grade.comparisons("complete", keys, direct.POLICIES)
    extra = (("condition", "repeat"), ("detection", "repeat"), ("public", "repeat"), ("internal", "erased"))
    pairs += tuple((f"{p}.{a}", f"{p}.{b}") for p in direct.POLICIES for a, b in extra)
    require(len(pairs) == len(set(pairs)) == 52, "incomplete comparison family")
    return pairs


@njit(cache=True)
def peak_words(off, hits):
    """Keep each measured peak once per slot, even for repeated or isotope assignments."""
    words = np.zeros((3, len(off) - 1), np.uint32)
    if off[0] != 0 or off[-1] != len(hits):
        raise ValueError("bad incidence endpoints")
    for j in range(len(off) - 1):
        if off[j + 1] < off[j] or off[j + 1] > len(hits):
            raise ValueError("bad incidence order")
        for p in range(off[j], off[j + 1]):
            peak = hits[p, 0]
            if peak < 0 or peak >= 96:
                raise ValueError("bad peak index")
            words[peak // 32, j] |= np.uint32(1) << (peak % 32)
    return words


def occupied(moments):
    """An oriented cut can have several H transfers but receives one occurrence rate."""
    require(moments.shape[1:] == (2, 32) and moments.dtype == np.uint8, "invalid transition encoding")
    return moments[:, :, 3:28:4].any(2).sum(1, dtype=np.uint8)


def witness_counts(v, alias, active):
    widths = np.diff(v.cut_off)[v.index.ravel()]
    ends = widths.cumsum(dtype=np.int64)
    require(
        len(ends) and ends[-1] == len(alias) and ((alias >= 0) & (alias < len(active))).all(),
        "misaligned cut moments",
    )
    count = np.empty(len(alias) + 1, np.int32)
    count[0] = 0
    np.cumsum(active[alias], dtype=np.int32, out=count[1:])
    return v.restore((count[ends] - count[ends - widths]).reshape(v.index.shape))


@dataclass(frozen=True)
class Support:
    k1: np.ndarray
    k2: np.ndarray
    occupied: np.ndarray


def restore_words(v, off, hits):
    words = peak_words(off, hits).reshape(3, *v.index.shape)
    return v.restore(words)


def supports(role, menus, owners):
    """Use the authenticated K1, K2 and neutral releases without matching peaks again."""
    require(role in previous.CONTROL, "development support only")
    views = resolve.load(role)
    pin = getattr(path_ladder_release, role.upper())
    payload, active = None, None
    result = {}
    for p in direct.POLICIES:
        v = views.pop(p)
        require(
            data.sha(v.source.owners) == owners and np.array_equal(v.sid[v.source.index], menus[p].sid),
            "wrong physical projection",
        )
        alias, moments = path_ladder_issue.columns(role, p, pin, v)
        if payload is None:
            payload = moments
            active = occupied(moments.read()[0])
        require(payload == moments, "different neutral release")
        count = witness_counts(v, alias.read()[0], active)
        k2 = second.load(role, p, v)

        result[p] = Support(restore_words(v, v.hit_off, v.hits), restore_words(v, k2.off, k2.hits), count)
        del k2, v
    return result


def mechanism(menu, prices, slot, s):
    """Equal weight to each owner with an eligible rival. Use the same numerical ties as RR."""
    live = menu.sid >= 0
    n, k = live.shape
    hit = slot < k
    i, j = np.arange(n), np.where(hit, slot, 0)
    require(s.k1.shape == s.k2.shape == (3, n, k) and s.occupied.shape == live.shape, "wrong support axis")
    rival = hit[:, None] & live & (np.arange(k) != j[:, None])
    direct_same = rival & (s.k1 == s.k1[:, i, j, None]).all(0)
    both = direct_same & (s.k2 == s.k2[:, i, j, None]).all(0)
    same_formula = menu.groups[i, j, None] == menu.groups
    subsets = {
        "same_direct": direct_same,
        "different_direct": rival & ~direct_same,
        "same_both": both,
        "same_both_formula": both & same_formula,
    }
    result = {}
    for key, use in subsets.items():
        den = use.sum(1)
        eligible = den > 0
        result[key] = dict(owners=int(eligible.sum()), pairs=int(den.sum()), preference={})
    for arm, z in prices.items():
        higher, tied = metric.place(z, z[i, j, None])
        for key, use in subsets.items():
            den = use.sum(1)
            eligible = den > 0
            credit = (use & ~(higher | tied)).sum(1) + 0.5 * (use & tied).sum(1)
            result[key]["preference"][arm] = (
                float((credit[eligible] / den[eligible]).mean()) if eligible.any() else None
            )
    counts = np.unpackbits(s.k1[:, i, j].T.copy().view(np.uint8), axis=1).sum(1)
    active = s.occupied[i, j]
    sparse = (counts <= 2) & (active >= 2)
    cells = dict(
        sparse_direct_multiple_sides=hit & sparse,
        no_witness=hit & (active == 0),
        other_witness=hit & ~sparse & (active > 0),
    )
    require(np.array_equal(sum(cells.values()), hit.astype(int)), "nonexclusive truth incidence")
    return result, cells


def describe(mask, rows, losses):
    out = previous.describe(mask, rows, losses, "repeat")
    for a, b in (
        ("complete", "erased"),
        ("complete", "reverse"),
        ("complete", "internal"),
        ("internal", "erased"),
    ):
        m, ref = rows[a], rows[b]
        require(np.array_equal(m["match"], ref["match"]), "changed physical offers")
        live = mask & m["match"]
        gain = live & (m["rank"] == 1) & (ref["rank"] != 1)
        drop = live & (m["rank"] != 1) & (ref["rank"] == 1)
        out["scores"][a][f"vs_{b}"] = dict(
            changed=int((mask & (m["top"] != ref["top"])).sum()),
            first_rescues=int(gain.sum()),
            first_losses=int(drop.sum()),
            cross_rescues=int((gain & ~ref["correct_group"]).sum()),
            cross_losses=int((drop & ~m["correct_group"]).sum()),
        )
    return out


def assess(run, fit, pin, role):
    require(
        role in previous.CONTROL
        and role in event.ROLES
        and run.name == TRIAL
        and run.PRIMARY == ("complete", "repeat")
        and (fit, pin) == (FIT, PIN),
        "wrong internal loss development grade",
    )
    # This replay checks repeat on both roles and both policies as uint32 before labels.
    values, menus, doc = previous.replay(run, fit, pin)
    pairs = comparisons(tuple(values[role]["products"]))
    require(
        all(tuple(values[r][p]) == ARMS for r in event.ROLES for p in direct.POLICIES),
        "inconsistent alternatives",
    )
    report = doc["reports"][role]
    owner = report["owners"]
    path = event.ROOT / "yield_reader_issue" / f"{role}_grade.json"
    require(data.digest(path) == previous.CONTROL[role], "invalid repeat control")
    old = json.loads(path.read_bytes())
    require(old["pin"] == previous.PARENT and old["owners"] == owner, "changed repeat release")
    support = supports(role, menus[role], owner)
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    require(data.sha(bank.ids) == owner, "different raw population")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        old["family"] == data.sha(labels.family) and old["truth"] == data.sha(labels.truth_key),
        "changed answers or families",
    )
    rows, losses, controls, incidence = {}, {}, {}, {}
    for p in direct.POLICIES:
        menu, prices = menus[role][p], values[role][p]
        slot = ladder.target_slots(menu, labels)
        rows[p] = common.outcomes(prices, menu, slot)
        losses[p] = audit.costs(menu, prices, slot, rows[p])
        controls[p], cells = mechanism(menu, prices, slot, support.pop(p))
        incidence[p] = {k: describe(m, rows[p], losses[p]) for k, m in cells.items() if m.any()}
    rr = {f"{p}.{a}": r["rr"] for p, d in rows.items() for a, r in d.items()}
    points, ci = common.intervals(role, labels.family, labels.cells, rr, pairs)
    grade.reference(role, labels, points, owner)
    require(
        all(abs(points[p + ".repeat"] - old["prices"][p + ".repeat"]) < 1e-12 for p in direct.POLICIES),
        "repeat credit changed",
    )
    a, b = (rows[p]["repeat"]["match"] for p in ("products", "full"))
    cells = dict(labels.cells, product_only=a & ~b, early_only=b & ~a, both=a & b)
    sources = (
        audit,
        common,
        grade,
        anchored,
        previous,
        ladder,
        previous.prior,
        resolve,
        second,
        path_ladder_issue,
    )
    out = dict(
        owners=owner,
        truth=old["truth"],
        family=old["family"],
        role=role,
        prices=points,
        contrasts=ci,
        reference=previous.CONTROL[role],
        primary=list(run.PRIMARY),
        draws=8192,
        details={
            k: {p: describe(mask, rows[p], losses[p]) for p in direct.POLICIES}
            for k, mask in cells.items()
            if mask.any()
        },
        coverage=controls,
        incidence=incidence,
        ladder=getattr(path_ladder_release, role.upper()),
        sources={m.__name__: data.digest(m.__file__) for m in sources},
        grader=data.digest(__file__),
        allow_promotion=False,
    )
    anchored.verify(role, out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("pin")
    parser.add_argument("role", choices=tuple(previous.CONTROL))
    args = parser.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    for policy in direct.POLICIES:
        key = f"{policy}.complete - {policy}.repeat"
        print(key, result["contrasts"][key])
