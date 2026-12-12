"""Raw density-ratio comparisons and resolution of equal-coverage physical alternatives."""

from __future__ import annotations

import argparse

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import observed_cross_scale as geometry
from scripts.discovery import observed_cross_scale_rivals as rivals
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_event_grade as grade
from scripts.discovery import observed_objective_grade as objective
from scripts.discovery import observed_physical_resolve as resolve
from scripts.discovery import observed_tail_contrast as precision
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import observed_two_channel_issue as second
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

TRIAL = "residual_background_issue"
FIT = "088cbd3f9428179545f5caf197394633fd177bc9442f981a6256ed81da0d7fe5"
PIN = "17e0126fe8efbc14a50c5141215e9b4cec70a27eb37a2403fdd6443beca7d944"
ARMS = ("flat", "chemistry", "cross", "repeat", "without", "erased")
CONTROLS = ("cross", "flat", "without", "erased")
PAIRS = (
    *(("chemistry", k) for k in CONTROLS),
    ("chemistry", "repeat"),
    ("flat", "cross"),
    ("without", "erased"),
    ("cross", "repeat"),
)
JOINT = 1 << precision.FIELDS.index("joint")


@njit(cache=True)
def incidence(index, values, off1, hits1, off2, hits2):
    """Exactly two depths × two windows × 96 measured positions per structure.

    Group non-clipped signed tick pairs jointly across depths. First encounter
    stores a representative and a second *distinct* one marks ambiguity. No
    count of physical paths enters the number of ambiguous observations.
    """
    out = np.zeros((14, index.size), np.uint32)
    seen = np.full(96, -1, np.int64)
    multiple = np.full(96, -1, np.int64)
    signature = np.empty(96, np.int64)
    clipped = 0
    for slot, live in enumerate(index.ravel()):
        q = slot // index.shape[1]
        for depth in range(2):
            off = off1 if depth == 0 else off2
            hits = hits1 if depth == 0 else hits2
            for j in range(off[slot], off[slot + 1]):
                h = hits[j]
                p = h[0]
                if not live or p >= 96 or values[q, p, 0] <= 0:
                    raise ValueError("foreign product or padding")
                word = depth * 3 + p // 32
                bit = np.uint32(1) << (p % 32)
                out[word, slot] |= bit
                d = np.int64(h[4]) + 256 * np.int64(h[5])
                loss = np.int64(h[6]) + 256 * np.int64(h[7])
                if d == 32767 or d == 32768 or loss == 32767 or loss == 32768:
                    clipped += 1
                    continue
                key = (loss << 16) | d
                if seen[p] != slot:
                    seen[p] = slot
                    signature[p] = key
                    out[12, slot] += 1
                elif signature[p] != key and multiple[p] != slot:
                    multiple[p] = slot
                    out[13, slot] += 1
                flags = precision.passband(h, np.float64(values[q, p, 0]), np.float64(values[q, p, 2]))
                if flags & JOINT:
                    out[6 + word, slot] |= bit
    return out, clipped


def support(v, menu):
    require(np.array_equal(v.sid[v.source.index], menu.sid), "changed physical slots")
    k2 = second.load(v.role, v.policy, v)
    for off, hits in ((v.hit_off, v.hits), (k2.off, k2.hits)):
        require(
            off.shape == (v.index.size + 1,)
            and off[0] == 0
            and off[-1] == len(hits)
            and np.all(off[1:] >= off[:-1])
            and hits.shape == (len(hits), 8)
            and hits.dtype == np.uint8,
            "bad packed incidence",
        )
    words, clipped = incidence(v.index, v.values, v.hit_off, v.hits, k2.off, k2.hits)
    require(
        not (words[6:12] & ~words[:6]).any() and np.all(words[13] <= words[12]),
        "precision escaped the accepted window",
    )
    return v.restore(words.reshape(14, *v.index.shape)), dict(
        routes=len(v.hits) + len(k2.hits),
        clipped=clipped,
        finite_sites=int(words[12].sum()),
        ambiguous_sites=int(words[13].sum()),
    )


def estimates(owner, family, levels, *, draws=8192):
    """Physical and posterior preference share one interval family per competition level."""
    points = {k: float(v.mean()) for k, v in levels.items()}
    pairs = [(measure, a) for measure in ("physical", "posterior") for a in CONTROLS]
    table = {}
    for keys in (pairs, [("uniform", a) for a in CONTROLS] if ("uniform", "cross") in levels else []):
        if not keys:
            continue
        changes = np.column_stack([levels[m, "chemistry"] - levels[m, a] for m, a in keys])
        ci, sim = round_grade.intervals(family[owner], changes[..., None], draws=draws)
        for j, (m, a) in enumerate(keys):
            table.setdefault(m, {})[a] = dict(
                chemistry=points[m, "chemistry"],
                control=points[m, a],
                delta=float(changes[:, j].mean()),
                ci95=ci[j, 0].tolist(),
                simultaneous95=sim[j, 0].tolist(),
            )
    return table


def all_pairs(menu, prices, slot, family, *, draws=8192):
    """Each eligible owner has unit weight, irrespective of their number of rivals."""
    g = geometry.Geometry(menu.groups, menu.scores)
    hit = np.flatnonzero(slot < menu.sid.shape[1])
    truth = g.recover(np.arange(len(g.base)))[hit, slot[hit]].astype(np.int64)
    formula = g.structure.index[truth]
    record = {}
    for name, spans, answer in (("formula", g.formula, formula), ("structure", g.structure, truth)):
        q = rivals.exposures(spans, hit, answer)
        levels = {}
        for arm in ("chemistry", *CONTROLS):
            value = prices[arm][g.cells]
            if name == "formula":
                grouped = g.structure.total(value)
                measures = dict(
                    posterior=grouped,
                    physical=grouped - g.mass,
                    uniform=g.structure.total(value - g.base) - np.log(g.structure.length),
                )
            else:
                measures = dict(posterior=value, physical=value - g.base)
            for key, x in measures.items():
                score = rivals.preference(x[q.answer] - x[q.other])
                levels[key, arm] = q.index.mean(score)
        record[name] = dict(
            owners=len(q.owner),
            pairs=len(q.other),
            contrasts=estimates(q.owner, family, levels, draws=draws),
        )
    return record


def distinct(menu, prices, slot, words):
    """Distinctions among same-formula rivals with identical broad K1 and K2 coverage."""
    n, k = menu.sid.shape
    hit = slot < k
    i, j = np.arange(n), np.where(hit, slot, 0)
    known = hit[:, None] & (menu.groups == menu.groups[i, j, None]) & (np.arange(k) != j[:, None])
    equal = known & (words[:6] == words[:6, i, j, None]).all(0)
    split = equal & (words[6:12] != words[6:12, i, j, None]).any(0)
    masks = {"broad_equal": equal, "fine_split": split, "fine_equal": equal & ~split}
    out = {}
    for key, mask in masks.items():
        count = mask.sum(1)
        eligible = count > 0
        wins = {}
        if eligible.any():
            owner, col = np.nonzero(mask)
            for arm in ARMS:
                z = prices[arm]
                gap = z[owner, j[owner]] - z[owner, col]
                prior = menu.scores[owner, j[owner]] - menu.scores[owner, col]
                for term, x in (("physical", gap - prior), ("posterior", gap)):
                    weight = np.bincount(owner, rivals.preference(x), minlength=n)
                    wins.setdefault(term, {})[arm] = float((weight[eligible] / count[eligible]).mean())
        out[key] = dict(owners=int(eligible.sum()), pairs=int(count.sum()), preference=wins)
    return out


def ambiguity(slot, words, rows, losses):
    """Describe the measured-background intervention where signal competes with many masses."""
    _, n, k = words.shape
    hit = slot < k
    i = np.arange(n)
    j = np.where(hit, slot, 0)
    total, multi = words[12:, i, j]
    masks = {
        "no_finite": hit & (total == 0),
        "one_per_peak": hit & (total > 0) & (multi == 0),
        "some": hit & (multi > 0) & (multi * 2 < total),
        "at_least_half": hit & (multi > 0) & (multi * 2 >= total),
    }
    require(np.array_equal(sum(masks.values()), hit.astype(int)), "nonexclusive ambiguity")
    ans = {}
    for key, use in masks.items():
        if use.any():
            scores = {a: float(rows[a]["rr"][use].mean()) for a in ARMS}
            ans[key] = dict(
                owners=int(use.sum()),
                finite=int(total[use].sum()),
                ambiguous=int(multi[use].sum()),
                rr=scores,
                chemistry_minus_without=objective.baseline.decision(
                    use, rows, losses, "chemistry", "without"
                ),
            )
    return ans


def extra(role, menus, prices, labels, rows, losses):
    require(role in event.ROLES and tuple(menus) == direct.POLICIES, "expected both raw development menus")
    views = resolve.load(role)
    out = {}
    for p in direct.POLICIES:
        words, counts = support(views.pop(p), menus[p])
        slot = ladder.target_slots(menus[p], labels)
        out[p] = dict(
            incidence=counts,
            equal=distinct(menus[p], prices[p], slot, words),
            ambiguity=ambiguity(slot, words, rows[p], losses[p]),
        )
        del words
        if p == "products":
            out[p]["rivals"] = all_pairs(menus[p], prices[p], slot, labels.family)
    return out


def assess(run, fit, pin, role):
    require(
        run.name == TRIAL
        and role in event.ROLES
        and PAIRS[0] == run.PRIMARY
        and event.arms(run) == ARMS
        and (fit, pin) == (FIT, PIN),
        "wrong sealed residual release",
    )
    result = objective.assess(
        run,
        fit,
        pin,
        role,
        PAIRS,
        extra=extra,
        dependencies=(geometry, rivals, resolve, second, precision),
    )
    result.update(grader=data.digest(__file__))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fit")
    cli.add_argument("pin")
    cli.add_argument("role", choices=event.ROLES)
    args = cli.parse_args()
    run = event.trial(TRIAL)
    with usage.Scope() as scope:
        result = assess(run, args.fit, args.pin, args.role)
    grade.report(run, args.fit, args.pin, args.role, result, scope)
    for p in direct.POLICIES:
        key = f"{p}.chemistry - {p}.cross"
        print(key, result["contrasts"][key])
