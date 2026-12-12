"""Five-panel grade and matched comparison of sealed opponent interventions."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import opponent_contrast as contrast
from scripts.discovery import opponent_race as race
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

issue, source, grade = race.issue, race.source, race.grade
contest = grade.contest
ROOT = race.queue.ROOT


def open_issue(arm, pin):
    recipe = race.recipe(arm)
    root = source.directory(recipe)
    doc = read_receipt(root / "issue.json", pin)
    require(
        doc["binding"] == issue.binding(recipe, doc["binding"]["fit"])
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and not doc["deployment_only"],
        "untrusted issue",
    )
    arrays = vars(issue.archive.load(root / "prices.npz", doc["sha256"]))
    require(set(arrays) == set(doc["panels"]) == set(source.PANELS), "incomplete issue")
    for full, major, delta, match, _, context, _ in arrays.values():
        require(
            np.max(np.abs(delta - (full - major))) < 5e-5
            and np.max(np.abs(delta - (match + context))) < 5e-5,
            "broken nested contrast",
        )
    return doc["panels"], arrays


def pair_geometry(role, pos, anchor, menu, raw):
    valid = pos >= 0
    if role in ("history", "prospective"):
        x = contrast.read(role)
        require(
            np.array_equal(menu.owners, x.owner) and np.array_equal(pos[valid] % 128, x.order[:, :15][valid]),
            "product address drift",
        )
        return x.pair[:, 1], x.same[:, 1]
    one = contrast.data.one
    doc = read_receipt(one.ROOT / f"{role}.json", contrast.head.PINS[role])
    path = one.ROOT / f"{role}.npz"
    require(doc["program"] == digest(one.__file__) and digest(path) == doc["sha256"], "changed head tape")
    with np.load(path, allow_pickle=False) as src:
        x = {k: src[k] for k in (*contrast.ALLOWED, "v13")}
    require(all(sha(v) == doc["pins"][k] for k, v in x.items()), "changed geometry")
    proof = read_receipt(one.c.ROOT / f"{role}.json", doc["parent"])["input_hashes"]["v13"]
    if role == "w1":
        owners, rows, _, loc, shape = one.c.menus.literal(("mk", "score"))
        require(np.array_equal(owners, menu.owners), "changed owners")
        score = rows["score"].to_numpy()
        key = rows["mk"].to_numpy().astype("S14")
        owner = loc[0]
        tie = rows["ik14"].to_numpy().astype("S14")
        addr = np.ravel_multi_index(loc, shape)
    else:
        score, key, owner, tie = raw.score, raw.key, raw.owner, raw.tie
        addr = None
    order = one.c.ordered(owner, key, tie, score)
    require(proof == [sha(score), sha(owner[order]), sha(key[order])], "changed incumbent")
    start = np.r_[0, np.bincount(owner[order], minlength=len(pos)).cumsum()[:-1]]
    pick = order[(start[:, None] + np.arange(15))[valid]]
    require(
        np.array_equal(valid, x["valid"])
        and np.array_equal(anchor[valid], x["v13"][valid])
        and (
            np.array_equal(pos[valid], addr[pick])
            if addr is not None
            else np.array_equal(raw.top[valid], pick)
        ),
        "changed positions",
    )
    return contrast.data.symmetric(x)[:, 1], x["same"][:, 1] & valid[:, 1]


def outcomes(pos, target, before, anchor, update):
    keep = target >= 0
    y = target[keep, None]
    z = np.where(pos >= 0, anchor + 0.25 * update.astype(float), -np.inf)[keep]
    true = np.take_along_axis(z, y, 1)
    ahead = (z > true) | ((z == true) & (np.arange(z.shape[1]) < y))
    r = ahead.sum(1)
    out = before.copy()
    out[keep] = np.where(r == target[keep], before[keep], 1 / (1 + r))
    return out


def margins(target, anchor, mask, tapes):
    ids = np.flatnonzero(mask & (target >= 0) & (target < 2))
    if not len(ids):
        return dict(n=0)

    def difference(a):
        z = a[ids, :2].astype(float)
        return (z[:, 0] - z[:, 1]) * np.where(target[ids] == 0, 1, -1)

    prior = difference(anchor)
    result = dict(n=len(ids), first=int((target[ids] == 0).sum()), base=float(np.logaddexp(0, -prior).mean()))
    for arm, tape in tapes.items():
        for key, k in (("joint", 2), ("blind", 6)):
            margin = difference(tape[k])
            result[arm + "_" + key] = dict(
                win=float((np.sign(margin).mean() + 1) * 0.5),
                loss=float(np.logaddexp(0, -prior - 0.25 * margin).mean()),
            )
    return result


def evaluate(pins):
    axes, stored = zip(*(open_issue(k, pins[k]) for k in race.ARMS), strict=True)
    require(axes[0] == axes[1], "unpaired readers")
    menus = source.axes()
    reports = {arm: {} for arm in pins}
    contrasts = {}
    for role in source.PANELS:
        if role in menus:
            raw = None
            pos, _ = issue.layout.data.axes(menus[role])
            ref = contest.products(role, menus[role], pos)
            if role == "w1":
                ref[3]["O4_no_N"] = grade.oxygen_group(menus[role].owners)
        else:
            raw = issue.literal.incumbent(role)
            pos = raw.positions
            ref = contest.native(role, raw)
        target, before, family, cells, anchor, _ = ref
        require(axes[0][role] == source.panel_identity(pos, anchor), "changed comparison")
        values = {}
        tapes = {k: a[role] for k, a in zip(race.ARMS, stored, strict=True)}
        for arm, tape in tapes.items():
            recipe = race.recipe(arm)
            reports[arm][role] = grade.grade.measure(recipe, role, tape, pos, *ref)
            for name, update in zip(source.names(recipe), tape, strict=True):
                values[arm + "_" + name] = outcomes(pos, target, before, anchor, update)
        kind = "history" if role in ("w1", "history") else "prospective"
        pairs = [("balanced_" + name, "rank_" + name) for name in source.contest.NAMES]
        points, ci = contest.common.intervals(kind, family, cells, values, pairs)
        for arm in tapes:
            for name in source.contest.NAMES:
                require(
                    abs(points[arm + "_" + name] - reports[arm][role]["points"][name]) < 1e-10,
                    "paired grade drift",
                )
        pair, same = pair_geometry(role, pos, anchor, menus.get(role), raw)
        near = (pair[:, :2].mean(1) >= 0.9) & (pair[:, 6] <= 0.01)
        contrasts[role] = dict(
            ci=ci,
            near=margins(target, anchor, same & near, tapes),
            other=margins(target, anchor, same & ~near, tapes),
        )
        print(role, ci["balanced_joint - rank_joint"], flush=True)
    return reports, contrasts


def main():
    pins = dict(zip(race.ARMS, sys.argv[1:], strict=True))
    modules = (
        __file__,
        race.__file__,
        contrast.__file__,
        grade.__file__,
        grade.grade.__file__,
        contest.__file__,
        contest.grade.__file__,
        contest.common.__file__,
        contest.local.__file__,
    )
    code = list(map(digest, modules))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports, paired = evaluate(pins)
        require(code == list(map(digest, modules)), "comparison drift")
    for arm in pins:
        recipe = race.recipe(arm)
        issue.archive.publish(
            source.directory(recipe) / "grade.json",
            scope,
            pin=pins[arm],
            arm=recipe.NAME,
            code=code,
            semantics=dict(zip(source.names(recipe), recipe.UPDATES, strict=True)),
            reports=reports[arm],
            allow_evaluation=False,
            deployment_only=False,
            allow_promotion=False,
        )
    issue.archive.publish(
        ROOT / "compare.json",
        scope,
        pins=pins,
        code=code,
        paired=paired,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    main()
