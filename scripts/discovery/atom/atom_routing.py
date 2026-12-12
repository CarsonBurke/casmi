"""Decompose frozen prefix decisions by nomination without changing other positions."""

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import head_contest_grade as contest
from scripts.discovery.refit_model_data import digest, require

issue = grade.issue
ROOT = Path("data/tmp/discovery_atom_routing_20261212")
PINS = {
    "triad": "44af01e598e56f7427014fba6519c8a8fa28886b6e6e760afc314c83850176f1",
    "weak": "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e",
    "intervene": "0d6ade37860ede962287d867d179b666d4f653ae71bfd30648cead1089a5d14c",
}


def permutations(score, member, valid):
    plain = np.broadcast_to(np.arange(score.shape[1]), score.shape)
    full = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind="stable")
    yield "full", full
    fixed = plain.copy()
    for label, selected in (("listed", member), ("generated", ~member)):
        order = plain.copy()
        mask = selected & valid
        order[mask] = full[np.take_along_axis(mask, full, 1)]
        fixed[mask] = order[mask]
        yield label, order
    yield "fixed", fixed


def run(pins):
    data = {name: grade.read(issue.recipe(name), pin) for name, pin in pins.items()}
    reports = {}
    for role in ("w1", "h1", "np500"):
        d = contest.load(role)
        if role == "w1":
            menu = issue.layout.base.menus.w1()
            pos, _ = issue.layout.data.axes(menu)
            result = grade.contest.products(role, menu, pos)
        else:
            raw = issue.literal.incumbent(role)
            pos = raw.positions
            result = grade.contest.native(role, raw)
        y, before, family, cells, anchor, expected = result
        live = y >= 0
        owner = np.flatnonzero(live)
        target = y[live]
        member = d["member"]
        valid = pos >= 0
        require(
            np.array_equal(d["valid"], valid)
            and np.array_equal(d["v13"][valid], anchor[valid])
            and np.array_equal(d["rank"][live], target + 1),
            "different order",
        )
        truth = member[owner, target]
        arms = {"base": before}
        changes = {}
        for name, (spec, tape) in data.items():
            require(spec["panels"][role] == issue.panel_identity(pos, anchor), "changed anchor")
            score = anchor + 0.25 * tape[role][2].astype(float)
            for tag, order in permutations(score, member, valid):
                rank = (order[live] == target[:, None]).argmax(1)
                moved = before.copy()
                moved[live] = np.where(rank == target, before[live], 1.0 / (1 + rank))
                k = name + "_" + tag
                arms[k] = moved
                changes[k] = {}
                for channel, c in (("listed", truth), ("generated", ~truth)):
                    a, b = before[owner[c]], moved[owner[c]]
                    changes[k][channel] = dict(
                        n=len(a),
                        rescued=int(((a < 1) & (b == 1)).sum()),
                        spoiled=int(((a == 1) & (b < 1)).sum()),
                        sum=float((b - a).sum()),
                    )
        pairs = [(k, "base") for k in arms if k != "base"] + [(n + "_fixed", n + "_full") for n in data]
        points, ci = grade.contest.common.intervals(
            "history" if role == "w1" else "prospective", family, cells, arms, pairs
        )
        require(abs(points["base"] - expected) < 1e-10, "changed baseline")
        print(role, {k: round(v - expected, 6) for k, v in points.items()}, flush=True)
        reports[role] = dict(points=points, ci=ci, changes=changes)
    return reports


if __name__ == "__main__":
    pins = PINS.copy()
    if len(sys.argv) == 2:
        pins["repriced"] = sys.argv[1]
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run(pins)
    issue.archive.publish(
        ROOT / ("four.json" if len(pins) == 4 else "three.json"),
        scope,
        code=digest(__file__),
        pins=pins,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
