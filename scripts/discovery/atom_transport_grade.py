"""Read a complete transport release only after validating both kinds of axes."""

import sys

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as short
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_transport_issue as produce
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

issue, challenge, train = produce.issue, produce.challenge, produce.train
COUNCIL = "3f60afaa345795a6118538345203cc4e7e5cb2d5b6451617f0a7aa89276a00c0"


def read(pin):
    doc = read_receipt(produce.ROOT / "issue.json", pin)
    spec = doc["binding"]
    require(
        not doc["allow_evaluation"] and not doc["allow_promotion"] and spec == produce.binding(spec["fit"]),
        "wrong inference",
    )
    panels = vars(challenge.archive.load(produce.ROOT / "prices.npz", doc["sha256"]))
    require(set(panels) == set(doc["panels"]) == set(challenge.PANELS), "missing arrays")

    def verify(name, key, proof):
        receipt = read_receipt(issue.directory(name) / "receipt.json", doc[key])
        require(receipt["proof"] == proof, "wrong full release")
        values = issue.load(name, doc[key])
        require(all(np.array_equal(m.valid, active) for m, _, active in values.values()), "partial menu")
        return values

    main = verify(train.NAME, "main", spec)
    controls = verify(train.NAME + "_controls", "controls", dict(spec, main=doc["main"]))
    return doc, panels, main, controls


def e180(menu, ref, scores, controls, old):
    subset = ref.cells["enveda-180"]
    retained = subset & ref.hit.any(1)
    require(subset.sum() == 700 and retained.sum() == 649, "wrong E180 support")

    def within(values):
        return grade.outcomes(ref, menu.groups, values, menu.valid)["within"]

    values = dict(base=within(ref.scores))
    for name, score in dict(
        council=old, joint=scores["joint"], **{produce.CONTROLS[k]: v for k, v in controls.items()}
    ).items():
        values[name] = within(score)
        values[name + "_added"] = within(
            grade.reprice(menu.groups, ref.scores, score.astype(float) * 0.25, menu.valid)
        )
    pairs = [(key, "base") for key in ("joint", "joint_added")]
    pairs.extend(
        ("joint" + suffix, name + suffix)
        for name in ("council", *produce.CONTROLS.values())
        for suffix in ("", "_added")
    )
    points, ci = common.intervals(
        "prospective", ref.family[retained], {}, {k: v[retained] for k, v in values.items()}, pairs
    )
    return dict(
        retained=int(retained.sum()),
        owners=int(subset.sum()),
        points=points,
        ci=ci,
        unconditional={k: float(v[subset].mean()) for k, v in values.items()},
    )


def run(pin):
    doc, panels, main, controls = read(pin)
    old = issue.load("council", COUNCIL)["prospective"]
    reports, complete = {}, {}
    for role, tape in panels.items():
        if role in main:
            menu, scores, active = main[role]
            pos, _ = challenge.layout.data.axes(menu)
            ref = grade.historical(menu) if role == "w1" else grade.product(menu)
            hit = ref.hit.ravel()[pos] & (pos >= 0)
            require((hit.sum(1) <= 1).all(), "prefix duplicates")
            labels = np.where(hit.any(1), hit.argmax(1), -1)
            anchor = np.where(pos >= 0, ref.scores.ravel()[pos], 0.0)
            before = grade.outcomes(ref, menu.groups, ref.scores, menu.valid)["rr"]
            result = labels, before, ref.family, ref.cells, anchor, ref.expected
            complete[role] = grade.compare(menu, scores, active, ref)
            if role == "prospective":
                require(
                    menu.identity() == old[0].identity() and np.array_equal(active, old[2]),
                    "different council axes",
                )
                matched = e180(menu, ref, scores, controls[role][1], old[1]["joint"])
        else:
            raw = challenge.literal.incumbent(role)
            pos = raw.positions
            result = short.contest.native(role, raw)
        require(doc["panels"][role] == challenge.panel_identity(pos, result[-2]), "prefix changed")
        reports[role] = short.measure(train, role, tape, pos, *result)
    require(doc["binding"] == produce.binding(doc["binding"]["fit"]), "inference changed")
    return dict(reports=reports, complete=complete, e180=matched, council=COUNCIL, controls=produce.CONTROLS)


if __name__ == "__main__":
    sources = (__file__, grade.__file__, short.__file__, short.contest.__file__, common.__file__)
    code = list(map(digest, sources))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(sys.argv[1])
    require(code == list(map(digest, sources)), "grading drift")
    challenge.archive.publish(
        produce.ROOT / "grade.json",
        scope,
        pin=sys.argv[1],
        code=code,
        allow_evaluation=False,
        allow_promotion=False,
        **report,
    )
