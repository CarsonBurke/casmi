"""Compare marked and unmarked likelihoods and verify E180 denominator policies."""

import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import detector_grade as grade
from scripts.discovery import detector_mark_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PRIOR = "fb0f3538e00eb0a669209ac7882c0a4c7e50f4a2ee129362b900d178783986d3"


def e180(old, new, panel):
    menu = issue.base.menus.products()["prospective"]
    pos, _ = issue.source.layout.data.axes(menu)
    api = grade.grade.contest.grade
    ref = api.product(menu)
    valid = pos >= 0
    anchor = np.where(valid, ref.scores.ravel()[pos], 0.0)
    require(panel == issue.source.panel_identity(pos, anchor), "changed E180")
    main = ref.cells["enveda-180"]
    hit = valid & ref.hit.ravel()[pos]
    full = main & ref.hit.any(1)
    kept = main & hit.any(1)
    require(main.sum() == 700 and full.sum() == 649 and kept.sum() == 648, "wrong retention")
    baseline = api.outcomes(ref, menu.groups, ref.scores, menu.valid)["rr"]
    y = hit.argmax(1)
    original = baseline[kept]

    def grade_one(update):
        z = np.where(valid, anchor + 0.25 * update.astype(float), -np.inf)
        order = np.argsort(-z[kept], axis=1, kind="stable")
        rank = (order == y[kept, None]).argmax(1)
        rr = baseline.copy()
        rr[kept] = np.where(rank == y[kept], original, 1.0 / (rank + 1))
        return rr

    rr = {"base": baseline}
    for label, names, array in (("old", issue.core.NAMES, old), ("new", issue.NAMES, new)):
        for name, x in zip(names, array, strict=True):
            rr[label + "_" + name] = grade_one(x)
    require(np.array_equal(rr["old_donor"], rr["new_donor"]), "different donor")
    return {
        name: dict(
            n=int(mask.sum()),
            rr={k: float(v[mask].mean()) for k, v in rr.items()},
            effect={k: grade.stats.estimates((v - baseline)[mask], ref.family[mask]) for k, v in rr.items()},
        )
        for name, mask in (("all", main), ("retained128", full), ("retained15", kept))
    }


def evaluate(pin):
    doc = read_receipt(issue.ROOT / "issue.json", pin)
    proof = doc["binding"]
    require(
        proof == issue.binding(proof["spec"]["fit"])
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"],
        "source drift",
    )
    arrays = vars(issue.source.archive.load(issue.ROOT / "prices.npz", doc["sha256"]))
    before, old = grade.read(PRIOR)
    require(set(arrays) == set(old) and doc["panels"] == before["panels"], "different panel")
    for role, v in arrays.items():
        require(
            np.isfinite(v).all() and np.array_equal(v[-1], old[role][-1]) and v.shape[0] == len(issue.NAMES),
            "changed reference",
        )
        for a, b in ((v[2], v[0] - v[1]), (v[2], (v[5] + v[6]) * 0.5), (v[3], v[8] + v[9])):
            require(np.max(abs(a - b)) < 2e-5, "incorrect controls")
    model = SimpleNamespace(NAME=issue.model.NAME, CHALLENGE_CONTROLS=issue.NAMES[7:])
    internal, reports = grade.evaluate(doc, arrays, issue.NAMES, model)
    subset = e180(old["prospective"], arrays["prospective"], doc["panels"]["prospective"])
    require(
        abs(
            reports["prospective"]["groups"]["enveda-180"]["delta"]
            - subset["all"]["effect"]["new_amplitude"][0]
        )
        < 1e-10,
        "inconsistent E180",
    )
    require(proof == issue.binding(proof["spec"]["fit"]), "changed issue")
    return dict(
        internal=internal,
        reports=reports,
        e180=subset,
        semantics=dict(zip(issue.source.names(model), issue.NAMES, strict=True)),
    )


if __name__ == "__main__":
    modules = (
        __file__,
        grade.__file__,
        grade.grade.__file__,
        grade.dynamic.__file__,
        grade.stats.__file__,
        grade.grade.contest.__file__,
        grade.grade.contest.grade.__file__,
        grade.grade.contest.common.__file__,
        grade.grade.contest.local.__file__,
    )
    code = list(map(digest, modules))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = evaluate(sys.argv[1])
        require(code == list(map(digest, modules)), "changed grade")
    issue.source.archive.publish(
        issue.ROOT / "grade.json",
        scope,
        pin=sys.argv[1],
        prior=PRIOR,
        code=code,
        **result,
        allow_promotion=False,
        allow_evaluation=False,
    )
