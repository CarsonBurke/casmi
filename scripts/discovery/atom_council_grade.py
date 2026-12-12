"""Separate incumbent prefix reordering from all-offer standalone measurements."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_council_issue as produce
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery.refit_model_data import digest, require


def leading(menu, ref, logits, positions, full):
    require(
        np.array_equal(positions, produce.prefix(menu))
        and logits.shape == (6, *positions.shape)
        and np.isfinite(logits).all(),
        "invalid prefix release",
    )
    valid = positions >= 0
    hit = ref.hit.ravel()[positions] & valid
    found = hit.any(1)
    original = grade.outcomes(ref, menu.groups, ref.scores, menu.valid)["rr"]
    old = 1 / (hit.argmax(1) + 1.0)
    require(
        np.allclose(old[found], original[found]) and np.all(original[~found] <= 1 / 16 + 1e-8),
        "different prefix",
    )
    anchor = ref.scores.ravel()[positions].astype(np.float64)
    values = dict(v13=original)
    pairs = []
    changes = {}
    for name, price in (
        ("leading", logits[2]),
        ("native", full.ravel()[positions]),
        ("independent", logits[3]),
        ("uniform", logits[4]),
        ("isolated", logits[5]),
    ):
        for label, score in ((name, anchor + 0.25 * price), (name + "_alone", price)):
            order = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind="stable")
            new_rank = np.take_along_axis(hit, order, axis=1).argmax(1) + 1
            values[label] = np.where(found, 1.0 / new_rank, original)
            pairs.append((label, "v13"))
            changes[label] = dict(
                spoil=int(((original == 1) & (values[label] < 1)).sum()),
                rescued=int(((original < 1) & (values[label] == 1)).sum()),
            )
        if name != "leading":
            pairs.append(("leading", name))
    points, ci = common.intervals("history", ref.family, ref.cells, values, pairs)
    require(abs(points["v13"] - ref.expected) < 1e-12, "wrong W1 baseline")
    return dict(n=int(found.sum()), points=points, ci=ci, changes=changes)


def within(menu, ref, arms, controls):
    e180 = ref.cells["enveda-180"]
    retained = e180 & ref.hit.any(1)
    values = {}
    for label, score in [
        ("base", ref.scores),
        ("joint", arms["joint"]),
        ("independent", controls["atom"]),
        ("isolated", controls["joint"]),
    ]:
        values[label] = grade.outcomes(ref, menu.groups, score, menu.valid)["within"]
        if label != "base":
            adjusted = grade.reprice(menu.groups, ref.scores, 0.25 * score.astype(np.float64), menu.valid)
            values[label + "_added"] = grade.outcomes(ref, menu.groups, adjusted, menu.valid)["within"]
    pairs = [("joint_added", "base"), ("joint", "base"), ("joint", "independent"), ("joint", "isolated")]
    points, ci = common.intervals(
        "prospective", ref.family[retained], {}, {k: x[retained] for k, x in values.items()}, pairs
    )
    return dict(
        retained=int(retained.sum()),
        owners=int(e180.sum()),
        points=points,
        ci=ci,
        unconditional={k: float(v[e180].mean()) for k, v in values.items()},
    )


def run(args):
    root = issue.directory("council")
    primary = issue.load("council", args.main)
    tests = issue.load("council_controls", args.controls)
    proof = json.loads((root / "receipt.json").read_bytes())["proof"]
    other = json.loads((issue.directory("council_controls") / "receipt.json").read_bytes())["proof"]
    require(
        other == dict(proof, main=args.main, arms=produce.recipe.CONTROLS)
        and proof["issuer"] == digest(produce.__file__),
        "changed issuer or controls",
    )
    x = issue.inputs.archive.load(root / "leading.npz", args.prefix)
    m, z, _ = primary["w1"]
    head = leading(m, grade.historical(m), x.logits, x.positions, z["joint"])
    m, z, _ = primary["prospective"]
    return dict(prefix=head, e180=within(m, grade.product(m), z, tests["prospective"][1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("main", "controls", "prefix"):
        parser.add_argument(name)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args)
    issue.inputs.archive.publish(
        issue.directory("council") / "prefix.json",
        scope,
        pins=vars(args),
        reports=result,
        code=digest(__file__),
        allow_evaluation=False,
        allow_promotion=False,
    )
