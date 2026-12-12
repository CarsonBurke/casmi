"""Verify scan-aware challenge scores against the original five role contracts."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as grade
from scripts.discovery import atom_dynamic_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

source, contest = issue.source, grade.contest


def run(model, pin):
    root = source.directory(model)
    spec = read_receipt(root / "issue.json", pin)
    proof = spec["binding"]
    require(
        not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and proof == issue.binding(model, proof["fit"]),
        "untrusted issue",
    )
    arrays = vars(issue.archive.load(root / "prices.npz", spec["sha256"]))
    require(set(spec["panels"]) == set(arrays) == set(issue.PANELS), "partial comparison")
    menus = source.axes()
    reports = {}
    for role, tape in arrays.items():
        if role in menus:
            menu = menus[role]
            pos, _ = issue.layout.data.axes(menu)
            result = contest.products(role, menu, pos)
        else:
            raw = issue.literal.incumbent(role)
            pos = raw.positions
            result = contest.native(role, raw)
        require(spec["panels"][role] == source.panel_identity(pos, result[-2]), "changed axis")
        if model.NAME == "nested":
            full, major, delta, match, _, context, _ = tape
            require(
                np.max(np.abs(delta - (full - major))) < 5e-5
                and np.max(np.abs(delta - (match + context))) < 5e-5,
                "nested evidence decomposition",
            )
        report = grade.measure(model, role, tape, pos, *result)
        reports[role] = report
        print(role, report["ci"]["joint - base"], report["changes"]["joint"], flush=True)
    require(proof == issue.binding(model, proof["fit"]), "issuer changed")
    return reports


if __name__ == "__main__":
    model, pin = source.arguments()
    modules = (
        __file__,
        grade.__file__,
        contest.__file__,
        contest.grade.__file__,
        contest.common.__file__,
        contest.local.__file__,
    )
    code = list(map(digest, modules))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run(model, pin)
    require(code == list(map(digest, modules)), "grade drift")
    issue.archive.publish(
        source.directory(model) / "grade.json",
        scope,
        pin=pin,
        arm=model.NAME,
        code=code,
        semantics=dict(zip(source.names(model), model.UPDATES, strict=True)),
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
