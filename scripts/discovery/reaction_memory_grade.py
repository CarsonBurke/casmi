"""Measure frozen reaction contrasts, separately assessing uniform tie credit without an anchor."""

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_grade as judge
from scripts.discovery import reaction_memory_issue as issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

contest = issue.contest
PIN = "2458350a2a1010e29925792c39aa230dd1150fbc1825c8644487e8c12adcacb2"


def fair(scores, valid, target):
    z = np.where(valid, scores, -np.inf)
    truth = z[np.arange(len(z)), target, None]
    require(np.isfinite(truth).all(), "unavailable target")
    ahead = (z > truth).sum(axis=1)
    tied = (z == truth).sum(axis=1)
    h = np.r_[0.0, np.cumsum(1.0 / np.arange(1, z.shape[1] + 1))]
    return (h[ahead + tied] - h[ahead]) / tied


def standalone(tape, pos, target, anchor):
    keep = target >= 0
    versions = dict(zip(issue.ARMS, tape, strict=True), chance=np.zeros_like(anchor), anchor=anchor)
    return {k: float(fair(v[keep], pos[keep] >= 0, target[keep]).mean()) for k, v in versions.items()}


def validation(tape, pos, target, family, anchor):
    keep = target >= 0
    scores = {k: anchor + 0.25 * v for k, v in zip(issue.ARMS, tape, strict=True)}
    scores.update(base=anchor, full=anchor + tape[2], standalone=tape[2])
    data = {}
    for k, v in scores.items():
        order = np.argsort(-np.where(pos >= 0, v, -np.inf), axis=1, kind="stable")
        rank = np.argmax(order == target[:, None], axis=1) + 1
        data[k] = np.where(keep, 1.0 / rank, 0.0)
    return dict(
        owners=len(pos),
        hits=int(keep.sum()),
        points={k: float(v.mean()) for k, v in data.items()},
        retained={k: float(v[keep].mean()) for k, v in data.items()},
        delta={k: issue.prior.summary(v - data["base"], family) for k, v in data.items()},
    )


def run():
    doc = read_receipt(issue.ROOT / "challenge.json", PIN)
    require(
        doc["binding"] == issue.contract()
        and not doc["allow_evaluation"]
        and not doc["allow_promotion"]
        and digest(issue.ROOT / "library.npz") == doc["table"],
        "issue changed",
    )
    arrays = vars(issue.events.archive.load(issue.ROOT / "challenge.npz", doc["payload"]))
    require(set(arrays) == set(doc["panels"]) == set(contest.PANELS) | {"validation"}, "wrong roles")
    reports = {}
    m, y, rows, pos, anchor = issue.validation()
    target = y.target[rows]
    target = np.where((target >= 0) & (target < pos.shape[1]), target, -1)
    require(
        contest.panel_identity(pos, anchor) == doc["panels"]["validation"]["identity"], "validation drift"
    )
    tape = arrays["validation"]
    report = validation(tape, pos, target, y.family[rows], anchor)
    report["direct"] = standalone(tape, pos, target, anchor)
    reports["validation"] = report
    print("validation", report["hits"], report["delta"]["joint"], flush=True)
    del m, y
    menus = contest.axes()
    for role in contest.PANELS:
        tape = arrays[role]
        if role in menus:
            menu = menus[role]
            pos, _ = contest.layout.data.axes(menu)
            result = judge.contest.products(role, menu, pos)
        else:
            raw = contest.literal.incumbent(role)
            pos = raw.positions
            result = judge.contest.native(role, raw)
        require(contest.panel_identity(pos, result[-2]) == doc["panels"][role]["identity"], "axis changed")
        report = judge.measure(issue, role, tape, pos, *result)
        report["direct"] = standalone(tape, pos, result[0], result[-2])
        reports[role] = report
        print(role, report["hits"], report["ci"]["joint - base"], report["changes"]["joint"], flush=True)
    require(issue.contract() == doc["binding"], "changed issue")
    return reports


if __name__ == "__main__":
    files = [__file__, judge.__file__, judge.contest.__file__]
    code = list(map(digest, files))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run()
    require(code == list(map(digest, files)), "grader changed")
    issue.events.archive.publish(
        issue.ROOT / "challenge_grade.json",
        scope,
        pin=PIN,
        code=code,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
