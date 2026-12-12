"""Grade signed 15-way challenge tapes against the frozen incumbent and paired controls."""

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_challenge_issue as issue
from scripts.discovery import atom_contest_grade as contest
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt


def measure(model, role, tape, pos, target, before, family, cells, anchor, expected):
    arms = issue.names(model)
    keep = target >= 0
    valid = pos >= 0
    label = target[keep, None]
    require(
        tape.shape == (len(arms), *pos.shape) and np.isfinite(tape).all() and not tape[:, ~valid].any(),
        "bad responses",
    )
    require(
        keep.any()
        and (target >= -1).all()
        and (target[keep] < pos.shape[1]).all()
        and valid[keep, target[keep]].all(),
        "invalid retained targets",
    )
    require(np.all(np.diff(np.where(valid, anchor, -1e20), axis=1) <= 1e-7), "bad pre-order")
    values = dict(base=before)
    losses = {}

    def add(name, score):
        z = np.where(valid, score, -np.inf)[keep]
        rank = np.argmax(np.argsort(-z, axis=1, kind="stable") == label, axis=1) + 1
        losses[name] = float((logsumexp(z, axis=1) - np.take_along_axis(z, label, axis=1).ravel()).mean())
        unchanged = rank == label.ravel() + 1
        if name == "base":
            require(unchanged.all(), "base mismatch")
            return
        moved = before.copy()
        # Preserve exact tie credit for every unchanged slot and every unselected key.
        moved[keep] = np.where(unchanged, before[keep], 1.0 / rank)
        values[name] = moved

    add("base", anchor)
    for name, update in zip(arms, tape.astype(float), strict=True):
        add(name, anchor + 0.25 * update)
        if name == "joint":
            add("full", anchor + update)
            add("standalone", update)
    controls = ("independent", "uniform", "blind", "isolated", *arms[len(issue.contest.NAMES) :])
    pairs = [(k, "base") for k in values if k != "base"] + [("joint", k) for k in controls]
    kind = "history" if role in ("w1", "history") else "prospective"
    points, ci = contest.common.intervals(kind, family, cells, values, pairs)
    require(abs(expected - points["base"]) < 1e-10, "base mismatch")
    changes = {
        k: dict(spoil=int(((before == 1) & (v < 1)).sum()), rescue=int(((before < 1) & (v == 1)).sum()))
        for k, v in values.items()
    }
    groups = {
        k: dict(n=int(mask.sum()), delta=float((values["joint"] - before)[mask].mean()))
        for k, mask in cells.items()
        if mask.any()
    }
    return dict(
        owners=len(pos),
        hits=int(keep.sum()),
        points=points,
        ci=ci,
        changes=changes,
        nll=losses,
        groups=groups,
    )


def read(model, pin):
    root = issue.directory(model)
    spec = read_receipt(root / "issue.json", pin)
    require(
        not spec["allow_evaluation"]
        and not spec["allow_promotion"]
        and issue.binding(model, spec["binding"]["fit"]) == spec["binding"],
        "untrusted scores",
    )
    arrays = vars(issue.archive.load(root / "prices.npz", spec["sha256"]))
    require(set(spec["panels"]) == set(arrays) == set(issue.PANELS), "incomplete panels")
    return spec, arrays


def run(model, pin):
    spec, arrays = read(model, pin)
    menus = issue.axes()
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
        require(spec["panels"][role] == issue.panel_identity(pos, result[-2]), "axis changed")
        report = measure(model, role, tape, pos, *result)
        print(role, report["hits"], report["ci"]["joint - base"], report["changes"]["joint"], flush=True)
        reports[role] = report
    require(issue.binding(model, spec["binding"]["fit"]) == spec["binding"], "issuer drift")
    return reports


if __name__ == "__main__":
    model, pin = issue.arguments()
    code = digest(__file__)
    parent = digest(contest.__file__)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports = run(model, pin)
    require(code == digest(__file__) and parent == digest(contest.__file__), "grader drift")
    issue.archive.publish(
        issue.directory(model) / "grade.json",
        scope,
        pin=pin,
        arm=model.NAME,
        code=code,
        contest=parent,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
