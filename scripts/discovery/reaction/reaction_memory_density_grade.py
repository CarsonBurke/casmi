"""Grade sealed strict amplitude likelihood and its incremental value on matched menus."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import reaction_memory_density as model
from scripts.discovery import reaction_memory_grade as original
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "6f9027d7d18467dd22ff047c26cc826dfac12c593a24187b932656340727d61c"
judge = original.judge
contest = original.contest
issue = model.issue
summary = issue.prior.summary


def axes():
    m, y, rows, pos, anchor = issue.validation()
    target = y.target[rows]
    target = np.where((target >= 0) & (target < pos.shape[1]), target, -1)
    yield "validation", pos, (target, None, y.family[rows], None, anchor, None), None
    del m, y
    menus = contest.axes()
    require(np.array_equal(menus["history"].owners, menus["w1"].owners), "misaligned history")
    for role in contest.PANELS:
        mask = None
        if role in menus:
            m = menus[role]
            pos, _ = contest.layout.data.axes(m)
            if role == "w1":
                g = judge.contest.grade
                ref = g.historical(m)
                mask = (pos >= 0) & ~ref.member.ravel()[pos]
                before = g.outcomes(ref, m.groups, ref.scores, m.valid)["rr"]
                hit = ref.hit.ravel()[pos] & (pos >= 0)
                require((hit.sum(1) <= 1).all(), "repeated target")
                target = np.where(hit.any(1), hit.argmax(1), -1)
                anchor = np.where(pos >= 0, ref.scores.ravel()[pos], 0.0)
                result = target, before, ref.family, ref.cells, anchor, ref.expected
            else:
                result = judge.contest.products(role, m, pos)
        else:
            raw = contest.literal.incumbent(role)
            pos = raw.positions
            result = judge.contest.native(role, raw)
        yield role, pos, result, mask


def held(p):
    data = {}
    for k, v in p.values.items():
        order = np.argsort(-np.where(p.valid, p.anchor + 0.25 * v, -np.inf), axis=1, kind="stable")
        rank = np.argmax(order == p.target[:, None], axis=1) + 1
        data[k] = np.where(p.target >= 0, 1.0 / rank, 0.0)
    return dict(
        owners=len(p.target),
        hits=int((p.target >= 0).sum()),
        points={k: float(v.mean()) for k, v in data.items()},
        delta={k: summary(v - data["base"], p.family) for k, v in data.items()},
        incremental={
            k: summary(data[k] - data[m], p.family)
            for k, m in (("cumulative", "activation_joint"), ("summed", "activation"))
        },
    )


def describe(p, s):
    f = p.fields[:, s]
    n = int(f[0].sum())
    d = dict(offers=int(s.sum()), sites=n)
    if n:
        tags = ("both", "supported", "null", "histogram", "reflect", "base", "gain")
        d.update({k: float(v.sum() / n) for k, v in zip(tags, f[1:], strict=True)})
        d["candidate"] = float(f[-1].mean())
    return d


def pressure(p, select, opponents):
    truth = (np.arange(p.valid.shape[1]) == p.target[:, None]) & select[:, None]
    wrong = p.valid & ~truth & opponents & select[:, None] & (p.target[:, None] >= 0)
    active = wrong.any(1)
    truth &= active[:, None]
    candidates = wrong | truth
    result = dict(targets=describe(p, truth), rivals=describe(p, wrong))
    if not active.any():
        return result
    values = {}
    for k, scores in p.values.items():
        z = scores[active]
        target = p.target[active]
        off = wrong[active]
        diff = z[np.arange(len(z)), target, None] - z
        ties = np.abs(diff) <= 1.0e-9
        sign = np.sign(np.where(ties, 0.0, diff))
        values[k] = original.fair(z, candidates[active], target)
        result[k] = dict(
            rr=summary(values[k], p.family[active]),
            win=float((0.5 + 0.5 * (sign * off).sum(1) / off.sum(1)).mean()),
            ties=float(((ties & off).sum(1) / off.sum(1)).mean()),
        )
    result["incremental"] = summary(values["summed"] - values["activation"], p.family[active])
    return result


def run():
    doc = read_receipt(model.ROOT / "density.json", PIN)
    require(
        doc["binding"] == model.contract() and not doc["allow_evaluation"] and not doc["allow_promotion"],
        "stale model",
    )
    arrays = vars(model.events.archive.load(model.ROOT / "density.npz", doc["payload"]))
    before = read_receipt(model.ROOT / "challenge.json", model.ACTIVATION)
    require(
        before["binding"] == issue.contract()
        and not before["allow_evaluation"]
        and not before["allow_promotion"],
        "old issue changed",
    )
    old = vars(model.events.archive.load(model.ROOT / "challenge.npz", before["payload"]))
    panels = {}
    reports = {}
    for role, pos, result, generated in axes():
        target, _, family, _, anchor, _ = result
        require(contest.panel_identity(pos, anchor) == doc["panels"][role]["identity"], "wrong incumbent")
        tape = arrays[role]
        p = SimpleNamespace(
            valid=pos >= 0,
            target=target,
            family=family,
            anchor=anchor,
            generated=generated,
            fields=arrays[role + "_detail"],
        )
        p.values = dict(
            zip(model.ARMS, tape, strict=True),
            base=np.zeros_like(anchor),
            activation_joint=old[role][2],
            activation=old[role][3],
            independent_centered=tape[3] - p.fields[3],
            independent_histogram=p.fields[4],
            independent_reflect=p.fields[5],
        )
        require(
            np.array_equal(tape[12], tape[3] + old[role][3])
            and np.array_equal(tape[11], tape[2] + old[role][2]),
            "cumulative mismatch",
        )
        report = held(p) if role == "validation" else judge.measure(model, role, tape, pos, *result)
        report["direct"] = pressure(p, target >= 0, p.valid)
        print(
            role,
            report["hits"],
            report["points"]["joint"] - report["points"]["base"],
            report["direct"]["independent"]["rr"],
            flush=True,
        )
        reports[role] = report
        panels[role] = p
    h, w = panels["history"], panels["w1"]
    shared = (h.target >= 0) & (w.target >= 0)
    require(
        shared.sum() == 496 and not w.generated[np.where(shared)[0], w.target[shared]].any(),
        "changed W1 truth source",
    )
    matched = dict(
        history=pressure(h, shared, h.valid),
        w1=pressure(w, shared, w.valid),
        generated=pressure(w, shared, w.generated),
        member=pressure(w, shared, ~w.generated),
    )
    matched["delta"] = {}
    for k in h.values:
        left, right = [original.fair(p.values[k][shared], p.valid[shared], p.target[shared]) for p in (h, w)]
        matched["delta"][k] = summary(right - left, w.family[shared])
    require(doc["binding"] == model.contract(), "model drift")
    return reports, matched


if __name__ == "__main__":
    files = [__file__, judge.__file__, judge.contest.__file__, original.__file__]
    code = list(map(digest, files))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports, matched = run()
    require(code == list(map(digest, files)), "changed grader")
    model.events.archive.publish(
        model.ROOT / "density_grade.json",
        scope,
        pin=PIN,
        code=code,
        reports=reports,
        matched=matched,
        allow_promotion=False,
        allow_evaluation=False,
    )
