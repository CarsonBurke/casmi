"""Evaluate the fixed local reader derivative and same-support analog baselines."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import neighbor_adaptation_issue as model
from scripts.discovery import reaction_memory_density_grade as benchmark
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "e4a4bbf5110fd4924602622193abd427ec5fa25154907bb61a590d1d89612ea3"
judge = benchmark.judge
fair = benchmark.original.fair
summary = benchmark.summary


def subset(p, rows, opponents):
    truth = np.arange(p.valid.shape[1]) == p.target[:, None]
    wrong = opponents & p.valid & ~truth
    keep = rows & wrong.any(1) & (p.target >= 0)
    if not keep.any():
        return dict(owners=0)
    target = p.target[keep]
    valid = (truth | wrong)[keep]
    family = p.family[keep]
    values = {}
    reports = {}
    for name, r in p.values.items():
        z = r[keep]
        scores = fair(z, valid, target)
        values[name] = scores
        d = z[np.arange(len(z)), target, None] - z
        ties = np.abs(d) < 1.0e-9
        wins = 0.5 + 0.5 * np.where(ties, 0.0, np.sign(d))
        use = wrong[keep]
        reports[name] = dict(
            rr=summary(scores, family),
            tie=float(((ties & use).sum(1) / use.sum(1)).mean()),
            win=float(((wins * use).sum(1) / use.sum(1)).mean()),
        )
    effects = {k: summary(values["joint"] - v, family) for k, v in values.items()}
    return dict(owners=len(target), rivals=int(wrong[keep].sum()), arms=reports, effects=effects)


def held(p):
    data = {}
    for name, v in p.values.items():
        order = np.argsort(-np.where(p.valid, p.anchor + 0.25 * v, -np.inf), axis=1, kind="stable")
        rank = np.argmax(order == p.target[:, None], axis=1) + 1
        data[name] = np.where(p.target >= 0, 1.0 / rank, 0.0)
    return dict(
        owners=len(p.target),
        hits=int((p.target >= 0).sum()),
        points={k: float(v.mean()) for k, v in data.items()},
        delta={k: summary(v - data["base"], p.family) for k, v in data.items()},
        effects={k: summary(data["joint"] - v, p.family) for k, v in data.items()},
    )


def run():
    spec = read_receipt(model.ROOT / "issue.json", PIN)
    require(
        not spec["allow_evaluation"] and not spec["allow_promotion"] and spec["binding"] == model.binding(),
        "different issuer",
    )
    arrays = vars(model.archive.load(model.ROOT / "issue.npz", spec["payload"]))
    reports = {}
    panels = {}
    for role, pos, result, generated in benchmark.axes():
        target, _, family, _, anchor, _ = result
        require(spec["panels"][role]["identity"] == model.contest.panel_identity(pos, anchor), "wrong axis")
        tape = arrays[role]
        fields = arrays[role + "_fields"]
        values = dict(zip(model.ARMS, tape, strict=True), base=np.zeros_like(anchor))
        p = SimpleNamespace(
            target=target, valid=pos >= 0, generated=generated, anchor=anchor, family=family, values=values
        )
        report = held(p) if role == "validation" else judge.measure(model, role, tape, pos, *result)
        cells = dict(
            all=target >= 0,
            strong=fields[0] >= 0.6,
            weak=fields[0] < 0.4,
            near=fields[1] >= 0.6,
            distant=fields[1] < 0.6,
        )
        if role == "w1":
            gen_truth = (generated & (np.arange(pos.shape[1]) == target[:, None])).any(1)
            cells.update(member=~gen_truth, generated=gen_truth)
        report["direct"] = {k: subset(p, v, p.valid) for k, v in cells.items()}
        reports[role] = report
        panels[role] = p
        print(
            role,
            report["hits"],
            report["points"]["joint"] - report["points"]["base"],
            report["direct"]["all"]["effects"]["independent"],
            flush=True,
        )
    h, w = panels["history"], panels["w1"]
    both = (h.target >= 0) & (w.target >= 0)
    require(
        both.sum() == 496 and not w.generated[np.where(both)[0], w.target[both]].any(),
        "different retained cases",
    )
    matched = dict(
        history=subset(h, both, h.valid),
        w1=subset(w, both, w.valid),
        member=subset(w, both, ~w.generated),
        generated=subset(w, both, w.generated),
    )
    require(model.binding() == spec["binding"], "axis drift")
    return reports, matched


if __name__ == "__main__":
    files = [
        __file__,
        judge.__file__,
        judge.contest.__file__,
        benchmark.__file__,
        benchmark.original.__file__,
    ]
    code = list(map(digest, files))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports, matched = run()
    require(code == list(map(digest, files)), "different programs")
    model.archive.publish(
        model.ROOT / "grade.json",
        scope,
        pin=PIN,
        code=code,
        reports=reports,
        matched=matched,
        allow_evaluation=False,
        allow_promotion=False,
    )
