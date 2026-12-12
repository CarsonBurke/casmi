"""Grade sealed shared-edit K2 corrections on existing exposed competitions."""

from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import neighbor_adaptation_edits as model
from scripts.discovery import neighbor_adaptation_grade as prior
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "0e24bbcd23d53d6d7445a61008c2ca78938a79669fdae78aa774c255f05071ed"
judge = prior.judge
benchmark = prior.benchmark


def run():
    spec = read_receipt(model.ROOT / "edits.json", PIN)
    require(
        spec["binding"] == model.binding() and not spec["allow_evaluation"] and not spec["allow_promotion"],
        "invalid issue",
    )
    y = model.base.archive.load(model.ROOT / "edits.npz", spec["payload"])
    reports = {}
    panels = {}
    for role, pos, result, generated in benchmark.axes():
        target, _, family, _, anchor, _ = result
        require(
            spec["panels"][role]["identity"] == model.base.contest.panel_identity(pos, anchor),
            "different choices",
        )
        tape = getattr(y, role)
        common, wrong, signal, _ = getattr(y, role + "_fields")
        values = dict(zip(model.ARMS, tape, strict=True), base=np.zeros_like(anchor))
        p = SimpleNamespace(
            target=target, valid=pos >= 0, generated=generated, anchor=anchor, family=family, values=values
        )
        report = prior.held(p) if role == "validation" else judge.measure(model, role, tape, pos, *result)
        cells = dict(
            all=target >= 0,
            common=common >= 0.3,
            wrong=wrong >= 0.3,
            sparse=common < 0.3,
            strong=signal >= 0.6,
        )
        if role == "w1":
            gen_truth = (generated & (np.arange(pos.shape[1]) == target[:, None])).any(1)
            cells.update(member=~gen_truth, generated=gen_truth)
        report["direct"] = {k: prior.subset(p, v, p.valid) for k, v in cells.items()}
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
        "different paired owners",
    )
    matched = dict(
        history=prior.subset(h, both, h.valid),
        w1=prior.subset(w, both, w.valid),
        member=prior.subset(w, both, ~w.generated),
        generated=prior.subset(w, both, w.generated),
    )
    require(model.binding() == spec["binding"], "issuer drift")
    return reports, matched


if __name__ == "__main__":
    files = [
        __file__,
        prior.__file__,
        judge.__file__,
        judge.contest.__file__,
        benchmark.__file__,
        benchmark.original.__file__,
    ]
    code = list(map(digest, files))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        reports, matched = run()
    require(code == list(map(digest, files)), "changed programs")
    model.base.archive.publish(
        model.ROOT / "edit_grade.json",
        scope,
        pin=PIN,
        code=code,
        reports=reports,
        matched=matched,
        allow_evaluation=False,
        allow_promotion=False,
    )
