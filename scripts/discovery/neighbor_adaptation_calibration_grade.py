"""Grade sealed calibrated K2 analog corrections on existing exposed competitions."""

from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import neighbor_adaptation_calibration as model
from scripts.discovery import neighbor_adaptation_grade as prior
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "83c1178200127e16fa0f3e8fd8cd89b19a8e97bfa20798b0fc80c6c1ead1b1f9"
judge = prior.judge
benchmark = prior.benchmark


def direction(p, rows):
    out = prior.subset(p, rows, p.valid)
    keep = rows & (p.target >= 0) & (p.valid.sum(1) > 1)
    if not keep.any():
        return out
    mask = p.valid[keep]
    family = p.family[keep]
    idx = (np.arange(len(mask)), p.target[keep])
    count = mask.sum(1)
    anchor = np.where(mask, p.anchor[keep], -np.inf)
    prob = softmax(anchor, axis=1)

    def nll(z):
        return logsumexp(np.where(mask, z, -np.inf), axis=1) - z[idx]

    ref = nll(anchor)
    for name in (
        "joint",
        "independent",
        "graph",
        "isolated",
        "permuted",
        "negative",
        "blind",
        "weak",
        "global",
        "scalar",
    ):
        z = p.values[name][keep]
        diff = z[idx][:, None] - z
        signed = np.where((np.abs(diff) < 1.0e-9) | ~mask, 0.0, np.sign(diff))
        m = out["arms"][name]
        m.update(
            sign=prior.summary(0.5 + 0.5 * signed.sum(1) / (count - 1), family),
            untied=(m["win"] - 0.5 * m["tie"]) / (1.0 - m["tie"]) if m["tie"] < 1 else None,
            margin=prior.summary((diff * mask).sum(1) / (count - 1), family),
            slope=prior.summary(z[idx] - (z * prob).sum(1), family),
            nll=prior.summary(nll(z) - np.log(count), family),
            conditional=prior.summary(nll(anchor + 0.25 * z) - ref, family),
        )
    return out


def run():
    spec = read_receipt(model.ROOT / "calibration.json", PIN)
    require(
        spec["binding"] == model.binding() and not spec["allow_evaluation"] and not spec["allow_promotion"],
        "invalid issue",
    )
    y = model.base.archive.load(model.ROOT / "calibration.npz", spec["payload"])
    raw = read_receipt(model.ROOT / "issue.json", prior.PIN)
    old = model.base.archive.load(model.ROOT / "issue.npz", raw["payload"])
    reports = {}
    panels = {}
    for role, pos, result, generated in benchmark.axes():
        target, _, family, _, anchor, _ = result
        require(
            spec["panels"][role]["identity"] == model.base.contest.panel_identity(pos, anchor),
            "different choices",
        )
        tape = getattr(y, role)
        require(np.allclose(tape[3], getattr(old, role)[3], atol=1.0e-6, rtol=1.0e-5), "raw vote changed")
        band = np.searchsorted(model.BOUNDARIES, getattr(y, role + "_reach"), side="right")
        values = dict(zip(model.ARMS, tape, strict=True), base=np.zeros_like(anchor))
        p = SimpleNamespace(
            target=target, valid=pos >= 0, generated=generated, anchor=anchor, family=family, values=values
        )
        report = prior.held(p) if role == "validation" else judge.measure(model, role, tape, pos, *result)
        cells = dict(all=target >= 0, far=band == 0, mid=band == 1, near=band == 2)
        if role == "w1":
            gen_truth = (generated & (np.arange(pos.shape[1]) == target[:, None])).any(1)
            cells.update(member=~gen_truth, generated=gen_truth)
        report["direct"] = {k: direction(p, v) for k, v in cells.items()}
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
        model.ROOT / "calibration_grade.json",
        scope,
        pin=PIN,
        code=code,
        reports=reports,
        matched=matched,
        allow_evaluation=False,
        allow_promotion=False,
    )
