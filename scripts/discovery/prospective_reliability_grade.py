"""Replay 40688 and 40692 only on the predeclared FIT and two exposed controls."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import prospective_calibrated_grade as prior
from scripts.discovery import prospective_regate_grade as raw
from scripts.discovery import prospective_reliability_fit as fit
from scripts.discovery import prospective_reliability_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.prospective_frame import require, sha

PIN = "94f28ca4dd8d8e86e241880817f0836935798172c8276ef3688f275534daaaa6"
PREVIOUS = {
    "history": "c1428be757a4b5c91b0220a2a1a8556f0882b7ef2d1ef0ac9cedd058301c21e7",
    "prospective": "e2abb0db6dbf1a8cd0939ef67a3074fc29c2a7656b7abc5cde3a5a60c014e2a4",
}


def shadow(frame, arm, weights, verify):
    eligible = (np.diff(np.r_[frame.start, len(frame.row)]) > 1) & verify[frame.row[frame.start]]
    x, y = (fit.law.transformed(frame, arm, weights, shift=shift) for shift in (0.0, np.log1p(np.exp(-3.0))))

    def best(z):
        maximum = np.maximum.reduceat(z, frame.start)
        return np.minimum.reduceat(
            np.where(z == maximum[frame.segment], frame.col, frame.shape[1]), frame.start
        )

    delta = x - y
    drift = np.maximum.reduceat(delta, frame.start) - np.minimum.reduceat(delta, frame.start)
    if arm in ("acquisition", "context"):
        require(np.max(drift) < 1e-10, "exogenous price drift under an irrelevant alternative")
    return dict(
        n=int(eligible.sum()),
        changes=int(np.sum((best(x) != best(y)) & eligible)),
        drift=np.quantile(drift[eligible], [0.5, 0.95, 0.99, 1.0]).tolist(),
    )


def fit_grade():
    doc = issue.training()
    m, part, frames, receipt, _, original = fit.inputs()
    scores = fit.score(frames, doc["models"], original)
    require(
        doc["support"] == data.sha(m.sid) and {k: data.sha(v) for k, v in scores.items()} == doc["scores"],
        "changed FIT prices",
    )
    verify = part[part >= fit.split.LEARN] == fit.split.VERIFY
    diagnostic = {
        r + "." + mode: shadow(frame, mode, doc["models"][r][mode]["weights"], verify)
        for r, frame in frames.items()
        for mode in fit.law.MODES
    }
    target, family = fit.prior.labels(part, fit.split.VERIFY, receipt)
    menu = SimpleNamespace(sid=m.sid[verify], groups=m.groups[verify])
    selected = {k: values[verify] for k, values in scores.items()}
    # Use the unchanged ranking judge; formula mass validation is part of portable.price.
    rows = {k: prior.ranking.outcome(menu, target, z) for k, z in selected.items()}
    hit = target < menu.sid.shape[1]
    for k, z in selected.items():
        rows[k]["nll"] = raw.native.nll(menu, target, z)
    points = {
        k: {metric: float(row[metric].mean()) for metric in ("rr", "first", "within", "nll")}
        for k, row in rows.items()
    }
    old = fit.prior.read(fit.prior.ROOT / "verification.json", fit.VERIFICATION)
    require(
        all(
            abs(points[k][metric] - old["scores"][k][metric]) < 1e-10
            for k in original
            for metric in points[k]
        ),
        "different 40606 controls",
    )
    contrasts = issue.contrasts()
    details = {}
    for a, b in contrasts:
        x, y = rows[a]["rank"] == 1, rows[b]["rank"] == 1
        details[a + " - " + b] = dict(won=int((x & ~y).sum()), lost=int((y & ~x).sum()))
    for metric in ("rr", "within", "nll"):
        delta = np.column_stack([rows[a][metric] - rows[b][metric] for a, b in contrasts])
        ci, limits = round_grade.intervals(
            family[hit] if metric == "nll" else family, delta[:, :, None], draws=8192
        )
        for j, (a, b) in enumerate(contrasts):
            details[a + " - " + b][metric] = dict(
                delta=float(delta[:, j].mean()), ci95=ci[j, 0].tolist(), simultaneous95=limits[j, 0].tolist()
            )
    return dict(
        prices=points, calibration=issue.FIT, shadow=diagnostic, contrasts=details, **fit.split.GRANTS
    )


def transfer(role, record):
    arrays, proof, anchor = issue.open_reference()
    models = issue.training()["models"]
    m, scores = issue.score(role, arrays, proof, anchor, models, fit.observed_search.catalogue())
    require(issue.describe(m, scores) == record["roles"][role], "different transfer decision")
    old = fit.prior.read(issue.reference.ROOT / (role + "_transfer.json"), PREVIOUS[role])
    require(old["issue"] == issue.OLD, "wrong earlier receipt")
    labels, targets, _ = raw.attach(role, arrays)
    aligned = {**targets, **{r: targets["balanced"] for r in fit.READERS}}
    result = raw.evaluate(role, labels, aligned, ((k, m, z) for k, z in scores.items()), issue.contrasts())
    for name in fit.READERS:
        for condition in ("triple", "half"):
            key = name + "." + condition
            alias = "D.half" if condition == "half" else "D." + key
            require(abs(result["rr"][key] - old["rr"][alias]) < 1e-12, "wrong deployment controls")
    return dict(control=PREVIOUS[role], **result, **issue.reference.BOUNDS)


def assess(role):
    doc = fit.prior.read(issue.FILE, PIN)
    require(doc["binding"] == issue.binding() and set(doc["roles"]) == set(PREVIOUS), "unregistered decision")
    result = fit_grade() if role == "fit" else transfer(role, doc)
    return dict(role=role, issue=PIN, script=sha(__file__), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["fit", *PREVIOUS])
    role = parser.parse_args().role
    path = fit.ROOT / (role + "_grade.json")
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        report = assess(role)
    report.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(sha(path), report["contrasts"]["broad.context - broad.triple"], report["process"])
