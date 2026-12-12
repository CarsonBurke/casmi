"""Assess presigned directional interventions on the two exposed cohorts only."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from scripts.discovery import observed_event_grade as original
from scripts.discovery import observed_tail_power_grade as prior
from scripts.discovery import prospective_probes_issue as issue
from scripts.discovery.prospective_frame import require, sha

PINS = {
    "history": "cc824e71ff895bfb8d4de0b2d76453f47987e18c9c05fbb3de92bce88937651a",
    "prospective": "11b113a85a44e419986926300b0613a8be52e513725add1a0d4734b426fd220a",
}
PRIMARY = "paired"
BASE = "base"
ARM = tuple(a for a in issue.ARMS if a != "alone")


def mean(values, families):
    """Descriptive cluster-robust standard error conditional on acquired prices."""
    if not len(values):
        return dict(n=0)
    raw = float(values.mean())
    _, index = np.unique(families, return_inverse=True)
    totals = np.bincount(index, weights=values - raw)
    k = len(totals)
    se = np.sqrt(k / (k - 1) * (totals @ totals)) / len(values) if k > 1 else None
    return dict(n=len(values), families=k, mean=raw, se=se)


def slope(prior, change, ok, target, family):
    """Derivative of mean log probability at zero dose, evaluated on retained targets."""
    rows = np.arange(len(target))
    require(ok[rows, target].all() and prior.shape == change.shape == ok.shape, "invalid conditional set")
    support = np.where(ok, prior, -np.inf)
    original_logz = np.logaddexp.reduce(support, axis=1)
    p = np.exp(support - original_logz[:, None])
    require(np.allclose(p.sum(1), 1), "invalid exposure weights")
    expectation = (p * change).sum(1)
    d = change[rows, target]
    gradient = d - expectation
    variance = (p * (change - expectation[:, None]) ** 2).sum(1)
    updated = np.logaddexp.reduce(support + change, axis=1)
    gain = d - (updated - original_logz)
    require(np.all(gain <= gradient + 1e-7), "log probability not concave")
    rms = float(np.sqrt(variance.mean()))
    return dict(
        derivative=mean(gradient, family),
        log_improvement=mean(gain, family),
        rms=rms,
        standardized=float(gradient.mean() / rms) if rms > 0 else None,
        baseline=float((original_logz - prior[rows, target]).mean()),
        after=float((updated - (prior[rows, target] + d)).mean()),
    )


def rival(prior, change, support, target, family):
    """Best fixed rival by baseline, omitting the actual target."""
    candidates = support.copy()
    candidates[np.arange(len(target)), target] = False
    rows = np.flatnonzero(candidates.any(axis=1))
    truth = target[rows]
    other = np.where(candidates[rows], prior[rows], -np.inf).argmax(axis=1)
    before = prior[rows, truth] - prior[rows, other]
    movement = change[rows, truth] - change[rows, other]
    fam = family[rows]

    def credit(x):
        return (x > 1e-10) + 0.5 * (np.abs(x) <= 1e-10)

    gain = credit(before + movement) - credit(before)
    out = {}
    for key, mask in dict(
        all=np.ones(len(rows), bool), wins=before > 0, losses=before < 0, equal=before == 0
    ).items():
        selected = movement[mask]
        pos = int((selected > 1e-10).sum())
        neg = int((selected < -1e-10).sum())
        out[key] = dict(
            positive=pos,
            negative=neg,
            directional=pos / (pos + neg) if pos + neg else None,
            movement=mean(selected, fam[mask]),
            net=mean(gain[mask], fam[mask]),
            rescued=int(np.sum(gain[mask] > 0)),
            regressed=int(np.sum(gain[mask] < 0)),
        )
    return out


def conditional(menu, target, families, classes, baseline, effects):
    rows = np.flatnonzero(target < menu.sid.shape[1])
    truth = target[rows]
    live = menu.sid[rows] >= 0
    same = live & (menu.groups[rows] == menu.groups[rows, truth, None])
    tied = same & (classes[rows] == classes[rows, truth, None])
    p = baseline[rows].astype(np.float64)
    fam = families[rows]
    attrs = {}
    for name, delta in zip(issue.ARMS, effects, strict=True):
        if name == "alone":
            continue
        inc = delta[rows]
        attrs[name] = dict(
            overall=slope(p, inc, live, truth, fam),
            same=slope(p, inc, same, truth, fam),
            rival=rival(p, inc, live, truth, fam),
            isomer=rival(p, inc, same, truth, fam),
            tied=rival(p, inc, tied, truth, fam),
        )
    return attrs


def grades(role, records, labels):
    comparisons = tuple([(a, BASE) for a in ARM] + [(PRIMARY, a) for a in ARM if a != PRIMARY])
    points, ci = original.common.intervals(
        role, labels.family, labels.cells, {k: v["rr"] for k, v in records.items()}, comparisons
    )
    metrics = dict(control=records[BASE])
    metrics.update({("primary" if k == PRIMARY else k): v for k, v in records.items() if k != BASE})
    cells = {}
    for name, mask in labels.cells.items():
        if mask.any():
            cells[name] = original.common.summarize(dict(paired=metrics["control"], **metrics), mask)
            del cells[name]["scores"]["paired"]
    return points, ci, cells


def controls(role):
    previous, effects, classes, doc = issue.read(PINS, role)
    s = issue.source
    run = s.event.trial(s.RUN)
    z, old = s.direct.load(run, s.FIT, s.BASELINE)
    order, witness = s.event.products.menus()
    m = order[role][s.POLICY]
    correction = z[role][s.POLICY][s.event.arms(run).index("independent")]
    valid = m.sid >= 0
    require(
        old["reports"][role]["owners"] == doc["owners"] == witness["reports"][role]["owners"]
        and doc["sid"] == issue.sha_array(m.sid)
        and doc["groups"] == issue.sha_array(m.groups)
        and np.array_equal(previous, m.scores + correction)
        and np.array_equal(classes >= 0, valid)
        and not effects[:, ~valid].any()
        and np.isfinite(effects).all()
        and effects.shape == (len(issue.ARMS), *valid.shape),
        "changed control or candidate axis",
    )
    anchor = run.root / f"{role}_grade.json"
    require(sha(anchor) == prior.REFERENCE[role], "wrong frozen comparison")
    return previous, effects, classes, doc, m, json.loads(anchor.read_bytes())


def run(role):
    require(role in PINS, "no other rosters")
    baseline, effects, classes, doc, m, anchor = controls(role)
    bank, layout, z, source = original.rank.open_all(role, *original.judge.closure()[role])
    require(issue.sha_array(bank.ids) == doc["owners"], "wrong exposed labels")
    labels = original.judge.labels(bank, layout, source)
    del bank, layout, z, source
    target = original.grade.target_slots(m, labels)
    prices = {BASE: baseline}
    for k, v in zip(issue.ARMS, effects, strict=True):
        prices[k] = v if k == "alone" else baseline + v
    rows = original.common.outcomes(prices, m, target)
    points, ci, cells = grades(role, rows, labels)
    require(
        anchor["pin"] == issue.source.BASELINE
        and anchor["owners"] == doc["owners"]
        and anchor["family"] == issue.sha_array(labels.family)
        and anchor["truth"] == issue.sha_array(labels.truth_key)
        and abs(points[BASE] - anchor["prices"]["products.independent"]) < 1e-12,
        "wrong prior or grade scope",
    )
    extra = conditional(m, target, labels.family, classes, baseline, effects)
    return dict(
        **issue.density.BOUND,
        role=role,
        issue=PINS,
        anchor=prior.REFERENCE[role],
        grader=sha(__file__),
        modules={m.__name__: sha(m.__file__) for m in (original.grade, original.judge, original.common)},
        prices=points,
        intervals=ci,
        cells=cells,
        details=extra,
        labels=anchor["truth"],
        family=anchor["family"],
        owners=doc["owners"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=PINS)
    role = parser.parse_args().role
    path = issue.ROOT / (role + "_grade.json")
    require(not path.exists(), "duplicate grade")
    with usage.Scope() as context:
        result = run(role)
    result.update(process=usage.process(), scope=context.report())
    with path.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        role,
        sha(path),
        result["prices"],
        result["intervals"][PRIMARY + " - " + BASE],
        result["process"],
        result["scope"],
    )
