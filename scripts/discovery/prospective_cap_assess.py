"""Conditional ceilings on the frozen, exposed products menus. No deployable decision rule."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import metric, usage
from scripts.discovery import prospective_cap as cap
from scripts.discovery import prospective_cap_chemistry as chemistry
from scripts.discovery.prospective_frame import require, sha

PINS = {
    "history": "e4849f4942ee71454bc91ce28218dbb10559b68c5c3ee2431e23bd479edbb8de",
    "prospective": "6207dd623fa7110574fc476ab2a4f0eeaa6b4c2619b10a0f099f83ce509dde08",
}
credit = cap.original.grade.round_grade.frozen.credit


def rr(prices, offered, correct):
    """Compare with a distinguished true score, excluded from the competitor mask."""
    above, tied = metric.place(prices, correct[:, None])
    better = (above & offered).sum(axis=1)
    equal = (tied & offered).sum(axis=1)
    return credit(better, equal)[:, 0]


def peers(alias, truth):
    rivals = alias.copy()
    i = np.arange(len(truth))
    require(rivals[i, truth].all(), "answer excluded from own class")
    rivals[i, truth] = False
    return rivals


def ambiguity(prices, public, truth, alias, lead):
    """Perfect class identification with an indifferent, baseline or public tie breaker."""
    i = np.arange(len(prices))
    rival = peers(alias, truth)
    size = rival.sum(axis=1)
    flat = credit(np.zeros_like(size), size)[:, 0]
    original = rr(prices, rival, prices[i, truth])
    lit = rr(public, rival, public[i, truth])
    return (
        dict(
            pairs=int(size.sum()),
            largest=int(size.max(initial=0)) + 1,
            shared=int((size > 0).sum()),
            outranked=int((original < 1).sum()),
            leading_tie=int(rival[i, lead].sum()),
        ),
        dict(uniform=flat, base=original, public=lit),
    )


def conditional(prices, valid, group):
    """Assign the entire unnormalised weight of the correct group to its answer."""
    require(np.all(group.any(axis=1)) and not np.any(group & ~valid), "invalid answer group")
    best = np.logaddexp.reduce(np.where(group, prices, -np.inf), axis=1)
    return rr(prices, valid & ~group, best)


def quantiles(values):
    if not len(values):
        return None
    return np.quantile(values, [0.1, 0.5, 0.9]).tolist()


def errors(prices, terms, movement, truth, valid, same, lead, flags):
    row = np.arange(len(lead))
    deficit = prices[row, lead] - prices[row, truth]
    components = {k: p[row, lead] - p[row, truth] for k, p in terms.items()}
    require(np.allclose(sum(components.values()), deficit, atol=1e-10, rtol=0), "score gap changed")
    lit = components["public"]
    step = movement[row, truth] - movement[row, lead]
    same_formula = same[row, lead]
    wrong = deficit > 0
    changed = prices - terms["public"]
    stripped = np.where(valid, changed, -np.inf).argmax(axis=1)
    positive = cap.feasible(prices, movement, valid, truth, radius=np.inf)
    signed = cap.feasible(prices, movement, valid, truth, radius=np.inf, signed=True)
    stripped_positive = cap.feasible(changed, movement, valid, truth, radius=np.inf)
    require(np.all(~positive | signed), "ordering of signed bounds")
    measures = dict(
        improves=step > 0,
        degrades=step < 0,
        unchanged=step == 0,
        beats_leader=step > deficit,
        loses_to_another=(step > 0) & ~positive,
        positive=positive,
        signed=signed,
        price_wins_lead=lit > deficit,
        price_helps=lit > 0,
        stripped=truth == stripped,
        stripped_positive=stripped_positive,
        zero_to_one=cap.feasible(prices, movement, valid, truth),
    )
    groups = dict(
        all=wrong,
        different=wrong & ~same_formula,
        same=wrong & same_formula,
        binary_tied=wrong & flags["prefix"],
        prefix_split=wrong & same_formula & ~flags["prefix"],
        broader_split=wrong & flags["prefix"] & ~flags["broad"],
        chemical_split=wrong & flags["broad"] & ~flags["joint"],
        context_split=wrong & flags["joint"] & ~flags["context"],
        opportunity_split=wrong & flags["context"] & ~flags["inventory"],
        unresolved=wrong & flags["inventory"],
        same_measured_split=wrong & same_formula & ~flags["joint"],
        same_all_split=wrong & same_formula & ~flags["inventory"],
        prior_overturned=wrong & same_formula & (lit > deficit),
        risk_even_without_price=wrong & same_formula & (lit <= deficit),
    )
    results = {}
    for name, m in groups.items():
        helpful = m & (step > 0)
        results[name] = dict(
            n=int(m.sum()),
            **{k: int((f & m).sum()) for k, f in measures.items()},
            margin=quantiles(deficit[m]),
            favorable_step=quantiles(step[helpful]),
            required_scale=quantiles(deficit[helpful] / step[helpful]),
            components={k: quantiles(z[m]) for k, z in components.items()},
        )
    return results


def describe(x, aliases, terms):
    i = np.flatnonzero(x.keep)
    row = np.arange(len(i))
    p = x.base[i]
    valid = x.menu.sid[i] >= 0
    truth = x.target[i]
    labels = x.menu.groups[i]
    same = valid & (labels == labels[row, truth, None])
    lead = np.where(valid, p, -np.inf).argmax(axis=1)
    pieces = {name: values[i] for name, values in terms.items()}

    def weighted(v):
        out = np.zeros_like(x.keep, np.float64)
        out[i] = v
        return cap.mean(x, out)

    summary = {}
    flags = {}
    for level, alias in aliases.items():
        subset = alias[i]
        require(not (subset & ~same).any() and not alias[~x.keep].any(), "crossed answer group")
        report, views = ambiguity(p, pieces["public"], truth, subset, lead)
        summary[level] = {**report, **{k: weighted(v) for k, v in views.items()}}
        flags[level] = subset[row, lead]
    return dict(
        classes=summary,
        conditional=weighted(conditional(p, valid, same)),
        conditional_stripped=weighted(conditional(p - pieces["public"], valid, same)),
        errors=errors(p, pieces, x.effects["paired"][i], truth, valid, same, lead, flags),
    )


def assess(role):
    receipt = cap.ROOT / (role + "_supplement.json")
    require(role in PINS and sha(receipt) == PINS[role], "unconfirmed earlier result")
    check = json.loads(receipt.read_bytes())
    require(check["code"] == sha(cap.__file__) and check["grade"] == cap.ORIGINAL[role], "changed inputs")
    x = cap.inputs(role)
    terms = cap.decompose(x)
    issue = cap.locked.issue
    v, two, inc, t, b = issue.density.roots(role)
    require(
        np.array_equal(v.source.sid[v.source.index], x.menu.sid)
        and np.array_equal(v.source.groups, x.menu.groups)
        and np.array_equal(issue.anchor(role, v.source), x.base),
        "different physical comparator",
    )
    aliases, trace = chemistry.evidence(v, two, inc, t, b, x.classes, x.target)
    report = describe(x, aliases, terms)
    require(
        report["errors"]["all"]["n"] == check["scalar"]["all"]["errors"]
        and report["errors"]["same"]["n"] == check["scalar"]["same"]["errors"]
        and report["errors"]["binary_tied"]["n"] == check["scalar"]["tied"]["errors"]
        and check["finite"]["best_formula_slot"] - 1e-10
        <= report["conditional"]
        <= check["finite"]["retained"] + 1e-10
        and check["stripped"]["best_formula_slot"] - 1e-10
        <= report["conditional_stripped"]
        <= check["stripped"]["retained"] + 1e-10
        and trace["comparisons"] == report["classes"]["prefix"]["pairs"],
        "lost frozen comparison",
    )
    return dict(
        earlier=PINS[role],
        scope_role=role,
        code=sha(__file__),
        signatures=sha(chemistry.__file__),
        trace=trace,
        **report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=PINS)
    role = parser.parse_args().role
    dest = cap.ROOT / (role + "_ceilings.json")
    require(not dest.exists(), "supplement already issued")
    with usage.Scope() as scope:
        report = assess(role)
    report.update(**cap.locked.issue.density.BOUND, process=usage.process(), scope=scope.report())
    with dest.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(role, sha(dest), report["classes"], report["trace"], report["process"], report["scope"])
