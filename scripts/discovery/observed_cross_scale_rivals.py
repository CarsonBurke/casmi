"""Check whether prior-selected and all-pairs preferences agree with old-model rival selection."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_cross_scale as issue
from scripts.discovery import observed_cross_scale_grade as first
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_transfer_grade as ladder
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

CONTROLS = {
    "history": "8f82f54d7f6459db90ad97311d2b9cfdfa1feef38b66c426cdea14f31e079fba",
    "prospective": "3fbd9d0433b66dd1b4a41723cac931b98cfd8fa4ce52e92a845fb6e6118a561a",
}


def exposures(span, hit, truth):
    """Build an exhaustive equal-owner comparison to each legal alternative."""
    keep = span.length[span.index[truth]] > 1
    owner = hit[keep]
    correct = truth[keep]
    active = span.index[correct]
    require(
        len(correct) > 0 and np.all(np.diff(active) > 0),
        "unordered or empty contrast",
    )
    mask = np.zeros(len(span.starts), dtype=bool)
    mask[active] = True
    accepted = mask[span.index]
    accepted[correct] = False
    other = np.flatnonzero(accepted)
    count = span.length[active] - 1
    index = issue.Segments.make(np.r_[0, count.cumsum()[:-1]], len(other))
    answer = correct[index.index]
    require(
        len(other) == count.sum() and np.array_equal(span.index[answer], span.index[other]),
        "mismatched pair",
    )
    return SimpleNamespace(index=index, owner=owner, answer=answer, other=other)


def best(q, scores):
    """One strongest rival, in stable original geometric order on ties."""
    values = scores[q.other]
    peak = np.maximum.reduceat(values, q.index.starts)
    return np.minimum.reduceat(
        np.where(values == peak[q.index.index], np.arange(len(values)), len(values)), q.index.starts
    )


def select(span, q, prior, old, new):
    def logp(x):
        return x - span.total(x)[span.index]

    symmetric = np.maximum(logp(old), logp(new))
    return dict(
        all=None,
        prior=best(q, prior),
        reverse=best(q, new),
        symmetric=best(q, symmetric),
        original=best(q, old),
    )


def preference(gap):
    return 0.5 + 0.5 * ((gap > first.TOL).astype(float) - (gap < -first.TOL))


def effects(q, selectors, values):
    """All rivals average to one vote per eligible owner, whatever the count."""
    result = {}
    for key, (old, new) in values.items():
        a = old[q.answer] - old[q.other]
        b = new[q.answer] - new[q.other]
        stats = np.column_stack(
            (
                preference(a),
                preference(b),
                (a < -first.TOL) & (b > first.TOL),
                (a > first.TOL) & (b < -first.TOL),
            )
        )
        for policy, take in selectors.items():
            selected = (
                stats[take]
                if take is not None
                else (np.add.reduceat(stats, q.index.starts, axis=0) / q.index.length[:, None])
            )
            result[key, policy] = selected
    return result


def pairings(menu, old, new, target):
    g = issue.Geometry(menu.groups, menu.scores)
    hit = np.flatnonzero(target < menu.sid.shape[1])
    require((menu.sid[hit, target[hit]] >= 0).all(), "padded answer")
    yes = g.recover(np.arange(len(g.base)))[hit, target[hit]].astype(np.int64)
    offer = g.structure.index[yes]
    a, b = old[g.cells], new[g.cells]
    x, y = g.structure.total(a), g.structure.total(b)
    output = {}
    for name, spans, index, base, left, right in (
        ("formula", g.formula, offer, g.mass, x, y),
        ("structure", g.structure, yes, g.base, a, b),
    ):
        q = exposures(spans, hit, index)
        selectors = select(spans, q, base, left, right)
        signals = dict(physical=(left - base, right - base), posterior=(left, right))
        if name == "formula":
            # Uniform starting weights on structures within a composition.
            def equal(score):
                return g.structure.total(score - g.base) - np.log(g.structure.length)

            signals["uniform"] = (equal(a), equal(b))
        output[name] = q, effects(q, selectors, signals)
    return output


def summarize(table, keep):
    report = {}
    for (signal, selection), values in table.items():
        before, after, won, lost = values[keep].mean(0)
        report.setdefault(signal, {})[selection] = dict(
            old=float(before),
            new=float(after),
            delta=float(after - before),
            won=float(won),
            lost=float(lost),
        )
    return report


def report(menu, labels, scores, old, previous):
    slot = ladder.target_slots(menu, labels)
    comparisons = pairings(menu, scores[old], scores["cross"], slot)
    result = {}
    for term, (q, table) in comparisons.items():
        original = table["physical", "original"]
        control = previous["details"]["all"]["rivals"][old][term]
        require(
            len(q.owner) == control["all"]["count"]
            and original[:, 2].sum() == control["positive"]["count"]
            and original[:, 3].sum() == control["negative"]["count"],
            "changed original comparator",
        )
        endpoints = [(a, b) for a, b in table if b != "original"]
        shifts = np.column_stack([table[key][:, 1] - table[key][:, 0] for key in endpoints])
        ci, limits = round_grade.intervals(labels.family[q.owner], shifts[..., None], draws=8192)
        details = {}
        for name, use in labels.cells.items():
            keep = use[q.owner]
            if keep.any():
                details[name] = dict(
                    count=int(keep.sum()),
                    pairs=int(q.index.length[keep].sum()),
                    scores=summarize(table, keep),
                )
        for j, (a, b) in enumerate(endpoints):
            details["all"]["scores"][a][b].update(
                ci95=ci[j, 0].tolist(),
                simultaneous95=limits[j, 0].tolist(),
            )
        result[term] = details
    return result


def assess(role):
    require(role in CONTROLS, "unsupported role")
    both, locked = issue.load(first.PIN)
    menu, scores = both[role]
    del both
    path = issue.ROOT / f"{role}_grade.json"
    require(data.digest(path) == CONTROLS[role], "wrong comparator")
    previous = json.loads(path.read_bytes())
    bank, layout, z, original = rank.open_all(role, *judge.closure()[role])
    del z
    require(data.sha(bank.ids) == locked["reports"][role]["owners"], "wrong roster")
    labels = judge.labels(bank, layout, original)
    del bank, layout, original
    require(
        previous["issue"] == first.PIN
        and data.sha(labels.family) == previous["families"]
        and data.sha(labels.truth_key) == previous["truth"],
        "different outcome metadata",
    )
    return dict(
        role=role,
        issue=first.PIN,
        reference=CONTROLS[role],
        grader=data.digest(__file__),
        helpers={m.__name__: data.digest(m.__file__) for m in (first, issue, ladder, round_grade)},
        tolerance=first.TOL,
        draws=8192,
        results={k: report(menu, labels, scores, k, previous) for k in issue.OLD},
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(CONTROLS))
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = assess(args.role)
    result.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / f"{args.role}_rivals.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("graded", data.digest(path), result["usage"], result["scope"])
    for k in issue.OLD:
        print(k, result["results"][k]["formula"]["all"]["scores"]["physical"])
