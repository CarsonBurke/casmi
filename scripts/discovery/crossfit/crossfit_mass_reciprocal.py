"""Resolve repeated negative contact into common and spectrum-dependent preferences."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import catalogue_replay, crossfit_mass_bank, isomer_exchange, rel_bank
from scripts.discovery import crossfit_mass_grade as grade
from scripts.discovery import crossfit_mass_issue as issue
from scripts.discovery.refit_model_data import digest, require

ISSUED = "96bd89e5e31e525a67564d30592d64c59341a70dcc69629a6a760be0c9f31348"
FIT = "d8ced466e6f18d998d482e03f2d1328ae61223e7aa4333bd22c79d0de06d3369"
GRADE = "4ea6ed2427c8ec10537b4f00a8f774d12e52d9571320cee40b00fcddab2d5ea0"
MEASURES = ("a", "b", "common", "discrimination", "prefer_i_on_i", "prefer_i_on_j", "assignment", "both")


def pairs(group, exposed, control):
    """Cartesian product of the two disjoint states inside each formula."""
    require(not (exposed & control).any(), "overlapping contact states")
    i, j = np.flatnonzero(exposed), np.flatnonzero(control)
    j = j[np.argsort(group[j], kind="stable")]
    lo = np.searchsorted(group[j], group[i])
    count = np.searchsorted(group[j], group[i], side="right") - lo
    a = np.repeat(i, count)
    b = j[np.arange(len(a)) + np.repeat(lo - count.cumsum() + count, count)]
    require(np.array_equal(group[a], group[b]), "cross-formula pair")
    return a, b


def measures(a, b):
    """Both margins face the contacted answer, including on the other query."""
    return np.stack(
        (
            a,
            b,
            (a + b) / 2,
            (a - b) / 2,
            (a > 0) + 0.5 * (a == 0),
            (b > 0) + 0.5 * (b == 0),
            isomer_exchange.credit(a, -b),
            (a > 0) & (b < 0),
        ),
        axis=-1,
    )


def collapse(i, values):
    """Weight contacted answers equally, averaging over all their peers."""
    require(len(i) == len(values) and np.all(np.diff(i) >= 0), "disordered answers")
    owners, first, counts = np.unique(i, return_index=True, return_counts=True)
    return owners, np.add.reduceat(values, first, axis=0) / counts[:, None, None]


def summary(c, i, j, values, names):
    owners, means = collapse(i, values)
    groups = np.unique(c.bank.group[owners])
    # An observation can bridge compositions through its family, including
    # spectra used only in the third-query estimate.
    contexts = np.isin(c.bank.group, groups)
    _, family = np.unique(c.family[contexts], return_inverse=True)
    edges = np.column_stack((family, c.bank.group[contexts] + len(family)))
    components = isomer_exchange.component_labels(edges)
    assignment = components[np.searchsorted(np.flatnonzero(contexts), owners)]
    count = np.unique(assignment, return_counts=True)[1]
    require(
        len(count) >= 2 and np.isfinite(means).all() and means.shape == (len(owners), 4, len(names)),
        "invalid paired support",
    )
    delta = means[:, 1:] - means[:, :1]
    _, bands = grade.lab.intervals(assignment, delta)
    return dict(
        formulas=len(groups),
        exposed=len(owners),
        controls=len(np.unique(j)),
        pairs=len(i),
        contexts=int(contexts.sum()),
        components=len(count),
        effective=float(len(owners) ** 2 / (count @ count)),
        largest=float(count.max() / len(owners)),
        metrics=names,
        average=means.mean(0).tolist(),
        delta=delta.mean(0).tolist(),
        bands=bands.tolist(),
    )


def score(c, prices, cells):
    # All comparisons share one gather and one third-query pass per tape row.
    i, j = (np.concatenate(parts) for parts in zip(*cells.values(), strict=True))
    slots = tuple(isomer_exchange.slots(c, x, y) for x, y in ((i, i), (i, j), (j, i), (j, j)))
    require((c.answers[i] != c.answers[j]).all(), "duplicate answer")
    values = np.empty((len(i), len(prices), len(MEASURES)))
    third = np.empty(values.shape[:2])
    for k, row in enumerate(prices):
        aa, ab, ba, bb = (row[x].astype(float) for x in slots)
        values[:, k] = measures(aa - ab, ba - bb)
        third[:, k] = isomer_exchange.donor_preference(c, row, i, j)
        issue.kernel.stream.release_pages(prices)
    supported = np.bincount(c.bank.group)[c.bank.group[i]] > 2
    require(
        np.array_equal(np.isfinite(third), np.broadcast_to(supported[:, None], third.shape)), "third context"
    )
    output = {}
    start = 0
    for name, (left, right) in cells.items():
        take = slice(start, start + len(left))
        main = summary(c, left, right, values[take], MEASURES)
        keep = supported[take]
        pair = values[take][keep, :, :4]
        direct = third[take][keep, :, None]
        other = np.concatenate((pair, direct, pair[:, :, 2:3] - direct), axis=-1)
        main["third"] = summary(c, left[keep], right[keep], other, (*MEASURES[:4], "third", "residual"))
        output[name] = main
        start += len(left)
    return output


def run():
    ref = issue.read_receipt(issue.ROOT / "grade/grade.json", GRADE)
    prices, proof = issue.tape(ISSUED, FIT)
    require(
        ref["evaluator"] == digest(grade.__file__)
        and ref["issued"] == ISSUED
        and ref["fit"] == FIT
        and ref["binding"] == proof
        and ref["answers"] == catalogue_replay.ANSWER_SHA
        and tuple(ref["arms"][1:]) == issue.NAMES
        and ref["bootstrap"] == grade.lab.judge.DRAWS == 4096
        and digest(isomer_exchange.__file__) == grade.lab.EXCHANGE_SCRIPT,
        "untrusted exposed release",
    )
    bank, layout = catalogue_replay.open_bank(proof["catalogue"])
    answers, _, family = catalogue_replay.receiver(bank)
    c = SimpleNamespace(bank=bank, layout=layout, answers=answers, family=family)
    native, _ = rel_bank.open_bank()
    slot = grade.compact(native, rel_bank.sids(bank, answers))
    uniform, head, prefix = grade.proposal_contacts(crossfit_mass_bank.read(proof["bank"]), slot)
    contact = ref["contact"]
    require(
        (answers < 0).sum() == 446
        and not ((prefix | head | uniform) & (answers < 0)).any()
        and not (head & ~prefix).any()
        and all(
            int(mask.sum()) == contact["cells"][k]["owners"]
            for k, mask in (("uniform", uniform), ("head", head), ("prefix", prefix))
        ),
        "changed exposure",
    )
    valid = answers >= 0
    cells = {
        name: pairs(bank.group, use & kind, use & ~kind)
        for name, use, kind in (
            ("outside_uniform", valid & ~uniform, head),
            ("all", valid, head),
            ("within_uniform", valid & uniform, head),
            ("ranks9_31", valid & ~uniform & ~head, prefix),
        )
    }
    results = score(c, prices, cells)
    for name, entry in contact["matched"].items():
        got = results[name]
        require(
            got["formulas"] == entry["groups"]
            and got["exposed"] == entry["exposed"]
            and got["controls"] + got["exposed"] == entry["owners"],
            "changed within-composition population",
        )
    print(json.dumps(dict(arms=issue.NAMES, cells=results), allow_nan=False))


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run()
    print(usage.process(), scope.report())
