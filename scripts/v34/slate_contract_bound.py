"""Answer-free upper bounds on rank sensitivity to post-issue rival deletion on fixed Direct slates."""

from __future__ import annotations

import json

import numpy as np

from casmi.metric import expected_rr, place
from casmi.usage import Scope, process
from scripts.v34 import slate_contract as checks
from scripts.v34 import slate_contract_audit as audit
from scripts.v34 import slate_contract_exposure as exposure

MAX_WEIGHT = max(0.85 / 607, 0.15 / 238)


def _destinations(base, positions, proposal, rr):
    """Give each candidate its interval over any unresolved key tie."""
    x = proposal[positions]
    d = base[positions]
    order = np.lexsort((-d, -x))
    start = np.r_[0, 1 + np.flatnonzero((np.diff(x[order]) != 0) | (np.diff(d[order]) != 0))]
    count = np.diff(np.r_[start, len(order)])
    values = rr[positions[np.argsort(-d)]]
    bounds = np.empty((2, len(order)))
    bounds[:, order] = np.repeat(
        [np.minimum.reduceat(values, start), np.maximum.reduceat(values, start)], count, axis=1
    )
    return bounds


def worst_case(base, eligible, before, after, formula=None):
    """Maximum for any hypothetical true slot with all incumbent keys present, including fixed rivals."""
    above, tied = place(base[None, :], base[:, None])
    rr = expected_rr(above.sum(1), tied.sum(1) - 1)
    selected = np.flatnonzero(eligible)
    groups = [selected]
    if formula is not None:
        labels = formula[selected]
        groups = [selected[labels == k] for k in np.unique(labels)]
    maximum = 0.0
    for pos in groups:
        if len(pos) < 2:
            continue
        low, high = _destinations(base, pos, before, rr)
        alt_low, alt_high = _destinations(base, pos, after, rr)
        maximum = max(maximum, float(np.maximum(high - alt_low, alt_high - low).max()))
    return maximum


def bounds(data, prior, retained, release):
    checks.require(release in (audit.ORIGINAL, audit.CORRECTED), "unregistered release")

    def read(name, pin):
        path = audit.SLATE / (name + release.suffix)
        meta = audit._manifest(path, pin)
        return audit._bundle(path / "scores.npz", meta["predictions"]), meta

    model, meta = read("model", release.model)
    pool, _ = read("combined", release.combined)
    edges = audit._npy(audit.SLATE / ("model" + release.suffix), meta, "edges")
    vertex = exposure._vertices(data, retained)
    variants = exposure.restricted_variants(data, prior, model, edges, pool["pool"], retained, vertex)
    starts = np.r_[data["start"], len(retained)]
    owners = np.flatnonzero(np.logical_or.reduceat(retained, data["start"]))
    checks.require(len(owners) == 132, "partial owner roster")
    results = {}
    for name, (before, after) in variants.items():
        for same in (False, True):
            values = []
            for i in owners:
                s = slice(starts[i], starts[i + 1])
                values.append(
                    worst_case(
                        prior["direct"][s],
                        retained[s],
                        before[s],
                        after[s],
                        data["formula_id"][s] if same else None,
                    )
                )
            results[name + ("/same_formula" if same else "/all")] = dict(
                owners=int(np.count_nonzero(values)), largest=max(values), weighted=MAX_WEIGHT * sum(values)
            )
    return dict(model=release.model, combined=release.combined, bounds=results)


if __name__ == "__main__":
    with Scope() as scope:
        data, priors = audit._inputs()
        _, use = exposure.strict_masks(data)
        use &= ~np.logical_and.reduceat(use, data["start"])[data["owner"]]
        report = dict(
            projection=audit.PROJECTION,
            prior=audit.PRIOR,
            ancestry=exposure.ANCESTRY,
            max_weight=MAX_WEIGHT,
            allow_promotion=False,
            original=bounds(data, priors, use, audit.ORIGINAL),
            corrected=bounds(data, priors, use, audit.CORRECTED),
        )
    report.update(usage=process(), scope=scope.report())
    audit.OUTPUT.mkdir(exist_ok=True)
    with (audit.OUTPUT / "bounds.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(json.dumps(report))
