"""Density interaction and pooled descriptive changes for the peak replication."""

from __future__ import annotations

import numpy as np

from casmi.metric import grouped_rr
from scripts.v33 import peak_response_report as grade


def _point_and_intervals(point, draws):
    return dict(
        delta=float(point),
        ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
        family95=np.quantile(draws, [0.025 / 3, 1 - 0.025 / 3]).tolist(),
    )


def density(arms, formulas, high):
    """Common cluster weights for high and low strata, including shared formulas."""
    high = np.asarray(high, bool)
    if high.all() or not high.any():
        raise ValueError("Expected both observation strata")
    weights = grade._cluster_weights(formulas)
    x = arms[:, 3] - arms[:, 0]
    wh, wl = weights[:, high], weights[:, ~high]
    nh, nl = wh.sum(1), wl.sum(1)
    valid = (nh > 0) & (nl > 0)
    hi = x[high].mean()
    hi_boot = (wh[valid] @ x[high]) / nh[valid]
    lo_boot = (wl[valid] @ x[~high]) / nl[valid]
    result = dict(
        all=_point_and_intervals(x.mean(), weights @ x / weights.sum(1)),
        dense=_point_and_intervals(hi, hi_boot),
        dense_minus_partial=_point_and_intervals(hi - x[~high].mean(), hi_boot - lo_boot),
    )
    result["dense_supported"] = bool(result["dense"]["family95"][0] > 0)
    result["specificity_supported"] = bool(result["dense_minus_partial"]["family95"][0] > 0)
    out = {}
    for group, mask in (("dense", high), ("partial", ~high)):
        means = arms[mask].mean(axis=0)
        counts = weights[:, mask].sum(1)
        boot = (weights[:, mask] @ arms[mask])[counts > 0] / counts[counts > 0, None]
        out[group] = dict(
            n=int(mask.sum()),
            mrr=dict(zip(grade.ARMS, means.tolist(), strict=True)),
            contrasts={
                name: dict(delta=float(means @ c), ci95=np.quantile(boot @ c, [0.025, 0.975]).tolist())
                for name, c in grade.CONTRASTS.items()
            },
        )
    return result, out


def pool(prior, new, unchanged):
    """Pool disjoint owner means only. The first read retained no owner-level labels or scores."""
    if prior["n"] <= 0 or new["n"] <= 0 or unchanged < 0:
        raise ValueError("Invalid roster sizes")
    m, n = prior["n"], new["n"]

    def weighted(a, b):
        return (m * a + n * b) / (m + n)

    arms = {}
    for name in grade.ARMS:
        arms[name] = {}
        for head in grade.HEADS:
            x, y = prior["arms"][name][head], new["arms"][name][head]
            arms[name][head] = {k: weighted(x[k], y[k]) for k in x}
    combined, overall = {}, {}
    for name in grade.CONTRASTS:
        combined[name] = {}
        overall[name] = {}
        for head in grade.HEADS:
            x, y = prior["contrasts"][name][head], new["contrasts"][name][head]
            delta = weighted(x["delta"], y["delta"])
            combined[name][head] = delta
            overall[name][head] = delta * (m + n) / (m + n + unchanged)
    strata = {}
    for name in ("saturated", "partial"):
        x, y = prior["total_first_minus_fixed"][name], new["total_first_minus_fixed"][name]
        count = x["n"] + y["n"]
        strata[name] = dict(n=count, delta=(x["delta"] * x["n"] + y["delta"] * y["n"]) / count)
    return dict(
        affected=m + n,
        full=m + n + unchanged,
        unchanged=unchanged,
        affected_arms=arms,
        affected_changes=combined,
        full_changes=overall,
        affected_group_total_first_minus_fixed=strata,
    )


def summarize(results, grading, prior, unchanged):
    # Original grader enforces direct-call parity, metric-key uniqueness and complete scoring.
    new = grade.summarize(results, grading)
    formulas, keys, truth = zip(*grading, strict=True)
    starts = np.cumsum([0] + list(map(len, keys[:-1])))
    keys = np.concatenate(keys)
    truth = np.concatenate(truth)
    total = np.column_stack(
        [
            np.nan_to_num(
                grouped_rr(starts, truth, np.concatenate([out[arm][0] for out, _, _ in results]), keys=keys),
                nan=0.0,
            )
            for arm in grade.ARMS
        ]
    )
    np.testing.assert_allclose(
        total.mean(0), [new["arms"][a]["total"]["mrr"] for a in grade.ARMS], atol=1e-12, rtol=0
    )
    primary, strata = density(total, formulas, [s["saturated"] for _, _, s in results])
    return dict(
        replication=new, primary=primary, full_by_density=strata, descriptive=pool(prior, new, unchanged)
    )
