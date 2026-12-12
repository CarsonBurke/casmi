"""Grade already issued peak-allocation interventions. Never called by the physical model."""

from __future__ import annotations

from collections import Counter

import numpy as np

from casmi.metric import grouped_rr, place

HEADS = ("total", "physical", "cleared")
ARMS = ("fixed", "expanded", "drop", "first")
CONTRASTS = {
    "first-fixed": (-1, 0, 0, 1),
    "expanded-fixed": (-1, 1, 0, 0),
    "drop-fixed": (-1, 0, 1, 0),
    "first-drop": (0, 0, -1, 1),
    "first-expanded": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
}


def grade(scores, keys, truth):
    """Expected RR at 25, tie-aware top-one credit and truth-minus-best-rival margin."""
    truth = np.asarray(truth, dtype=bool)
    k = len(keys)
    if (
        len(set(keys)) != k
        or not all(keys)
        or truth.shape != (k,)
        or truth.sum() > 1
        or scores.shape != (3, k)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need complete finite scores on a unique set of metric keys")
    if not truth.any():
        return np.zeros((3, 3))
    rr = grouped_rr(np.arange(3) * k, np.tile(truth, 3), scores.ravel(), keys=np.tile(keys, 3))
    st = scores[:, truth]
    better, tied = place(scores, st)
    top = (better.sum(1) == 0) / tied.sum(1)
    margin = (st[:, 0] - scores[:, ~truth].max(1)) if k > 1 else np.zeros(3)
    return np.stack((rr, top, margin), axis=-1)


def _cluster_weights(formulas):
    labels, index = np.unique(formulas, return_inverse=True)
    n = len(labels)
    draws = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=4096)
    return draws[:, index]


def _describe(delta, weights):
    rr, top, margin = delta.T
    boot = (weights @ rr) / weights.sum(axis=1)
    return dict(
        delta=float(rr.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        wins=int((rr > 0).sum()),
        losses=int((rr < 0).sum()),
        gain=float(rr.clip(min=0).mean()),
        loss=float((-rr).clip(min=0).mean()),
        top_gain=int((top > 0).sum()),
        top_loss=int((top < 0).sum()),
        delta_top1=float(top.mean()),
        delta_margin=float(margin.mean()),
    )


def summarize(results, grading):
    """Share paired formula resamples across every arm, head and subgroup."""
    if not results:
        raise ValueError("No scored cases")
    outcomes = []
    formulas = []
    checks = 0
    max_score_abs = 0.0
    totals = Counter()
    for (issued, direct, stats), (formula, keys, truth) in zip(results, grading, strict=True):
        if set(issued) != set(ARMS) or (direct and set(direct) != {"fixed", "drop", "first"}):
            raise ValueError("Missing treatment or incomplete direct verification")
        row = np.stack([grade(issued[a], keys, truth) for a in ARMS])
        if direct:
            for name, reference in direct.items():
                compared = grade(reference, keys, truth)
                if not np.array_equal(row[ARMS.index(name), :, :2], compared[:, :2]):
                    raise ValueError(f"Direct rank mismatch for {name}")
                max_score_abs = max(max_score_abs, float(np.abs(reference - issued[name]).max()))
                checks += 1
        formulas.append(formula)
        totals.update(stats)
        outcomes.append(row)
    y = np.asarray(outcomes)
    weights = _cluster_weights(formulas)
    arms = {
        a: {
            h: dict(zip(("mrr", "top1", "margin"), y[:, i, j].mean(0).tolist(), strict=True))
            for j, h in enumerate(HEADS)
        }
        for i, a in enumerate(ARMS)
    }
    comparisons = {}
    for label, coefs in CONTRASTS.items():
        change = np.einsum("i,niht->nht", coefs, y)
        comparisons[label] = {h: _describe(change[:, j], weights) for j, h in enumerate(HEADS)}
    saturated = np.array([s["saturated"] for _, _, s in results], bool)
    groups = {}
    for name, mask in (("partial", ~saturated), ("saturated", saturated)):
        if not mask.any():
            continue
        w = weights[:, mask]
        w = w[w.sum(1) > 0]
        primary = y[mask, 3, 0] - y[mask, 0, 0]
        groups[name] = dict(
            n=int(mask.sum()),
            formulas=len(set(np.array(formulas)[mask])),
            absolute_move=float(np.abs(primary[:, 0]).mean()),
            **_describe(primary, w),
        )
    return dict(
        n=len(y),
        formulas=len(set(formulas)),
        direct_checks=checks,
        max_score_abs=max_score_abs,
        mechanism=dict(totals),
        arms=arms,
        contrasts=comparisons,
        total_first_minus_fixed=groups,
    )
