"""Canonical ranking and paired, whole-component bootstrap for compact-only comparisons."""

from functools import lru_cache

import numpy as np

from casmi import metric


def metrics(logits, correct, same_formula, keys=None):
    """Expected RR with one representative per key. The paid read keeps every position."""
    scores = np.asarray(logits, float)
    truth = np.asarray(correct)
    formula = np.asarray(same_formula)
    if (
        scores.ndim != 1
        or truth.shape != scores.shape
        or formula.shape != scores.shape
        or scores.size
        and (truth.dtype != bool or formula.dtype != bool)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("unaligned scores or flags")
    truth, formula = truth.astype(bool), formula.astype(bool)
    if keys is not None:
        k = np.asarray(keys, object)
        if k.shape != scores.shape or any(
            key is not None and (not isinstance(key, str) or not key.strip()) for key in k
        ):
            raise ValueError("misaligned or missing key")
        aliases = set(k[truth]) - {None}
        if aliases:
            truth |= np.array([key in aliases for key in k])
    else:
        k = None
    result = dict(
        rr=0.0,
        hit=0.0,
        reachable=bool(truth.any()),
        formula_reach=bool(formula.any()),
        formula_hit=False,
        within_rr=0.0,
        paid_rr=0.0,
    )
    if not scores.size:
        return result
    start = np.array([0])
    order = np.argsort(-scores, kind="stable")
    rep = order if k is None else order[metric.key_representatives(start, k, scores)[order]]
    result["formula_hit"] = bool(formula[rep[: metric.MAX_RANK]].any())
    if not truth.any():
        return result
    hit = np.flatnonzero(truth[order[: metric.MAX_RANK]])
    if hit.size:
        result["paid_rr"] = float(1 / (1 + hit[0]))
    _, better, tied, _ = metric.key_counts(start, truth, scores, None if k is None else lambda idx: k[idx])
    result["hit"] = float(np.clip((metric.MAX_RANK - better[0]) / (tied[0] + 1), 0, 1))
    result["rr"] = float(metric.expected_rr(better, tied)[0])
    if (truth & formula).any():
        result["within_rr"] = float(
            metric.grouped_rr(start, truth[formula], scores[formula], None if k is None else k[formula])[0]
        )
    return result


@lru_cache(maxsize=5)
def _draws(k):
    return np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=4096).astype(float)


def paired(delta, family):
    """Resample whole families and retain owner weighting within each draw."""
    delta = np.asarray(delta, float)
    family = np.asarray(family)
    if (
        delta.ndim != 1
        or family.shape != delta.shape
        or not delta.size
        or not np.isfinite(delta).all()
        or family.dtype.kind not in "iu"
    ):
        raise ValueError("invalid family-paired input")
    labels, ix = np.unique(family, return_inverse=True)
    draws = _draws(len(labels))
    means = (draws @ np.bincount(ix, weights=delta)) / (draws @ np.bincount(ix))
    return dict(
        n=len(delta),
        families=len(labels),
        mean=float(delta.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )
