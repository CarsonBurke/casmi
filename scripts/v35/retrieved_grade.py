"""Paired internal evaluation of fixed out-of-fold TRAIN predictions.

The caller authenticates training roles, canonical key uniqueness, exclusions
and held-component fits. The evaluator consumes only arrays on that same axis.
No empty or missed question leaves the unconditional means.
"""

from __future__ import annotations

import numpy as np

from casmi.eval.replay import require
from casmi.metric import MAX_RANK, expected_rr, place

ARMS = ("uniform", "source", "retrieval", "full")
PAIRS = (("full", "source"), ("retrieval", "source"), ("full", "retrieval"))
METRICS = ("rr25", "top1", "top25", "joint_nll", "outside_nll", "outside_brier", "conditional_nll")
MIN_COMPONENTS = 20


def _measure(start, target, owner, score, outside):
    """Rank candidates only. Outside is the binary log odds of missing the slate."""
    nonempty = np.diff(start) > 0
    present = target >= 0
    n = len(target)
    x, z = np.asarray(score, dtype=float), np.asarray(outside, dtype=float)
    require(x.shape == owner.shape and np.isfinite(x).all(), "invalid candidate scores")
    require(
        z.shape == (n,) and (np.isfinite(z) | (~nonempty & np.isposinf(z))).all(),
        "invalid outside logits",
    )
    z = np.where(nonempty, z, np.inf)
    outside_nll = np.logaddexp(0.0, np.where(present, z, -z))
    probability = np.exp(-np.logaddexp(0.0, -z))
    rr, top, hit, conditional = np.zeros((4, n))
    if present.any():
        actual = np.full(n, -np.inf)
        actual[present] = x[start[:-1][present] + target[present]]
        above, equal = place(x, actual[owner])
        better = np.bincount(owner[above], minlength=n)[present]
        tied = np.bincount(owner[equal], minlength=n)[present]
        require((tied > 0).all(), "missing target from tie group")
        rr[present] = expected_rr(better, tied - 1)
        top[present] = (better == 0) / tied
        hit[present] = np.minimum(tied, np.maximum(0, MAX_RANK - better)) / tied

        # Keep only nonempty starts for reduceat. Empty starts can repeat,
        # including the terminal offset, and must never borrow the next slot.
        peak = np.zeros(n)
        active = start[:-1][nonempty]
        peak[nonempty] = np.maximum.reduceat(x, active)
        mass = np.zeros(n)
        mass[nonempty] = np.add.reduceat(np.exp(x - peak[owner]), active)
        conditional[present] = (peak[present] - actual[present]) + np.log(mass[present])

    metrics = np.column_stack(
        [rr, top, hit, outside_nll + conditional, outside_nll, (probability - ~present) ** 2, conditional]
    )
    require(np.isfinite(metrics).all(), "nonfinite loss")
    return metrics, probability


def _calibration(probability, missing):
    """Fixed deciles of predicted probability, including p=1 in the last bin."""
    bucket = np.minimum(9, (10 * probability).astype(int))
    size = np.bincount(bucket, minlength=10)
    predicted = np.bincount(bucket, weights=probability, minlength=10)
    observed = np.bincount(bucket, weights=missing, minlength=10)
    return dict(
        mean_prediction=float(probability.mean()) if len(bucket) else None,
        prevalence=float(missing.mean()) if len(bucket) else None,
        ece10=float(abs(predicted - observed).sum() / len(bucket)) if len(bucket) else None,
        counts=size.tolist(),
        predicted_sum=predicted.tolist(),
        missing=observed.astype(int).tolist(),
    )


def _means(sums, counts):
    return {
        k: float(value / count) if count else None
        for k, value, count in zip(METRICS, sums, counts, strict=True)
    }


def _summary(width, present, components, measured, keep):
    n = int(keep.sum())
    hits = int(present[keep].sum())
    _, sizes = np.unique(components[keep], return_counts=True)
    support = dict(
        owners=n,
        slots=int(width[keep].sum()),
        components=len(sizes),
        largest_component=int(sizes.max(initial=0)),
        effective_components=n * n / float(sizes @ sizes) if n else None,
        empty=int((width[keep] == 0).sum()),
        singleton=int((width[keep] == 1).sum()),
        present=hits,
        missing=n - hits,
    )
    scores = {}
    for name, (values, p) in measured.items():
        row = _means(values[keep].sum(0), [n] * (len(METRICS) - 1) + [hits])
        row["calibration"] = _calibration(p[keep], ~present[keep])
        scores[name] = row
    return dict(support=support, scores=scores)


def _contrasts(components, present, measured, draws):
    """Resample whole components jointly and reweight each denominator per draw."""
    _, groups = np.unique(components, return_inverse=True)
    n = int(groups.max()) + 1
    pairs = PAIRS + (("full", "tied_within"),) if "tied_within" in measured else PAIRS
    # Columns end with the hit-only loss, then one denominator per population.
    diff = np.column_stack([measured[a][0] - measured[b][0] for a, b in pairs])
    grouped = np.zeros((n, diff.shape[1] + 2))
    np.add.at(grouped, groups, np.column_stack([diff, np.ones(len(groups)), present]))
    counts = np.array([len(groups)] * (len(METRICS) - 1) + [int(present.sum())])
    effect = diff.sum(0).reshape(len(pairs), len(METRICS))
    allowed = np.full(len(METRICS), n >= MIN_COMPONENTS)
    allowed[-1] = np.count_nonzero(grouped[:, -1]) >= MIN_COMPONENTS
    if allowed.any():
        samples = np.zeros((draws, len(pairs), len(METRICS)))
        rng = np.random.default_rng(20261211)
        for i in range(0, draws, 128):
            b = min(128, draws - i)
            pick = rng.integers(n, size=(b, n)) + n * np.arange(b)[:, None]
            totals = np.bincount(pick.ravel(), minlength=b * n).reshape(b, n) @ grouped
            changes = totals[:, :-2].reshape(b, len(pairs), len(METRICS))
            samples[i : i + b, :, :-1] = changes[:, :, :-1] / totals[:, -2, None, None]
            if allowed[-1]:
                require((totals[:, -1] > 0).all(), "empty conditional draw")
                samples[i : i + b, :, -1] = changes[:, :, -1] / totals[:, -1, None]
        ci = np.quantile(samples, [0.025, 0.975], axis=0)
    report = {}
    for j, (a, b) in enumerate(pairs):
        point = _means(effect[j], counts)
        report[f"{a} - {b}"] = {
            k: dict(delta=point[k], ci95=ci[:, j, m].tolist() if allowed[m] else None)
            for m, k in enumerate(METRICS)
        }
    return report


def grade(start, target, components, arms, *, full_width=None, full_present=None, masks=None, draws=4096):
    """Grade unique-key slates with n+1 offsets and local targets (-1 for outside).

    arms maps each named reader to (flat candidate logits, binary outside logits).
    The conditional loss denominator is the number of retained answers. All
    other metrics average over every question, including fixed empty slates.
    Larger ranking credits and smaller losses are better. Pointwise paired
    intervals condition on fixed predictions and require 20 components in the
    denominator. Optional slices are descriptive. Omit both prefilter arrays
    when the original support is unobserved.
    """
    start, target, components = map(np.asarray, (start, target, components))
    require(
        start.ndim == 1
        and start.dtype == np.int64
        and len(start) >= 2
        and start[0] == 0
        and (start[1:] >= start[:-1]).all(),
        "invalid slate offsets",
    )
    width = np.diff(start)
    require(
        target.dtype == np.int64
        and target.shape == width.shape
        and ((target >= -1) & (target < width)).all(),
        "invalid local target",
    )
    require(
        components.dtype == np.int64 and components.shape == width.shape and (components >= 0).all(),
        "invalid component ids",
    )
    require(set(arms) - {"tied_within"} == set(ARMS), "unexpected reader menu")
    require(all(np.shape(x) == (start[-1],) for x, _ in arms.values()), "invalid candidate scores")
    if "tied_within" in arms:
        require(np.array_equal(arms["full"][1], arms["tied_within"][1]), "changed tied outside logits")
    require(type(draws) is int and draws > 0, "invalid number of draws")
    present = target >= 0
    slices = {"nonempty": width > 0}
    require((full_width is None) == (full_present is None), "incomplete prefilter support")
    prefilter = None
    if full_width is not None:
        prior, had = np.asarray(full_width), np.asarray(full_present)
        require(
            prior.shape == had.shape == width.shape
            and prior.dtype == np.int64
            and had.dtype == bool
            and (prior >= width).all()
            and (~had | (prior > 0)).all()
            and (~present | had).all()
            and ((prior > width) | (present == had)).all(),
            "inconsistent prefilter support",
        )
        slices.update(complete=width == prior, filtered=width < prior)
        prefilter = dict(
            slots=int(prior.sum()),
            empty=int((prior == 0).sum()),
            present=int(had.sum()),
            missing=int((~had).sum()),
            lost_targets=int((had & ~present).sum()),
        )
    for name, mask in (masks or {}).items():
        use = np.asarray(mask)
        require(
            isinstance(name, str)
            and name
            and name not in {"nonempty", "complete", "filtered"}
            and use.shape == width.shape
            and use.dtype == bool,
            "invalid reporting slice",
        )
        slices[name] = use
    owner = np.repeat(np.arange(len(width)), width)
    measured = {k: _measure(start, target, owner, x, z) for k, (x, z) in arms.items()}
    return dict(
        **_summary(width, present, components, measured, np.ones_like(present)),
        prefilter=prefilter,
        contrasts=_contrasts(components, present, measured, draws),
        bootstrap=dict(draws=draws, minimum_components=MIN_COMPONENTS, pointwise=True),
        slices={name: _summary(width, present, components, measured, mask) for name, mask in slices.items()},
    )
