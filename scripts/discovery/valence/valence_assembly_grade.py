"""Grade sealed valence-assembly offers with catalogue priority and expected tie credit."""

import argparse

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import valence_assembly_resolve as resolve
from scripts.discovery.refit_model_data import require
from scripts.discovery.rel_completion_grade import simultaneous

io = resolve.io
ARMS = ("direct", "hub", "union")
POLICIES = ("alone", "merged", "omitted")
DRAWS = 8192


def credit(scores, target):
    """One value per local identity. Absent truths are zero even on empty menus."""
    truth = scores[np.arange(len(scores)), target]
    hit = np.isfinite(truth)
    above, tied = metric.place(scores, truth[:, None])
    high = above.sum(1)
    ties = tied.sum(1)
    return np.column_stack(
        (
            hit,
            hit * (high == 0) / ties,
            hit * np.clip((metric.MAX_RANK - high) / ties, 0, 1),
            hit * metric.expected_rr(high, ties - 1),
        )
    )


def grade(ids, prices, fixed):
    n, width = prices.shape
    require(
        prices.shape == ids.shape
        and width > fixed > 1
        and (width - fixed) % 2 == 0
        and np.isneginf(prices[:, 0]).all()
        and np.array_equal(ids // width, np.broadcast_to(np.arange(n)[:, None], ids.shape)),
        "cross-owner alias or changed menu geometry",
    )
    target = ids[:, 0] % width
    catalog = np.full_like(prices, -np.inf)
    np.maximum.at(catalog.ravel(), ids[:, 1:fixed], prices[:, 1:fixed])
    anchored = np.isfinite(catalog)
    baseline = credit(catalog, target)
    omit = anchored.copy()
    omit[np.arange(n), target] = False
    split = fixed + (width - fixed) // 2
    arms = []
    for cut in (slice(fixed, split), slice(split, width), slice(fixed, width)):
        generated = np.full_like(prices, -np.inf)
        np.maximum.at(generated.ravel(), ids[:, cut], prices[:, cut])
        arms.append(
            np.stack(
                [
                    credit(generated, target),
                    credit(np.where(anchored, catalog, generated), target),
                    credit(np.where(omit, catalog, generated), target),
                ],
                axis=1,
            )
        )
    return baseline, np.stack(arms, axis=1)


def bands(groups, values, draws=DRAWS):
    """Resample whole clusters, retaining the owner-weighted estimand for each contrast."""
    _, codes = np.unique(groups, return_inverse=True)
    sizes = np.bincount(codes)
    n = len(sizes)
    require(n >= 2 and len(values) == len(codes) and values.ndim == 2, "invalid resampling group")
    sums = np.column_stack([np.bincount(codes, column) for column in values.T])
    samples = np.empty((draws, values.shape[1]))
    rng = np.random.default_rng(40770)
    for start in range(0, draws, 128):
        m = min(draws - start, 128)
        idx = rng.integers(n, size=(m, n)) + np.arange(m)[:, None] * n
        weights = np.bincount(idx.ravel(), minlength=n * m).reshape(m, n).astype(float)
        samples[start : start + m] = (weights @ sums) / (weights @ sizes)[:, None]
    return dict(n=len(values), clusters=n, **simultaneous(values.mean(axis=0), samples))


def report(rows, fixed):
    baseline, credit_rows = grade(rows["ids"], rows["prices"], fixed)
    y = rows["indexed"]
    paired, control = rows["pairs"].T
    require(
        np.array_equal(baseline[:, 0], rows["target"] < fixed - 1)
        and not baseline[~y].any()
        and np.array_equal(credit_rows[~y, :, 1], credit_rows[~y, :, 2])
        and np.array_equal(credit_rows[:, :, 0, 0], credit_rows[:, :, 2, 0]),
        "target axis drift",
    )
    contrasts = credit_rows[:, :, 1, 3] - baseline[:, None, 3]
    delta = np.column_stack((contrasts, contrasts[:, 2] - contrasts[:, 0]))
    strata = dict(
        genuine=~y, outside=rows["outside"], neither=rows["neither"], matched=paired, indexed=control
    )
    scores = {}
    for k, mask in strata.items():
        block = credit_rows[mask]
        scores[k] = dict(
            baseline=baseline[mask].sum(0).tolist(),
            totals=block.sum(0).tolist(),
            paired=bands(rows["family"][mask], delta[mask]),
            hub_only=int((block[:, 2, 0, 0] - block[:, 0, 0, 0]).sum()),
            lost_first=(baseline[mask, None, 1] > block[:, :, 1, 1]).sum(0).tolist(),
            won_first=(baseline[mask, None, 1] < block[:, :, 1, 1]).sum(0).tolist(),
        )
        print(k, len(block), block[:, :, 1].sum(0).round(4), flush=True)
    gap = credit_rows[paired, :, 1] - credit_rows[control, :, 2]
    matched = bands(rows["group"][paired], gap.reshape(len(gap), -1))
    return dict(strata=scores, matched=matched), dict(credits=credit_rows, baseline=baseline)


def run(pin):
    rows, doc = resolve.load(pin)
    summary, arrays = report(rows, doc["fixed"])
    path = resolve.ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(
        role="fit",
        allow_promotion=False,
        allow_evaluation=False,
        source=io.digest(__file__),
        resolved=pin,
        sha=io.digest(path),
        draws=DRAWS,
        arms=list(ARMS),
        policies=list(POLICIES),
        metrics=["reach", "first", "paid", "rr25"],
        contrasts=["direct-db", "hub-db", "union-db", "union-direct"],
        matched_order="arms x metrics, genuine merged minus matched indexed omitted",
        **summary,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("resolved")
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.resolved)
    result.update(process=usage.process(), scope=scope.report())
    print(result["process"])
    io.stamp(resolve.ROOT / "grade.json", result)
