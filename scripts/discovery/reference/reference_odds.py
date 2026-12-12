"""Conditional reference likelihood with explicit unsupported identity.

A feature belongs to a single observed bag and measured identity. Deleting
another key never changes it. The prior over identities is uniform conditional
on availability, with a separate outcome for no independent measurement.
"""

import numpy as np
from scipy.optimize import minimize

from scripts.discovery.refit_model_data import require


def encode(link, scan, donor, measurements, n_query, n_reference):
    """All counts are physical measurements. Neither source nor owner IDs enter."""
    link = np.asarray(link, dtype=np.int64)
    x = np.asarray(measurements, dtype=np.float64)
    require(
        x.shape == (len(link), 6)
        and len(scan) == len(donor) == len(n_query) == len(n_reference) == len(link)
        and np.isfinite(x).all()
        and (link >= 0).all(),
        "invalid reference observations",
    )
    full, frag, count, minor, ppm, carrier = x.T
    require(
        ((full >= 0) & (full <= 1) & (frag >= 0) & (frag <= 1)).all()
        and ((minor <= n_query) & (minor <= n_reference) & (minor >= 0) & (count >= 0)).all()
        and ((count <= n_query) & (count <= n_reference)).all(),
        "invalid matched peak counts",
    )
    n = int(link.max()) + 1
    widths = np.bincount(link)
    require((widths > 0).all(), "discontinuous links")

    def maximum(v):
        out = np.zeros(n, np.float64)
        np.maximum.at(out, link, v)
        return out

    def distinct(index):
        code = link * (int(index.max()) + 1) + index
        return np.bincount(np.unique(code) // (int(index.max()) + 1), minlength=n)

    # Full entropy can consist almost entirely of the precursor. Treat a high
    # score on few peaks differently from many independent fragment agreements.
    strength = frag * np.log1p(minor)
    hi = maximum(strength)
    f, g = maximum(full), maximum(frag)
    qhit = count / np.maximum(n_query, 1)
    rhit = count / np.maximum(n_reference, 1)
    paired = np.sqrt(qhit * rhit)
    # Best bottleneck of two edges with disjoint query and donor scans.
    # The winning pair may share one end with each of two disjoint runners.
    # Thus we need both alternatives in addition to pairs disjoint from it.
    best = np.full(n, len(link), np.int64)
    np.minimum.at(best, link, np.where(strength == hi[link], np.arange(len(link)), len(link)))
    different_q = scan != scan[best[link]]
    different_r = donor != donor[best[link]]
    repeat = np.maximum(
        maximum(strength * (different_q & different_r)),
        np.minimum(maximum(strength * different_q), maximum(strength * different_r)),
    )
    e = np.abs(ppm)
    columns = (
        np.ones(n),
        f,
        g,
        f * g,
        f**2,
        g**2,
        np.maximum(f - 0.50, 0),
        np.maximum(g - 0.50, 0),
        maximum(np.log1p(count)),
        maximum(np.log1p(minor)),
        hi,
        maximum(full * np.log1p(count)),
        maximum(frag * np.log1p(count)),
        maximum(frag * np.log1p(minor) ** 2),
        maximum(paired),
        maximum(rhit),
        maximum(qhit),
        maximum(frag * paired),
        maximum(full * paired),
        maximum(carrier),
        maximum(carrier * frag),
        maximum(carrier * strength),
        maximum(np.exp(-e / 2)),
        maximum(frag * np.exp(-e / 2)),
        maximum(strength * np.exp(-e / 2)),
        np.bincount(link, weights=frag) / widths,
        np.bincount(link, weights=full) / widths,
        np.log(widths),
        np.log(distinct(scan)),
        np.log(distinct(donor)),
        repeat,
        maximum(strength * different_q),
        maximum(strength * different_r),
        maximum(frag * (minor >= 4)),
        maximum(frag * (minor >= 8)),
        maximum(full * (minor >= 4)),
    )
    return np.column_stack(columns)


def grouped_objective(x, owner, positive, ridge):
    """Equal class odds. One positive or a no-match response per query.

    All rivals share the same per-query AND conditional prior. Half the outside
    weight goes to natural no-match cases and half to counterfactual deletions
    when available. Counterfactuals keep every rival observation unchanged.
    """
    n = int(owner.max()) + 1
    sizes = np.bincount(owner, minlength=n)
    labels = np.bincount(owner[positive], minlength=n)
    require(
        len(owner) == len(positive) == len(x)
        and positive.dtype == np.bool_
        and (labels <= 1).all()
        and labels.sum() > 0,
        "bad grouped targets",
    )
    p = labels == 1
    absent = (~p) & (sizes > 0)
    masks = p & (sizes > 1)
    require(absent.any(), "no measured no-match controls")
    w = p.astype(float)
    outside = w.sum() / (1 + masks.any())
    w[absent] = outside / absent.sum()
    deletion = masks * (outside / max(int(masks.sum()), 1))
    offsets = np.log(sizes[owner])
    after = np.log(np.maximum(sizes[owner] - 1, 1))
    keep = ~positive
    reg = np.full(x.shape[1], ridge)
    reg[0] = 0

    def objective(theta):
        scores = x @ theta

        def probabilities(values):
            best = np.zeros(n)
            np.maximum.at(best, owner, values)
            unnorm = np.exp(values - best[owner])
            z = np.exp(-best) + np.bincount(owner, weights=unnorm, minlength=n)
            return best + np.log(z), unnorm / z[owner]

        z, prob = probabilities(scores - offsets)
        masked_z, masked_prob = probabilities(np.where(keep, scores - after, -np.inf))
        loss = (
            w @ z
            + deletion @ masked_z
            - np.sum(scores[positive] - offsets[positive])
            + 0.5 * reg @ (theta * theta)
        )
        gradient = x.T @ (w[owner] * prob + deletion[owner] * masked_prob - positive)
        return loss, gradient + reg * theta

    return objective


def fit(x, owner, positive, ridge=2.0):
    scale = np.std(x, axis=0)
    scale[scale < 1.0e-7] = 1
    center = np.mean(x, axis=0)
    center[0] = 0
    objective = grouped_objective((x - center) / scale, owner, positive, ridge)
    result = minimize(
        objective,
        np.zeros(len(scale)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1.0e-10, "maxiter": 500, "maxcor": 30},
    )
    require(result.success and np.isfinite(result.x).all(), f"failed estimation {result.message}")
    weights = result.x / scale
    weights[0] -= center @ weights
    return weights, dict(
        pass_count=int(result.nit),
        loss=float(result.fun),
        gradient=float(np.linalg.norm(result.jac)),
        baseline=float(objective(np.zeros_like(weights))[0]),
    )


def access(owner, scores, n):
    """Log LR contributed by each key. Keep out-of-inventory and unseen mass."""
    count = np.bincount(owner, minlength=n)
    lr = scores - np.log(count[owner])
    m = np.full(n, -np.inf)
    np.logaddexp.at(m, owner, lr)
    return lr, m


def logit(p):
    require(0 < p < 1, "invalid availability prior")
    return np.log(p) - np.log1p(-p)
