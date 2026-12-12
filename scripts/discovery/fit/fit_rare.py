"""Conditional categorical support accounting with six overlapping catalogue indicators."""

from __future__ import annotations

import numpy as np

from scripts.discovery.refit_model_data import require

MASK = np.arange(64)
BITS = ((MASK[:, None] >> np.arange(6)) & 1).astype(np.float64)
CONTROLS = ("independent", "partial", "common", "any")
ARMS = ("original", *CONTROLS, "erased", "lipid_zero")
LIPID = 4


def collapse(logits, live, flags, targets):
    """Keep the exact summed likelihood of every membership pattern within an offer."""
    n, k = live.shape
    require(
        logits.shape == flags.shape == live.shape
        and live.dtype == np.bool_
        and targets.shape == (n,)
        and targets.dtype.kind in "iu"
        and np.all((targets >= 0) & (targets <= k))
        and flags.dtype == np.uint8
        and (flags < 64).all()
        and (live.any(1)).all(),
        "bad offer axes",
    )
    hit = np.flatnonzero(targets < k)
    require(live[hit, targets[hit]].all(), "answer on padding")
    i, j = np.nonzero(live[hit])
    group = (i * 64 + flags[hit[i], j]).astype(np.int64)
    logmass = np.full(len(hit) * 64, -np.inf)
    np.logaddexp.at(logmass, group, logits[hit[i], j].astype(np.float64))
    logmass = logmass.reshape(len(hit), 64)
    label = flags[hit, targets[hit]]
    require(np.isfinite(logmass[np.arange(len(hit)), label]).all(), "invalid aggregated likelihood")
    return logmass, label


def design(arm):
    if arm in ("independent", "partial"):
        # beta_j = mu + e_j with independent unit normal mu and e_j
        return BITS, np.eye(6) - (np.ones((6, 6)) / 7 if arm == "partial" else 0)
    require(arm in ("common", "any"), "unknown membership model")
    return (BITS.sum(1, keepdims=True) if arm == "common" else (MASK != 0).astype(float)[:, None]), np.eye(1)


def objective(base, target, d, precision, beta):
    z = base + (d @ beta)
    m = z.max(1)
    w = np.exp(z - m[:, None])
    total = w.sum(1)
    p = w / total[:, None]
    count = p.sum(0)
    mean = p @ d
    penalty = precision @ beta
    loss = (m + np.log(total) - z[np.arange(len(m)), target]).sum() + 0.5 * (beta @ penalty)
    gradient = (count - np.bincount(target, minlength=64)) @ d + penalty
    hessian = (d.T * count) @ d - mean.T @ mean + precision
    return float(loss), gradient, hessian


def solve(base, target, arm):
    """Damped Newton in at most six dimensions. Per-query offsets cancel exactly."""
    d, precision = design(arm)
    beta = np.zeros(len(precision))
    for _ in range(32):
        loss, g, h = objective(base, target, d, precision, beta)
        step = np.linalg.solve(h, g)
        decrement = step @ g
        require(np.isfinite(decrement) and decrement >= 0, "ill-conditioned membership likelihood")
        if decrement < 1e-10:
            return d @ beta, beta.tolist()
        for e in range(14):
            proposal = beta - (2.0**-e) * step
            new, _, _ = objective(base, target, d, precision, proposal)
            if new <= loss - 0.01 * (2.0**-e) * decrement:
                beta = proposal
                break
        else:
            raise ValueError("nondecreasing membership solve")
    raise ValueError("membership solve did not converge")


def support(logmass, target):
    """Expected active membership, Bernoulli curvature and overlapping-source ownership."""
    p = np.exp(logmass - logmass.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    exposure = p @ BITS
    possible = (np.isfinite(logmass).astype(float) @ BITS) > 0
    alternative = (np.isfinite(logmass).astype(float) @ (1 - BITS)) > 0
    return dict(
        truth=BITS[target].sum(0).astype(int).tolist(),
        informative=(possible & alternative).sum(0).tolist(),
        expected=exposure.sum(0).tolist(),
        information=(exposure * (1 - exposure)).sum(0).tolist(),
        any=float((1 - p[:, 0]).sum()),
        overlap=(BITS.T @ (p.sum(0)[:, None] * BITS)).tolist(),
    )


def calibrate(logits, live, flags, target, coeff):
    """Only the six indicator coefficients may move. Never use the receiving fold."""
    original = np.asarray(coeff, dtype=np.float64)
    require(
        original.shape == (6,) and np.isfinite(original).all() and live[:, 0].all(),
        "wrong membership coefficients or native leader",
    )
    logmass, label = collapse(logits, live, flags, target)
    current = BITS @ original
    base = logmass - current
    informative = np.isfinite(base).sum(1) > 1
    result = dict(original=original.tolist())
    effects = {"original": current}
    for arm in CONTROLS:
        effects[arm], result[arm] = solve(base[informative], label[informative], arm)
    effects["erased"] = np.zeros_like(current)
    effects["lipid_zero"] = current - BITS[:, LIPID] * original[LIPID]
    require(tuple(effects) == ARMS, "wrong control order")
    # Effective ridge on a binary raw coefficient after the native-leader anchor.
    anchored = np.bitwise_xor(flags, flags[:, 0:1])
    eligible = live & (target < live.shape[1])[:, None]
    frequencies = np.bincount(anchored[eligible], minlength=64)
    penalty = (frequencies @ BITS) / (len(label) * live.shape[1])
    report = dict(
        fitted=result,
        penalty=penalty.tolist(),
        hit=len(label),
        varying=int(informative.sum()),
        support={a: support(base + b, label) for a, b in effects.items()},
    )
    return np.stack([v - current for v in effects.values()]), report
