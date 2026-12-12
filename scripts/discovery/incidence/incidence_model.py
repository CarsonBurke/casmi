"""Batch estimators of a new writer answer using anonymous proposal statistics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaincc, expit, logit, logsumexp
from scipy.stats import betabinom

from casmi.eval.replay import require

ARMS = ("excess", "calibrated", "mixture", "reversed", "source")
EPS = 1e-9


def witness(p, native_decay):
    """Any same-key physical win, separately in native top and bottom quartiles."""
    require(native_decay.shape == p.new.shape, "unbound ranks")
    rank = np.rint(np.exp(-native_decay))
    require(
        ((rank[p.new] >= 1) & (rank[p.new] <= 16)).all()
        and np.allclose(np.log(rank[p.new]), -native_decay[p.new], atol=1e-9, rtol=0),
        "invalid native rank",
    )
    win = p.new & (p.within[:, 0] > 0) & (p.within[:, 1] > 0)
    return np.column_stack([np.logical_or.reduceat(win & q, p.start) for q in (rank <= 4, rank >= 13)])


def excess(events):
    """Mean positive part of top-only minus tail-only mass under Dirichlet(1/2)."""
    top, tail = events.T
    a = (top & ~tail).sum() + 0.5
    b = (tail & ~top).sum() + 0.5
    # Total mass U and the top fraction V within this mass are independent.
    # The desired expectation is E[U] * E[max(2V - 1, 0)], V ~ Beta(a,b).
    return float((2 * a * betaincc(a + 1, b, 0.5) - (a + b) * betaincc(a, b, 0.5)) / (len(top) + 1.5))


def count_posterior(sample, truth, target):
    """Distribution of latent positive count conditional on held witness count."""
    require(
        sample.dtype == truth.dtype == target.dtype == bool
        and sample.shape == truth.shape
        and sample.ndim == target.ndim == 1
        and target.size
        and sample.size,
        "invalid binary calibration data",
    )
    n, hits = len(target), int(target.sum())
    k = np.arange(n + 1)[:, None]
    j = np.arange(hits + 1)[None, :]
    likelihood = betabinom.logpmf(k, n, 0.5, 0.5)

    # j and hits-j are independent beta-binomial counts conditional on k.
    # Integrate each sensitivity separately, then marginalize j.
    def predict(count, total, rows):
        win = sample[rows].sum()
        return betabinom.logpmf(count, total, win + 0.5, rows.sum() - win + 0.5)

    evidence = predict(j, k, truth) + predict(hits - j, n - k, ~truth)
    posterior = likelihood[:, 0] + logsumexp(evidence, axis=1)
    result = np.exp(posterior - logsumexp(posterior))
    require(abs(result.sum() - 1) < 1e-10, "invalid posterior")
    return result


def mixture(train_logits, target_logits):
    """Maximum likelihood class fraction assuming invariant class densities."""
    source_rate = np.clip(expit(train_logits).mean(), EPS, 1 - EPS)
    # Use bounded rescaled class likelihoods to avoid overflow at extreme odds.
    a = expit(target_logits - logit(source_rate))
    b = 1 - a

    def derivative(pi):
        return ((a - b) / (pi * a + (1 - pi) * b)).sum()

    if np.max(np.abs(a - b)) < 1e-12:
        return float(source_rate)
    if derivative(EPS) <= 0:
        return EPS
    if derivative(1 - EPS) >= 0:
        return 1 - EPS
    return brentq(derivative, EPS, 1 - EPS)


def match_rate(logits, rate):
    """Unique common offset achieving the requested empirical mean probability."""
    require(np.isfinite(logits).all() and logits.size and np.isfinite(rate), "invalid calibration input")
    z = logit(np.clip(rate, EPS, 1 - EPS))
    delta = brentq(
        lambda shift: expit(logits + shift).mean() - expit(z), z - logits.max() - 1, z - logits.min() + 1
    )
    return float(delta)


def fit_batch(train_wins, train_logits, train_event, target_wins, target_logits):
    """Train on one disjoint sample and predict an unlabeled batch, excluding empty menus."""
    for w, z in ((train_wins, train_logits), (target_wins, target_logits)):
        require(
            w.shape == (z.size, 2) and w.dtype == bool and z.ndim == 1 and z.size and np.isfinite(z).all(),
            "invalid witness batch",
        )
    weights = count_posterior(train_wins[:, 0], train_event, target_wins[:, 0])
    n = len(target_logits)
    rate = dict(
        excess=excess(target_wins),
        calibrated=float(np.arange(n + 1) @ weights / n),
        mixture=mixture(train_logits, target_logits),
        reversed=excess(target_wins[:, ::-1]),
        source=excess(train_wins),
    )
    shifts = {k: match_rate(target_logits, v) for k, v in rate.items()}
    stats = dict(
        n=n,
        projected=rate,
        shift=shifts,
        wins=target_wins.sum(axis=0).tolist(),
        both=int(target_wins.all(axis=1).sum()),
        train_wins=[[int(train_wins[cls, 0].sum()), int(cls.sum())] for cls in (train_event, ~train_event)],
        calibrated_count95=np.searchsorted(weights.cumsum(), [0.025, 0.975]).tolist(),
    )
    return shifts, stats
