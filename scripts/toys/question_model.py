"""Learn spectral evidence for local graph questions and route it through a formula bucket."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve, solve_triangular, svd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit


def bits(fp):
    return np.unpackbits(np.ascontiguousarray(fp).view(np.uint8), axis=-1, bitorder="little")


@dataclass
class JointAnswers:
    graph_mean: np.ndarray
    graph_projection: np.ndarray
    observed: np.ndarray
    correlation: np.ndarray

    def scores(self, projected, bag):
        r = self.correlation
        return projected @ (self.observed[bag] * r / (1 - r**2)) - projected**2 @ (0.5 * r**2 / (1 - r**2))


def joint_answers(graph, predicted, test):
    """Regularized CCA on calibration molecules. Neither test graphs nor spectra choose the axes."""

    def standardized(a):
        mean, sd = a.mean(0), np.maximum(a.std(0), 0.02)
        return (a - mean) / sd, mean, sd

    z, zm, zs = standardized(graph.astype(np.float64))
    h, hm, hs = standardized(predicted.astype(np.float64))

    def factor(a):
        cov = a.T @ a / len(a)
        cov.flat[:: len(cov) + 1] += 0.25
        return cholesky(cov, lower=True)

    zg, hg = factor(z), factor(h)
    cross = solve_triangular(hg, h.T @ z / len(z), lower=True)
    cross = solve_triangular(zg, cross.T, lower=True).T
    u, r, vt = svd(cross, full_matrices=False)
    k = min(32, len(r))
    assert r[0] < 1
    gz = solve_triangular(zg.T, vt[:k].T, lower=False) / zs[:, None]
    gh = solve_triangular(hg.T, u[:, :k], lower=False) / hs[:, None]
    return JointAnswers(
        zm.astype(np.float32),
        gz.astype(np.float32),
        ((test - hm) @ gh).astype(np.float32),
        r[:k].astype(np.float32),
    )


def bernoulli_evidence(graph, pred, test):
    """Class-balanced logistic calibration of each bit. Its logit estimates a spectral log likelihood ratio."""
    prior = graph.mean(0, dtype=np.float64)
    mean, sd = pred.mean(0), np.maximum(pred.std(0), 0.005)
    x = np.ascontiguousarray((pred - mean) / sd, np.float64)
    weights = np.where(graph, 0.5 / prior, 0.5 / (1 - prior))

    def objective(params):
        bias, slope = params.reshape(2, -1)
        u = bias + x * slope
        delta = (expit(u) - graph) * weights
        penalty = 0.02
        value = np.sum(weights * (np.logaddexp(0, u) - graph * u)) / len(u) + 0.5 * penalty * (slope @ slope)
        return value, np.r_[delta.mean(0), (delta * x).mean(0) + penalty * slope]

    opt = minimize(
        objective,
        np.zeros(2 * len(prior)),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1.0e-12, "gtol": 1.0e-5},
    )
    gradient = float(np.max(np.abs(opt.jac)))
    assert opt.success and gradient < 1e-4, (opt.message, gradient)
    bias, slope = opt.x.reshape(2, -1)
    return bias + (test - mean) / sd * slope, gradient


@dataclass
class Evidence:
    prior: np.ndarray
    predicted: np.ndarray
    prior_cov: np.ndarray
    error_cov: np.ndarray
    temperature: float
    joint: JointAnswers
    bernoulli: np.ndarray
    gradient: float


def covariance(x):
    cov = x.T @ x / len(x)
    # Shrink the correlations. The variance floor represents finite calibration support.
    diag = cov.diagonal().copy() + 0.002
    cov *= 0.8
    np.fill_diagonal(cov, diag)
    return cov


def fit(x, y, test, n, selected=None):
    cal = np.arange(n) % 5 == 0
    xt, yt = x[:n][~cal], y[:n][~cal].astype(np.float32)
    if selected is not None:
        yt = yt[:, selected]
    xm, ym = xt.mean(0), yt.mean(0)
    xt -= xm
    yt -= ym
    gram = xt.T @ xt
    # Scale the ridge to the mean eigenvalue. The intercept is unpenalized.
    gram.flat[:: len(gram) + 1] += 0.10 * np.trace(gram) / len(gram)
    rhs = xt.T @ yt
    w = solve(gram, rhs, assume_a="pos")
    residual = np.linalg.norm(gram @ w - rhs) / np.linalg.norm(rhs)
    yc = y[:n][cal].astype(np.float32)
    if selected is not None:
        yc = yc[:, selected]
    pred = (x[:n][cal] - xm) @ w + ym
    var = yc.var(0)
    quality = 1 - np.mean((yc - pred) ** 2, axis=0) / np.maximum(var, 1e-5)
    if selected is None:
        supported = np.flatnonzero((yc.sum(0) >= 8) & ((1 - yc).sum(0) >= 8))
        selected = supported[np.argsort(-quality[supported], kind="stable")[:512]]
        quality, yc, pred, w, ym = (
            quality[selected],
            yc[:, selected],
            pred[:, selected],
            w[:, selected],
            ym[selected],
        )
    prior = yc.mean(0)
    bias = (yc - pred).mean(0)
    pred += bias
    test_pred = (test - xm) @ w + ym + bias
    prior_cov, error_cov = covariance(yc - prior), covariance(yc - pred)
    bf = (pred - 0.5) / error_cov.diagonal() - (prior - 0.5) / prior_cov.diagonal()
    # In the calibration partition each bit's base odds are its actual prevalence.
    offset = logit(prior.clip(1e-6, 1 - 1e-6))

    def loss(scale):
        u = offset + scale * bf
        return float(np.mean(np.logaddexp(0, u) - yc * u, dtype=np.float64))

    temp = minimize_scalar(loss, bounds=(0, 5), method="bounded", options={"xatol": 1e-5})
    assert temp.success
    joint = joint_answers(yc, pred, test_pred)
    calibrated, grad = bernoulli_evidence(yc, pred, test_pred)
    return (
        Evidence(prior, test_pred, prior_cov, error_cov, temp.x, joint, calibrated, grad),
        selected,
        np.maximum(quality, 0) + 0.01,
        float(residual),
    )


@njit(cache=True)
def normal_odds(mean, cov, bit, last, last_ans, prev, prev_ans):
    """Log density at 1 minus at 0 under the fitted conditional Gaussian."""
    mu, var = mean[bit], cov[bit, bit]
    if last >= 0:
        k = cov[bit, last] / cov[last, last]
        mu += k * (last_ans - mean[last])
        var -= k * cov[last, bit]
        if prev >= 0:
            cross = cov[bit, prev] - k * cov[last, prev]
            prior_k = cov[prev, last] / cov[last, last]
            k2 = cross / (cov[prev, prev] - prior_k * cov[last, prev])
            mu += k2 * (prev_ans - mean[prev] - prior_k * (last_ans - mean[last]))
            var -= k2 * cross
    return (mu - 0.5) / var


@njit(cache=True)
def tree_scores(z, truth, quality, means, priors, errors, covs, scales, history, calibrated=None):
    """Build once for all arms. Each leaf inherits per-key evidence relative to uniform keys."""
    n, p = z.shape
    arms = len(scales)
    score = np.zeros((arms, n))
    gain = np.zeros((arms, 3))
    count = np.zeros(3, np.int64)
    order = np.arange(n)
    stack = [(0, n, -1, 0, -1, 0)]
    while stack:
        lo, hi, last, last_ans, prev, prev_ans = stack.pop()
        size = hi - lo
        if size < 2:
            continue
        n1 = np.zeros(p, np.int32)
        for i in range(lo, hi):
            row = z[order[i]]
            for j in range(p):
                n1[j] += row[j]
        best, bit = 0.0, -1
        for j in range(p):
            merit = float(n1[j]) * (size - n1[j]) * quality[j]
            if merit > best:
                best, bit = merit, j
        if bit < 0:
            continue
        one = n1[bit] / size
        start = lo
        on_path = False
        for i in range(lo, hi):
            key = order[i]
            on_path |= key == truth
            if z[key, bit] == 0:
                order[i], order[start] = order[start], key
                start += 1
        group = 0 if size > 8 else (1 if size > 4 else 2)
        if on_path:
            count[group] += 1
        for a in range(arms):
            parent = last if history[a] else -1
            bf = scales[a] * (
                normal_odds(means[a], errors[a], bit, parent, last_ans, prev, prev_ans)
                - normal_odds(priors[a], covs[a], bit, parent, last_ans, prev, prev_ans)
            )
            if calibrated is not None and a == arms - 1:
                bf = calibrated[bit]
            denom = np.logaddexp(np.log1p(-one), np.log(one) + bf) if bf != 0 else 0.0
            for i in range(lo, start):
                score[a, order[i]] -= denom
            for i in range(start, hi):
                score[a, order[i]] += bf - denom
            if on_path:
                gain[a, group] += bf * z[truth, bit] - denom
        stack.append((lo, start, bit, 0, last, last_ans))
        stack.append((start, hi, bit, 1, last, last_ans))
    return score, gain, count
