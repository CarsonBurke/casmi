"""Odd physical log-density contrasts with a prior-aware proper scoring loss.

There is no observed favorite in the paired fit. Marginalize an independent
favorite with known error rate exactly. A selected finalist can violate this
independence, so a separate reader tests the assumption on fixed predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require

Z = np.log(9.0)
ARMS = ("temperature", "physical", "neutral", "confidence")


@dataclass(frozen=True)
class Evidence:
    contrast: np.ndarray
    reliability: np.ndarray
    graph: np.ndarray


def aggregate(g, obs, q, n, graph):
    """Independent nonempty scans, anonymous candidate order. No pair or role input."""
    require(
        g.shape == (len(n), 2, 4)
        and graph.ndim == 3
        and graph.shape[:2] == (len(n), 2)
        and obs.shape == (n.sum(), 2, 16)
        and q.shape == (len(obs), 8)
        and (n > 0).all()
        and all(np.isfinite(a).all() for a in (g, obs, q, graph)),
        "invalid single-scan physical inputs",
    )
    start = n.cumsum() - n

    def total(a):
        return np.add.reduceat(a, start, axis=0, dtype=float)

    def maximum(a):
        return np.maximum.reduceat(a, start, axis=0)

    def difference(a):
        return a[:, 0] - a[:, 1]

    w = np.exp(4 * q[:, 4].astype(float))
    mass = total(w)
    w /= np.repeat(mass, n)
    # Posterior path expectation is defined for matched peaks. Set the
    # intensity mismatch penalty to zero when no prediction is available,
    # keeping missingness as its own term.
    matched, posterior, llr, peak_ll, prob = np.moveaxis(obs[..., :5], -1, 0)
    missing = obs[..., 6]
    error = np.abs(obs[..., 9]) * (1 - missing)
    shared = matched[:, 0] * matched[:, 1]
    ll = difference(peak_ll)
    ion = np.stack(
        [
            matched,
            posterior,
            llr,
            peak_ll,
            np.sqrt(prob),
            missing,
            error,
            posterior * error,
            *np.moveaxis(obs[..., 10:14], -1, 0),
        ],
        axis=-1,
    )
    d = difference(ion)
    directional = np.column_stack(
        [
            difference(g),
            total(w * ll * shared),
            total(w * ll * (1 - shared)),
            total(w**2 * ll),
            maximum(np.maximum(w * ll, 0)) - maximum(np.maximum(-w * ll, 0)),
            total(d) / n[:, None],
            total(w[:, None] * d),
        ]
    )
    # All controls are even under candidate exchange. Their only route into
    # logits is to modulate bilateral and observed likelihood evidence.
    symmetric = np.column_stack(
        [
            g.mean(axis=1),
            n,
            mass,
            maximum(w),
            total(w**2),
            total(q[:, 6:8]) / n[:, None],
            total(w * q[:, 0]),
            total(w * shared),
            total(w * np.abs(difference(posterior))),
            total(w * np.abs(ll)),
            maximum(w * np.abs(ll)),
            total(w * posterior.mean(axis=1)),
        ]
    )
    return Evidence(directional, symmetric, difference(graph))


def scale(evidence):
    """Estimate scales on fit scans only. Zero is the origin for every odd feature."""
    d, c, h = evidence.contrast, evidence.reliability, evidence.graph
    return {
        "rms": np.maximum(np.sqrt(np.mean(d**2, axis=0)), 1e-6).tolist(),
        "center": c.mean(axis=0).tolist(),
        "std": np.maximum(c.std(axis=0), 1e-6).tolist(),
        "graph_rms": np.maximum(np.sqrt(np.mean(h**2, axis=0)), 1.0).tolist(),
    }


def design(evidence, ref):
    raw = evidence.contrast / ref["rms"]
    controls = np.clip((evidence.reliability - ref["center"]) / ref["std"], -3.0, 3.0)
    # Compress very strong votes and allow a separate slope around ambiguous
    # decisions. The temperature-only column is kept exactly linear.
    evidence_log = np.arcsinh(4 * raw)
    mod = (controls[:, :, None] * evidence_log[:, None, :2]).reshape(len(raw), -1)
    graph = evidence.graph / ref["graph_rms"]
    x = np.column_stack((raw[:, 0], evidence_log, mod, graph))
    penalty = np.concatenate(
        [[1.0], np.full(raw.shape[1], 4.0), np.full(mod.shape[1], 24.0), np.full(graph.shape[1], 24.0)]
    )
    require(np.isfinite(x).all(), "invalid scaled features")
    return x, penalty


def loss_grad(w, signed_x, penalty, shifted):
    """Exact expectation over whether a synthetic favorite names the measured owner."""
    m = signed_x @ w
    loss = np.logaddexp(0, -m)
    derivative = -expit(-m)
    if shifted:
        loss = 0.5 * (loss + 0.9 * np.logaddexp(0, -m - Z) + 0.1 * np.logaddexp(0, Z - m))
        derivative = 0.5 * (derivative - 0.9 * expit(-m - Z) - 0.1 * expit(Z - m))
    value = loss.sum() + 0.5 * (penalty * w) @ w
    return value, signed_x.T @ derivative + penalty * w


def fit(evidence, orientation):
    require(
        orientation.shape == (len(evidence.contrast),) and (np.abs(orientation) == 1).all(),
        "wrong target axis",
    )
    ref = scale(evidence)
    x, penalty = design(evidence, ref)
    signed = x * orientation[:, None]
    weights = {}
    report = {}
    n_features = x.shape[1]
    for arm in ARMS:
        k = {"temperature": 1, "physical": n_features - evidence.graph.shape[1]}.get(arm, n_features)
        obj = minimize(
            loss_grad,
            np.zeros(k),
            args=(np.ascontiguousarray(signed[:, :k]), penalty[:k], arm != "neutral"),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        require(obj.success and np.isfinite(obj.x).all(), f"{arm} did not converge")
        weights[arm] = obj.x.tolist()
        report[arm] = dict(iterations=int(obj.nit), objective=float(obj.fun), features=k)
    require(weights["temperature"][0] > 0, "negative likelihood slope")
    return dict(ref=ref, weights=weights, training=report)


def predict(model, evidence):
    x, _ = design(evidence, model["ref"])
    require(tuple(model["weights"]) == ARMS, "missing calibration arm")
    return {k: x[:, : len(w)] @ np.asarray(w) for k, w in model["weights"].items()}
