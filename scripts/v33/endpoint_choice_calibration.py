"""Fit one shared calibration with an attachment-specific intensity contrast.

The shared part follows physical_correction. Extra coefficients are active only
on mapped one-end pairs. All peak features use a single acquisition.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as base
from scripts.v33 import physical_correction_judge as frozen
from scripts.v33 import response_judge
from scripts.v33.endpoint_choice_fit import measures
from scripts.v33.endpoint_choice_ions import L
from scripts.v33.ion_direction_compare import differences

TRANSFORMER = Path("data/tmp/v34_model_20261211/predictions.npz")
TAPE = "9ec33169921d9ce39de8d97afc398d63ebe2aff7b9339b11ea7c717fb291ecaa"
# Group 0 is deliberately blind to sites. The final group requires both masses.
GROUPS = ("global", "retained", "lost", "cleaved", "companion")


def _preference(errors, confidence):
    """Robust preference for the smaller absolute log ratio error."""
    x, y = errors.T
    score = np.stack(
        [
            (np.abs(y) - np.abs(x)).clip(-4, 4),
            np.tanh(0.5 * (y - x)) * np.tanh(0.5 * (y + x)),
            (np.exp(-np.abs(x)) - np.exp(-np.abs(y))),
        ],
        axis=1,
    )
    return np.stack((score, score * confidence[:, None]), axis=-1).reshape(len(x), 6)


def relative(obs, paths, companions):
    """Compare two graphs' log ratios to common anchors and displaced peers.

    A peak pair (i, j) compares log(w_i/w_j) to log(p_i/p_j). Equivalently
    compare the two log residuals after subtracting the one at j. The dense
    anchor comparison uses a shared weighted geometric mean in place of j.
    Counts saturate within each cut depth and do not weight repeated hits.
    """
    w = obs[:, :, 7].astype(float).mean(1)
    p = obs[:, :, 4].astype(float)
    common = ((obs[:, :, 0] > 0) & (p > 0)).all(1) & (w > 0)
    i, j = np.nonzero(companions & common[:, None] & common[None, :])
    result = np.zeros((len(GROUPS), 6))
    if common.sum() < 2:
        return result, 0

    residual = np.zeros_like(p)
    residual[common] = np.log(w[common, None]) - np.log(p[common])
    quality = obs[:, :, 1].min(1).astype(float) * common
    confidence = quality * np.sqrt(w)
    confidence /= np.sqrt(confidence @ confidence + 1e-12)
    if confidence.sum() <= 0:
        return result, 0

    # Peak support is symmetric in the candidates, the residual contrast odd.
    anchor = confidence @ residual / confidence.sum()
    score = _preference(residual - anchor, confidence)
    depth = np.array([1.0, 0.5, 0.125])
    total = np.expm1(paths[..., 2]) @ depth
    densities = [common.astype(float)]
    for column in (L + 1, L + 2, L + 11):
        density = (np.expm1(paths[..., column]) @ depth) / np.maximum(total, 1e-8)
        densities.append(density.max(0) * common)
    density = np.stack(densities)
    result[:-1] = (density @ score) / np.sqrt((density**2).sum(1, keepdims=True).clip(min=1))
    if len(i):
        support = np.sqrt(confidence[i] * confidence[j])
        pair = _preference(residual[i] - residual[j], support)
        result[-1] = pair.sum(0) / np.sqrt(len(i))
    return result, len(i)


def objective(beta, x, local, ids, offset, weight, midpoint):
    """Same physical-correction loss on all rows plus a sparse site interaction.

    Extra features are divided by two at training and inference, equivalent
    to a fourfold penalty on their coefficients before this rescaling.
    """
    n = x.shape[1]
    margin = offset + x @ beta[:n]
    margin[ids] += local @ beta[n:]
    oriented = margin.copy()
    oriented[1::2] *= -1
    loss = weight @ np.logaddexp(0.0, -oriented)
    grad = -weight * expit(-oriented)
    grad[1::2] *= -1
    if midpoint:
        mid = margin[ids].reshape(-1, 2).mean(1)
        pair_weight = weight[ids[::2]]
        loss += midpoint * (pair_weight @ (mid**2))
        grad[ids] += np.repeat(midpoint * pair_weight * mid, 2)
    update = np.r_[x.T @ grad, local.T @ grad[ids]]
    return loss + 0.5 * pc.RIDGE * (beta @ beta), update + pc.RIDGE * beta


def solve(x, local, ids, offset, weight, midpoint=0.0):
    require(
        len(x) == len(weight) == len(offset)
        and len(ids) == len(local)
        and len(local) % 2 == len(x) % 2 == 0
        and np.all(np.diff(ids) > 0)
        and np.all(ids[::2] % 2 == 0)
        and np.array_equal(ids[1::2], ids[::2] + 1)
        and (ids >= 0).all()
        and (ids < len(x)).all()
        and (weight > 0).all()
        and np.array_equal(weight[::2], weight[1::2]),
        "unaligned acquisition pair",
    )
    opt = minimize(
        objective,
        np.zeros(x.shape[1] + local.shape[1]),
        args=(x, local, ids, offset, weight, midpoint),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5, "maxcor": 30},
    )
    require(opt.success and np.isfinite(opt.x).all(), f"intensity fit failed {opt.message}")
    return opt.x


def _transformer(pairs, held, prior):
    rows = pairs.filter(pairs["fold"] == 0)
    require(response_judge.roster_sha256(rows) == response_judge.ROSTER, "different transformer holdout")
    tape = response_judge.read_tape(TRANSFORMER, TAPE, len(rows))
    response_judge.verify_control(tape["local_query"][held], prior)
    return tape["full"][held]


def _fit(x, ids, weight, a, x_test, b):
    """Train only on x and a, then apply to paired query rows x_test and b."""
    scale = np.sqrt(np.mean(x * x, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    z, z_test = (np.ascontiguousarray((v / scale).clip(-8, 8)) for v in (x, x_test))
    d = a.shape[1]
    rms = np.sqrt(np.mean(a * a, axis=0))
    scale_local = np.where(rms > 1e-8, rms, 1.0)
    a, b = ((v / scale_local).clip(-8, 8) * 0.5 for v in (a, b))

    scores = {}
    width = d // len(GROUPS)
    for arm, end, mid in (
        ("shared", 0, 0.0),
        ("relative", width, 0.0),
        ("no_companions", d - width, 0.0),
        ("localized", d, 0.0),
        ("midpoint", d, 0.05),
    ):
        beta = solve(z, np.ascontiguousarray(a[:, :end]), ids, x[:, 0], weight, mid)
        pred = x_test[:, 0] + z_test @ beta[: z.shape[1]] + b[:, :end] @ beta[z.shape[1] :]
        scores[arm] = pred.reshape(-1, 2)
    return scores, scale


def _crossfit(p, x, selected, weight, a):
    fold = p["fold"].to_numpy()
    require(set(fold) == {1, 2, 3, 4}, "wrong training split")
    near = p["similarity"].to_numpy()[selected] >= 0.5
    components = p["component"].to_numpy()[selected][near]
    query = x[np.repeat(selected, 2)]
    oof, train_loss = {}, {}
    for k in range(1, 5):
        train = fold != k
        test = ~train[selected]
        rows = np.repeat(train, 2)
        ids = np.flatnonzero(np.repeat(selected[train], 2))
        scores, _ = _fit(x[rows], ids, weight[rows], a[np.repeat(~test, 2)], query, a)
        for name, m in scores.items():
            oof.setdefault(name, np.empty_like(m))[test] = m[test]
            loss = np.logaddexp(0, m[near & ~test] * [-1, 1])
            train_loss.setdefault(name, []).append(loss.ravel())
    report = {}
    for name, m in oof.items():
        v = m[near]
        nll = np.logaddexp(0, v * [-1, 1]).mean(1)
        report[name] = np.column_stack((measures(v)[:, [0, 2]], nll, abs(v.mean(1))))
        diff = differences(report[name], report["shared"], components)
        print(
            "crossfit",
            name,
            int(near.sum()),
            len(np.unique(components)),
            report[name].mean(0).round(6).tolist(),
            "in-fit loss",
            round(float(np.concatenate(train_loss[name]).mean()), 6),
            "minus shared single, loss",
            np.round(np.asarray(diff["delta_single_both_exchange"])[[0, 2]], 6).tolist(),
        )


def train(source, keep, relative, prior):
    """Select training rows before feature normalization and fitting."""
    pairs, obs, g, off = source
    selected = np.zeros(len(pairs), bool)
    selected[keep] = True
    held = pairs["fold"].to_numpy() == 0
    p, fit_idx = base.split(pairs, False)
    require(
        np.array_equal(keep, np.flatnonzero(selected))
        and len(p) == 13646
        and len(relative) == len(keep)
        and np.isfinite(relative).all(),
        "bad site roster",
    )
    ids = np.flatnonzero(np.repeat(selected[~held], 2))
    test_idx = np.flatnonzero(np.repeat(selected & held, 2))
    names, x, _, _ = base.extract(obs, g, off, fit_idx)
    n, x_test, _, _ = base.extract(obs, g, off, test_idx)
    model = json.loads(checked(base.MODEL, frozen.MODEL_SHA).read_bytes())
    require(
        names == n and model["bindings"] == base.bindings() and model["fit_pairs"] == len(p),
        "changed calibration",
    )
    idx = pc.arm_indices(names, "conditional")
    weight = np.repeat(np.where(p["similarity"].to_numpy() >= 0.5, 4.0, 1.0), 2)
    extra = relative.reshape(len(keep), 2, -1)
    d = extra.shape[-1]
    a, b = (extra[m].reshape(-1, d) for m in (~held[keep], held[keep]))
    _crossfit(p, x[:, idx], selected[~held], weight, a)
    scores, scale = _fit(x[:, idx], ids, weight, a, x_test[:, idx], b)
    require(
        np.allclose(scale, np.asarray(model["scale"])[idx], rtol=1e-8, atol=1e-10), "normalization mismatch"
    )
    controls = pc.predict(model, n, x_test)
    require(
        np.allclose(scores["shared"].ravel(), controls["conditional"], rtol=1e-5, atol=1e-5)
        and np.array_equal(np.sign(scores["shared"].ravel()), np.sign(controls["conditional"])),
        "failed to reproduce frozen calibration",
    )
    scores["shared"] = controls["conditional"].reshape(-1, 2)
    scores["raw"] = controls["raw"].reshape(-1, 2)
    scores["transformer"] = _transformer(pairs, selected[held], prior)
    return scores
