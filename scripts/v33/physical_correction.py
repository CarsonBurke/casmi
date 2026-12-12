"""A signed pairwise correction to FoldA. All inputs refer to one acquisition at a time.

No acquisition-side or graph identity field reaches the features or scorer.
A positive margin favors the first graph. Swapping graph columns negates it.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import require

OBS = tuple(
    [
        "matched",
        "posterior",
        "llr",
        "peak_ll",
        "p_pred",
        "log_p_pred",
        "missing",
        "w_safe",
        "ll_norm",
        "intensity_residual",
        "water",
        "nl64",
        "cut_depth",
        "edge_entropy",
        "ll_obs",
        "ll_fwd",
    ]
)
GLOBAL = ("ll_fwd", "ll_obs", "unmatched_mass", "smooth_log_m")
ARMS = ("evidence", "pooled", "conditional")
RIDGE = 16.0


def _diff(x):
    return x[:, 0] - x[:, 1]


def _validate(obs, g, off):
    require(
        g.ndim == 3 and g.shape[1:] == (2, 4) and obs.shape == (len(obs), 2, len(OBS)),
        "wrong channel or candidate axes",
    )
    require(
        off.shape == (len(g) + 1,)
        and off.dtype.kind == "i"
        and off[0] == 0
        and off[-1] == len(obs)
        and (np.diff(off) >= 0).all(),
        "invalid scan boundaries",
    )
    require(np.isfinite(obs).all() and np.isfinite(g).all(), "nonfinite evidence")
    require(
        ((obs[:, :, 0] == 0) | (obs[:, :, 0] == 1)).all() and np.array_equal(obs[:, :, 6], obs[:, :, 4] == 0),
        "wrong support flags",
    )
    require((obs[:, :, 4] >= 0).all() and (obs[:, :, 7] >= 0).all(), "negative probability or weight")
    require(np.allclose(obs[:, 0, 7], obs[:, 1, 7], atol=1e-6, rtol=1e-5), "inconsistent observed weights")
    require(
        np.array_equal(obs[:, :, 14:], np.repeat(g[:, :, 1::-1], np.diff(off), axis=0)),
        "observed and global rows misaligned",
    )


def features(obs, g, off):
    """Build odd coordinates and support counts for a bounded chunk of independent scans."""
    _validate(obs, g, off)
    n = len(g)
    scan = np.repeat(np.arange(n), np.diff(off))

    def total(x):
        return np.bincount(scan, weights=x, minlength=n)

    # Preserve raw relative evidence, even outside the top-48 projection.
    columns = {
        "raw": _diff(g[:, :, 0].astype(float)),
        "obs": _diff(g[:, :, 1].astype(float)),
        "unmatched": _diff(g[:, :, 2].astype(float)),
        "smooth": _diff(g[:, :, 3].astype(float)),
    }
    m, post, llr, ll, p, _, missing, w, gain, res, water, nl, cuts, entropy = (
        obs[:, :, :14].astype(float).transpose(2, 0, 1)
    )
    w = w.mean(1)
    usable = w > 0
    valid = (m > 0) & (missing == 0) & usable[:, None]
    unique = valid.sum(1) == 1
    both = valid.all(1)
    # Presence of a predicted edge and its disagreement in intensity are
    # separate events. A censored cell must never act as a perfect prediction.
    weight = w / np.sqrt(total(w * w)[scan].clip(min=1e-16))
    uniform = usable / np.sqrt(total(usable)[scan].clip(min=1.0))

    def pool(prefix, key, v, mask, *, weighted=True):
        delta = _diff(v) * mask
        columns[prefix + "." + key] = total(delta * uniform)
        if weighted:
            columns[prefix + "." + key + "_w"] = total(delta * weight)

    for group, where in (("unique", unique), ("shared", both)):
        for name, z in (
            ("matched", m),
            ("posterior", post),
            ("llr", llr.clip(-5, 12)),
            ("gain", gain),
            ("ll", ll),
            ("entropy", entropy),
            ("cuts", cuts),
            ("water", water),
            ("nl64", nl),
            ("certain", np.maximum(llr - 6, 0)),
            ("weak", np.minimum(llr, 1)),
            ("posterior_entropy", post * entropy),
            ("posterior_water", post * water),
        ):
            pool("evidence." + group, name, z, where)
    # A useful response can have a query-dependent offset. Estimate it
    # symmetrically from co-predicted high-posterior ions of THIS scan only.
    common_weight = both * post.min(1) * np.sqrt(w)
    shift = total(common_weight * res.mean(1).clip(-5, 5)) / (0.25 + total(common_weight))
    corrected = res - shift[scan, None]
    residuals = {
        "res": res,
        "absolute": abs(res),
        "under": np.maximum(res - np.log(8), 0),
        "over": np.maximum(-res - np.log(8), 0),
        "robust": np.tanh(res / 2),
        "posterior_error": post * abs(res),
        "centered_abs": abs(corrected),
        "centered_shape": np.tanh(corrected / 2),
        "positive_p": np.sqrt(p),
        "imbalance": (w[:, None] - p) / (w[:, None] + p + 1e-8),
    }
    for name, z in residuals.items():
        # Pooled arm reproduces zero-filled errors even if one graph has no
        # prediction. Conditional arm estimates separate costs on each type.
        pool("pooled", name, z, unique | both)
        for group, where in (("unique", unique), ("shared", both)):
            pool("conditional." + group, name, z * valid, where)

    def affinity(pred):
        return np.column_stack(
            [
                total(pred[:, i] * w) / np.sqrt((total(pred[:, i] ** 2) * total(w * w)).clip(min=1e-18))
                for i in range(2)
            ]
        )

    for key, pred in (("cos", p), ("cos_sqrt", np.sqrt(p))):
        sim = _diff(affinity(pred * valid))
        columns["pooled." + key] = sim
        columns["conditional." + key] = sim
        columns["conditional.shared." + key] = _diff(affinity(pred * both[:, None]))
    # The following counts are retained for incidence only. No labels, no
    # threshold on them and no weighting by them are used in model fitting.
    matched_only = unique & (m.sum(1) == 1)
    score = (llr * valid).sum(1)
    positive = matched_only & (score > 0)
    moderate = positive & (score <= 6)
    under = moderate & ((res * valid).sum(1) >= np.log(8))
    weak = under & ((p * valid).sum(1) <= 0.002)
    cells = {
        "unique": matched_only,
        "positive": positive,
        "moderate": moderate,
        "under": under,
        "weak": weak,
        "literal": under & (w >= 0.4),
        "high_weight": under & (w >= 0.1),
        "shared": both,
    }
    counts = {k: np.stack([total(mask & v) for v in valid.T], axis=1) for k, mask in cells.items()}
    counts["selected"] = np.stack((np.diff(off), total(usable)), axis=1)
    return tuple(columns), np.column_stack(tuple(columns.values())), counts


def arm_indices(names, arm):
    require(arm in ARMS, "unknown correction arm")
    return np.array([not k.startswith(("pooled.", "conditional.")) or k.startswith(arm + ".") for k in names])


def train(names, x, y, weight):
    """Take only fit rows. Labels are supplied independently of feature order."""
    require(
        x.shape == (len(y), len(names))
        and weight.shape == y.shape
        and (weight > 0).all()
        and (abs(y) == 1).all()
        and names[0] == "raw"
        and np.isfinite(x).all(),
        "invalid fit rows",
    )
    rms = np.sqrt(np.mean(x * x, axis=0))
    # A constant zero during fitting cannot carry a new learned correction.
    scale = np.where(rms > 1e-8, rms, 1.0)
    z = (x / scale).clip(-8, 8) * y[:, None]
    offset = x[:, 0] * y
    arms = {}
    for arm in ARMS:
        keep = arm_indices(names, arm)
        data = np.ascontiguousarray(z[:, keep])

        def objective(beta, data=data):
            neg = -(offset + data @ beta)
            loss = weight @ np.logaddexp(0, neg) + 0.5 * RIDGE * (beta @ beta)
            return float(loss), RIDGE * beta - data.T @ (weight * expit(neg))

        opt = minimize(
            objective,
            np.zeros(keep.sum()),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-5, "maxcor": 30},
        )
        require(opt.success and np.isfinite(opt.x).all(), f"{arm} fit failed: {opt.message}")
        arms[arm] = {"beta": opt.x.tolist(), "iterations": int(opt.nit), "loss": float(opt.fun)}
    return {"columns": list(names), "scale": scale.tolist(), "ridge": RIDGE, "arms": arms}


def predict(model, names, x):
    """Apply a frozen model without re-estimating any moments on its queries."""
    require(
        list(names) == model["columns"] and names[0] == "raw" and x.shape[1] == len(names), "wrong features"
    )
    scale = np.asarray(model["scale"])
    require(
        (scale > 0).all() and np.isfinite(scale).all() and np.isfinite(x).all(), "invalid scale or features"
    )
    z = (x / scale).clip(-8, 8)
    out = {"raw": x[:, 0]}
    for arm in ARMS:
        beta = np.asarray(model["arms"][arm]["beta"])
        out[arm] = x[:, 0] + z[:, arm_indices(names, arm)] @ beta
        require(np.isfinite(out[arm]).all(), "nonfinite score")
    return out


def score(model, obs, g, off):
    """Return one trained X-minus-Y margin per observation."""
    names, x, _ = features(obs, g, off)
    return predict(model, names, x)["conditional"]
