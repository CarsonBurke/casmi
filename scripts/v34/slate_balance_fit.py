"""Calibrate the existing physical balance head only on cross-fitted training pairs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import issue_physical as physical
from scripts.v33 import physical_correction as pc
from scripts.v33 import physical_correction_fit as base
from scripts.v33 import response_balance as rb

ROOT = Path("data/tmp/v34_slate_balance_20261211")
FROZEN = "665f1d4b2f3c4722481d60742145ef09d990105c6b387eaa97c7c43713c753fc"
FOLDS = (1, 2, 3, 4)


def frozen():
    """Bind the old fit and columns. No rescaling on the new support."""
    model = json.loads(checked(rb.ROOT / "frozen.json", FROZEN).read_bytes())
    require(
        model["code"] == base.digest(Path(rb.__file__))
        and model["bindings"] == base.bindings()
        and model["control"] == physical.FROZEN
        and model["train_pairs"] == 13_646
        and model["ridge"] == pc.RIDGE,
        "physical balance provenance changed",
    )
    issuer = physical.PhysicalIssuer.load(base.MODEL)
    beta = np.asarray(model["arms"]["balance"]["beta"])
    require(beta.shape == issuer.beta.shape == (100,) and np.isfinite(beta).all(), "bad balance head")
    return issuer, beta


def temperature(margin, weight):
    """Positive inverse temperature for true-signed, pair-balanced binary likelihood."""
    require(
        margin.ndim == 1
        and weight.shape == margin.shape
        and np.isfinite(margin).all()
        and np.isfinite(weight).all()
        and (weight > 0).all()
        and (margin < 0).any()
        and weight @ margin > 0,
        "need finite interior calibration optimum",
    )
    normalized = weight / weight.sum()

    def slope(t):
        return -float((normalized * margin) @ expit(-t * margin))

    high = 1.0
    while slope(high) < 0:
        high *= 2
        require(np.isfinite(high), "unbounded calibration")
    t = brentq(slope, 0, high)
    require(t > 0 and np.isfinite(t), "nonpositive calibration")
    return t


def crossfit(x, folds, weights):
    """One X-minus-Y row on each observation, with the two observations adjacent."""
    require(
        x.ndim == 2
        and x.shape[1] > 0
        and folds.ndim == 1
        and weights.shape == folds.shape
        and len(x) == 2 * len(folds)
        and set(folds) == set(FOLDS)
        and np.isfinite(x).all()
        and np.isfinite(weights).all()
        and (weights > 0).all(),
        "invalid calibration roles",
    )
    signed = np.empty(len(x), np.float64)
    steps = {}
    for k in FOLDS:
        train = folds != k
        take = np.repeat(train, 2)
        fit = x[take]
        rms = np.sqrt((fit * fit).mean(0))
        scale = np.where(rms > 1e-8, rms, 1.0)
        result = rb.fit_arm("balance", fit[:, 0], (fit / scale).clip(-8, 8), weights[train])
        hold = x[~take]
        signed[~take] = hold[:, 0] + (hold / scale).clip(-8, 8) @ np.asarray(result["beta"])
        steps[str(k)] = result["steps"]
    signed[1::2] *= -1
    return signed, steps


def fit():
    issuer, _ = frozen()
    pairs, obs, g, off = base.read()
    p, idx = base.split(pairs, False)
    require(
        len(p) == 13_646 and (idx[::2] % 2 == 0).all() and np.array_equal(idx[1::2], idx[::2] + 1),
        "invalid training pairs",
    )
    names, x, _, _ = base.extract(obs, g, off, idx)
    keep = pc.arm_indices(names, "conditional")
    require(tuple(np.asarray(names)[keep]) == issuer.names and names[0] == "raw", "feature order changed")
    # Match the original fit's row-major scaling, before selecting columns.
    scales = np.sqrt((x * x).mean(0))[keep]
    require(np.array_equal(np.where(scales > 1e-8, scales, 1.0), issuer.scale), "RMS mismatch")
    folds = p["fold"].to_numpy()
    near = p["similarity"].to_numpy() >= 0.5
    weights = np.where(near, 4.0, 1.0)
    signed, steps = crossfit(np.ascontiguousarray(x[:, keep]), folds, weights)
    w = np.repeat(weights, 2)
    t = temperature(signed, w)

    def summary(mask):
        a = np.repeat(mask, 2)
        return dict(
            pairs=int(mask.sum()),
            before=float(np.average(np.logaddexp(0, -signed[a]), weights=w[a])),
            after=float(np.average(np.logaddexp(0, -t * signed[a]), weights=w[a])),
        )

    return dict(
        schema="casmi.v34.slate-balance-temperature.v1",
        code=base.digest(Path(__file__)),
        balance=FROZEN,
        calibration=physical.PACKAGE,
        bindings=base.bindings(),
        multiplier=t,
        all=summary(np.ones(len(p), bool)),
        near=summary(near),
        folds={str(k): summary(folds == k) for k in FOLDS},
        steps=steps,
        allow_promotion=False,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "temperature.json"
    require(not path.exists(), "already calibrated")
    with Scope() as scope:
        result = fit()
    result.update(usage=process(), scope=scope.report())
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"sha": base.digest(path), **result}))
