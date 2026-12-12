"""Training-fold additive balance fit with an independent local diagnostic after freezing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_fit as base
from scripts.v33 import physical_correction_judge as judge
from scripts.v33 import response_balance as rb
from scripts.v34 import slate_balance as sb
from scripts.v34 import slate_balance_fit as fit
from scripts.v34 import slate_unary as unary
from scripts.v34.slate_balance_drift import TRANSFER

ROOT = Path("data/tmp/v34_slate_unary_20261211")
MODEL = ROOT / "model.json"


def head(x, w):
    """Return one linear candidate score, including the frozen raw offset."""
    rms = np.sqrt((x * x).mean(axis=0))
    scale = np.where(rms > 1e-8, rms, 1.0)
    result = rb.fit_arm("balance", x[:, 0], x / scale, w)
    vector = np.array(result["beta"]) / scale
    vector[0] += 1.0
    return vector


def train(x, folds, near):
    require(
        x.shape == (2 * len(folds), unary.WIDTH)
        and set(folds) == set(fit.FOLDS)
        and folds.ndim == 1
        and near.dtype == bool
        and near.shape == folds.shape,
        "wrong training pairs",
    )
    weights = np.where(near, 4.0, 1.0)
    signed = np.empty(len(x))
    for k in fit.FOLDS:
        train = folds != k
        take = np.repeat(train, 2)
        signed[~take] = x[~take] @ head(x[take], weights[train])
    signed[1::2] *= -1
    w = np.repeat(weights, 2)
    multiplier = fit.temperature(signed, w)
    return dict(
        schema="casmi.v34.slate-unary.v1",
        fit=base.digest(Path(__file__)),
        scorer=base.digest(Path(unary.__file__)),
        balance=base.digest(Path(rb.__file__)),
        temperature_code=base.digest(Path(fit.__file__)),
        training=base.bindings(),
        pairs=len(folds),
        multiplier=multiplier,
        loss_before=float(np.average(np.logaddexp(0, -signed), weights=w)),
        loss_after=float(np.average(np.logaddexp(0, -signed * multiplier), weights=w)),
        weights=(head(x, weights) * multiplier).tolist(),
        allow_promotion=False,
    )


def diagnostic(controls, components, mask):
    metrics = {k: judge.measures(v[mask]) for k, v in controls.items()}
    others = ("balance", "raw", "conditional")
    delta = np.column_stack([metrics["unary"]["single"] - metrics[k]["single"] for k in others])
    ci = judge.intervals(delta, components[mask])
    return dict(
        pairs=int(mask.sum()),
        scores={
            k: {name: float(a[name].mean()) for name in ("single", "both", "exchange", "nll")}
            for k, a in metrics.items()
        },
        single_difference={k: [float(delta[:, i].mean()), *ci[i].tolist()] for i, k in enumerate(others)},
    )


def run():
    # Check the original objective, signed controls and underlying reducers.
    fit.frozen()
    pairs, obs, g, off = base.read()
    p, idx = base.split(pairs, False)
    require(
        len(p) == 13_646 and np.array_equal(idx[1::2], idx[::2] + 1) and (idx[::2] % 2 == 0).all(),
        "training layout",
    )
    x = unary.differences(obs, g, off, idx)
    model = train(x, p["fold"].to_numpy(), p["similarity"].to_numpy() >= 0.5)
    ROOT.mkdir(exist_ok=False)
    with MODEL.open("x") as f:
        json.dump(model, f, allow_nan=False, indent=2)
        f.write("\n")
    frozen = base.digest(MODEL)

    model = json.loads(checked(MODEL, frozen).read_bytes())
    held, ids = base.split(pairs, True)
    near = held["similarity"].to_numpy() >= 0.5
    require(len(held) == 3204 and near.sum() == 261 and (held["fold"] == 0).all(), "diagnostic layout")
    z = unary.differences(obs, g, off, ids)
    receipt = json.loads(checked(rb.ROOT / "receipt.json", TRANSFER).read_bytes())
    with np.load(
        checked(rb.ROOT / "diagnostic.npz", receipt["diagnostic"]["sha256"]), allow_pickle=False
    ) as ref:
        values = {k: ref[k] for k in ("raw", "conditional", "balance")}
    require(np.array_equal(z[:, 0], values["raw"].ravel()), "unary pair axis drift")
    values["balance"] *= json.loads(checked(fit.ROOT / "temperature.json", sb.TEMPERATURE).read_bytes())[
        "multiplier"
    ]
    values["unary"] = (z @ model["weights"]).reshape(-1, 2)
    components = held["component"].to_numpy()
    return dict(
        frozen=frozen,
        reference=TRANSFER,
        balance_temperature=sb.TEMPERATURE,
        all=diagnostic(values, components, np.ones(len(held), bool)),
        near=diagnostic(values, components, near),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    result.update(usage=process(), scope=scope.report())
    path = ROOT / "diagnostic.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(json.dumps({"sha": base.digest(path), **result}))
