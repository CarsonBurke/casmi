"""Held descriptive decomposition of residuals in the actual candidate direction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as judge
from scripts.v35 import replicate_noise as noise
from scripts.v35 import replicate_noise_fit as fit
from scripts.v35 import replicate_noise_issue as issue

REFERENCE = "878f5b9d59f169e23aa8087cb907a32f1c24ddb71992de1e64cda2239ec6b916"


def projection(index, residual, variance, side):
    """Condition on a fixed contrast. Centering changes the ideal diagonal share."""
    n = len(side)
    norm = 1 / variance
    sign = 1 - 2 * side
    require(np.isin(side, (0, 1)).all() and (norm > 0).all(), "invalid direction")

    def total(y):
        return np.bincount(index, weights=y, minlength=n).astype(float, copy=False)

    def center(x):
        mean = np.divide(total(norm * x), weight, out=np.zeros(n), where=weight > 0)
        return x - mean[index]

    signed, z, _ = noise.shape(index, residual, variance, n)
    weight = total(norm)
    d = center(residual[:, 1] - residual[:, 0])
    e = center(residual[np.arange(len(index)), side[index]])
    info = total(norm * d * d)
    valid = (info > 1e-20) & (np.bincount(index, minlength=n) >= 2)
    sd = np.sqrt(np.where(valid, info, 0))
    a = sign[index] * norm * d / np.where(valid, sd, 1)[index]
    term = a * e
    error = total(term)
    expected = sd / 2
    require(
        np.allclose(error[valid], (sign * z - expected)[valid], atol=1e-10, rtol=0), "directional residual"
    )
    diagonal = total(term**2)
    cross = error**2 - diagonal
    reference = np.divide(total(a * a), weight, out=np.zeros(n), where=weight > 0)
    return np.column_stack((signed, expected, error, diagonal, cross, reference))


def summarize(z, bounds, anchors, mask):
    counts = np.diff(bounds)
    directions = np.repeat(mask, 2)
    chosen = np.repeat(directions, counts)
    take = chosen & anchors & (z[:, 1] > 0)
    _, prediction, error, diag, cross, reference = z[take].T
    informative = chosen & (z[:, 1] > 0)
    n = np.add.reduceat(informative.astype(int), bounds[:-1])
    eligible = n >= 2
    avg = np.add.reduceat(z[:, 2] * informative, bounds[:-1]) / n.clip(min=1)
    second = np.add.reduceat(z[:, 2] ** 2 * informative, bounds[:-1]) / n.clip(min=1)
    repeated = second[eligible]
    w = (repeated - avg[eligible] ** 2) * n[eligible] / (n[eligible] - 1)
    return dict(
        informative=int(take.sum()),
        expected=float(prediction.mean()),
        mean_error=float(error.mean()),
        observed=float((prediction + error).mean()),
        bias_squared=float(error.mean() ** 2),
        mse=float(np.mean(error**2)),
        variance=float(error.var()),
        diagonal=float(diag.mean()),
        cross=float(cross.mean()),
        ideal_diagonal=float(1 - reference.mean()),
        ideal_cross=float(reference.mean()),
        repeats=len(repeated),
        repeat_mse=float(repeated.mean()),
        within=float(w.mean()),
        persistent=float((repeated - w).mean()),
    )


def run():
    model = issue.load()
    reference = json.loads(fit.data.checked(fit.ROOT / "report.json", REFERENCE).read_bytes())
    series, old, new = fit.inputs("held")
    groups, which = fit.select(series, [0])
    ids, bounds = fit.rows(series, which)
    side = series.index[ids] % 2
    anchors = series.selected[ids]
    parts = []
    for start in range(0, len(ids), 1536):
        rows = series.index[ids[start : start + 1536]]
        obs, _, off, _ = fit.pack.take(old, new, rows)
        live = noise.observed(obs)
        index = np.repeat(np.arange(len(rows)), np.diff(off))[live]
        residual, phi = noise.moments(obs[live])
        variances = noise.variances(phi, model["variance"])
        v = np.maximum(variances["within"], variances["total"])
        z = projection(index, residual, v, side[start : start + 1536])
        flat = noise.shape(
            index, residual, np.full(len(v), model["variance"]["total"]["constant"]), len(rows)
        )[0]
        parts.append(np.column_stack((z, flat)))
    result = {}
    z = np.vstack(parts)
    for name, mask in (("near", groups["similarity"].to_numpy() >= 0.5), ("all", np.ones(len(groups), bool))):
        info = summarize(z[:, :6], bounds, anchors, mask)
        one = z[anchors].reshape(-1, 2, z.shape[1])[mask]
        delta = []
        for arm, k in (("shape_total", 0), ("shape_flat", -1)):
            values = judge.measures(one[:, :, k])["single"]
            original = reference[name]["single"]["scores"][arm]["single"]
            require(abs(values.mean() - original) < 1e-12, "changed previous direction")
            delta.append(values)
        difference = delta[0] - delta[1]
        ci = judge.intervals(difference[:, None], groups["component"].to_numpy()[mask])
        info["shape_delta"] = [float(difference.mean()), *ci[0].tolist()]
        result[name] = info
    return result


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    result.update(
        source=REFERENCE,
        frozen=issue.FROZEN,
        code=fit.data.sha(Path(__file__)),
        usage=process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    path = fit.ROOT / "direction.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"sha": fit.data.sha(path), **result}))
