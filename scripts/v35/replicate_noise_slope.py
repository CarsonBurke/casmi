"""Integrate persistent error along the candidate contrast over observed settings."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import physical_correction_judge as judge
from scripts.v35 import replicate_noise as noise
from scripts.v35 import replicate_noise_fit as fit
from scripts.v35 import replicate_noise_issue as issue

ROOT = fit.ROOT / "slope"
NAMES = ("original", "independent", "joint")


def sums(values, bounds):
    return np.add.reduceat(values, bounds[:-1])


def estimate(d, truth_z, bounds):
    """Profile the mean slope and error scale exactly at each variance ratio."""
    require(
        d.shape == truth_z.shape
        and d.ndim == 1
        and (d >= 0).all()
        and bounds.ndim == 1
        and len(bounds) >= 2
        and bounds.dtype.kind == "i"
        and bounds[0] == 0
        and bounds[-1] == len(d)
        and (bounds[1:] > bounds[:-1]).all()
        and np.isfinite(d).all()
        and np.isfinite(truth_z).all(),
        "invalid signed series",
    )
    use = d > 0
    n = int(use.sum())
    g = sums(d * d, bounds)
    b = sums(d * truth_z, bounds)
    require(n > 0 and g.sum() > 0, "no shape evidence")
    slope = np.divide(b, g, out=np.zeros_like(b, dtype=float), where=g > 0)
    orthogonal = (truth_z - d * np.repeat(slope, np.diff(bounds)))[use]
    fixed = orthogonal @ orthogonal
    # Exclude zero-information settings, which have neither precision nor likelihood.
    b, g = b[g > 0], g[g > 0]

    def profile(ratio):
        denom = 1 + ratio * g
        beta = (b / denom).sum() / (g / denom).sum()
        residual = b - beta * g
        ss = fixed + np.sum((residual**2 / g) / denom)
        var = ss / n
        require(np.isfinite(var) and var > 0, "degenerate fitted dispersion")
        nll = (n * (1 + np.log(var)) + np.log(denom).sum()) * 0.5
        derivative = (np.sum(g / denom) - np.sum((residual / denom) ** 2) / var) * 0.5
        return dict(
            beta=float(beta), sigma2=float(var), tau2=float(ratio * var), risk=float(nll / n)
        ), derivative

    # This likelihood need not be unimodal. A high-leverage series with
    # almost no residual can make the origin a local but suboptimal minimum.
    # Keep the boundary and bracket stationary minima on all observed scales.
    scale = g.max()

    def derivative(u):
        return profile(np.expm1(u) / scale)[1]

    end = np.log1p(scale / g.min() / np.sqrt(np.finfo(float).eps))
    grid = np.linspace(0.0, end, max(257, int(np.ceil(end * 12)) + 1))
    slopes = np.array([derivative(u) for u in grid])
    require(slopes[-1] > 0, "no finite positive residual variance optimum")
    choices = [profile(0)[0]]
    for i in np.flatnonzero((slopes[:-1] < 0) & (slopes[1:] >= 0)):
        u = brentq(derivative, grid[i], grid[i + 1])
        choices.append(profile(np.expm1(u) / scale)[0])
    models = dict(
        original=dict(beta=1.0, sigma2=1.0, tau2=0.0),
        independent=choices[0],
        joint=min(choices, key=lambda x: x["risk"]),
    )
    require(all(v["beta"] > 0 for v in models.values()), "reversed shape fit")
    return models


def predict(model, d, z, bounds=None):
    """Return signed likelihood ratio and equal-odds shape resolution."""
    require(
        np.isfinite([model["beta"], model["sigma2"], model["tau2"]]).all()
        and model["beta"] > 0
        and model["sigma2"] > 0
        and model["tau2"] >= 0
        and d.shape == z.shape
        and d.ndim == 1
        and np.isfinite(d).all()
        and (d >= 0).all()
        and np.isfinite(z).all()
        and (
            bounds is None
            or (
                bounds.ndim == 1
                and len(bounds) >= 2
                and bounds.dtype.kind == "i"
                and bounds[0] == 0
                and bounds[-1] == len(d)
                and (bounds[1:] > bounds[:-1]).all()
            )
        ),
        "invalid directional inputs or law",
    )
    g, b = d * d, d * z
    if bounds is not None:
        g, b = sums(g, bounds), sums(b, bounds)
    var = model["sigma2"] + model["tau2"] * g
    return 2 * model["beta"] * b / var, 2 * ndtr(model["beta"] * np.sqrt(g / var)) - 1


def physical(obs, g, off, params, baseline=True):
    """Extract D and z once. Recover the original frozen response when needed."""
    live = noise.observed(obs)
    residual, phi = noise.moments(obs[live])
    index = np.repeat(np.arange(len(g)), np.diff(off))[live]
    v = noise.variances(phi, params["variance"])
    var = np.maximum(v["within"], v["total"])
    signed, z, _ = noise.shape(index, residual, var, len(g))
    h = 1 / var
    delta = residual[:, 1] - residual[:, 0]
    norm = np.bincount(index, weights=h, minlength=len(g)).astype(float)
    total = np.bincount(index, weights=h * delta, minlength=len(g))
    mean = np.divide(total, norm, out=np.zeros(len(g)), where=norm > 0)
    info = np.bincount(index, weights=h * (delta - mean[index]) ** 2, minlength=len(g))
    d = np.where((info > 1e-20) & (np.bincount(index, minlength=len(g)) >= 2), np.sqrt(info) * 0.5, 0)
    require(np.allclose(2 * d * z, signed, atol=1e-11, rtol=0), "shape reconstruction")
    f = np.zeros(len(g))
    if baseline:
        anchor = params["anchor"]
        lengths = fit.issue_physical._check_observations(obs, g, off)
        cols = fit.issue_physical._reduce(obs, g, lengths)
        f = fit.model.predict(anchor, anchor["names"], np.column_stack([cols[k] for k in anchor["names"]]))
    return np.column_stack((d, z, f))


def directions(inputs, folds, params, estimate_only=False):
    series, old, new = inputs
    groups, which = fit.select(series, folds)
    idx, bounds = fit.rows(series, which)
    if set(folds) == {4}:
        idx = idx[series.selected[idx]]
        require(len(idx) == len(which), "wrong calibration settings")
        bounds = np.arange(len(idx) + 1)
    chunks = []
    for start in range(0, len(idx), 1536):
        obs, g, off, _ = fit.pack.take(old, new, series.index[idx[start : start + 1536]])
        chunks.append(physical(obs, g, off, params, not estimate_only))
    return groups, np.vstack(chunks), bounds, series.selected[idx]


def gates(model, x):
    d, z, f = x.T
    s, c = predict(model, d, z)
    return noise.design(f, (s, z, c))


def train(params):
    inputs = fit.inputs("fit")
    groups, x, bounds, _ = directions(inputs, [1, 2, 3], params, True)
    d, z, _ = x.T
    y = np.repeat(np.tile([1, -1], len(groups)), np.diff(bounds))
    models = estimate(d, z * y, bounds)
    calibration, x, _, _ = directions(inputs, [4], params)
    labels = np.tile([1.0, -1.0], len(calibration))
    w = np.repeat(np.where(calibration["similarity"].to_numpy() >= 0.5, 4.0, 1.0), 2)
    arms = {"original": params["arms"]["total"]}
    for k in NAMES[1:]:
        arms[k] = fit.model.calibrate(*gates(models[k], x), labels, w)
    return dict(
        models=models,
        arms=arms,
        scans=len(d),
        informative=int((d > 0).sum()),
        frozen=issue.FROZEN,
        code=fit.data.sha(__file__),
        allow_promotion=False,
    )


def corrections(models, x):
    return {k: fit.model.predict(models["arms"][k], *gates(models["models"][k], x)) for k in NAMES}


def evaluate(models, params):
    groups, x, bounds, anchor = directions(fit.inputs("held"), [0], params)
    d, z, _ = x.T
    pred = corrections(models, x)
    result = {}
    for name, mask in (("near", groups["similarity"].to_numpy() >= 0.5), ("all", np.ones(len(groups), bool))):
        rows = np.repeat(mask, 2)
        component = groups["component"].to_numpy()[mask]
        result[name] = {}
        for policy in ("single", "joint"):
            arms = {}
            metrics = {}
            for k, m in models["models"].items():
                s, c = predict(m, d[anchor], z[anchor]) if policy == "single" else predict(m, d, z, bounds)
                a = s[rows].reshape(-1, 2)
                metrics[k] = judge.measures(a)
                r = issue.reliability(a.ravel(), c[rows], np.tile([1, -1], len(a)))
                arms[k] = {b: r[b] for b in ("observed", "predicted", "mse")}
                arms[k]["nll"] = float(metrics[k]["nll"].mean())
                if policy == "single":
                    v = judge.measures(pred[k][anchor][rows].reshape(-1, 2))
                    arms[k].update(combined=float(v["single"].mean()), combined_nll=float(v["nll"].mean()))
            require(len(set(m["observed"] for m in arms.values())) == 1, "shape sign changed")
            delta = np.column_stack([metrics["joint"]["nll"] - metrics[k]["nll"] for k in NAMES[:2]])
            ci = judge.intervals(delta, component)
            result[name][policy] = dict(
                arms=arms,
                joint_nll_minus={
                    k: [float(delta[:, i].mean()), *ci[i].tolist()] for i, k in enumerate(NAMES[:2])
                },
            )
    source = json.loads(
        fit.data.checked(
            fit.ROOT / "report.json", "878f5b9d59f169e23aa8087cb907a32f1c24ddb71992de1e64cda2239ec6b916"
        ).read_bytes()
    )
    require(
        abs(
            source["near"]["single"]["scores"]["total"]["single"]
            - result["near"]["single"]["arms"]["original"]["combined"]
        )
        < 1e-12,
        "original sign drift",
    )
    return result


def transfer(models, params):
    src = issue.slate_inputs
    grid = issue.slate_physics
    original = grid.receipt(src.TRANSFER, src.TRANSFER_SHA)
    off = grid._arrays(src.TRANSFER, original, ("off",))["off"]
    meta = grid.receipt(issue.transfer.ROOT, issue.CORRECTED)
    tape = grid._physics(issue.transfer.ROOT, meta)
    chunks = []
    for start in range(0, len(off) - 1, 1536):
        end = min(start + 1536, len(off) - 1)
        chunks.append(
            physical(
                tape["obs"][off[start] : off[end]],
                tape["global"][start:end],
                off[start : end + 1] - off[start],
                params,
            )
        )
    x = np.vstack(chunks)
    out = corrections(models, x)
    for k, model in models["models"].items():
        out["shape_" + k] = predict(model, x[:, 0], x[:, 1])[0]
    for v in out.values():
        v[np.diff(off) == 0] = 0
    ref = "6999de9679220b587749053b02f0e14d39a50c6c0787ce13b41e4430fa8bee78"
    with np.load(fit.data.checked(fit.ROOT / "transfer.npz", ref), allow_pickle=False) as archive:
        require(
            np.allclose(out["original"], archive["total"], rtol=0, atol=1e-11)
            and np.allclose(out["shape_original"], archive["shape_total"], rtol=0, atol=1e-11),
            "original transfer drift",
        )
    path = ROOT / "transfer.npz"
    with path.open("xb") as f:
        np.savez(f, **out)
    return fit.data.sha(path)


if __name__ == "__main__":
    with Scope() as scope:
        params = issue.load()
        models = train(params)
        ROOT.mkdir()
        path = ROOT / "frozen.json"
        path.write_text(json.dumps(models, allow_nan=False, indent=2) + "\n")
        sha = fit.data.sha(path)
        models = json.loads(fit.data.checked(path, sha).read_bytes())
        issued = transfer(models, params)
        result = evaluate(models, params)
    result.update(frozen=sha, transfer=issued, usage=process(), scope=scope.report(), allow_promotion=False)
    path = ROOT / "report.json"
    path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                sha=fit.data.sha(path),
                transfer=issued,
                models=models["models"],
                usage=result["usage"],
                near=result["near"],
            )
        )
    )
