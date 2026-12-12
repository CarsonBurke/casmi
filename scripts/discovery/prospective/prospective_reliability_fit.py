"""Learn monotone calibration laws on the unchanged 40602 FIT calibration labels."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from casmi import usage
from casmi.inverse import conditional_reliability as law
from scripts.discovery import fit_routes, observed_search, panel_spectra, rel_ions
from scripts.discovery import prospective_calibrated_issue as prior
from scripts.discovery import prospective_calibrated_split as split
from scripts.discovery import refit_model_data as data
from scripts.discovery.prospective_frame import require, sha

ROOT = Path("data/tmp/discovery_prospective_reliability_20261212")
BASE = "122c1103b7faf88f675b949013fbcefefa903a0429886a65d432aaf7cb551c74"
VERIFICATION = "c1c65fad5d5cdb0d28d5a36a935d9ce21c671b01000fbf22b489e1f6b1c0c761"
PENALTY = 0.2
READERS = prior.physical.ARMS


def binding():
    return dict(
        script=sha(__file__),
        portable=sha(law.__file__),
        protocol=prior.binding(),
        base=BASE,
        verification=VERIFICATION,
        ions=rel_ions.FIT,
        inventory=observed_search.PINS,
        sources={x.__name__: sha(x.__file__) for x in (fit_routes, observed_search, panel_spectra, rel_ions)},
        penalty=PENALTY,
        modes=list(law.MODES),
        **split.GRANTS,
    )


def inputs():
    anchored = prior.read(prior.ROOT / "calibration.json", BASE)
    verification = prior.read(prior.ROOT / "verification.json", VERIFICATION)
    require(
        anchored["binding"] == prior.binding() and verification["calibration"] == BASE, "changed calibration"
    )
    menu, part, physical, receipt = prior.projection()
    spectrum = rel_ions.load_fit()
    require(
        np.array_equal(spectrum.owners, fit_routes.owners()) and data.sha(menu.sid) == anchored["support"],
        "changed owner axis",
    )
    obs = spectrum.values[part >= split.LEARN]
    grid = observed_search.catalogue()
    frames = {
        name: law.prepare(menu.groups, menu.native, menu.scores, scores, obs, grid)
        for name, scores in physical.items()
    }
    original = {}
    for key, v in prior.score(menu, physical, anchored["models"]):
        if key.split(".")[1] in ("half", "triple"):
            require(data.sha(v) == anchored["scores"][key], "changed static price")
            original[key] = v
    return menu, part, frames, receipt, anchored["models"], original


def training_rows(frame, owners, target):
    """Collect complete answer formula groups only. Decisions stay label-free."""
    require(
        owners.shape == target.shape
        and len(np.unique(owners)) == len(owners)
        and (target <= frame.shape[1]).all()
        and (target >= 0).all(),
        "invalid selected training labels",
    )
    keep = target < frame.shape[1]
    lookup = np.full(frame.shape, -1, np.int32)
    lookup[frame.row, frame.col] = np.arange(len(frame.row))
    where = lookup[owners[keep], target[keep]]
    require(len(where) > 0 and np.all(where >= 0), "missing training target")
    keys = frame.segment[where]
    length = np.diff(np.r_[frame.start, len(frame.row)])[keys]
    starts = np.r_[0, length.cumsum()[:-1]]
    row = np.repeat(np.arange(len(keys)), length)
    positions = np.arange(len(row)) + (frame.start[keys] - starts)[row]
    positive = starts + where - frame.start[keys]
    require(
        np.array_equal(positions[positive], where) and np.array_equal(frame.segment[positions], keys[row]),
        "wrong comparison set",
    )
    return positions, starts, row, positive


def regularizer(mode):
    linear, _, width = law.layout(mode)
    p = np.eye(width)
    p[:linear] = 0.0
    for i in range(3, linear):
        p[i, i], p[i, i - 3] = 1.0, -1.0
    return (p.T @ p) / (PENALTY**2)


class Loss:
    def __init__(self, x, starts, index, mode):
        self.x = x
        self.starts = starts
        self.index = index
        self.ridge = regularizer(mode)

    def evaluate(self, w, *, scales=False):
        u = self.x @ w
        best = np.maximum.reduceat(u, self.starts)
        ex = np.exp(u - best[self.index])
        denom = np.add.reduceat(ex, self.starts)
        prob = ex / denom[self.index]
        if scales:
            diagonal = np.diag(self.ridge).copy()
            for j, v in enumerate(self.x.T):
                e = prob * v
                expected = np.add.reduceat(e, self.starts)
                diagonal[j] += e @ v - expected @ expected
            return np.maximum(diagonal, 1.0) ** -0.5
        penalty = self.ridge @ w
        value = (best + np.log(denom)).sum() + 0.5 * (penalty @ w)
        return value, self.x.T @ prob + penalty


def learn(frame, positions, mode, beta):
    start = perf_counter()
    take, offsets, index, positive = positions
    x = law.design(frame.logs[take], frame.context, frame.segment[take], mode)
    chosen = x[positive]
    for i, col in enumerate(x.T):
        col -= chosen[index, i]
    require(not x[positive].any() and np.isfinite(x).all(), "uncentered targets")
    loss = Loss(x, offsets, index, mode)
    linear, _, width = law.layout(mode)
    initial = np.zeros(width)
    initial[:linear] = np.tile(beta, linear // 3)
    lower = np.zeros(width)
    lower[:linear] = law.FLOOR
    scale = loss.evaluate(initial, scales=True)

    def evaluate(t):
        value, gradient = loss.evaluate(t * scale)
        return value, gradient * scale

    result = minimize(
        evaluate,
        initial / scale,
        method="L-BFGS-B",
        jac=True,
        bounds=[(x, None) for x in lower / scale],
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500, "maxcor": 16},
    )
    coefficients = np.maximum(lower, result.x * scale)
    value, grad = loss.evaluate(coefficients)
    projected = np.where(coefficients > lower + 1e-12, grad, np.minimum(0, grad))
    discrepancy = float(np.abs(projected).max() / len(offsets))
    require(
        result.success and discrepancy < 1e-5 and np.isfinite(coefficients).all(),
        f"unconverged fit {result.message}, {discrepancy=}",
    )
    return dict(
        weights=coefficients.tolist(),
        nll=float((value - 0.5 * coefficients @ loss.ridge @ coefficients) / len(offsets)),
        gradient=discrepancy,
        seconds=perf_counter() - start,
        evaluations=int(result.nfev),
        edges=len(index),
        kept=len(offsets),
        columns=x.shape[1],
    )


def calibrate(part, frames, receipt, models):
    target, _ = prior.labels(part, split.LEARN, receipt)
    owners = np.flatnonzero(part[part >= split.LEARN] == split.LEARN)
    fits = {}
    for name, frame in frames.items():
        positions = training_rows(frame, owners, target)
        beta = [models[name]["triple"]["settings"][key] for key in prior.mle.TERMS]
        fits[name] = {}
        for mode in law.MODES:
            fit = learn(frame, positions, mode, beta)
            print(name, mode, {k: v for k, v in fit.items() if k != "weights"}, flush=True)
            fits[name][mode] = fit
    return fits


def score(frames, models, original):
    scores = dict(original)
    for name, frame in frames.items():
        for mode in law.MODES:
            key = name + "." + mode
            scores[key] = law.price(frame, mode, models[name][mode]["weights"])
    return scores


def issue():
    cfg = binding()
    menu, part, frames, receipt, models, original = inputs()
    fits = calibrate(part, frames, receipt, models)
    scores = score(frames, fits, original)
    return dict(
        binding=cfg,
        models=fits,
        scores={k: data.sha(z) for k, z in scores.items()},
        support=data.sha(menu.sid),
    )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "calibration.json"
    require(not path.exists(), "already issued")
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(path), result["process"])
