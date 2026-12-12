"""Listwise training with exact marginalization of a biased nomination process."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33.response_tree import publish, split
from scripts.v34 import nomination, nomination_grid
from scripts.v34 import nomination_model as issuer

RIDGE = 12.0
ACCURACY = 0.9
NOMINATION_MIX = 0.5
TEMPERATURE = 3.5810138790051314
TEMPERATURE_FIT = "dff411d0cafc2aa2e379b0195ce279675fbeb0faae46bad5ef1564a411ce3376"
FIT_PATH = nomination.OUT / "fit.json"


@dataclass(frozen=True)
class Choice:
    start: np.ndarray
    owner: np.ndarray
    target: np.ndarray

    @staticmethod
    def make(start, target):
        n = np.diff(start)
        require(
            start.ndim == 1
            and start[0] == 0
            and len(n) > 0
            and n.min() >= 2
            and target.shape == n.shape
            and ((target >= start[:-1]) & (target < start[1:])).all(),
            "invalid decision training axis",
        )
        return Choice(start[:-1], np.repeat(np.arange(len(n)), n), target)

    def total(self, x):
        return np.add.reduceat(x, self.start)

    def softmax(self, values):
        centered = values - np.maximum.reduceat(values, self.start)[self.owner]
        a = np.exp(centered)
        denominator = self.total(a)
        return a / denominator[self.owner], np.log(denominator) - centered[self.target]


def nomination_law(slate, weights):
    """P(j nominated | answer i) is 0.9 on i and remaining mass on other names."""
    q = weights / slate.total(weights)[slate.owner]
    require(np.isfinite(q).all() and q.min() > 0 and q.max() < 1, "invalid proposal weights")
    r = (1 - ACCURACY) / (1 - q)
    observed = q * r[slate.target][slate.owner]
    observed[slate.target] = ACCURACY
    return q, r, observed


def marker_laws(slate, raw, arms):
    """Share the two proposal laws over treatments of the same training slate."""
    laws = dict.fromkeys(arms)
    require(laws.keys() <= set(issuer.ARMS[1:]), "unknown treatment")
    if laws.keys() <= {"pair", "complete"}:
        return laws

    def treatment(assumed, observed):
        q, r, expected = assumed
        draw = observed[2]
        return q, r, draw, float(draw @ np.log(expected))

    uniform = 1 / np.bincount(slate.owner)[slate.owner]
    flat = nomination_law(slate, uniform)
    if "independent" in laws:
        laws["independent"] = treatment(flat, flat)
    if laws.keys() & {"nominee", "selection"}:
        biased = nomination_law(slate, 0.1 * uniform + 0.9 * slate.softmax(raw * TEMPERATURE)[0])
        if "nominee" in laws:
            laws["nominee"] = treatment(flat, biased)
        if "selection" in laws:
            laws["selection"] = treatment(biased, biased)
    return laws


def marker(slate, raw, arm):
    return marker_laws(slate, raw, (arm,))[arm]


def choice_loss(values, slate, law):
    """Loss and d(loss)/d(values) in linear space, no dense transition matrices."""
    p, costs = slate.softmax(values)
    loss = costs.sum()
    gradient = p.copy() if law is not None else p
    gradient[slate.target] -= 1
    if law is None:
        return loss, gradient
    q, r, observed, entropy_term = law

    def others(a):
        return np.maximum(0.0, slate.total(a)[slate.owner] - a)

    # Evidence for seeing each potential marker j, marginal over possible
    # answers. Candidate j cannot nominate itself as an incorrect incumbent.
    z = ACCURACY * p + q * others(p * r)
    loss += NOMINATION_MIX * (float(observed @ np.log(z)) - entropy_term)
    t = observed / z
    gradient += NOMINATION_MIX * p * (ACCURACY * t + r * others(q * t) - 1)
    return loss, gradient


def objective(beta, raw, matrix, slate, law):
    values = raw + matrix @ beta
    loss, dz = choice_loss(values, slate, law)
    return float(loss + 0.5 * RIDGE * (beta @ beta)), matrix.T @ dz + RIDGE * beta


def training_design(values, start, train=None):
    """Consume a private float64 feature matrix, scaling each decision equally.

    Square complete groups in blocks. Preserve both reduceat order and the single
    final mean across decisions. Reuse the issuer's clipping rule in place of
    retaining a second slot-by-feature matrix throughout optimization.
    """
    width = np.diff(start)
    variance = np.empty((len(width), values.shape[1]))
    for i in range(0, len(width), 1024):
        j = min(i + 1024, len(width))
        block = values[start[i] : start[j]]
        np.add.reduceat(block**2, start[i:j] - start[i], axis=0, out=variance[i:j])
    variance /= width[:, None]
    rms = np.sqrt((variance if train is None else variance[train]).mean(0))
    del variance
    scale = np.where(rms > 1e-8, rms, 1)
    for i in range(0, len(values), 8192):
        block = values[i : i + 8192]
        block[:] = issuer.design(block, scale)
    return values, scale


def fit_arms(start, target, obs, ion_off, global_scores, arms):
    slate = Choice.make(start, target)
    matrix, scale = training_design(issuer.features(start, ion_off, obs, global_scores), start)
    raw = global_scores[:, 0].astype(float)
    results = {}
    beta = np.zeros(matrix.shape[1])
    for name, law in marker_laws(slate, raw, arms).items():
        result = minimize(
            objective,
            beta,
            args=(raw, matrix, slate, law),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-10, "maxiter": 500, "maxcor": 20},
        )
        require(result.success and np.isfinite(result.x).all(), f"invalid {name} fit {result.message}")
        results[name] = dict(
            beta=result.x.tolist(),
            scale=scale.tolist(),
            iterations=int(result.nit),
            cost=float(result.fun),
            max_gradient=float(abs(result.jac).max()),
        )
        if name == "complete":
            beta = result.x
        print(name, result.nit, round(result.fun, 4), process(), flush=True)
    return results


def pairs(d):
    """Route exactly the two slots already scored in the original paired assay."""
    n = len(d["start"]) - 1
    chosen = np.flatnonzero(d["candidate"] // 2 == np.repeat(np.arange(n), np.diff(d["start"])) // 2)
    require(
        np.array_equal(d["candidate"][chosen], np.repeat(np.arange(n).reshape(-1, 2), 2, axis=0).ravel()),
        "original pair axis changed",
    )
    orig = d["ion_off"]
    off = np.r_[0, np.cumsum(orig[chosen + 1] - orig[chosen])]
    loc = np.arange(off[-1]) + np.repeat(orig[chosen] - off[:-1], np.diff(off))
    return dict(
        start=np.arange(0, 2 * n + 1, 2),
        candidate=d["candidate"][chosen],
        ion_off=off,
        obs=d["obs"][loc],
        **{"global": d["global"][chosen]},
    )


def fit(d, arms):
    start = d["start"]
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    target = np.flatnonzero(d["candidate"] == owner)
    return fit_arms(start, target, d["obs"], d["ion_off"], d["global"], arms)


def main(grid_sha):
    require(not FIT_PATH.exists(), "already fitted")
    meta = Path("data/tmp/v34_confidence_20261211/fit.json")
    temp = json.loads(checked(meta, TEMPERATURE_FIT).read_bytes())["model"]
    require(
        temp["weights"]["temperature"][0] / temp["ref"]["rms"][0] == TEMPERATURE,
        "changed nomination temperature",
    )
    p = pl.read_parquet(
        checked(nomination.PAIR_PATH, nomination.judge.PAIRS),
        columns=["formula", "component", "fold", "s", "t", "row_x", "row_y", "owner_x", "owner_y"],
    )
    held = split(p)
    for a, b in (("owner_x", "owner_y"), ("s", "t"), ("row_x", "row_y")):
        require(len(np.unique(p.select(a, b).to_numpy())) == len(p) * 2, "repeated physical endpoint")
    require(held.sum() == 3204 and set(p["fold"]) == set(range(5)), "wrong folds")
    signature = issuer.sha(issuer.__file__)
    d = nomination_grid.load(grid_sha)
    print("inputs", d["obs"].shape, process(), flush=True)
    result = fit(pairs(d), ("pair",))
    result.update(fit(d, issuer.ARMS[2:]))
    require(issuer.sha(issuer.__file__) == signature, "scorer changed during fit")
    record = dict(
        schema=issuer.FIT_SCHEMA,
        issuer=signature,
        role="fit",
        folds=[1, 2, 3, 4],
        pairs=nomination.judge.PAIRS,
        grid=grid_sha,
        model=result,
        training=issuer.sha(__file__),
        loader=issuer.sha(nomination_grid.__file__),
        forward=nomination_grid.FORWARD,
        ridge=RIDGE,
        accuracy=ACCURACY,
        mixture=NOMINATION_MIX,
        nomination_temperature=TEMPERATURE,
        temperature_fit=TEMPERATURE_FIT,
        allow_promotion=False,
        usage=process(),
    )
    print("fit", publish(FIT_PATH, record), record["usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True)
    main(parser.parse_args().grid)
