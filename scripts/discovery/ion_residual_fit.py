"""Outer-fold calibration of frozen pair-level odds. No frontier search here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from casmi.eval.replay import paired, require
from casmi.metric import grouped_rr, place
from scripts.discovery.ion_transfer_policy import swapped

DIRECTIONS = {"control": 0, "signed": 1, "reverse": -1}
CONTRASTS = [("signed", "control"), ("signed", "direct"), ("signed", "reverse"), ("control", "direct")]


@dataclass(frozen=True)
class Odds:
    scale: float
    a: float
    b: float
    c: float

    def predict(self, gap, ion):
        """Positive odds retain the higher-scored drawing. No membership information."""
        return self.a + self.b * gap + self.c * np.arcsinh(ion / self.scale)


def fit(gap, ion, target, scale, direction):
    """Conditional on either of two drawings being correct in training."""
    require(
        len(gap) == len(ion) == len(target) > 0
        and np.isfinite([gap, ion, target]).all()
        and scale > 0
        and direction in (-1, 0, 1),
        "invalid calibration inputs",
    )
    x = np.column_stack([np.ones_like(gap), gap, direction * np.arcsinh(ion / scale)])
    start = np.array([0.0, 1.0, 0.0])

    def objective(coef):
        logit = x @ coef
        delta = coef - start
        loss = np.logaddexp(0.0, np.where(target, -logit, logit)).sum() + 0.5 * delta @ delta
        return loss, x.T @ (expit(logit) - target) + delta

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0.001, None), (0.0, None)],
        options={"ftol": 1e-13},
    )
    require(result.success and np.isfinite(result.x).all(), f"failed fit {result.message}")
    a, b, c = result.x.tolist()
    return Odds(float(scale), a, b, direction * c)


def partition(family, axis, key):
    held = axis == key
    train = ~np.isin(family, family[held])
    require(train.any() and held.any() and not (train & held).any(), "empty or overlapping folds")
    return train, held


def orient(scores, pairs, margins):
    """Preserve the unordered endpoints nominated by the original policy."""
    a, b = pairs[:, 1:].T
    sign = np.where(scores[a] >= scores[b], 1, -1)
    gap = np.abs(scores[a] - scores[b])
    active = place(np.maximum(scores[a], scores[b]), np.minimum(scores[a], scores[b]))[0]
    return gap, sign * margins, active, sign


def crossfit(menu, pairs, margins, truth, family, axis, fits):
    idx, a, b = pairs.T
    x = menu.x["direct"]
    scored = np.full(len(x), np.nan)
    odds = {k: np.full(len(pairs), np.nan) for k in DIRECTIONS}
    logs = {}
    for label in np.unique(axis):
        train, held = partition(family, axis, label)
        info = fits[str(label)]
        require(train.sum() == info["train"] and held.sum() == info["test"], "changed recipient")
        coef = np.asarray(info["weights"]["direct"])[: x.shape[1]]
        base = np.where(np.isfinite(menu.fallback), menu.fallback, x @ coef)
        scored[held[menu.owner]] = base[held[menu.owner]]
        g, z, valid, sign = orient(base, pairs, margins)
        donor = valid & train[idx]
        nonzero = np.abs(z[donor & (z != 0)])
        scale = float(np.median(nonzero)) if len(nonzero) else 1.0
        # Restrict every label lookup to the purged training owners.
        p = np.flatnonzero(donor)
        use = p[truth[a[p]] | truth[b[p]]]
        y = np.where(sign[use] > 0, truth[a[use]], truth[b[use]])
        test = held[idx]
        logs[str(label)] = entry = {
            "train_truth_pairs": len(use),
            "train_errors": int((~y).sum()),
            "held_pairs": int(test.sum()),
            "scale": scale,
            "coefficients": {},
        }
        for name, direction in DIRECTIONS.items():
            model = fit(g[use], z[use], y, scale, direction)
            odds[name][test] = model.predict(g[test], z[test])
            entry["coefficients"][name] = [model.a, model.b, model.c]
    require(np.isfinite(scored).all() and np.isfinite(list(odds.values())).all(), "missing recipient")
    return scored, odds, logs


def evaluate(menu, pairs, margins, truth, family, masked, weights, issued):
    score, odds, logs = issued
    gap, _, valid, sign = orient(score, pairs, margins)
    idx, a, b = pairs.T
    y = np.where(sign > 0, truth[a], truth[b])
    use = (truth[a] | truth[b]) & valid
    require(len(np.unique(idx[use])) == use.sum(), "repeated truth")
    outcomes, stats = {}, {}
    for name, raw in {"direct": gap, **odds}.items():
        flip = valid & (raw < 0)
        rr = np.nan_to_num(grouped_rr(menu.start, truth, swapped(score, pairs, flip)), nan=0.0)
        outcomes[name] = rr
        delta = rr - outcomes["direct"]
        np.testing.assert_allclose(delta[~np.isin(np.arange(len(rr)), idx[use & flip])], 0.0, atol=1e-12)
        stats[name] = {
            "flips": int(flip.sum()),
            "corrections": int((use & ~y & flip).sum()),
            "errors": int((use & y & flip).sum()),
            "gross_gain": float(weights @ np.maximum(delta, 0)),
            "gross_loss": float(-weights @ np.minimum(delta, 0)),
            "nll": float(np.logaddexp(0.0, np.where(y[use], -raw[use], raw[use])).mean()),
            "brier": float(np.square(expit(raw[use]) - y[use]).mean()),
        }
    grade = paired(
        family, {"v13_C1C2": ~masked, "c3": masked, "v13_C3": masked}, outcomes, CONTRASTS, draws=4096
    )
    for group in [grade["scores"], grade["counts"], *grade["contrasts"].values()]:
        group.pop("v13cond", None)
        group.pop("v13_C3")
    return {
        "paired": grade,
        "diagnostic": stats,
        "fits": logs,
        "n_pairs": int(valid.sum()),
        "different_order": int((sign < 0).sum()),
        "conditional_pairs": int(use.sum()),
        "incumbent_errors": int((use & ~y).sum()),
    }
