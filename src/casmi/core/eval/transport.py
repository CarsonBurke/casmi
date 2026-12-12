"""Which public-score differences can an uncertain monotone panel actually resolve?

Reproduce the historical backtest with python -m casmi.eval.transport. Bounds
describe compatible mappings at a specified residual budget. They do not imply
a coverage probability for new systems. Keep unobserved scores out of fit().
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.transfer import (
    CELLS,
    FAMILIES,
    MODELS,
    TABLE,
    TABLE_HASH,
    History,
    checked,
    errors,
    history,
    registered_conditions,
)
from casmi.usage import process

PANELS = {
    "classes": ("v13_C1", "v13_C2", "c3"),
    "split": CELLS,
    "legacy": MODELS["legacy"],
    "exact": MODELS["exact"],
}
# Floating-point roundoff on the unit scale. Published scores use 3 decimals.
EPS = 32 * np.finfo(float).eps


def _cells(rows: np.ndarray) -> np.ndarray:
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0 or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("expected a nonempty release by cell matrix in [0,1]")
    return x


def _gap(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Maximum permitted increase f(x) - f(y) for monotone 1-Lipschitz f."""
    return np.maximum(0, (x[:, None, :] - y[None, :, :]).max(axis=2))


@dataclass(frozen=True)
class Forecast:
    low: np.ndarray
    high: np.ndarray
    upper_delta: np.ndarray  # [i,j] is the largest attainable public(i) - public(j)

    @property
    def midpoint(self) -> np.ndarray:
        return (self.low + self.high) / 2

    @property
    def worst_regret(self) -> np.ndarray:
        """For each choice j, maximum public loss relative to an alternative i."""
        return self.upper_delta.max(axis=0)


@dataclass(frozen=True)
class Envelope:
    x: np.ndarray
    y: np.ndarray
    radius: float

    @classmethod
    def fit(cls, cells: np.ndarray, public: np.ndarray) -> Envelope:
        """Smallest uniform discrepancy allowing one monotone, nonexpansive mapping.

        Necessity follows by applying the directional inequality to every pair.
        Sufficiency follows from the extension f(q) = max_i(y_i - t - D(i,q)),
        clipped to [0,1]. D satisfies the triangle inequality and vanishes if
        its first argument is dominated, so this extension obeys both constraints.
        """
        x = _cells(cells)
        y = np.asarray(public, dtype=float)
        if y.shape != (len(x),) or not np.all((y >= 0) & (y <= 1)):
            raise ValueError("invalid public observations")
        t = (y[:, None] - y[None, :] - _gap(x, x)).max() / 2
        return cls(x.copy(), y.copy(), float(t))

    def predict(self, cells: np.ndarray) -> Forecast:
        """Sharp marginal score and pair difference bounds at the training radius.

        A measured score can differ from f by t on either side of the contrast.
        A query pair must satisfy the training-to-query bounds *and* its own
        directional constraint. Each feasible assignment extends to all other
        points by the same max construction as fit(). Distinct upper endpoints
        need not be simultaneously attainable.
        """
        q = _cells(cells)
        if q.shape[1] != self.x.shape[1]:
            raise ValueError("incompatible panel cells")
        slack = 2 * self.radius
        low = np.maximum(0, (self.y[:, None] - _gap(self.x, q)).max(axis=0) - slack)
        high = np.minimum(1, (self.y[None, :] + _gap(q, self.x)).min(axis=1) + slack)
        upper = np.minimum(high[:, None] - low[None, :], _gap(q, q) + slack)
        np.fill_diagonal(upper, 0)
        return Forecast(low, high, upper)


def conflicts(h: History) -> dict:
    """Publish all reversals and a witness for the nonexpansive lower bound."""
    gap = _gap(h.x, h.x)
    difference = h.public[:, None] - h.public[None, :]
    i, j = np.nonzero((gap == 0) & (difference > 0))
    violation = difference - gap
    a, b = np.unravel_index(violation.argmax(), gap.shape)

    def witness(left, right):
        return {
            "public_winner": h.names[left],
            "other": h.names[right],
            "public_delta": float(difference[left, right]),
            "cell_deltas": (h.x[left] - h.x[right]).tolist(),
        }

    return {
        "monotone_error_floor": float(difference[i, j].max(initial=0) / 2),
        "reversals": [witness(left, right) for left, right in zip(i, j, strict=True)],
        "nonexpansive_error_floor": float(violation[a, b] / 2),
        "nonexpansive_witness": witness(a, b) if violation[a, b] > 0 else None,
    }


def _selection(names: tuple[str, ...], scores: np.ndarray, y: np.ndarray) -> dict:
    tied = scores >= scores.max() - EPS
    return {
        "chosen": [name for name, ok in zip(names, tied, strict=True) if ok],
        "regret": float(y.max() - y[tied].mean()),
    }


def held_family(h: History, held: tuple[str, ...]) -> dict:
    test = np.isin(h.family, held)
    if not held or len(set(held)) != len(held) or set(h.family[test]) != set(held):
        raise ValueError("absent or duplicate held family")
    names = tuple(np.asarray(h.names)[test].tolist())
    y = h.public[test]
    q = h.x[test]
    fit = Envelope.fit(h.x[~test], h.public[~test])
    f = fit.predict(q)
    winner = _selection(names, -f.worst_regret, y)
    truth = y[:, None] - y[None, :]
    # Each strict sign consumes one unordered pair. A tie cannot be a forced win.
    forced_loss = f.upper_delta < -EPS
    wrong = forced_loss & (truth >= 0)
    deletion = {}
    for group in sorted(set(h.family[~test])):
        keep = ~test & (h.family != group)
        reduced = Envelope.fit(h.x[keep], h.public[keep])
        forecast = reduced.predict(q)
        deletion[group] = {
            "radius": reduced.radius,
            "rmse": errors(forecast.midpoint, y)["rmse"],
            **_selection(names, -forecast.worst_regret, y),
        }
    return {
        "radius": fit.radius,
        "bounds": dict(zip(names, np.column_stack((f.low, f.high)).tolist(), strict=True)),
        "midpoint": errors(f.midpoint, y),
        "minimax": winner,
        "mean_width": float((f.high - f.low).mean()),
        "covered": int(((y >= f.low - EPS) & (y <= f.high + EPS)).sum()),
        "pairs": len(y) * (len(y) - 1) // 2,
        "forced": int(forced_loss.sum()),
        "wrong": int(wrong.sum()),
        "pair_bounds_violated": int((truth > f.upper_delta + EPS).sum()),
        "omit_additional_training_family": deletion,
    }


def _summarize(folds: dict) -> dict:
    records = list(folds.values())
    regret = np.array([r["minimax"]["regret"] for r in records])
    weights = [len(r["bounds"]) for r in records]
    return {
        "n": sum(weights),
        "pooled_rmse": float(
            np.sqrt(np.average([r["midpoint"]["rmse"] ** 2 for r in records], weights=weights))
        ),
        "mean_width": float(np.average([r["mean_width"] for r in records], weights=weights)),
        "mean_family_regret": float(regret.mean()),
        "worst_family_regret": float(regret.max()),
        **{
            key: sum(r[key] for r in records)
            for key in ("covered", "pairs", "forced", "wrong", "pair_bounds_violated")
        },
    }


def _choose(h: History, held: tuple[str, ...]) -> dict:
    test = np.isin(h.family, held)
    names = tuple(np.asarray(h.names)[test].tolist())
    return _selection(names, h.predict(held)[test], h.public[test])


def _controls(data: Path) -> dict:
    result = {}
    for name in ("mean", "legacy", "exact", "strata"):
        h = history(data, MODELS[name])

        folds = {family: _choose(h, (family,)) for family in FAMILIES}
        regret = np.array([row["regret"] for row in folds.values()])
        result[name] = {
            "folds": folds,
            "mean_family_regret": float(regret.mean()),
            "worst_family_regret": float(regret.max()),
            "last_eight": _choose(h, ("writer", "modern")),
        }
    return result


def prior_intervention(data: Path) -> dict:
    metrics = json.loads(checked(data / TABLE, TABLE_HASH).read_text())["system_metrics"]
    names = tuple(FAMILIES["modern"])
    public = np.array(list(FAMILIES["modern"].values()))
    points = np.array([[metrics[n + "__v13_cond_" + k]["v13_C2"] for k in ("f00", "zp")] for n in names])
    _cells(points)
    pairs = []
    for i, j in zip(*np.triu_indices(len(names), 1), strict=True):
        delta = points[i] - points[j]
        pairs.append(
            {
                "pair": [names[i], names[j]],
                "public_delta": float(public[i] - public[j]),
                "f00_delta": float(delta[0]),
                "zp_delta": float(delta[1]),
                "undecided": bool(delta.min() < 0 < delta.max() or np.all(delta == 0)),
            }
        )
    return {"condition": "v13_cond, C2 only, f00 and zp", "pairs": pairs}


def report(data: Path) -> dict:
    outcomes = {}
    for name, columns in PANELS.items():
        h = history(data, columns)
        folds = {family: held_family(h, (family,)) for family in FAMILIES}
        outcomes[name] = {
            "cells": columns,
            "conflicts": conflicts(h),
            "summary": _summarize(folds),
            "folds": folds,
            "last_eight": held_family(h, ("writer", "modern")),
        }
    return {
        "archive_sha256": TABLE_HASH,
        "conditions": registered_conditions(),
        "panels": outcomes,
        "controls": _controls(data),
        "intervention": prior_intervention(data),
        "allow_promotion": False,
        "scope": "Known releases, heterogeneous protocols. Attainable ranges at training discrepancy, no nominal coverage.",
        "usage": process(),
    }


@dataclass(frozen=True)
class FamilyOffsets:
    """Allow a free additive intercept for each architecture. Only paired gains remain identified."""

    x: np.ndarray
    y: np.ndarray
    group: np.ndarray
    slack: float  # twice the least uniform residual radius

    @classmethod
    def fit(cls, cells: np.ndarray, public: np.ndarray, family: np.ndarray) -> FamilyOffsets:
        x = _cells(cells)
        y = np.asarray(public, dtype=float)
        if y.shape != (len(x),) or not np.all((y >= 0) & (y <= 1)) or np.shape(family) != y.shape:
            raise ValueError("inconsistent family observations")
        groups, ix = np.unique(family, return_inverse=True)
        # For every pair a,b of groups we need offset[a] - offset[b] >= B[a,b] - slack.
        # Feasible exactly when every directed cycle sum is nonpositive.
        # A maximum-mean cycle may be taken simple, so only lengths 1..n are needed.
        b = np.full((len(groups), len(groups)), -np.inf)
        np.maximum.at(b, (ix[:, None], ix[None, :]), y[:, None] - y[None, :] - _gap(x, x))
        path = b
        slack = np.diag(b).max()
        for length in range(2, len(b) + 1):
            path = (path[:, :, None] + b[None, :, :]).max(axis=1)
            slack = max(slack, np.diag(path).max() / length)
        return cls(x.copy(), y.copy(), ix, float(slack))

    def upper_delta(self, cells: np.ndarray) -> np.ndarray:
        """Maximum public(i)-public(j) within one *new* family for each ordered pair."""
        q = _cells(cells)
        if q.shape[1] != self.x.shape[1]:
            raise ValueError("incompatible panel cells")
        all_rows = np.vstack([q, self.x])
        n = len(all_rows)
        # U[i,j] bounds potential[i] - potential[j]. The first n potentials
        # are shared response values. Each remaining one is a negative offset.
        size = n + int(self.group.max()) + 1
        u = np.full((size, size), np.inf)
        u[:n, :n] = _gap(all_rows, all_rows)
        rows = len(q) + np.arange(len(self.x))
        u[rows, n + self.group] = self.y + self.slack / 2
        u[n + self.group, rows] = -self.y + self.slack / 2
        np.fill_diagonal(u, 0)
        # Closure gives sharp bounds, with a common intercept cancelling for the new pair.
        for k in range(size):
            u = np.minimum(u, u[:, k, None] + u[None, k, :])
        upper = np.minimum(1, u[: len(q), : len(q)] + self.slack)
        np.fill_diagonal(upper, 0)
        return upper


def _within_fold(h: History, group: str) -> dict:
    test = h.family == group
    names = tuple(np.asarray(h.names)[test].tolist())
    q, y = h.x[test], h.public[test]

    def bounds(keep):
        offsets = FamilyOffsets.fit(h.x[keep], h.public[keep], h.family[keep])
        upper = offsets.upper_delta(q)
        return upper, {"slack": offsets.slack, **_selection(names, -upper.max(axis=0), y)}

    upper, decision = bounds(~test)
    i, j = np.triu_indices(len(y), 1)
    actual = y[i] - y[j]
    low, high = -upper[j, i], upper[i, j]
    forced = (low > EPS) | (high < -EPS)
    decision.update(
        pairs=len(i),
        forced=int(forced.sum()),
        wrong=int((forced & ((low + high) * actual <= 0)).sum()),
        missed=int(((actual < low - EPS) | (actual > high + EPS)).sum()),
        midpoint=errors((low + high) / 2, actual),
        no_change=errors(np.zeros_like(actual), actual),
        omit_additional_training_family={
            other: bounds(~test & (h.family != other))[1] for other in sorted(set(h.family[~test]))
        },
        bounds=[
            dict(pair=[names[a], names[b]], interval=[lo, hi], actual=d)
            for a, b, lo, hi, d in zip(i, j, low, high, actual, strict=True)
        ],
    )
    return decision


def within(data: Path) -> dict:
    panels = {}
    for name, columns in PANELS.items():
        h = history(data, columns)
        folds = {group: _within_fold(h, group) for group in FAMILIES}
        rows = list(folds.values())
        panels[name] = dict(
            columns=columns,
            within_family_slack=FamilyOffsets.fit(h.x, h.public, h.family).slack,
            mean_family_regret=float(np.mean([r["regret"] for r in rows])),
            folds=folds,
            **{key: sum(r[key] for r in rows) for key in ("pairs", "forced", "wrong", "missed")},
            **{
                method: {
                    "mae": float(
                        np.average([r[method]["mae"] for r in rows], weights=[r["pairs"] for r in rows])
                    ),
                    "worst": max(r[method]["worst"] for r in rows),
                }
                for method in ("midpoint", "no_change")
            },
        )
    return dict(
        archive_sha256=TABLE_HASH,
        conditions=registered_conditions(),
        panels=panels,
        scope="Within-family public contrasts only. No nominal coverage.",
        allow_promotion=False,
        usage=process(),
    )


def paired_stress(data: Path, comparison: dict) -> dict:
    """Stress an in-memory screen.compare result, retaining its original receipt bindings."""
    if comparison["allow_promotion"] is not False or comparison["bindings"].keys() != {"control", "trial"}:
        raise ValueError("expected a pair of development receipts")
    scores = comparison["scores"]
    outputs = {}
    for name, columns in PANELS.items():
        h = history(data, columns)
        x = np.array(
            [[scores[c.removeprefix("BoardClassMix_")][arm] for c in columns] for arm in ("control", "trial")]
        )
        joint = Envelope.fit(h.x, h.public).predict(x).upper_delta
        matched = FamilyOffsets.fit(h.x, h.public, h.family).upper_delta(x)
        outputs[name] = {
            "cells": columns,
            "trial_minus_control": (x[1] - x[0]).tolist(),
            "common_mapping": [-joint[0, 1], joint[1, 0]],
            "shared_family_offset": [-matched[0, 1], matched[1, 0]],
        }
    c2 = scores["v13_C2"]
    full, cleared = (c2["trial" + suffix] - c2["control" + suffix] for suffix in ("", "_clear"))
    return dict(
        archive_sha256=TABLE_HASH,
        bindings=comparison["bindings"],
        panels=outputs,
        c2_delta={"full": full, "cleared": cleared, "reversal": bool(full * cleared < 0)},
        scope="Adaptive development sensitivity. Public delta bounds at historical residual budgets, no coverage guarantee.",
        allow_promotion=False,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--within", action="store_true", help="Hold out entire families and score within-family deltas"
    )
    mode.add_argument(
        "--pair", nargs=2, type=Path, metavar=("CONTROL", "TRIAL"), help="Stress two full v33 panel receipts"
    )
    args = p.parse_args()
    root = Path("data")
    if args.pair:
        from casmi.eval.screen import compare

        result = compare(root, *args.pair)
        result["transport_stress"] = paired_stress(root, result)
    else:
        result = within(root) if args.within else report(root)
    print(json.dumps(result, indent=2, allow_nan=False))
