"""What would .650 or .700 require? Use existing public and local aggregates only.

Run python -m scripts.discovery.target_score for tables or add --json for all
pairs, input fingerprints, optimization results and the current register head.
Conditional sensitivity analysis. No new grades, forecast or release decision.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from casmi.eval import cumulative, transfer
from casmi.eval.replay import require
from casmi.usage import process

PAIRS = Path("tmp/paired_deltas_20261211/report.json")
ATLAS = Path("tmp/loss_atlas_20261211/report_slices.json")
CHOICE = Path("tmp/discovery_20261211/choice.json")
PINS = {
    transfer.TABLE: transfer.TABLE_HASH,
    PAIRS: "d2b87a65afd0be58f3daf49642b6b123baf8be5d20c84243f4daadedac1c311a",
    ATLAS: "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9",
    CHOICE: "476ae63b21a14b9936b677365f033c63a2b521c7199cd5b34df0e34840f59bf9",
}
CELLS = transfer.CELLS
COUNTS = dict(zip(CELLS, (48, 381, 178, 238), strict=True))
TARGETS = (0.650, 0.700)
SHARES = (0.15, 0.25, 0.30, 0.39)
PUBLIC = transfer.FAMILIES["writer"]["v13_shipped"]
V7 = transfer.FAMILIES["writer"]["v7-fix"]
MASK_CREDIT = 0.074  # Generated-only public mask 59109045 on v7-fix.
ROUNDING = 0.001  # Two three-decimal public endpoints.
BASES = ("v8", "v31_f010")
CHANNELS = {
    "C1": [0],
    "C2": [1, 2],
    "members": [0, 1, 2],
    "C3": [3],
    "C2+C3": [1, 2, 3],
    "all": [0, 1, 2, 3],
}


def composition(q):
    require(0 < q < 1, "invalid absent share")
    return np.r_[(1 - q) * np.array([48, 381, 178]) / 607, q]


def public_hurdle(q, target):
    """Sharp two-group capacity bounds conditional on q and assigned credit.

    A group with share q and aggregate credit c can add at most q-c.
    Crediting each release's public route as a fixed truth partition is an
    added assumption in the second case only.
    """
    weights = composition(q)
    gap = target - PUBLIC
    require(0 < gap <= 1 - PUBLIC, "invalid public target")
    lo, hi = max(0.0, PUBLIC - (1 - q)), min(q, PUBLIC)

    def capacity(a, b):
        if b < a:
            return None
        return {
            "absent_credit": [a, b],
            "absent_headroom": [q - b, q - a],
            "member_lift_if_absent_perfect": [max(0.0, gap - (q - c)) / (1 - q) for c in (a, b)],
        }

    return {
        "net": gap,
        "share_of_remaining_error": gap / (1 - PUBLIC),
        "required_average_lift_if_alone": {
            name: float(gap / weights[cols].sum()) for name, cols in CHANNELS.items()
        },
        "unrestricted": capacity(lo, hi),
        "both_v7_credits_retained": capacity(max(lo, MASK_CREDIT), min(hi, MASK_CREDIT + PUBLIC - V7)),
    }


@dataclass(frozen=True)
class Pairs:
    names: list
    family: np.ndarray
    local: np.ndarray
    public: np.ndarray
    cells: list


def history_pairs(history, paired):
    """Every within-lineage, matching-condition pair except the fitted comparator."""
    by_pair = {tuple(row["pair"]): row for row in paired["pairs"]}
    n = len(history.names)
    expected = {(history.names[i], history.names[j]) for i, j in combinations(range(n), 2)}
    require(len(paired["pairs"]) == len(expected) and by_pair.keys() == expected, "incomplete pair census")
    require(all(paired["n_by_cell"][k] == v for k, v in COUNTS.items()), "different paired panel")
    labels, families, rows, y, cells = [], [], [], [], []
    for i, j in combinations(range(n), 2):
        a, b = history.names[i], history.names[j]
        if (
            "v13_shipped" in (a, b)
            or history.family[i] != history.family[j]
            or history.conditions[i] != history.conditions[j]
        ):
            continue
        raw = by_pair[a, b]
        change = history.public[j] - history.public[i]
        # The source reports left minus right. All rows here use right minus left.
        measures = {}
        for k in (*CELLS, "v13_C2", "exact"):
            d, low, high = raw["cells"][k]
            measures[k] = [-d, -high, -low]
        delta = np.array([measures[k][0] for k in CELLS])
        require(
            raw["block"] == [history.family[i], history.family[j]]
            and abs(change + raw["actual"]) < 1e-10
            and np.allclose(delta, history.x[j] - history.x[i], rtol=0, atol=1.01e-6)
            and abs(delta @ composition(0.15) - measures["exact"][0]) < 1e-10,
            "different historical contrast",
        )
        labels.append([a, b])
        families.append(str(history.family[i]))
        rows.append(delta)
        y.append(change)
        cells.append(measures)
    require(len(labels) > 0, "no comparable pairs")
    return Pairs(labels, np.asarray(families), np.array(rows), np.array(y), cells)


def historical_summary(pairs):
    """Describe all registered pairs, retaining the discordant ones."""
    exact = np.array([cells["exact"] for cells in pairs.cells])
    informative = (exact[:, 1] > 0) | (exact[:, 2] < 0)
    signs = pairs.public * exact[:, 0]
    out = {}
    for name in ["all", *sorted(set(pairs.family))]:
        idx = np.flatnonzero(pairs.family == name) if name != "all" else np.arange(len(signs))
        out[str(name)] = {
            "pairs": len(idx),
            "agree": int(np.sum(signs[idx] > 0)),
            "ties": int(np.sum(signs[idx] == 0)),
            "nominal_local_excludes_zero": int(informative[idx].sum()),
            "opposite_despite_nominal_interval": int(np.sum(informative[idx] & (signs[idx] < 0))),
            "largest_absolute_public_change": pairs.names[idx[np.argmax(abs(pairs.public[idx]))]],
        }
    return out


def _minimum(cost, lhs, rhs, caps):
    result = linprog(
        cost,
        A_ub=lhs,
        b_ub=rhs,
        bounds=[(0, c) for c in caps],
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    require(result.success, f"infeasible transfer stress: {result.message}")
    return float(result.fun)


@dataclass(frozen=True)
class Compatible:
    """All slopes b satisfying abs(public shift - local shift @ b) <= radius."""

    lhs: np.ndarray
    rhs: np.ndarray
    weights: np.ndarray
    radius: float

    @classmethod
    def fit(cls, moves, public, weights):
        x, y, w = [np.asarray(a, dtype=float) for a in (moves, public, weights)]
        require(
            x.ndim == 2
            and x.shape == (len(y), len(w))
            and y.ndim == w.ndim == 1
            and len(y) > 0
            and np.all(np.abs(x) <= 1)
            and np.all(np.abs(y) <= 1)
            and np.all(w >= 0)
            and abs(w.sum() - 1) < 1e-12,
            "invalid paired shifts or composition",
        )
        a, b = np.vstack((x, -x)), np.r_[y, -y]
        # Minimize the uniform discrepancy t across both directions of every pair.
        t = _minimum(np.r_[np.zeros(len(w)), 1], np.c_[a, -np.ones(len(b))], b, [*w, None])
        return cls(a, b, w, t + ROUNDING)

    def support(self, direction):
        """Extrema of the structural shift before residuals."""
        require(np.isfinite(self.radius) and self.radius >= 0, "invalid discrepancy")
        v = np.asarray(direction, dtype=float)
        require(v.shape == self.weights.shape and np.all(np.abs(v) <= 1), "invalid direction")
        low, high = (_minimum(s * v, self.lhs, self.rhs + self.radius, self.weights) for s in (1, -1))
        return low, -high

    def required_discrepancy(self, direction, gain):
        """Fit all old pairs, adding a hard *future* movement floor without residual credit."""
        require(np.isfinite(gain) and gain > 0, "invalid requested gain")
        if direction @ self.weights < gain - 1e-12:
            return None
        inequalities = np.c_[self.lhs, -np.ones(len(self.rhs))]
        return _minimum(
            np.r_[np.zeros(len(self.weights)), 1],
            np.vstack((inequalities, np.r_[-direction, 0])),
            np.r_[self.rhs, -gain],
            [*self.weights, None],
        )


def stress(pairs, weights):
    """Every held comparison excludes both endpoints and their entire lineage."""
    held, omissions = [], {}
    worst = 0.0
    for family in sorted(set(pairs.family)):
        train = pairs.family != family
        fit = Compatible.fit(pairs.local[train], pairs.public[train], weights)
        omissions[str(family)] = fit
        for j in np.flatnonzero(~train):
            low, high = fit.support(pairs.local[j])
            y = float(pairs.public[j])
            error = max(abs(y - low), abs(y - high))
            worst = max(worst, error)
            lower, upper = low - fit.radius, high + fit.radius
            held.append(
                dict(
                    pair=pairs.names[j],
                    family=str(family),
                    public=y,
                    structural=[low, high],
                    train_radius=fit.radius,
                    stress_range=[lower, upper],
                    outside=bool(y < lower - 1e-9 or y > upper + 1e-9),
                    forced_sign=1 if lower > 1e-9 else (-1 if upper < -1e-9 else 0),
                    worst_structural_error=error,
                )
            )
    fit = Compatible.fit(pairs.local, pairs.public, weights)
    adverse = replace(fit, radius=max(fit.radius, worst + ROUNDING))
    return fit, adverse, held, omissions


def requirement(hurdle, potential):
    """Fraction of a path that must be realized. Null means no positive shift."""
    return float(hurdle / potential) if potential > 1e-12 else None


def frontier(public, levels, fit, adverse):
    """Move a fraction of selected baseline cell deficits to perfect RR, holding others fixed."""
    require(levels.shape == fit.weights.shape and np.all((levels >= 0) & (levels <= 1)), "bad baseline")
    rows = {}
    for name, cols in CHANNELS.items():
        direction = np.zeros_like(levels)
        direction[cols] = 1 - levels[cols]
        potential = float(direction @ fit.weights)
        low, high = fit.support(direction)
        stressed, favorable = adverse.support(direction)
        paths = {
            "unit": (potential, 0.0),
            "quarter": (0.25 * potential, 0.0),
            "favorable_fit": (high, 0.0),
            "adverse_fit": (low, fit.radius),
            "adverse_held": (stressed, adverse.radius),
        }
        rows[name] = dict(
            unit_headroom=potential,
            fit_structural=[low, high],
            held_structural=[stressed, favorable],
            perfect_local_public_under_stress={
                k: min(1.0, max(0.0, public + p - r)) for k, (p, r) in paths.items()
            },
            required_fraction={
                str(t): {k: requirement(t - public + r, p) for k, (p, r) in paths.items()} for t in TARGETS
            },
        )
    return rows


def local_scale(atlas, choice, weights):
    """Separate diagnostics on v32 slates. These have no public level anchor."""
    views = atlas["views"]
    require(
        choice["n"] == 845
        and choice["families"] == 581
        and len(choice["comparisons"]) == 105
        and all(views[k]["n"] == n for k, n in COUNTS.items()),
        "changed local panel or comparison menu",
    )

    def mix(values):
        return float(weights @ np.asarray(values))

    rows = {}
    for arm in ("v32", "global", "direct", "transfer_direct"):
        cells = np.array([views[k]["scores"][arm] for k in CELLS])
        change = cells - np.array([views[k]["scores"]["v32"] for k in CELLS])
        parts = {k: mix([views[g][arm]["parts"][k] for g in CELLS]) for k in views["exact"][arm]["parts"]}
        require(
            abs(mix(cells) + sum(parts.values()) - 1) < 1e-10
            and abs(float(cells @ composition(0.15)) - choice["scores"]["exact"][arm]) < 1e-10,
            "local loss budget or grade mismatch",
        )
        out = dict(local=mix(cells), delta_v32=mix(change), by_cell=change.tolist(), loss=parts)
        if arm != "v32":
            diff = choice["comparisons"][arm + " - v32"]["exact"]
            require(
                abs(float(change @ composition(0.15)) - diff["delta"]) < 1e-10, "changed direct comparison"
            )
            out["only_at_15pct_105_contrasts"] = {k: diff[k] for k in ("delta", "simultaneous95")}
        rows[arm] = out
    return rows


def registry(data):
    ledger = cumulative.history(data)
    rows = list(ledger["prefix"].values())
    require(len(rows) == ledger["prefix_contrasts"] == 118, "changed signed prefix")
    return {
        **{k: ledger[k] for k in ("as_of", "critical95", "comparisons", "contrasts", "allow_promotion")},
        "initial_contrasts": len(rows),
        "initial_positive_adjusted": sum(r["simultaneous95"][0] > 0 for r in rows),
        "initial_largest_vs_v32": max(
            (v["delta"], k) for k, v in ledger["prefix"].items() if k.endswith(" vs v32")
        ),
        "seed_sha256": cumulative.PREFIX_SHA,
    }


def scenario(history, pairs, atlas, choice, q):
    weights = composition(q)
    fit, adverse, held, omissions = stress(pairs, weights)
    evidence = {}
    for name in BASES:
        i = history.names.index(name)
        public = float(history.public[i])
        deficit = 1 - history.x[i]
        paths = frontier(public, history.x[i], fit, adverse)
        own = omissions[str(history.family[i])]
        high = paths["all"]["fit_structural"][1]
        evidence[name] = dict(
            public=public,
            archived_panel=history.x[i].tolist(),
            local=float(history.x[i] @ weights),
            paths=paths,
            perfect_local_structural_if_lineage_omitted=own.support(deficit),
            min_positive_residual_needed={str(t): max(0.0, t - public - high) for t in TARGETS},
            min_archive_discrepancy_to_support={
                str(t): fit.required_discrepancy(deficit, t - public) for t in TARGETS
            },
        )
    return dict(
        weights=weights.tolist(),
        public_hurdles={str(t): public_hurdle(q, t) for t in TARGETS},
        minimax_discrepancy=fit.radius - ROUNDING,
        fit_radius=fit.radius,
        stress_radius=adverse.radius,
        outside_held=sum(r["outside"] for r in held),
        forced_signs=sum(r["forced_sign"] != 0 for r in held),
        wrong_forced_signs=sum(r["forced_sign"] * r["public"] < 0 for r in held),
        held=held,
        baselines=evidence,
        local_scale=local_scale(atlas, choice, weights),
    )


def run(data=Path("data")):
    def source(path):
        return json.loads(transfer.checked(data / path, PINS[path]).read_bytes())

    history = transfer.history(data, CELLS)
    pairs = history_pairs(history, source(PAIRS))
    require(len(pairs.names) == 35 and len(set(pairs.family)) == 5, "changed historical comparison menu")
    observed = [
        dict(family=str(group), from_to=names, public_delta=float(y), paired_local=cells)
        for names, group, y, cells in zip(pairs.names, pairs.family, pairs.public, pairs.cells, strict=True)
    ]
    atlas, choice = source(ATLAS), source(CHOICE)["full"]
    return {
        "scope": "Targets conditional on specified composition and transfer. All public scores previously seen. "
        "No inferred hidden mixture, prospective coverage, causal effects or candidate forecast.",
        "allow_promotion": False,
        "v13_public_only": PUBLIC,
        "v7_public": V7,
        "v7_credit_probe": MASK_CREDIT,
        "public_scores": dict(zip(history.names, history.public.tolist(), strict=True)),
        "cells": list(CELLS),
        "historical_summary": historical_summary(pairs),
        "historical_pairs": observed,
        "scenarios": {str(q): scenario(history, pairs, atlas, choice, q) for q in SHARES},
        "journal": registry(data),
        "inputs": {str(k): v for k, v in PINS.items()},
    }


def table(report):
    print(report["scope"])
    print("absent  target  C2-only  C3-only  error share   v8 unit  v31 unit  v31 favorable  v31 adverse")
    for q, s in report["scenarios"].items():
        for t, h in s["public_hurdles"].items():
            one = h["required_average_lift_if_alone"]
            a, b = [s["baselines"][k]["paths"]["all"]["required_fraction"][t] for k in BASES]
            values = [
                one["C2"],
                one["C3"],
                h["share_of_remaining_error"],
                a["unit"],
                b["unit"],
                b["favorable_fit"],
                b["adverse_held"],
            ]
            print(f"{q:>6}  {t:>6}", *(f"{v:>9.3f}" if v is not None else "        —" for v in values))
    print("First two numbers are within-class lifts from .529. Remaining numbers are fractions of error.")
    print("Values above one exceed the stated budget. A dash means zero guaranteed positive movement.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="All comparisons and stress assumptions")
    args = parser.parse_args()
    report = run()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        table(report)
    print(process(), file=sys.stderr)
