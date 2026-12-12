"""How many challengers can cover the hidden error? Print a conditional stress table as JSON.

Only historical v7 public aggregates enter the optimization. The signed Direct
archive measures how the same slot budgets behave on historical development.
No label-dependent deployments, predictions, or newly graded models.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from casmi.eval.replay import require
from casmi.eval.transfer import FAMILIES, checked
from casmi.metric import MAX_RANK, key_counts
from casmi.usage import process
from scripts.discovery import target_premise_shift as shift

PROBES = Path("data/tmp/board_anatomy_20261129")
TRANSFER = Path("data/tmp/v34_transfer_20261211")
TAPE = "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c"
CLOSURE = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"
GRADE = TRANSFER / f"score_{TAPE}_physics.json"
PINS = {
    PROBES / "score-receipt.json": "59365c433c64d46506cc835b92b1febbc919c0f46a11f0e26dc499e62cdf9885",
    PROBES / "channel-submission.json": "97958903e5f3c60d6d94ad22cd7abfbab576fd0fd6c407cfa38bc37e0f82aeaf",
    TRANSFER / "receipt.json": "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff",
    GRADE: "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7",
}

# Unknown x has two blocks for issued member and generated slots. The
# remaining probability 1-sum(x) misses the list and contributes nothing.
RANK = np.tile(np.arange(1, MAX_RANK + 1), 2)
GEN = np.arange(len(RANK)) >= MAX_RANK
RR = 1 / RANK
HEAD = RANK == 1
MOMENTS = np.array([np.ones_like(RR), RR, HEAD, RR * GEN])
K = MAX_RANK - 1
GAIN = (1 - RR[:, None]) * (RANK[:, None] == np.arange(2, MAX_RANK + 1))
TARGETS = (0.65, 0.70)


def solve(*args, **kwargs):
    result = linprog(*args, **kwargs)
    require(result.success, "infeasible or unresolved moment problem: " + result.message)
    return result


@dataclass(frozen=True)
class Population:
    """All nonnegative rank × channel masses with lo <= moments <= hi."""

    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        require(self.lo.shape == self.hi.shape == (4,), "invalid moment shape")
        require(np.all((self.lo >= 0) & (self.lo <= self.hi) & (self.hi <= 1)), "invalid bounds")
        self.minimum(RR)  # Reject incompatible cross-moments before any arithmetic.

    @property
    def constraints(self):
        return np.vstack([MOMENTS, -MOMENTS]), np.r_[self.hi, -self.lo]

    def minimum(self, credit):
        return float(solve(credit, *self.constraints).fun)

    def span(self, credit):
        return [self.minimum(credit), -self.minimum(-credit)]

    def tail_means(self):
        """Range of conditional RR at ranks 2–25, scaling by 1/tail mass."""
        require(self.minimum((~HEAD).astype(float)) > 0, "no guaranteed tail mass")
        if np.array_equal(self.lo, self.hi):
            reach, rr, head, _ = self.lo
            return [float((rr - head) / (reach - head))] * 2
        a, b = self.constraints
        means = []
        for sign in (1, -1):
            out = solve(
                np.r_[sign * RR * ~HEAD, 0],
                np.column_stack([a, -b]),
                np.zeros_like(b),
                [np.r_[(~HEAD).astype(float), 0]],
                [1],
            )
            means.append(float(sign * out.fun))
        return means

    def full_tv(self, laws):
        """Distance over head, the 24 tail ranks and one explicit miss bin."""
        laws = np.asarray(laws)
        n = len(laws)
        require(n and laws.shape == (n, MAX_RANK) and np.all(laws >= 0), "invalid rank laws")
        require(np.all(laws.sum(axis=1) <= 1 + 1e-10), "overfull rank laws")
        local = np.column_stack([laws, 1 - laws.sum(axis=1)])
        # Each column represents one rank/route mass. Include 1-sum(x)
        # at the last position with a constant translation in the RHS.
        public = np.vstack([r == RANK for r in range(1, MAX_RANK + 1)] + [-np.ones(len(RANK))])
        delta = np.column_stack([public, -local.T])
        m = MAX_RANK + 1
        unit = np.eye(m)
        a, b = self.constraints
        out = solve(
            np.r_[np.zeros(len(RANK) + n), np.full(m, 0.5)],
            np.vstack(
                [
                    np.column_stack([a, np.zeros((len(b), n + m))]),
                    np.block([[delta, -unit], [-delta, -unit]]),
                ]
            ),
            np.r_[b, -unit[-1], unit[-1]],
            [np.r_[np.zeros(len(RANK)), np.ones(n), np.zeros(m)]],
            [1],
        )
        x, weights = out.x[: len(RANK)], out.x[len(RANK) : -m]
        variation = 0.5 * np.abs(public @ x + unit[-1] - weights @ local).sum()
        np.testing.assert_allclose(out.fun, variation, atol=1e-9)
        return {"min_tv": float(out.fun), "one_witness": weights.tolist()}

    def required(self, target, spoil):
        """Worst recovery requirement with all 24 rivals and worst displacement.

        Maximize (target - (RR - spoil*cost) @ x) / ((1-RR) @ x) over
        consistent x. Scale x by the inverse denominator to make this linear.
        A result over one means the conservative profile cannot certify the target.
        """
        require(0 <= spoil <= 1 and 0 <= target <= 1, "invalid recovery profile")
        require(self.minimum(1 - RR) > 0, "no guaranteed tail error")
        a, b = self.constraints
        result = solve(
            np.r_[defense(spoil), -target],
            np.column_stack([a, -b]),
            np.zeros_like(b),
            [np.r_[1 - RR, 0]],
            [1],
        )
        return max(0.0, float(-result.fun))

    def game(self, k, recovery=1.0, spoil=0.0):
        """Maximize worst expected score for a fixed budget of k rival slots.

        p is the vector of marginal inclusion probabilities. For fixed p,
        minimizing c(p) @ x subject to A x <= b, x >= 0 has dual
        max -b @ z for -A.T z <= c(p), z >= 0. Optimize p and z together.
        """
        require(1 <= k <= K and int(k) == k, "invalid budget")
        require(0 <= recovery <= 1 and 0 <= spoil <= 1, "invalid capabilities")
        a, b = self.constraints
        base, gain = defense(spoil), recovery * GAIN
        out = solve(
            np.r_[np.zeros(K), b],
            np.column_stack([-gain, -a.T]),
            base,
            [np.r_[np.ones(K), np.zeros_like(b)]],
            [k],
            bounds=[(0, 1)] * K + [(0, None)] * len(b),
        )
        p = out.x[:K]
        # Check both a worst distribution against this p and the other side
        # of the game. Given x, best k earns the sum of its k largest gains.
        # sum_largest_k(v) = min_t k*t + sum_j max(v[j]-t, 0).
        reverse = solve(
            np.r_[base, k, np.ones(K)],
            np.block([[a, np.zeros((len(b), K + 1))], [gain.T, -np.ones((K, 1)), -np.eye(K)]]),
            np.r_[b, np.zeros(K)],
        )
        score = self.minimum(base + gain @ p)
        np.testing.assert_allclose([score, -out.fun], reverse.fun, atol=1e-9, rtol=0)
        return score, p


def defense(spoil):
    """Charge each spoiled head at the maximum possible swap distance."""
    return RR - (1 - 1 / MAX_RANK) * spoil * HEAD


def menu(p, offset):
    """Realize the exact budget with marginal p when offset is uniform in [0,1).

    Each rank owns a contiguous interval of length p[j] <= 1. A unit lattice
    with random phase visits it with probability p[j] and at most once.
    """
    p = np.asarray(p)
    k = round(p.sum())
    require(p.shape == (K,) and np.all((p >= 0) & (p <= 1)), "invalid margins")
    require(0 <= offset < 1 and abs(p.sum() - k) < 1e-9, "invalid phase or budget")
    return np.searchsorted(p.cumsum(), offset + np.arange(k), side="right") + 2


def direct_mass(fixed):
    """Resolve ties conditionally, assigning no mass beyond rank 25 or on misses."""
    start, truth, weight = (fixed[key] for key in ("start", "truth", "weight"))
    require((np.add.reduceat(truth, start) <= 1).all(), "multiple Direct truths")
    require(np.isclose(weight.sum(), 1) and (weight >= 0).all(), "bad owner weights")
    score = fixed["score"]
    scored = ~np.isnan(score)
    st, better, tied, has = key_counts(start, truth, np.where(scored, score, -np.inf), counted=scored)
    rank = np.arange(1, MAX_RANK + 1)
    delta = rank[None, :] - better[:, None]
    present = has & np.isfinite(st)
    prob = ((delta > 0) & (delta <= (1 + tied[:, None]))) * (present / (1 + tied))[:, None]
    np.testing.assert_allclose(prob @ (1 / rank), fixed["prior_rr"], atol=1e-12, rtol=0)
    generated = np.logical_or.reduceat(truth & fixed["generated"], start)
    return np.r_[(weight * ~generated) @ prob, (weight * generated) @ prob], prob


def scenarios(probes, channel):
    """Stress reported reach intervals, without assuming independent probes."""
    head, generated = probes["H"], float(channel["publicScore"])
    point = probes["envelope"]["reach"]
    inferred = head + (probes["S"] - head) / RR[1:MAX_RANK].mean()
    require(abs(point - inferred) < 1e-10, "shuffled-tail convention drift")
    m = np.array([point, FAMILIES["writer"]["v7-fix"], head, generated])
    result = {"point": Population(m, m)}
    for key, error in (("envelope", 0.0005), ("jitter", 0.003)):
        low, high = probes[key]["ci95"]
        result[key] = Population(np.r_[low, m[1:] - error], np.r_[high, m[1:] + error])
    return result


def sweep(pop, direct=None):
    rows = []
    for k in range(1, K + 1):
        prefix = GAIN[:, :k].sum(axis=1)
        guaranteed, p = pop.game(k)
        robust, q = pop.game(k, 0.8, 0.05)
        item = {
            "rivals": k,
            "earliest": pop.span(RR + prefix),
            "uniform_floor": pop.minimum(RR + (1 - RR) * (k / K)),
            "perfect_floor": guaranteed,
            "inclusion": p.tolist(),
            "recovery80_spoil05_floor": robust,
            "recovery80_spoil05_inclusion": q.tolist(),
        }
        if direct is not None:
            item["direct_earliest"] = float((RR + prefix) @ direct)
            item["direct_perfect_menu"] = float((RR + GAIN @ p) @ direct)
        rows.append(item)
    return {
        "lo": pop.lo.tolist(),
        "hi": pop.hi.tolist(),
        "member_gain": pop.span((1 - RR) * ~GEN),
        "generated_gain": pop.span((1 - RR) * GEN),
        "gain_below_first_five": pop.span((1 - RR) * (RANK > 5)),
        "required_recovery_all": {
            str(target): {str(e): pop.required(target, e) for e in (0, 0.05, 0.10)} for target in TARGETS
        },
        "budgets": rows,
    }


def report():
    blobs = {path: json.loads(checked(path, sha).read_bytes()) for path, sha in PINS.items()}
    grade = blobs[GRADE]
    require(
        grade["tape"] == TAPE
        and grade["forward"] == CLOSURE
        and grade["transfer"] == PINS[TRANSFER / "receipt.json"]
        and grade["primary"] == "strict/cross"
        and not grade["allow_promotion"],
        "unbound signed diagnostics",
    )
    judge = TRANSFER / "judge.npz"
    digest = blobs[TRANSFER / "receipt.json"]["judge"]
    with np.load(checked(judge, digest), allow_pickle=False) as archive:
        require(len(archive["weight"]) == 845, "wrong Direct panel")
        fixed = {
            k: archive[k] for k in ("weight", "truth", "generated", "masked", "score", "prior_rr", "start")
        }
        direct, direct_prob = direct_mass(fixed)
    public = scenarios(blobs[PROBES / "score-receipt.json"], blobs[PROBES / "channel-submission.json"])
    intervals = {label: pop.tail_means() for label, pop in public.items()}
    w1, masks = shift.w1_ranks()
    require(np.array_equal(masks["c3"], fixed["masked"]), "Direct cohort changed")
    expected_weight = 0.85 / 607 * masks["v13_C1C2"] + 0.15 / 238 * masks["c3"]
    np.testing.assert_allclose(expected_weight, fixed["weight"], rtol=0, atol=1e-12)
    pins = {**PINS, judge: digest}
    pins.update({Path("data") / k: shift.deltas.SOURCES[k] for k in (shift.SCORES, shift.INDICES)})
    return {
        "conditional_tail": {
            "intervals": intervals,
            "w1_v7": shift.composition(w1, masks, intervals, public, detailed=True),
            "direct": shift.composition(direct_prob, masks, intervals, public),
        },
        "source": {str(path): sha for path, sha in pins.items()},
        "scope": "v7-fix stress only. Direct and strict/cross V34 are adaptive development diagnostics.",
        "allow_promotion": False,
        "moments": ["reach25", "rr25", "head", "generated_credit"],
        "direct": {
            "moments": (MOMENTS @ direct).tolist(),
            "member": direct[:MAX_RANK].tolist(),
            "generated": direct[MAX_RANK:].tolist(),
            "strict_cross_full": grade["strict"]["summary"]["cross"]["full"]["all"],
        },
        "v7": {label: sweep(pop, direct if label == "point" else None) for label, pop in public.items()},
        "usage": process(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
