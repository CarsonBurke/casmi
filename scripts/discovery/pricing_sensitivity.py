"""Finite-mixture arithmetic for a frozen ranking contrast.

No query rows or learned parameters. The caller supplies means and mass
constraints. Every bound assumes transport of conditional means within each
cell, with no claim that the scenario is observable from an input.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require

TOL = 1e-11


def probability(x):
    if not 0 <= x <= 1:
        raise ValueError("share outside [0,1]")
    return x


def crossing(a, b):
    """Strict gain at some shares of the second population, with exact indifference distinguished."""
    require(np.isfinite([a, b]).all(), "nonfinite endpoint")
    root = None
    if abs(a - b) <= TOL:
        gain = "all" if a > TOL else "none"
    elif min(a, b) <= 0 <= max(a, b):
        root = float(-a / (b - a))
        gain = "above" if b > a else "below"
        if max(a, b) <= 0:
            gain = "none"
    else:
        gain = "all" if min(a, b) > 0 else "none"
    return dict(at_zero=float(a), at_one=float(b), indifference=root, gain=gain)


@dataclass(frozen=True)
class MaskedPools:
    """Two source pools crossed with two answer routes. Other includes every miss."""

    np_other: float
    np_writer: float
    e180_other: float
    e180_writer: float

    def __post_init__(self):
        require(all(-1 <= v <= 1 for v in vars(self).values()), "invalid RR difference")

    def effect(self, enveda, writer, joint):
        """Conditional masked RR difference for known marginals and their intersection."""
        e, w = probability(enveda), probability(writer)
        require(max(0, e + w - 1) - TOL <= joint <= min(e, w) + TOL, "impossible intersection")
        return float(
            (1 - e - w + joint) * self.np_other
            + (w - joint) * self.np_writer
            + (e - joint) * self.e180_other
            + joint * self.e180_writer
        )

    def bounds(self, member, masked, enveda, writer):
        """Sharp interval if only P(Enveda | masked) and P(writer-only | masked) are supplied."""
        e, w, m = probability(enveda), probability(writer), probability(masked)
        require(-1 <= member <= 1, "invalid member effect")
        lo, hi = max(0, e + w - 1), min(e, w)
        endpoints = [self.effect(e, w, t) for t in (lo, hi)]
        mixed = [float((1 - m) * member + m * d) for d in endpoints]
        line = crossing(*mixed)
        t = line["indifference"]
        return dict(
            joint_range=[lo, hi],
            masked_interval=sorted(endpoints),
            mixed_interval=sorted(mixed),
            mixed_at_independence=(1 - m) * member + m * self.effect(e, w, e * w),
            mixed_at_joint_limits=mixed,
            break_even_joint=None if t is None else lo + t * (hi - lo),
            positive_joint=line["gain"],
        )


def mix(cells, masses):
    """Apply one explicit distribution to every observed rate. Fail on unsupported mass."""
    require(set(cells) == set(masses) and len(cells) > 0, "unmatched groups")
    require(abs(sum(masses.values()) - 1) < TOL and min(masses.values()) >= 0, "invalid scenario")
    names = set(next(iter(cells.values())))
    require(all(set(values) == names for values in cells.values()), "incompatible measures")
    return {key: float(sum(masses[k] * row[key] for k, row in cells.items())) for key in sorted(names)}


def envelope(values, reference, fixed=None):
    """Exact finite-support LP intervals and minimum total variation to erase the reference sign.

    fixed is an optional sequence of cell vectors whose weighted means must
    equal the means under the supplied reference. Return optima, never weights.
    """
    from scripts.discovery.rank_transport import contamination
    from scripts.discovery.transport_bounds import solve

    y, p = map(lambda q: np.asarray(q, dtype=float), (values, reference))
    require(
        y.ndim == 1
        and y.shape == p.shape
        and np.isfinite(y).all()
        and (abs(y) <= 1 + TOL).all()
        and (p > 0).all()
        and abs(p.sum() - 1) < TOL,
        "invalid support or reference",
    )
    n = len(y)
    a = np.ones((1, n)) if fixed is None else np.vstack((np.ones(n), fixed))
    require(a.shape[1] == n and np.isfinite(a).all(), "bad moments")
    point = float(p @ y)

    def interval(factor):
        upper = np.ones(n) if factor is None else np.minimum(1, p * factor)
        lower = np.zeros(n) if factor is None else p / factor
        constraints = dict(
            A_eq=a, b_eq=a @ p, A_ub=np.vstack((np.eye(n), -np.eye(n))), b_ub=np.r_[upper, -lower]
        )
        lo, neg_hi = solve(y, constraints), solve(-y, constraints)
        require(
            lo is not None and neg_hi is not None and lo - TOL <= point <= -neg_hi + TOL,
            "reference outside envelope",
        )
        return [lo, -neg_hi]

    # z_i >= w_i - p_i and z_i >= 0. Its least sum is TV on equal-mass distributions.
    tv = dict(
        A_eq=np.pad(a, ((0, 0), (0, n))),
        b_eq=a @ p,
        A_ub=np.vstack((np.c_[np.eye(n), -np.eye(n)], np.r_[np.sign(point) * y, np.zeros(n)])),
        b_ub=np.r_[p, 0.0],
    )
    distance = 0.0 if abs(point) <= TOL else solve(np.r_[np.zeros(n), np.ones(n)], tv)
    limits = {str(k): interval(k) for k in (1.1, 2)}
    return dict(
        reference=point,
        free=interval(None),
        density_ratio=limits,
        min_tv_to_erase=distance,
        unsupported_at_reference=contamination([point, point]),
        unsupported_at_ratio_1_1=contamination(limits["1.1"]),
    )


def main():
    """Evaluate externally specified rates and marginals without the CASMI archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", type=float, required=True, help="member mean RR change")
    parser.add_argument("--masked", type=float, required=True, help="total masked share")
    parser.add_argument("--enveda", type=float, required=True, help="Enveda share within masked")
    parser.add_argument("--writer", type=float, required=True, help="writer-only share within masked")
    parser.add_argument(
        "--rates",
        type=float,
        nargs=4,
        required=True,
        metavar=("NP_OTHER", "NP_WRITER", "E_OTHER", "E_WRITER"),
    )
    parser.add_argument("--joint", type=float, help="Enveda and writer-only share within masked")
    a = parser.parse_args()
    model = MaskedPools(*a.rates)
    result = model.bounds(a.member, a.masked, a.enveda, a.writer)
    if a.joint is not None:
        result["specified_mix"] = (1 - a.masked) * a.member + a.masked * model.effect(
            a.enveda, a.writer, a.joint
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
