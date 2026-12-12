from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from casmi.metric import expected_rr, place

if TYPE_CHECKING:
    from scripts.discovery.panel_issue import Issue

WEIGHTS = (0.15, 0.39)
SCORES = ("direct", "treatment", "direct_cleared", "treatment_cleared")
FULL = np.array([-1.0, 1.0, 0.0, 0.0])
CLEARED = np.array([0.0, 0.0, -1.0, 1.0])
COMPARISONS = {
    "full": FULL,
    "cleared": CLEARED,
    "average": (FULL + CLEARED) / 2,
    "full_minus_cleared": FULL - CLEARED,
    "direct_full_minus_cleared": np.array([1.0, 0.0, -1.0, 0.0]),
    "treatment_full_minus_cleared": np.array([0.0, 1.0, 0.0, -1.0]),
}


def _sorted_credit(start, owner, sorted_scores):
    if not len(owner):
        return np.empty(0)
    first, last = start[owner], start[owner + 1] - 1
    edge = np.tile(np.arange(len(owner)), (2, 1))
    for shift in reversed(range(int((last - first).max()).bit_length())):
        step = 1 << shift
        proposed = np.stack((np.maximum(first, edge[0] - step), np.minimum(last, edge[1] + step)))
        _, tied = place(sorted_scores[proposed], sorted_scores)
        np.copyto(edge, proposed, where=tied)
    return expected_rr(last - edge[1], edge[1] - edge[0])


def _credits(start, control, treatment):
    owner = np.repeat(np.arange(len(start) - 1), np.diff(start))
    base = np.lexsort((control, owner))
    moved = np.lexsort((treatment, owner))
    scores = control[base]
    if not np.array_equal(scores, treatment[moved]):
        raise ValueError("treatment changed the Direct score multiset")
    credit = _sorted_credit(start, owner, scores)
    direct, issued = np.empty_like(credit), np.empty_like(credit)
    direct[base] = issued[moved] = credit
    return direct, issued


def _extrema(start, rr, coefficients):
    a, b, c, d = coefficients
    change = (a * rr[0] + b * rr[1]) + (c * rr[2] + d * rr[3])
    return np.column_stack((np.minimum.reduceat(change, start), np.maximum.reduceat(change, start)))


def _check_count(n, k):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 0 < k < n:
        raise ValueError("both panel strata need at least one owner")
    return int(k)


@dataclass(frozen=True)
class Bounds:
    sha: str
    lower: np.ndarray
    upper: np.ndarray
    _start: np.ndarray
    _rr: np.ndarray
    _fallback: int
    _empty: int
    _shared_keys: int

    def contrast(self, coefficients, *, absent=None, n_absent=None) -> dict[str, float]:
        table = np.asarray(coefficients, dtype=np.float64)
        if table.shape != (len(WEIGHTS), len(SCORES)) or not np.isfinite(table).all():
            raise ValueError("expected finite coefficients with shape (2, 4)")
        if (absent is None) == (n_absent is None):
            raise ValueError("supply one of absent or n_absent")
        n = len(self.lower)
        if absent is not None:
            absent = np.asarray(absent)
            if absent.shape != (n,) or absent.dtype != bool:
                raise ValueError("expected boolean absence mask in issue order")
            n_absent = int(absent.sum())
        k = _check_count(n, n_absent)
        weight = np.asarray(WEIGHTS)
        member = _extrema(self._start, self._rr, ((1 - weight) @ table) / (n - k))
        missing = _extrema(self._start, self._rr, (weight @ table) / k)
        if absent is None:
            delta = missing - member
            assignment = np.zeros((2, n), dtype=bool)
            assignment[0, np.argpartition(delta[:, 0], k - 1)[:k]] = True
            assignment[1, np.argpartition(delta[:, 1], n - k)[-k:]] = True
        else:
            assignment = absent[None, :]
        endpoints = np.where(assignment, missing.T, member.T).sum(axis=1)
        if not np.isfinite(endpoints).all():
            raise ValueError("contrast overflow")
        return dict(lower=float(endpoints[0]), upper=float(endpoints[1]))

    def _report(self, **roles):
        weighted = {}
        for weight, row in zip(WEIGHTS, np.eye(len(WEIGHTS)), strict=True):
            weighted[str(weight)] = {
                name: self.contrast(np.outer(row, coeff), **roles) for name, coeff in COMPARISONS.items()
            }
        return dict(
            schema="casmi.panel.opportunity.v1",
            issue=self.sha,
            allow_evaluation=False,
            allow_promotion=False,
            owners=len(self.lower),
            keys_repeated_across_owners=self._shared_keys,
            independent_owner_answers=True,
            empty=self._empty,
            fallback=self._fallback,
            movable={
                name: int((self.upper[:, i] > self.lower[:, i]).sum())
                for i, name in enumerate(("full", "cleared"))
            },
            weighted=weighted,
            all_four=self.contrast(np.tile((FULL + CLEARED) / 4, (2, 1)), **roles),
        )

    def blind(self, n_absent: int) -> dict:
        k = _check_count(len(self.lower), n_absent)
        return dict(self._report(n_absent=k), strata="count_only", n_absent=k)

    def aggregate(self, absent: np.ndarray) -> dict:
        return dict(self._report(absent=absent), strata="fixed", n_absent=int(np.sum(absent)))


def _bounds(issued: Issue) -> Bounds:
    start = issued.start
    width = np.diff(start)
    boundary = start + np.arange(len(start))
    rr = np.zeros((4, boundary[-1]), dtype=np.float64)
    offered = np.ones(boundary[-1], dtype=bool)
    offered[boundary[1:] - 1] = False
    rr[:2, offered] = _credits(start, issued.direct, issued.treatment)
    rr[2:, offered] = _credits(start, issued.direct_cleared, issued.treatment_cleared)
    axis = boundary[:-1]
    full = _extrema(axis, rr, FULL)
    cleared = _extrema(axis, rr, CLEARED)
    lower, upper = np.stack((full, cleared), axis=1).transpose(2, 0, 1)
    for array in (lower, upper, axis, rr):
        array.flags.writeable = False
    counts = np.unique(issued.keys, return_counts=True)[1]
    return Bounds(
        issued.sha,
        lower,
        upper,
        axis,
        rr,
        int(issued.fallback.sum()),
        int((width == 0).sum()),
        int((counts > 1).sum()),
    )


def get_bounds(issued: Issue, *, issue_sha: str | None = None) -> Bounds:
    from scripts.discovery import panel_issue

    if issue_sha is None:
        issue_sha = issued.sha
    if not isinstance(issue_sha, str) or issue_sha != issued.sha:
        raise ValueError("issue commitment mismatch")
    panel_issue.validate(issued, issue_sha)
    return _bounds(issued)


if __name__ == "__main__":
    from scripts.discovery.panel_issue import load

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("sha256", help="independent receipt commitment")
    parser.add_argument("--n-absent", type=int, required=True)
    args = parser.parse_args()
    summary = _bounds(load(args.root, args.sha256)).blind(args.n_absent)
    print(json.dumps(summary, allow_nan=False, indent=2))
