"""Private arithmetic for the prospective Direct comparison, with no I/O.

The caller must independently establish the held roles, observed scan identities,
private mapping and eligibility of all refits. This module neither releases
targets nor grants permission to evaluate or promote a model.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from casmi.metric import grouped_rr
from scripts.discovery.panel_allowlist import LOCK

if TYPE_CHECKING:
    from scripts.discovery.panel_issue import Issue


MEMBERS, ABSENT, SCANS = 2338, 262, 36094
OWNERS = MEMBERS + ABSENT
DRAWS = 8192
WEIGHTS = (0.15, 0.39)
PRIORS = ("full", "cleared")


class Targets(NamedTuple):
    """Private judge rows, one per held family, in arbitrary order."""

    owner: np.ndarray
    family: np.ndarray
    absent: np.ndarray
    target: np.ndarray
    scan_count: np.ndarray


class Custody(NamedTuple):
    """Independently frozen acquisition release and panel_issue.grouping digests."""

    acquisitions: str
    grouping: str


def target_digest(rows: Targets, custody: Custody) -> str:
    """Commit targets and acquisition custody before issue, in opaque ID order."""
    if not isinstance(custody, Custody) or not all(
        isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in custody
    ):
        raise ValueError("Expected independent acquisition and group commitments")
    if not isinstance(rows, Targets) or any(
        not isinstance(a, np.ndarray) or a.shape != (OWNERS,) for a in rows
    ):
        raise ValueError("Expected the complete private roster")
    if (
        rows.owner.dtype.kind != "U"
        or rows.target.dtype.kind != "U"
        or rows.family.dtype.kind not in "iu"
        or rows.absent.dtype != bool
        or rows.scan_count.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid private column types")
    if not all(re.fullmatch("[0-9a-f]{20,64}", s) for s in rows.owner):
        raise ValueError("Expected opaque owner IDs")
    if not all(re.fullmatch("[A-Z]{14}", s) for s in rows.target):
        raise ValueError("Expected canonical metric keys")
    if (
        (rows.family < 0).any()
        or np.unique(rows.family).size != OWNERS
        or np.unique(rows.target).size != OWNERS
        or np.unique(rows.owner).size != OWNERS
    ):
        raise ValueError("Repeated owner, family or target alias")
    if int(rows.absent.sum()) != ABSENT:
        raise ValueError("Wrong natural absence count")
    if (rows.scan_count < 1).any() or (rows.scan_count > SCANS).any() or int(rows.scan_count.sum()) != SCANS:
        raise ValueError("Wrong acquisition counts")
    order = np.argsort(rows.owner)
    data = ["casmi.board.private.v1", LOCK, custody, *(a[order].tolist() for a in rows)]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def _align(issue, private, custody, target_sha):
    # The validated issuer has recomputed grouping from every ordered scan
    # tuple. Comparing both independent pins rejects a freshly signed swap.
    lineage = json.loads(issue.lineage)
    if custody != Custody(lineage["acquisitions"], lineage["grouping"]):
        raise ValueError("Acquisition or ordered scan grouping commitment mismatch")
    if type(target_sha) is not str or target_digest(private, custody) != target_sha:
        raise ValueError("Private commitment mismatch")
    # Both rosters must contain exactly the same opaque IDs. Comparing counts
    # after the permutation catches transfers of scans between two owners.
    dst, src = np.argsort(issue.owner), np.argsort(private.owner)
    if not np.array_equal(issue.owner[dst], private.owner[src]):
        raise ValueError("Issued and private rosters differ")
    align = np.empty_like(dst)
    align[dst] = src
    if not np.array_equal(issue.scan_count, private.scan_count[align]):
        raise ValueError("Owner acquisition counts differ")
    return Targets(*(a[align] for a in private))


def _outcomes(issue, target):
    """Return N × prior × (Direct, treatment), restoring every zero-width owner."""
    width = np.diff(issue.start)
    occupied = width > 0
    starts = issue.start[:-1][occupied]
    offered = np.zeros(len(width), dtype=bool)
    rr = np.zeros((len(width), 2, 2))
    if not starts.size:
        return rr, offered
    truth = issue.keys == np.repeat(target, width)
    offered[occupied] = np.logical_or.reduceat(truth, starts)
    for j, pair in enumerate(
        ((issue.direct, issue.treatment), (issue.direct_cleared, issue.treatment_cleared))
    ):
        for k, score in enumerate(pair):
            values = grouped_rr(starts, truth, score, keys=issue.keys)
            if not np.array_equal(np.isnan(values), ~offered[occupied]):
                raise ValueError("Unexpected missing reciprocal rank")
            rr[occupied, j, k] = np.where(offered[occupied], values, 0.0)
    if not np.array_equal(rr[issue.fallback, :, 0], rr[issue.fallback, :, 1]):
        raise ValueError("Fallback changed the incumbent")
    return rr, offered


def _resample(delta, rng):
    """One pair of changes per family. Gather both priors on the same draw."""
    means = np.empty((DRAWS, len(PRIORS)))
    block = 128
    for start in range(0, DRAWS, block):
        dest = means[start : start + block]
        index = rng.integers(len(delta), size=(len(dest), len(delta)))
        for j, change in enumerate(delta.T):
            dest[:, j] = change[index].mean(axis=1)
    return means


def _intervals(rr, absent):
    """Fixed-size, paired family bootstrap on ascending family order."""
    rng = np.random.Generator(np.random.PCG64(0))
    delta = rr[:, :, 1] - rr[:, :, 0]
    member, missing = (_resample(delta[mask], rng) for mask in (~absent, absent))
    summary = np.concatenate([rr, delta[:, :, None]], axis=2)
    left, right = (summary[mask].mean(axis=0) for mask in (~absent, absent))
    weighted = {}
    for w in WEIGHTS:
        means = (1 - w) * left + w * right
        draws = (1 - w) * member + w * missing
        ci = np.quantile(draws, (0.025, 0.975), axis=0, method="linear")
        weighted[str(w)] = {
            prior: dict(
                direct=float(means[j, 0]),
                treatment=float(means[j, 1]),
                delta=float(means[j, 2]),
                ci95=ci[:, j].tolist(),
            )
            for j, prior in enumerate(PRIORS)
        }
    return weighted


def _joint(weighted):
    return all(weighted[str(w)][prior]["ci95"][0] > 0 for w in WEIGHTS for prior in PRIORS)


def _population(issue, index, rr, offered):
    scores = rr[index]
    width = np.diff(issue.start)[index]
    change = scores[:, :, 1] - scores[:, :, 0]
    return dict(
        families=len(index),
        owners=len(index),
        scans=int(issue.scan_count[index].sum()),
        empty=int((width == 0).sum()),
        fallback=int(issue.fallback[index].sum()),
        fallback_nonempty=int((issue.fallback[index] & (width > 0)).sum()),
        missing_nonempty=int((~offered[index] & (width > 0)).sum()),
        offered=int(offered[index].sum()),
        priors={
            prior: dict(
                direct=float(scores[:, j, 0].mean()),
                treatment=float(scores[:, j, 1].mean()),
                delta=float(d.mean()),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                unchanged=int((d == 0).sum()),
                gross_gain=float(np.maximum(d, 0).mean()),
                gross_loss=float(np.maximum(-d, 0).mean()),
            )
            for j, (prior, d) in enumerate(zip(PRIORS, change.T, strict=True))
        },
    )


def grade(issue: Issue, private: Targets, *, custody: Custody, issue_sha: str, target_sha: str) -> dict:
    """Verify the issued comparison before looking at private data. Return aggregates only.

    Supply pre-issue release and grouping pins from the private acquisition
    export, never copied from the prediction receipt. Both issue_sha and
    target_sha must also come from independent custody. An authorized
    release would additionally have to enforce a single invocation and bind
    actual acquisitions and training ancestry to the locked primary split.
    """
    from scripts.discovery import panel_opportunity

    if type(issue_sha) is not str or not re.fullmatch("[0-9a-f]{64}", issue_sha):
        raise ValueError("Independent issue commitment required")
    # get_bounds first validates the complete signed issue against this pin.
    bounds = panel_opportunity.get_bounds(issue, issue_sha=issue_sha)
    rows = _align(issue, private, custody, target_sha)
    rr, offered = _outcomes(issue, rows.target)
    delta = rr[:, :, 1] - rr[:, :, 0]
    if (delta < bounds.lower - 2e-14).any() or (delta > bounds.upper + 2e-14).any():
        raise ValueError("Realized change outside blind opportunity")
    order = np.argsort(rows.family)
    absent = rows.absent[order]
    weighted = _intervals(rr[order], absent)
    return dict(
        schema="casmi.board.paired-grade.v1",
        plan_sha256=LOCK,
        issue_sha256=issue_sha,
        target_sha256=target_sha,
        all=_population(issue, order, rr, offered),
        members=_population(issue, order[~absent], rr, offered),
        absent=_population(issue, order[absent], rr, offered),
        draws=DRAWS,
        weighted=weighted,
        all_four_positive=_joint(weighted),
        opportunity=bounds.aggregate(rows.absent),
        allow_evaluation=False,
        allow_promotion=False,
    )
