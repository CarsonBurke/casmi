"""Label-blind ambiguity on complete retrieved choices, with optional later coverage strata.

The issuer must authenticate the exact raw FoldA field and the entire retrieved
support before calling measure. Neither score units nor completeness can be
inferred from values. Use unavailable when either is unverified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.v33.issue_physical import FORWARD
from scripts.v35.difficulty import ambiguity_at_four


def unavailable(reason: str) -> dict:
    """Record a missing comparison without manufacturing any numerical results."""
    require(isinstance(reason, str) and reason.strip(), "missing reason for unavailable comparison")
    return {"status": "unavailable", "reference": "37221", "reason": reason.strip()}


@dataclass(frozen=True)
class Read:
    width: np.ndarray
    gap: np.ndarray
    leader_kept_four: np.ndarray
    uniform_four: np.ndarray


def measure(start, raw, *, checkpoint: str, quantity: str, unit: str, aggregation: str) -> Read:
    """Read raw ll_fwd before accessing the presence or position of any target."""
    require(
        checkpoint == FORWARD
        and quantity == "ll_fwd"
        and unit == "nat"
        and aggregation == "single_acquisition",
        "37221 requires raw single-acquisition FoldA ll_fwd in nats",
    )
    require(
        isinstance(raw, np.ndarray)
        and raw.ndim == 1
        and raw.dtype in (np.float32, np.float64)
        and np.isfinite(raw).all(),
        "missing or nonfinite raw scores",
    )
    require(
        isinstance(start, np.ndarray)
        and start.ndim == 1
        and start.dtype == np.int64
        and len(start) >= 2
        and start[0] == 0
        and start[-1] == len(raw)
        and (start[:-1] <= start[1:]).all(),
        "invalid retrieved scan boundaries",
    )
    width = np.diff(start)
    active = width >= 2
    gap, leader, uniform = np.full((3, len(width)), np.nan)
    if active.any():
        # Guard int64 products in the existing segmented search and n-choose-three.
        limit = (2**61 // len(width) - 1002) / 1000
        require(width.max() <= 2_000_000 and np.max(abs(raw)) < limit, "unsafe millinat arithmetic")
        scan = np.repeat(np.arange(len(width)), width)
        keep = active[scan]
        milli = np.rint(raw[keep].astype(np.float64) * 1000).astype(np.int64)
        order = np.lexsort((-milli, scan[keep]))
        ordered = milli[order]
        bounds = np.r_[0, width[active].cumsum()]
        pos = bounds[:-1]
        gap[active] = (ordered[pos] - ordered[pos + 1]) / 1000
        leader[active], uniform[active] = ambiguity_at_four(bounds, ordered)
    for arr in (width, gap, leader, uniform):
        arr.setflags(write=False)
    return Read(width, gap, leader, uniform)


def _summarize(read, mask):
    competitive = mask & (read.width >= 2)
    multi = mask & (read.width >= 4)

    def rate(values, which):
        return float(values[which].mean()) if which.any() else None

    ambiguous = read.gap <= 1
    return dict(
        scans=int(mask.sum()),
        empty=int(np.count_nonzero(mask & (read.width == 0))),
        singleton=int(np.count_nonzero(mask & (read.width == 1))),
        competitive=int(competitive.sum()),
        median_gap=float(np.median(read.gap[competitive])) if competitive.any() else None,
        ambiguous=rate(ambiguous, competitive),
        multiway=int(multi.sum()),
        full_multiway=rate(ambiguous, multi),
        leader_kept_four=rate(read.leader_kept_four, multi),
        uniform_four=rate(read.uniform_four, multi),
    )


def report(read: Read, target=None) -> dict:
    """Split only already measured rows. target is the local slot or -1 if absent."""
    result = dict(
        status="measured",
        reference="37221",
        checkpoint=FORWARD,
        quantity="ll_fwd",
        unit="nat",
        aggregation="single_acquisition",
        all=_summarize(read, np.ones(len(read.width), bool)),
    )
    if target is not None:
        require(
            isinstance(target, np.ndarray)
            and target.shape == read.width.shape
            and target.dtype == np.int64
            and ((target >= -1) & (target < read.width)).all(),
            "target must be a valid relative slot or -1",
        )
        result["present"] = _summarize(read, target >= 0)
        result["missing"] = _summarize(read, target == -1)
    return result
