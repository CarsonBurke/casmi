"""One neutral-prior price permutation on the original metric representatives."""

import json

import numpy as np
import polars as pl


def membership(slots, head, scores):
    """Read the FIRST original representative, regardless of a later alias's origin."""
    groups, first = np.unique(head.source, return_index=True)
    if not np.array_equal(groups, np.arange(head.anchor.size)):
        raise ValueError("missing metric representative")
    row = head.rows[first].reshape(head.anchor.shape)
    if not np.array_equal(scores[row], head.anchor):
        raise ValueError("different representative prices")
    known = np.zeros(head.anchor.shape, bool)
    if any(slots.schema.get(k) != pl.Boolean for k in ("member", "written")):
        return known, known.all(1)
    flags = slots.select("member", "written")[row.ravel()]
    present = flags["member"].is_not_null() & flags["written"].is_not_null()
    listed = (flags["member"] & ~flags["written"]).fill_null(False)
    return listed.to_numpy().reshape(row.shape), present.to_numpy().reshape(row.shape).all(1)


def assign(slots, scores, head, weak, applied):
    """Sort once for the assignment. Neither input is an already-reassigned price."""
    if weak.shape != head.anchor.shape or applied.shape != head.qids.shape or applied.dtype != np.bool_:
        raise ValueError("changed weak axis")
    if head.anchor.shape != (len(head.qids), 15) or not np.isfinite(weak).all():
        raise ValueError("invalid guarded update")
    listed, available = membership(slots, head, scores)
    active = applied & available
    score = head.anchor + 0.5 * listed
    score += 0.25 * weak.astype(np.float64)
    score[~active] = head.anchor[~active]
    order = np.argsort(-score, axis=1, kind="stable")
    moved = np.empty_like(head.anchor)
    np.put_along_axis(moved, order, head.anchor, axis=1)
    shift = (moved - head.anchor).ravel()
    delta = np.zeros(len(scores), np.float64)
    delta[head.rows] = shift[head.source]
    # The weak-only order is a read-only diagnostic, never fed into assignment.
    alone = np.argsort(-(head.anchor + 0.25 * weak), axis=1, kind="stable")
    baseline = np.arange(15)
    mixed = listed.any(1) & ~listed.all(1) & active
    different = order != baseline
    report = dict(
        prefixes=len(head.qids),
        applied=int(active.sum()),
        missing_flags=int((applied & ~available).sum()),
        listed=int(listed[active].sum()),
        mixed=int(mixed.sum()),
        positions=int(different.sum()),
        first=int(different[:, 0].sum()),
        lists=int(different.any(1).sum()),
        vs_weak_positions=int((order[active] != alone[active]).sum()),
        vs_weak_first=int((order[active, 0] != alone[active, 0]).sum()),
    )
    print("Compass result", json.dumps(report, sort_keys=True), flush=True)
    return delta
