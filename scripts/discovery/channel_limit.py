"""Retrospective source-price limits with fixed within-route order and full owner coverage."""

from __future__ import annotations

import json

import numpy as np

from casmi.eval.replay import require
from casmi.metric import TIE_RTOL, expected_rr, grouped_rr, place
from casmi.usage import process
from scripts.discovery.loss_atlas import TARGET, load


def frontier(start, truth, gen, scores, weights):
    """Evaluate every open interval between distinct price events in O(rows log rows).

    Fix the tie window around the original truth score. Entering a tie and
    leaving it are two separate events, even in multiway ties. Compute each
    owner's rank changes locally and then merge simultaneous price events.
    """
    entries = []
    initial = np.zeros(len(start))
    oracle = np.zeros(len(start))
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], len(truth)], strict=True)):
        g, s = gen[a:b], scores[a:b]
        y = truth[a:b]
        loc = np.flatnonzero(y)
        if not len(loc):
            continue
        require(len(loc) == 1, "duplicate target")
        t = loc[0]
        within = (g == g[t]) & ~y
        above, tied = place(s[within], np.asarray(s[t]))
        oracle[i] = expected_rr(above.sum(), tied.sum())
        rival = s[g != g[t]]
        sign = 1 if g[t] else -1
        # At minus infinity every catalogue key beats every generated key.
        n = len(rival)
        initial[i] = expected_rr(above.sum() + (n if g[t] else 0), tied.sum())
        if not n:
            continue
        boundary = sign * (rival - s[t])
        width = TIE_RTOL * max(1.0, abs(s[t]))
        steps, inv = np.unique(np.r_[boundary - width, boundary + width], return_inverse=True)
        enter = np.bincount(inv[:n], minlength=len(steps))
        leave = np.bincount(inv[n:], minlength=len(steps))
        higher = above.sum() + (n - enter.cumsum() if g[t] else leave.cumsum())
        equal = tied.sum() + (enter - leave).cumsum()
        changes = np.diff(np.r_[initial[i], expected_rr(higher, equal)])
        use = changes != 0
        entries.append((steps[use], changes[use], np.full(int(use.sum()), i, int)))
    if not entries or not any(len(e[0]) for e in entries):
        return np.array([0.0]), (initial @ weights)[None], oracle
    knots, delta, owner = (np.concatenate(parts) for parts in zip(*entries, strict=True))
    edges, inv = np.unique(knots, return_inverse=True)
    shifts = np.r_[edges[0] - 1, (edges[1:] + edges[:-1]) / 2, edges[-1] + 1]
    jump = np.zeros((len(shifts), weights.shape[1]))
    jump[0] = initial @ weights
    np.add.at(jump, inv + 1, delta[:, None] * weights[owner])
    return shifts, jump.cumsum(axis=0), oracle


def policy(preferred, eligible, secondary):
    if not eligible.any():
        return None
    tie = eligible & (preferred >= np.max(preferred[eligible]) - 1e-11)
    return int(np.argmax(np.where(tie, secondary, -np.inf)))


def analyze(captured, cells, methods, grades):
    masks = {k: cells[k] for k in ("v13_C1C2", "pool/np/c3", "pool/e180/c3", "pool/np/v13_C1C2", "c3")}
    matrix = np.column_stack([m / m.sum() for m in masks.values()])
    w = np.column_stack([0.85 * matrix[:, 0] + 0.15 * matrix[:, -1], matrix])
    labels = ["exact", *masks]

    def score(x):
        return dict(zip(labels, x.tolist(), strict=True))

    result = {}
    target = grades["v13_raw_window"] @ w
    for key, args in captured.items():
        start, truth, g, s = args
        shifts, z, oracle = frontier(*args, w)
        np.testing.assert_allclose(oracle, methods[key]["within_only"], atol=1e-12)
        baseline = grades[key] @ w
        shifts = np.r_[0, shifts]
        z = np.vstack((baseline, z))
        mix, member, np_mask = z[:, :3].T
        choices = dict(
            original=0,
            exact_best=policy(mix, np.ones(len(z), bool), -abs(shifts)),
            best_no_member_cost=policy(np_mask, member >= member[0] - 1e-11, mix),
            best_protect_mix=policy(np_mask, mix >= mix[0] - 1e-11, member),
            match_v13_np=policy(member, np_mask >= target[2] - 1e-11, mix),
            best_np=policy(np_mask, np.ones(len(z), bool), member),
        )
        rows = {}
        for name, idx in choices.items():
            if idx is None:
                rows[name] = None
                continue
            shifted = s + g * shifts[idx]
            read = np.nan_to_num(grouped_rr(start, truth, shifted), nan=0.0) @ w
            rows[name] = dict(
                shift=float(shifts[idx]),
                fixed=score(z[idx]),
                canonical=score(read),
                max_moving_error=float(abs(z[idx] - read).max()),
            )
        result[key] = dict(intervals=len(z) - 1, checks=rows, oracle=score(oracle @ w))
    return dict(
        results=result,
        reference=score(target),
        allow_promotion=False,
        scope="Post-read limits at fixed support and ranking. Price selection uses answers.",
    )


if __name__ == "__main__":
    captured = {}
    _, cells, _, methods, grades, *_ = load(capture=captured)
    result = analyze(captured, cells, methods, grades)
    result["usage"] = process()
    with (TARGET / "channel.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(result["usage"])
