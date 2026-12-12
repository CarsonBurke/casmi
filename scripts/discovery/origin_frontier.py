"""Exact listing preference envelope among the incumbent's 25 metric answers."""

from pathlib import Path

import numpy as np

from scripts.discovery import challenger_origin as origin
from scripts.discovery import writer_balanced as archive

c = origin.c
ROOT = Path("data/tmp/discovery_origin_frontier_20261212")


def curve(score, take, member, y):
    """Visit paid crossings in increasing offset, applying stable ties before strict changes."""
    i = np.arange(len(y))
    t = np.clip(y - 1, 0, score.shape[1] - 1)
    live = c.credit(y) > 0
    truth = member[i, t]
    opp = take & (member != truth[:, None]) & live[:, None]
    rows, other = np.nonzero(opp)
    sign = np.where(truth[rows], -1, 1)
    threshold = sign * (score[rows, t[rows]] - score[rows, other])
    after = (other > t[rows]) == (sign > 0)
    order = np.lexsort((rows, after, threshold))
    rows, threshold, after, sign = (a[order] for a in (rows, threshold, after, sign))
    # Starting with non-listed first removes all earlier listed rows if the truth is non-listed.
    same = ((np.arange(take.shape[1])[None] < t[:, None]) & take & ~opp).sum(1)
    start = 1 + same + truth * opp.sum(1)
    first = np.where(live, 1 / start, 0.0)
    j = np.arange(len(rows))
    grouped = np.argsort(rows, kind="stable")
    offset = np.empty_like(j)
    offset[grouped] = (
        j - np.maximum.accumulate(np.where(np.r_[True, np.diff(rows[grouped]) != 0], j, 0)) if len(j) else j
    )
    rank = start[rows] + sign * offset
    delta = 1 / (rank + sign) - 1 / rank
    ends = np.flatnonzero(np.r_[(np.diff(threshold) != 0) | (np.diff(after) != 0), True]) if len(rows) else j
    return first, rows, delta, threshold[ends], after[ends], ends


def frontier(path, w):
    first, rows, delta, t, a, ends = path
    value = w @ first + np.r_[0, np.cumsum(w[rows] * delta)[ends]]
    best = int(value.argmax())
    return dict(
        steps=len(ends),
        best=float(value[best]),
        left=None if not best else [float(t[best - 1]), bool(a[best - 1])],
        right=None if best == len(t) else [float(t[best]), bool(a[best])],
    )


def evaluate(panel):
    doc = c.read_receipt(c.ROOT / (panel + ".json"), origin.PINS[panel])
    hashes, ranks, scores, take, member, _, w, family, c3 = c.inputs(panel)
    c.require(hashes == doc["input_hashes"] and c.digest(c.__file__) == doc["program"], "source drift")
    y = ranks["v13"]
    z = scores["v13"]
    base = c.credit(y)
    path = curve(z, take, member, y)
    values = {}
    for slope in [-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8]:
        values[str(slope)] = c.credit(c.rerank(z + slope * member, take, y))
    values["other_first"] = c.credit(c.rerank((~member).astype(float), take, y))
    values["listed_first"] = c.credit(c.rerank(member.astype(float), take, y))
    c.require(np.array_equal(path[0], values["other_first"]), "wrong left extreme")
    first, rows, delta, t, after, ends = path
    moves = np.r_[0, np.cumsum(w[rows] * delta)[ends]]
    for key, v in list(values.items())[:10] + [("0", base)]:
        step = ((t < float(key)) | ((t == float(key)) & ~after)).sum()
        c.require(abs(w @ (v - first) - moves[step]) < 1e-10, "incorrect crossing")
    values["oracle"] = np.maximum(values["listed_first"], values["other_first"])
    differences = np.stack(list(values.values()), axis=1) - base[:, None]
    summary = dict(zip(values, c.intervals(w, family, c3, differences, np.ones(len(y), bool)), strict=True))
    for name, mask in [("indexed", ~c3), ("masked", c3)]:
        if mask.any():
            summary[name] = dict(zip(values, differences[mask].mean(0).tolist(), strict=True))
    bounds = {}
    for mix in [0.05, 0.15, 0.25, 0.35, 0.45] if c3.any() else [0.0]:
        w0 = np.where(c3, mix / max(c3.sum(), 1), (1 - mix) / (~c3).sum())
        bounds[str(mix)] = frontier(path, w0) | dict(base=float(w0 @ base))
    print(panel, summary["1"], bounds, flush=True)
    return dict(base=float(w @ base), bounds=bounds, summary=summary)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with c.usage.Scope() as scope, c.threadpool_limits(limits=1):
        result = {p: evaluate(p) for p in origin.PINS}
    archive.publish(
        ROOT / "grade.json",
        scope,
        code=c.digest(__file__),
        pins=origin.PINS,
        result=result,
        allow_evaluation=False,
        allow_promotion=False,
    )
