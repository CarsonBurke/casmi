"""Post-issuance route-count diagnostics on frozen repeat rivals and fixed K1 peers."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import (
    ion_two_cut,
    path_counts_issue,
    yield_counts,
    yield_grade,
    yield_reader_issue,
    yield_reissue,
)
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import path_orbit_issue as issue
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "7e584d2e7a323ecb3018a1cfa74177900713cd723022420b5b570af77b72df63",
    "historical": "e2fcd3010aaa589fdf3d5e2bac7dcefe67297bfbfb669b5ef18fc6ebe3ae9b79",
}
PAIRS = (
    ("resolved", "repeat"),
    ("resolved", "exponent"),
    ("resolved_joint", "repeat_joint"),
    ("mixed_joint", "repeat_joint"),
)


@njit(cache=True)
def opportunities(draws, offsets, codes, values):
    """m routes to the same inventory contribute m × 1/m = 1 distinct product."""
    out = np.empty((len(draws), 2), np.int64)
    for i in range(len(draws)):
        d = draws[i]
        if d <= 0 or d + 1 >= len(offsets):
            raise ValueError("invalid physical drawing")
        start, end = offsets[d], offsets[d + 1]
        if start < 0 or start > end or end > len(codes):
            raise ValueError("invalid path extent")
        unique = 0.0
        for position in range(start, end):
            c = codes[position]
            if c >= len(values) or values[c] <= 0:
                raise ValueError("invalid path code")
            unique += 1.0 / values[c]
        if abs(unique - round(unique)) > 1e-7:
            raise ValueError("nonintegral distinct count")
        out[i, 0] = end - start
        out[i, 1] = round(unique)
    return out


def strongest(z, valid, target, lexical=None):
    """Pick the highest-scoring nonanswer on the original benchmark, breaking ties as issued."""
    n, width = valid.shape
    mask = valid & (target[:, None] < width)
    answer = mask & (np.arange(width) == target[:, None])
    require(
        np.array_equal(valid, np.isfinite(z))
        and np.array_equal(answer.any(1), target < width)
        and np.all((target >= 0) & (target <= width)),
        "changed rival set",
    )
    rival = mask & ~answer
    q = np.where(rival, z, -np.inf)
    rows = np.flatnonzero(rival.any(1))
    winner = np.argmax(q, axis=1) if lexical is None else np.lexsort((lexical, -q), axis=1)[:, 0]
    return rows * width + winner[rows]


def contrasts(left, right):
    """Signed excess count and multiplicity ratio. Zero routes contribute zero excess and no ratio."""
    a, b = left.T.astype(np.int64, copy=False)
    c, d = right.T.astype(np.int64, copy=False)
    require(
        np.all((a >= b) & (b >= 0) & (c >= d) & (d >= 0))
        and np.array_equal(a == 0, b == 0)
        and np.array_equal(c == 0, d == 0),
        "impossible count",
    )
    return dict(
        excess=np.sign(a - b - (c - d)),
        ratio=np.where((b > 0) & (d > 0), np.sign(a * d - c * b), np.nan),
    )


def physical(role, table, ref):
    bridge = grade.old.ion_bridge.load(role) if role == "receiver" else grade.old.ion_bridge_live.load()
    # All necessary K2 values are already in the signed combined count projection.
    # Authenticate just the K2 axis and bindings, without remounting its event payload.
    pin = table.doc["products"]
    doc = path_counts_issue._receipt(ion_two_cut.ROOT / role, pin)
    identity = SimpleNamespace(sha256=pin, role=doc["binding"]["role"], bridge=doc["binding"]["bridge"])
    require(
        doc["menu"] == bridge.menu == ref["menu"]
        and doc["sid"] == sha(bridge.sid)
        and doc["index"] == sha(bridge.index)
        and table.doc["bridge"] == bridge.sha256 == ref["physical"]["bridge"],
        "changed physical drawing order",
    )
    return bridge.index, path_counts_issue.load(bridge, identity)


def roster(p, old, lexical, sparse, index, counts):
    valid = np.isfinite(p.native)
    require(np.array_equal(index != 0, valid), "different projections")
    rights = {
        name: strongest(old.logits[old.arms.index(key)], valid, p.target, lexical)
        for name, key in (("strong", "repeat"), ("public", "repeat_joint"))
    }
    for name in ("same", "all"):
        if name in sparse.peers:
            rights[name] = sparse.slots[sparse.peers[name]]
    right = np.unique(np.concatenate(list(rights.values())))
    rows = right // sparse.width
    left = rows * sparse.width + p.target[rows]
    require(np.all((p.target[rows] < sparse.width) & (left != right)), "missing pair")
    draws, remap = np.unique(index.ravel()[np.stack((left, right))], return_inverse=True)
    actual = opportunities(draws, counts.offsets, counts.codes, counts.values)
    target, peer = actual[remap.reshape(2, -1)]
    signs = contrasts(target, peer)
    # Old K2 counts include all historical candidates, but only some of the new
    # receiver rivals. Exclude unprojected positions from this sensitivity alone.
    ids = np.minimum(np.searchsorted(sparse.slots, right), len(sparse.slots) - 1)
    known = sparse.slots[ids] == right
    signs["k2"] = np.where(known, np.sign(sparse.delta["redundant"][ids]), np.nan)
    require(
        np.array_equal(sparse.truth[ids[known]], left[known])
        and (sparse.actual["products"][ids[known]] <= peer[known, 0]).all()
        and (sparse.actual["distinct"][ids[known]] <= peer[known, 1]).all(),
        "inconsistent K2 opportunity",
    )
    groups = {name: np.isin(right, rivals) for name, rivals in rights.items()}
    if "all" in groups:
        groups["heavy"] = groups["all"] & p.masks["heavy550_notwin"][rows]
    return SimpleNamespace(
        rows=rows,
        left=left,
        right=right,
        target=target,
        peer=peer,
        groups=groups,
        signs=signs,
        drawings=len(draws),
        paths=int(actual[:, 0].sum()),
        distinct=int(actual[:, 1].sum()),
    )


def strata(p, panel):
    for key, group in panel.groups.items():
        yield key, group
        for measure, sign in panel.signs.items():
            for value, suffix in yield_grade.SIDES.items():
                yield f"{key}_{measure}_{suffix}", group & (sign == value)
        if key in ("strong", "public") and "heavy550_notwin" in p.masks:
            heavy = group & p.masks["heavy550_notwin"][panel.rows]
            for value, suffix in yield_grade.SIDES.items():
                yield f"heavy_{key}_{suffix}", heavy & (panel.signs["excess"] == value)


def owner_metrics(p, rows, bands=False):
    m = p.metrics
    report = dict(
        n=len(rows),
        rr=m.rank[rows, :-1, 0].mean(0).round(7).tolist(),
        nll=m.risk[rows, :, 0].mean(0).round(6).tolist(),
        first=(m.first[rows, :-1] == p.target[rows, None]).sum(0).tolist(),
    )
    if bands:
        report["intervals"] = grade.intervals(
            m.names[:-1], m.rank[rows, :-1, :1], ("rr25",), p.family[rows], PAIRS, p.draws
        )
    return report


def summarize(p, tape, panel):
    flat = tape.logits.reshape(len(tape.arms), -1)
    margin = (flat[:, panel.left].astype(float) - flat[:, panel.right]).T
    require(np.isfinite(margin).all(), "bad rival prices")
    scores, pairs = {}, {}
    for name, keep in strata(p, panel):
        if not keep.any():
            continue
        rows = panel.rows[keep]
        stats = yield_grade.pair_stats(rows, margin[keep], len(p.native))
        for metric in ("margin", "auc", "logloss"):
            stats[metric] = np.round(stats[metric], 6).tolist()
        pairs[name] = stats
        if name.startswith(("strong", "public", "heavy_strong", "heavy_public")):
            require(len(rows) == stats["owners"], "repeated strongest rivals")
            scores[name] = owner_metrics(p, rows, name in {"strong_excess_more", "public_excess_more"})
    if "heavy550_notwin" in p.masks:
        scores["heavy"] = owner_metrics(p, np.flatnonzero(p.masks["heavy550_notwin"]), True)
    selected = panel.groups["strong"] & (panel.target[:, 1] > 0)
    density = panel.target[selected, 0] / panel.target[selected, 1]
    median = float(np.median(density))
    owners = panel.rows[selected]
    for group, use in (("above_median", density > median), ("other", density <= median)):
        if use.any():
            scores[group] = owner_metrics(p, owners[use])
    return dict(
        median=median,
        drawings=panel.drawings,
        paths=panel.paths,
        distinct=panel.distinct,
        arms=tape.arms,
        scores=scores,
        comparisons=pairs,
    )


def run(role):
    ref = grade.context.reference(role)
    old_doc, old = audit.reopen(yield_reader_issue, role, yield_reissue.PINS[role], ref)
    doc, tape = audit.reopen(issue, role, PINS[role], ref)
    require(old_doc["fit"] == issue.PARENT and doc["primary"] == "resolved - repeat", "wrong benchmark")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed exposed labels")
    lexical = None
    if role == "historical":
        history = grade.live.inputs.load(ref["menu"])
        lexical = history.keys[history.selected()]
    replay = {
        key: yield_reissue.positions(
            old.logits[old.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
        )
        for key in ("repeat", "repeat_joint")
    }
    table = yield_counts.load(role, yield_grade.PINS[role], ref)
    sparse = yield_grade.offerings(table, p.target, np.isfinite(p.native), full=role == "historical")
    panel = roster(p, old, lexical, sparse, *physical(role, table, ref))
    return dict(replay=replay, **summarize(p, tape, panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
