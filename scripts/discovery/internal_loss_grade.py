"""Post-issue test of ion transitions at exactly matched absolute-product support."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import internal_loss_issue as trial
from scripts.discovery import (
    ion_bridge_match,
    ion_two_cut,
    path_alias,
    path_archive,
    path_ladder_issue,
    yield_grade,
    yield_reader_issue,
    yield_reissue,
)
from scripts.discovery import path_alias_grade as audit
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "119d5a60ee7d9ad04b0859681d5480aedd8217088c112efff43d3503f02220d4",
    "historical": "a886a4bcdb8d7324acb671fa9fd38fd73cc84ecee596628eaaac41c0ee3d0ea5",
}
CONTROL = ("repeat", "condition", "detection", "reverse", "internal", "erased")
PAIRS = (*(("complete", k) for k in CONTROL), ("complete_joint", "repeat_joint"))
INTERNAL = [*range(3, 28, 4), *range(28, 32)]


def multiple(moments):
    """Certify at least two weighted pair observations per oriented side, despite companding.

    Each pair has only one H state for a specified loss. The sum's lower bound must
    exceed the strongest pair's upper bound, even allowing byte rounding.
    """
    low = np.maximum(moments[..., 3:28:4].astype(float) - 0.5, 0)
    high = moments[..., 28].astype(float) + 0.5
    maximum = np.divide(high, 255 - high, out=np.full_like(high, np.inf), where=high < 255)
    return np.sum(low / (255 - low), axis=-1) > maximum + 1e-10


def undirected(moments):
    """Exact side-vector identifiers, paired per cut up to interchange of storage endpoints."""
    require(moments.dtype == np.uint8 and moments.ndim == 3 and moments.shape[1] == 2, "invalid marks")
    vectors = np.ascontiguousarray(moments).view(f"V{moments.shape[2]}").reshape(-1)
    _, ids = np.unique(vectors, return_inverse=True)
    codes = (ids.reshape(-1, 2).astype(np.uint64) + 1) * moments.any(-1)
    lo, hi = codes.min(1), codes.max(1)
    require(hi.max(initial=0) < 2**32, "too many distinct records")
    return (lo << 32) | hi


@njit(cache=True)
def same_multiset(off, keys, left, right):
    out = np.zeros(len(left), np.bool_)
    for i in range(len(left)):
        a, b = left[i], right[i]
        start, stop = off[a], off[a + 1]
        other = off[b]
        if stop - start != off[b + 1] - other:
            continue
        out[i] = True
        for k in range(stop - start):
            if keys[start + k] != keys[other + k]:
                out[i] = False
                break
    return out


def equal_records(slot, keys, n, left, right):
    """Ignore empty pairs. Retain repeated measured cuts with their actual multiplicity."""
    active = keys > 0
    rows, values = slot[active], keys[active]
    off = np.r_[0, np.bincount(rows, minlength=n).cumsum()]
    ordered = values[np.lexsort((values, rows))]
    return same_multiset(off, ordered, left, right)


@njit(cache=True)
def absolute_cuts(slots, start, hit_off, hits):
    """Whether either direction of a bridge has an absolute K1 assignment."""
    out = np.zeros(start[-1], np.bool_)
    for i in range(len(slots)):
        s = slots[i]
        for j in range(hit_off[s], hit_off[s + 1]):
            c = start[i] + hits[j, 1]
            if c >= start[i + 1]:
                raise ValueError("invalid bridge address")
            out[c] = True
    return out


def marks(role, bridge, slots, left, right):
    proof = trial.TRAIN.binding(role)
    pin = proof["ladder"]
    doc = path_archive._receipt(path_ladder_issue.ROOT / role, pin, path_ladder_issue.binding(role))
    require(
        doc["views"]["supplied"]["axes"] == path_ladder_issue._axes(bridge)
        and 2 * max(ion_bridge_match.MIN_DA, bridge.values[:, :, 2].max() * ion_bridge_match.RELATIVE)
        < ion_bridge_match.H,
        "different supplied axes or ambiguous H intervals",
    )
    aliases, table = (c.read()[0] for c in path_ladder_issue.columns(role, None, pin, proof))
    off = np.r_[0, np.diff(bridge.cut_off)[bridge.index.ravel()].cumsum()]
    require(off[-1] == len(aliases), "different cut order")
    sizes = off[slots + 1] - off[slots]
    start = np.r_[0, sizes.cumsum()]
    row = np.repeat(np.arange(len(slots)), sizes)
    addr = np.arange(len(row)) + (off[slots] - start[:-1])[row]
    used, local = np.unique(aliases[addr], return_inverse=True)
    require(used[0] >= 0 and used[-1] < len(table), "invalid transition index")
    values = table[used]
    absolute = absolute_cuts(slots, start, bridge.hit_off, bridge.hits)
    weighted = values[:, :, 3:28:4].any(-1)[local]
    repeated = multiple(values)[local]
    require(not np.any(repeated & ~weighted), "unsupported repeated observation")
    novelty = weighted & ~absolute[:, None]
    raw = values[:, :, :28:4].any(-1)[local]
    require(not np.any(weighted & ~raw), "weighted support without raw observations")

    def aggregate(active):
        return np.bincount(row, weights=active.sum(-1), minlength=len(slots)).astype(np.int64)

    def equal(x):
        return equal_records(row, undirected(x)[local], len(slots), left, right)

    amounts = dict(
        raw=aggregate(raw),
        weighted=aggregate(weighted),
        new=aggregate(novelty),
        repeated=aggregate(repeated),
        repeated_new=aggregate(repeated & novelty),
    )
    stats = dict(
        positions=len(slots),
        cuts=len(row),
        table_rows=len(used),
        **{k: int(v.sum()) for k, v in amounts.items()},
    )
    return SimpleNamespace(full=equal(values), internal=equal(values[:, :, INTERNAL]), stats=stats, **amounts)


def physical(role, p, ref):
    b, sites = grade.alias.physical(role)
    require(b.sha256 == ref["physical"]["bridge"] and b.menu == ref["menu"], "different bridge")
    w = grade.context.witnesses(role, b, sites, p.target, ref)
    del sites
    two = ion_two_cut.load(role, b)
    require(two.bridge == b.sha256 and two.menu == b.menu and two.role == role, "different K2 support")
    slots, ids = np.unique(np.stack([w.left, w.right]), return_inverse=True)
    left, right = ids.reshape(2, -1)
    words = path_alias.signatures(slots, b.hit_off, b.hits, two.off, two.hits)
    masks = path_alias.separate(words[left], words[right])
    count = two.exposure[b.index.ravel()[slots]].sum(1)
    a, c = count[left], count[right]
    masks.update(more=a > c, equal_count=a == c, fewer=a < c)
    require(sha(np.stack(list(masks.values()))) == audit.SIGNATURE[role], "changed K2 partition")
    del two
    peaks = np.bitwise_count(np.bitwise_or.reduce(words, axis=1)).sum(1)
    available = (b.values[..., 0] > 0).sum(1)
    transition = marks(role, b, slots, left, right)
    rows = w.left // b.index.shape[1]
    owner_mask = np.unique(rows, return_index=True)[1]
    fraction = peaks[left] / available[rows]
    median = np.median(fraction[owner_mask])
    require(np.all(fraction <= 1) and (transition.full <= transition.internal).all(), "invalid event support")
    typed = ~masks["any_typed"]
    groups = dict(
        same=w.masks["same"],
        split=masks["split"],
        union=masks["equal"],
        typed=typed,
        exact_typed=typed & w.masks["exact"],
        typed_full_same=typed & transition.full,
        typed_full_diff=typed & ~transition.full,
        typed_internal_same=typed & transition.internal,
        typed_internal_diff=typed & ~transition.internal,
        typed_low=typed & (fraction <= median),
        typed_high=typed & (fraction > median),
    )
    for key in ("new", "repeated", "repeated_new"):
        answer, rival = (getattr(transition, key)[index] > 0 for index in (left, right))
        groups[f"typed_{key}"] = typed & answer & rival
        groups[f"typed_{key}_answer"] = typed & answer & ~rival
        groups[f"typed_{key}_rival"] = typed & ~answer & rival
        groups[f"typed_{key}_none"] = typed & ~answer & ~rival
    groups["typed_repeat_low"] = typed & (fraction <= median) & (transition.repeated[left] > 0)
    stats = dict(
        **transition.stats,
        median_support=median,
        **{f"same_{k}": int(getattr(transition, k).sum()) for k in ("full", "internal")},
    )
    return SimpleNamespace(rows=rows, left=w.left, right=w.right, groups=groups, stats=stats)


def diagnostics(p, tape, w, base):
    names = tape.arms
    prices = tape.logits.reshape(len(names), -1)
    margin = (prices[:, w.left].astype(float) - prices[:, w.right]).T
    native = base.transfer.ravel()
    absolute = margin[:, names.index("repeat")] - (native[w.left].astype(float) - native[w.right])
    require(np.isfinite(margin).all() and np.isfinite(absolute).all(), "unpriced comparison")
    a, b = names.index("complete"), names.index("repeat")
    added = margin[:, a] - margin[:, names.index("erased")]
    old_first, new_first = p.metrics.first[w.rows, b], p.metrics.first[w.rows, a]
    gain = (old_first == w.right % p.native.shape[1]) & (new_first == p.target[w.rows])
    loss = (new_first == w.right % p.native.shape[1]) & (old_first == p.target[w.rows])
    out = {}
    for key, keep in w.groups.items():
        if not keep.any():
            continue
        x = margin[keep]
        row = w.rows[keep]
        stats = yield_grade.pair_stats(row, x, len(p.native))
        owners, loc, n = np.unique(row, return_inverse=True, return_counts=True)
        weight = 1 / n[loc] / len(n)
        u, v = absolute[keep], added[keep]
        d, e = u - weight @ u, v - weight @ v
        denom = np.sqrt((weight @ d**2) * (weight @ e**2))
        stats.update(
            first=[int(gain[keep].sum()), int(loss[keep].sum())],
            increment_auc=float(weight @ ((v > 0) + 0.5 * (v == 0))),
            increment_corr=float(weight @ (d * e) / denom) if denom > 0 else None,
        )
        for field in ("auc", "logloss", "margin"):
            stats[field] = np.round(stats[field], 6).tolist()
        if key in ("typed", "exact_typed", "typed_internal_diff", "typed_internal_same"):
            wins = (x > 0) + 0.5 * (x == 0)
            means = np.stack([np.bincount(loc, col) / n for col in wins.T], 1)
            stats["intervals"] = grade.intervals(
                names, means[..., None], ("auc",), p.family[owners], PAIRS, p.draws
            )
        out[key] = stats
    return out


def run(role):
    ref = grade.context.reference(role)
    old_doc, old = audit.reopen(yield_reader_issue, role, yield_reissue.PINS[role], ref)
    doc, tape = audit.reopen(trial, role, PINS[role], ref)
    require(old_doc["fit"] == trial.PARENT and doc["primary"] == "complete - repeat", "wrong benchmark")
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
    del old, lexical
    if role == "historical":
        del history
    panel = physical(role, p, ref)
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "changed transfer baseline")
    result = diagnostics(p, tape, panel, base)
    prior = doc["turnover"]["complete - repeat"]
    require(
        result["same"]["first"] == [prior["rescued_same"], prior["lost_same"]]
        and all(
            abs(result["same"]["auc"][j] - doc["rivals"]["same"]["scores"][k]["pair_auc"]) < 1e-6
            for j, k in enumerate(tape.arms)
        ),
        "changed K1 score",
    )
    return dict(replay=replay, arms=tape.arms, projection=panel.stats, groups=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
