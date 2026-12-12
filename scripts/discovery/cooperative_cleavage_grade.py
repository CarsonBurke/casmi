"""Compare measured bridge separations at fixed one- and two-cut coverage."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import cooperative_cleavage_issue as trial
from scripts.discovery import event_grade as grade
from scripts.discovery import internal_loss_grade as earlier
from scripts.discovery import ion_two_cut, path_alias
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import trajectory_site_archive as arc
from scripts.discovery.refit_model_data import require, sha

PAIRS = tuple(pair for pair in trial.COMPARISONS if pair[1] != "cross" and not pair[0].endswith("_joint"))
NAMES = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))


def segments(hits, owners, count, base, span, left, right):
    """Compare multisets of (measured peak, exact 16-bit central segment).

    Only a pair of bridges produces a span. A ring has no central
    feature, and the all-zero span code on a bridge is a real state.
    """
    keep = hits[:, 1] < 64
    active = owners[keep]
    u, v = hits[keep, 2:4].astype(np.int64).T
    i, j = np.maximum(u, v), np.minimum(u, v)
    address = base[active] + i * (i - 1) // 2 + j
    require(
        (j < i).all()
        and (i < count[active]).all()
        and (address >= 0).all()
        and (address < len(span)).all()
        and span.dtype == np.uint16,
        "invalid segment",
    )
    keys = ((hits[keep, 0].astype(np.uint32) + 1) << 16) | span[address]
    n = len(count)
    off = np.r_[0, np.bincount(active, minlength=n).cumsum()]
    ordered = keys[np.lexsort((keys, active))]
    same = earlier.same_multiset(off, ordered, left, right)
    equal_count = earlier.same_multiset(off, ordered >> 16, left, right)
    require(not (same & ~equal_count).any(), "changed parent counts")
    blank = (np.diff(off)[left] == 0) & (np.diff(off)[right] == 0)
    return dict(blank=blank, identical=same & ~blank, separated=equal_count & ~same, count=~equal_count)


def groups(role, p, ref):
    b, sites = grade.alias.physical(role)
    require(b.sha256 == ref["physical"]["bridge"] and b.menu == ref["menu"], "different physical menu")
    w = grade.context.witnesses(role, b, sites, p.target, ref)
    del sites
    k = ion_two_cut.load(role, b)
    require(k.bridge == b.sha256 and k.menu == b.menu and k.role == role, "wrong two-cut projection")
    m, _ = path_alias.split(w, b, k)
    require(sha(np.stack(list(m.values()))) == audit.SIGNATURE[role], "changed physical split")
    typed = ~m["any_typed"]
    masks = dict(
        same=w.masks["same"],
        new=m["split"],
        type_only=m["typed_only"],
        old_only=m["any_typed"] & ~m["split"] & ~m["typed_only"],
        typed=typed,
        exact=typed & w.masks["exact"],
    )
    doc = arc.inspect(role, trial.trajectory_site_issue.TRAIN.PINS[role])
    require(doc["sid"] == sha(b.sid) and doc["k1"] == len(b.cuts), "wrong segment projection")
    index, span = (col.read()[0] for col in arc._columns(arc.ROOT / role, doc) if col.path.name != "words")
    slots, ids = np.unique(np.stack([w.left[typed], w.right[typed]]), return_inverse=True)
    draw = b.index.ravel()[slots]
    lengths = k.off[slots + 1] - k.off[slots]
    start = np.r_[0, lengths.cumsum()]
    owners = np.repeat(np.arange(len(slots)), lengths)
    records = k.hits[np.arange(len(owners)) + (k.off[slots] - start[:-1])[owners]]
    for name, same in segments(
        records, owners, np.diff(b.cut_off)[draw], index[draw, 2], span, *ids.reshape(2, -1)
    ).items():
        masks[name] = np.zeros_like(typed)
        masks[name][typed] = same
    require(
        np.all(sum(masks[k] for k in ("new", "type_only", "old_only", "typed")) == 1)
        and np.array_equal(sum(masks[k] for k in ("blank", "identical", "separated", "count")), typed),
        "incomplete physical partition",
    )
    return w, masks


def compare(p, tape, w, masks):
    width = p.native.shape[1]
    row, rival = np.divmod(w.right, width)
    require(
        np.array_equal(w.left, row * width + p.target[row]) and len(np.unique(w.right)) == len(row),
        "wrong comparison axis",
    )
    prices = {key: tape.logits[tape.arms.index(key)] for key in NAMES}
    first = {key: p.metrics.first[row, tape.arms.index(key)] for key in NAMES}
    truth = p.target[row]
    wins = {k: (first[a] == truth) & (first[b] == rival) for k, (a, b) in enumerate(PAIRS)}
    lost = {k: (first[b] == truth) & (first[a] == rival) for k, (a, b) in enumerate(PAIRS)}
    out = {}
    for key, mask in masks.items():
        if not mask.any():
            continue
        draws = p.draws if key in ("same", "typed", "new", "separated", "identical") else 0
        x = grade.comparisons(prices, p.family, w.left[mask], w.right[mask], PAIRS, draws)
        out[key] = dict(
            pairs=x["pairs"],
            owners=len(np.unique(row[mask])),
            auc=[x["scores"][name]["pair_auc"] for name in NAMES],
            wins=[int(v[mask].sum()) for v in wins.values()],
            lost=[int(v[mask].sum()) for v in lost.values()],
            changed=[v["changed"] for v in x["turnover"].values()],
            bands=[v["pair_auc"]["simultaneous95"] for v in x.get("matched", {}).values()],
        )
    return out


def run(role, pin):
    ref = grade.context.reference(role)
    doc, tape = audit.reopen(trial, role, pin, ref)
    require(doc["primary"] == "affinity - geometry", "wrong primary")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "changed owners")
    cells = compare(p, tape, *groups(role, p, ref))
    for i, (a, b) in enumerate(PAIRS):
        previous = doc["turnover"][f"{a} - {b}"]
        require(
            previous["rescued_same"] == cells["same"]["wins"][i]
            and previous["lost_same"] == cells["same"]["lost"][i],
            "changed K1 result",
        )
    return dict(names=NAMES, pairs=PAIRS, cells=cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(args.role, args.grade)
    print(json.dumps(report, allow_nan=False))
    print(usage.process(), scope.report())
