"""Locate direction-dependent decisions under fixed absolute and transition support."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import conditional_cleavage_issue as trial
from scripts.discovery import event_grade as grade
from scripts.discovery import internal_loss_grade as earlier
from scripts.discovery import (
    ion_two_cut,
    path_alias,
    path_archive,
    path_ladder_issue,
    path_ladder_release,
    rel_ions,
    scan_marks_grade,
    yield_grade,
    yield_reissue,
)
from scripts.discovery import path_alias_grade as audit
from scripts.discovery.refit_model_data import require, sha

PINS = {
    "receiver": "0a77e7ed589664488a76c2c0204b6bbe69124370838b0601c18704b007f8dab0",
    "historical": "52dae2242b445f5da36720ed398c31dce002be1fef8dc51750862b487b46a43f",
}
CONTROL = ("quality", "factor", "raw", "internal", "rich", "reverse", "static", "erased")
PAIRS = tuple(("posterior", k) for k in ("quality", "factor", "reverse", "static", "erased"))


def carrier(ions):
    """Use distinct represented scan ordinals, never count two peaks of a scan as repeats."""
    valid = ions[:, :, 2] > 0
    scan = ions[:, :, 5].astype(np.int32)
    adduct = ions[:, :, 6].astype(np.int32)
    require(
        valid.any(1).all()
        and (scan[valid] >= 0).all()
        and (adduct[valid] >= 0).all()
        and (adduct[valid] < rel_ions.ADDUCTS).all(),
        "invalid scan metadata",
    )
    stride = int(scan.max()) + 1
    codes = np.sort(np.where(valid, adduct * stride + scan, -1), axis=1)
    return ((codes[:, 1:] != codes[:, :-1]) & (codes[:, 1:] // stride == codes[:, :-1] // stride)).any(1)


def classify(side, ids, owner, n, left, right):
    """Exact equality on all seven witness bytes, preserving sides as unordered pairs.

    Neither endpoint is canonical across drawings. Empty marks are counted here
    because observing no transition can still shift the posterior activation.
    """
    require(side.shape[1:] == (2, 32) and side.dtype == np.uint8, "wrong mark channels")
    marks = side[:, :, 3:28:4]
    records = earlier.undirected(marks)[ids]
    equal_nonempty = earlier.equal_records(owner, records, n, left, right)
    counts = np.bincount(owner, minlength=n)
    witnessed = marks.any(-1)[ids]
    active = np.bincount(owner, weights=witnessed.sum(1), minlength=n)
    asymmetric = (marks[:, 0] != marks[:, 1]).any(1)[ids]
    directed = np.bincount(owner, weights=asymmetric, minlength=n)
    blank = (active[left] == 0) & (active[right] == 0)
    same = equal_nonempty & (counts[left] == counts[right])
    return dict(
        same=same,
        shared=same & ~blank,
        unequal=~equal_nonempty,
        blank=blank,
        one_sided=(active[left] > 0) != (active[right] > 0),
        asymmetric=(directed[left] > 0) & (directed[right] > 0),
    )


def moments(role, bridge, slots, left, right):
    proof = path_ladder_issue.binding(role)
    pin = getattr(path_ladder_release, role.upper())
    doc = path_archive._receipt(path_ladder_issue.ROOT / role, pin, proof)
    require(doc["views"]["supplied"]["axes"] == path_ladder_issue._axes(bridge), "changed cuts")
    aliases, table = (x.read()[0] for x in path_ladder_issue.columns(role, None, pin, proof["parent"]))
    off = np.r_[0, np.diff(bridge.cut_off)[bridge.index.ravel()].cumsum()]
    require(off[-1] == len(aliases), "misaligned cut axis")
    sizes = off[slots + 1] - off[slots]
    loc = np.repeat(np.arange(len(slots)), sizes)
    index = np.arange(len(loc)) + (off[slots] - (sizes.cumsum() - sizes))[loc]
    which, ids = np.unique(aliases[index], return_inverse=True)
    require(which[0] >= 0 and which[-1] < len(table), "missing moment row")
    return classify(table[which], ids, loc, len(slots), left, right)


def panel(role, ref, p):
    b, sites = grade.alias.physical(role)
    require(b.sha256 == ref["physical"]["bridge"] and b.menu == ref["menu"], "wrong bridge")
    w = grade.context.witnesses(role, b, sites, p.target, ref)
    del sites
    two = ion_two_cut.load(role, b)
    require(two.bridge == b.sha256 and two.menu == b.menu and two.role == role, "misaligned K2")
    slots, ids = np.unique(np.stack([w.left, w.right]), return_inverse=True)
    left, right = ids.reshape(2, -1)
    words = path_alias.signatures(slots, b.hit_off, b.hits, two.off, two.hits)
    masks = path_alias.separate(words[left], words[right])
    count = two.exposure[b.index.ravel()[slots]].sum(1)
    a, c = count[left], count[right]
    masks.update(more=a > c, equal_count=a == c, fewer=a < c)
    require(sha(np.stack(list(masks.values()))) == audit.SIGNATURE[role], "different K2 partition")
    del two
    typed = ~masks["any_typed"]
    marks = moments(role, b, slots, left, right)
    repeated = carrier(b.values)
    groups = {k: typed & v for k, v in marks.items()}
    groups.update(
        k1=w.masks["same"],
        typed=typed,
        exact=typed & w.masks["exact"],
        matched=typed & repeated[w.left // b.index.shape[1]],
    )
    return w, repeated, groups


def disagreements(p, tape, w, groups):
    names = ("posterior", *CONTROL)
    width = p.native.shape[1]
    rows = w.left // width
    prices = tape.logits[[tape.arms.index(k) for k in names]].reshape(len(names), -1)
    margins = (prices[:, w.left].astype(float) - prices[:, w.right]).T
    require(np.isfinite(margins).all(), "invalid margins")
    first = p.metrics.first
    aligned = first[rows, tape.arms.index("posterior")]
    truth, rival = p.target[rows], w.right % width
    controls = first[rows][:, [tape.arms.index(k) for k in CONTROL]]
    wins = (aligned == truth)[:, None] & (controls == rival[:, None])
    lost = (aligned == rival)[:, None] & (controls == truth[:, None])
    out = {}
    for key, selected in groups.items():
        if not selected.any():
            continue
        x = margins[selected]
        owners, loc, counts = np.unique(rows[selected], return_inverse=True, return_counts=True)
        weight = 1 / counts[loc] / len(owners)
        effect = x[:, :1] - x[:, 1:]
        result = yield_grade.pair_stats(rows[selected], x, len(p.target))
        out[key] = dict(
            pairs=result["pairs"],
            owners=result["owners"],
            auc=np.round(result["auc"], 6).tolist(),
            direction=np.round(weight @ ((effect > 0) + 0.5 * (effect == 0)), 6).tolist(),
            abs_change=np.round(weight @ np.abs(effect), 6).tolist(),
            wins=wins[selected].sum(0).tolist(),
            losses=lost[selected].sum(0).tolist(),
        )
        if key in ("typed", "shared", "unequal", "blank", "matched") and len(owners) > 1:
            y = (x > 0) + 0.5 * (x == 0)
            means = np.stack([np.bincount(loc, v) / counts for v in y.T], 1)
            bands = grade.intervals(names, means[..., None], ("auc",), p.family[owners], PAIRS, p.draws)
            out[key]["bands"] = {
                k: [v["auc"]["delta"], *v["auc"]["simultaneous95"]] for k, v in bands.items()
            }
    return out


def run(role):
    ref = grade.context.reference(role)
    old, parent = audit.reopen(trial.parent, role, scan_marks_grade.PINS[trial.parent][role], ref)
    doc, tape = audit.reopen(trial, role, PINS[role], ref)
    require(old["fit"] == trial.PARENT and doc["primary"] == "posterior - quality", "changed fit")
    p = grade.population(role, tape, ref)
    require(sha(p.target) == ref["target"] and sha(p.family) == ref["family"], "wrong roster")
    lexical = None
    if role == "historical":
        history = grade.live.inputs.load(ref["menu"])
        lexical = history.keys[history.selected()]
        del history
    replay = {}
    for key in ("quality", "cross", "quality_joint", "cross_joint"):
        result = yield_reissue.positions(
            parent.logits[parent.arms.index(key)], tape.logits[tape.arms.index(key)], p.target, lexical
        )
        replay[key] = {k: result[k] for k in ("maximum", "first_changes", "top25_sets", "changed_truth_rank")}
    del parent
    base = grade.old.cleavage_base.load(role)
    require(base.menu == ref["menu"] and base.sha256 == ref["offsets"], "changed base")
    scores, _ = scan_marks_grade.describe(tape, p, base.transfer, "posterior", (*CONTROL, "cross"))
    w, repeat, groups = panel(role, ref, p)
    stats = disagreements(p, tape, w, groups)
    require(
        all(
            abs(doc["rivals"]["same"]["scores"][k]["pair_auc"] - v) < 1e-6
            for k, v in zip(("posterior", *CONTROL), stats["k1"]["auc"], strict=True)
        ),
        "changed K1 score",
    )
    strata = {}
    for k, use in (("repeated", repeat), ("single", ~repeat)):
        values = grade.intervals(
            tape.arms, p.metrics.rank[use, :-1, :1], ("rr",), p.family[use], PAIRS, p.draws
        )
        strata[k] = dict(
            n=int(use.sum()),
            bands={key: [v["rr"]["delta"], *v["rr"]["simultaneous95"]] for key, v in values.items()},
        )
    return dict(replay=replay, chemistry=scores, carriers=strata, comparisons=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
