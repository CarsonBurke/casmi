"""Do measured ancestry links help on equal product support after issuance?"""

from __future__ import annotations

import argparse
import json

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import fragment_lineage_issue as trial
from scripts.discovery import fragment_lineage_table as links
from scripts.discovery import internal_loss_grade as previous
from scripts.discovery import ion_two_cut, path_alias, path_archive, yield_reissue
from scripts.discovery import path_alias_grade as audit
from scripts.discovery import physical_centers_grade as loss
from scripts.discovery.refit_model_data import require, sha

COOPERATIVE = {
    "receiver": "c19ba91663e1978cd25738d1a8bbc0bb506a9ee79ffc26602afe98a2a837f732",
    "historical": "506588ca646784022be719def23a264a45e80b895694f92357c776e793e83cfe",
}
PAIRS = tuple(pair for pair in trial.COMPARISONS if pair[0] == "lineage")
NAMES = ("lineage", *(b for _, b in PAIRS))
CELLS = 96 * 96


def adjacency(role, one, two):
    root, _, doc = links.receipt(role)
    source = doc["binding"]["source"]
    step = doc["step"]
    require(
        source["menu"] == one.menu == two.menu
        and source["bridges"] == one.sha256 == two.bridge
        and source["paths"] == two.sha256
        and tuple(doc["shape"]) == one.index.shape
        and doc["primary"] == len(one.hits)
        and doc["secondary"] == len(two.hits)
        and step > 0
        and one.index.shape[1] % step == 0,
        "different ancestry projection",
    )
    spec = dict(offset=("<i4", (one.index.size // step + 1,)), pairs=("<u2", (doc["edges"], 2)))
    off, pairs = (col.read()[0] for col in path_archive._columns("lineage", root, spec, doc["files"]))
    require(off[0] == 0 and off[-1] == len(pairs) and np.all(np.diff(off) >= 0), "bad link axis")
    return step, off, pairs


@njit(cache=True)
def ranges(slots, step, off, pairs, h, k):
    """Bisection in physical slot order. Assignment addresses alone are unsorted.

    A group stores K1 then K2 addresses but writes links for each slot in
    sequence. Compare the parent address against the corresponding stream's
    prefix to skip all earlier slots, including those with no assignments.
    """
    out = np.empty((len(slots), 2), np.int64)
    for i in range(len(slots)):
        slot = slots[i]
        g = slot // step
        a = g * step
        n = h[a + step] - h[a]
        for j in range(2):
            lo, hi = off[g], off[g + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                u = pairs[mid, 0]
                bound = h[slot + j] - h[a] if u < n else n + k[slot + j] - k[a]
                if u < bound:
                    lo = mid + 1
                else:
                    hi = mid
            out[i, j] = lo
    return out


@njit(cache=True)
def measured(slots, step, sections, pairs, h, first, k, second):
    """Sort exact typed peak-pair words per candidate. No hashing or graph rebuild."""
    off = np.zeros(len(slots) + 1, np.int64)
    off[1:] = (sections[:, 1] - sections[:, 0]).cumsum()
    words = np.empty(off[-1], np.int32)
    for i in range(len(slots)):
        s = slots[i]
        a = (s // step) * step
        n = h[a + step] - h[a]
        for j in range(sections[i, 0], sections[i, 1]):
            key = kind = 0
            for side in range(2):
                item = pairs[j, side]
                if item < n:
                    p = h[a] + item
                    if p < h[s] or p >= h[s + 1]:
                        raise ValueError("wrong K1 link slot")
                    peak = first[p, 0]
                else:
                    p = k[a] + item - n
                    if p < k[s] or p >= k[s + 1] or second[p, 1] >= 64:
                        raise ValueError("wrong chain link slot")
                    peak = second[p, 0]
                if peak >= 96:
                    raise ValueError("wrong peak")
                kind = 2 * kind + int(item >= n)
                key = 96 * key + peak
            words[off[i] + j - sections[i, 0]] = CELLS * kind + key
        words[off[i] : off[i + 1]].sort()
    return off, words


def binary(off, words, left, right):
    """Collapse duplicates within a slot only. Adjacent drawings may share edges."""
    if not words.size:
        return np.ones_like(left, dtype=bool)
    keep = np.r_[True, words[1:] != words[:-1]]
    keep[off[:-1][np.diff(off) != 0]] = True
    compact = np.r_[0, keep.cumsum()][off]
    return previous.same_multiset(compact, words[keep], left, right)


def compare_edges(off, words, left, right):
    count = np.diff(off)
    empty = (count[left] == 0) & (count[right] == 0)
    same = binary(off, words, left, right)
    exact = previous.same_multiset(off, words, left, right)
    require(not (exact & ~same).any(), "impossible binary difference")
    return dict(
        none=empty,
        equal=exact & ~empty,
        counts=same & ~exact,
        distinct=~same,
        one_sided=(count[left] == 0) != (count[right] == 0),
    )


def groups(role, p, ref):
    b, sites = grade.alias.physical(role)
    require(b.sha256 == ref["physical"]["bridge"] and b.menu == ref["menu"], "different menu")
    w = grade.context.witnesses(role, b, sites, p.target, ref)
    del sites
    k = ion_two_cut.load(role, b)
    m, _ = path_alias.split(w, b, k)
    require(sha(np.stack(list(m.values()))) == audit.SIGNATURE[role], "changed K2 support")
    typed = ~m["any_typed"]
    draws = b.index.ravel()
    a, c = b.whole[draws[w.left]], b.whole[draws[w.right]]
    same = (a[:, 8:] == c[:, 8:]).all(1) & (a[:, 6] == c[:, 6])
    observed = (b.hit_off[w.left + 1] != b.hit_off[w.left]) | (k.off[w.left + 1] != k.off[w.left])
    supported = typed & same & observed
    masks = dict(same=w.masks["same"], added=m["split"], typed=typed, isomers=supported)
    step, off, pairs = adjacency(role, b, k)
    slots, ids = np.unique(np.stack([w.left[typed], w.right[typed]]), return_inverse=True)
    bounds = ranges(slots, step, off, pairs, b.hit_off, k.off)
    ptr, code = measured(slots, step, bounds, pairs, b.hit_off, b.hits, k.off, k.hits)
    for tag, mask in compare_edges(ptr, code, *ids.reshape(2, -1)).items():
        use = np.zeros_like(typed)
        use[typed] = mask
        masks[tag] = use & supported
        if tag == "distinct":
            masks["all_distinct"] = use
    require(
        np.array_equal(sum(masks[k] for k in ("none", "equal", "counts", "distinct")), supported),
        "incomplete opportunity partition",
    )
    return w, masks


def attribution(scores, targets, family, draws):
    """The exact score curve on the target and every rival in this class."""
    rows = np.arange(len(targets))
    costs = {}
    curves = {}
    for name, z in scores.items():
        curves[name] = loss.curve(z, targets)
        costs[name] = np.logaddexp.reduce(z, axis=1, dtype=float) - z[rows, targets]
    changes = {b: loss.decompose(curves[a], curves[b], costs[a] - costs[b]) for a, b in PAIRS}
    if draws and len(np.unique(family)) > 1:
        return loss.intervals(changes, family, np.ones(len(family), bool), draws)
    return {k: [[v] for v in x.mean(0)] for k, x in changes.items()}


def report(p, tape, w, masks):
    prices = {name: tape.logits[tape.arms.index(name)] for name in NAMES}
    hit = p.target < p.native.shape[1]
    full = attribution({k: v[hit] for k, v in prices.items()}, p.target[hit], p.family[hit], p.draws)
    m = p.metrics
    for a, b in PAIRS:
        first, second = (m.risk[hit, m.names.index(k), :2] for k in (a, b))
        delta = (first - second).mean(0)
        require(np.isclose(delta[0] - delta[1], full[b][0][0], atol=1e-10), "different conditional loss")
    row, rival = np.divmod(w.right, p.native.shape[1])
    require(
        np.array_equal(w.left, row * p.native.shape[1] + p.target[row]) and np.all(np.diff(w.right) > 0),
        "crossed or unsorted owner pairs",
    )
    truth = p.target[row]
    first = {k: m.first[row, m.names.index(k)] for k in NAMES}
    wins = [(first[a] == truth) & (first[b] == rival) for a, b in PAIRS]
    lost = [(first[a] == rival) & (first[b] == truth) for a, b in PAIRS]
    out = {}
    for name, use in masks.items():
        if not use.any():
            continue
        q, loc, count = np.unique(row[use], return_inverse=True, return_counts=True)
        draws = p.draws if name in ("same", "typed", "isomers", "distinct", "equal", "counts") else 0
        d = grade.comparisons(prices, p.family, w.left[use], w.right[use], PAIRS, draws)
        cells = dict(
            pairs=d["pairs"],
            owners=len(q),
            auc=[d["scores"][k]["pair_auc"] for k in NAMES],
            gains=[int(x[use].sum()) for x in wins],
            losses=[int(x[use].sum()) for x in lost],
            bands=[v["pair_auc"]["simultaneous95"] for v in d.get("matched", {}).values()],
        )
        if name in ("typed", "isomers", "distinct", "equal", "counts"):
            local = {}
            col = 1 + np.arange(len(loc)) - (count.cumsum() - count)[loc]
            for key, values in prices.items():
                scores = np.full((len(q), 1 + count.max()), -np.inf, np.float32)
                scores[:, 0] = values[q, p.target[q]]
                scores[loc, col] = values.ravel()[w.right[use]]
                local[key] = scores
            split = attribution(local, np.zeros(len(q), int), p.family[q], draws)
            for a, b in PAIRS:
                actual = d["scores"][a]["class_nll"] - d["scores"][b]["class_nll"]
                require(np.isclose(split[b][0][0], actual, atol=1e-10), "wrong class likelihood")
            cells["loss"] = split
        out[name] = cells
    return dict(names=NAMES, full=full, cells=out)


def run(role, pin):
    ref = grade.context.reference(role)
    doc, tape = audit.reopen(trial, role, pin, ref)
    prev, frozen = audit.reopen(trial.parent, role, COOPERATIVE[role], ref)
    require(prev["fit"] == trial.PARENT and doc["primary"] == "lineage - geometry", "wrong control")
    p = grade.population(role, tape, ref)
    require(sha(p.family) == ref["family"] and sha(p.target) == ref["target"], "changed population")
    lexical = None
    if role == "historical":
        h = grade.live.inputs.load(ref["menu"])
        lexical = h.keys[h.selected()]
        del h
    replay = {}
    for name in ("geometry", "like", "factor"):
        for k in (name, name + "_joint"):
            z, y = (v.logits[v.arms.index(k)] for v in (frozen, tape))
            delta = yield_reissue.positions(z, y, p.target, lexical)
            replay[k] = {
                a: delta[a] for a in ("maximum", "rms", "first_changes", "top25_sets", "changed_truth_rank")
            }
    del frozen, z, y, lexical
    result = report(p, tape, *groups(role, p, ref))
    for i, (a, b) in enumerate(PAIRS):
        original = doc["turnover"][f"{a} - {b}"]
        require(
            result["cells"]["same"]["gains"][i] == original["rescued_same"]
            and result["cells"]["same"]["losses"][i] == original["lost_same"],
            "different first-place changes",
        )
    return dict(replay=replay, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("--grade", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.grade)
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
