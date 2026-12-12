"""Counterfactual Direct rank/gap bounds through all raw primary competitors.

Only the two search-based features and empty-writer fallback move. Every
canonical maximum includes all of its archived raw drawings.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import TIE_RTOL, expected_rr, grouped_rr
from casmi.usage import Scope, process
from scripts.v34 import prior_limits as downstream
from scripts.v34 import slate_prior as prior
from scripts.v34 import slate_prior_inputs as archive

PACKETS = ("libraries", "panel")
OUTPUT = downstream.OUTPUT.parent / "upstream.json"
METHOD = downstream.PRIOR


@njit(cache=True)
def _features(active, start, key, owner_start, raw_start, intercept, catalogue, likelihood, cx, cy, rx, ry):
    """Midpoint, lower and upper bounds for log rank, log gap and raw fallback.

    One contiguous workspace per call. After the first few branch levels most
    owners are certified constant and do not enter the inner rival loop.
    """
    length = 0
    largest = 0
    for q in active:
        length += start[q + 1] - start[q]
        largest = max(largest, owner_start[q + 1] - owner_start[q])
    out = np.zeros((3, 3, length))
    slots = np.empty(length, dtype=np.int64)
    offset = np.empty(len(active), dtype=np.int64)
    cursor = 0
    m = np.empty(largest)
    sx = np.empty(largest)
    sy = np.empty(largest)
    radius = np.empty(largest)
    extra = np.empty(largest)
    guard = np.empty(largest)
    raw = np.empty(largest)
    point = rx == 0.0 and ry == 0.0
    for z in range(len(active)):
        q = active[z]
        offset[z] = cursor
        a, b = owner_start[q], owner_start[q + 1]
        for k in range(b - a):
            lo, hi = raw_start[a + k], raw_start[a + k + 1]
            win = lo
            best = -np.inf
            max_scale = 0.0
            for j in range(lo, hi):
                score = intercept[j] + cx * catalogue[j] + cy * likelihood[j]
                if score > best:
                    best, win = score, j
                scale = (
                    abs(intercept[j])
                    + (abs(cx) + rx) * abs(catalogue[j])
                    + (abs(cy) + ry) * abs(likelihood[j])
                )
                max_scale = max(max_scale, scale)
            raw[k] = intercept[win]
            m[k] = best
            sx[k], sy[k] = catalogue[win], likelihood[win]
            guard[k] = 64 * np.finfo(np.float64).eps * (1.0 + max_scale)
            radius[k] = rx * abs(sx[k]) + ry * abs(sy[k])
            # How far an alternate drawing can beat the center-winning
            # drawing anywhere in this box, after allowing for slope changes.
            extra[k] = 0.0
            for j in range(lo, hi):
                if j != win:
                    if (
                        intercept[j] == raw[k]
                        and (catalogue[j] == sx[k] or cx == rx == 0.0)
                        and (likelihood[j] == sy[k] or cy == ry == 0.0)
                    ):
                        # Duplicate affine drawings never overtake one another.
                        continue
                    possible = intercept[j] + cx * catalogue[j] + cy * likelihood[j] - best
                    possible += rx * abs(catalogue[j] - sx[k]) + ry * abs(likelihood[j] - sy[k])
                    extra[k] = max(extra[k], possible + 2 * guard[k])
        for slot in range(start[q], start[q + 1]):
            index = cursor
            cursor += 1
            slots[index] = slot
            if key[slot] < 0:
                continue
            j = key[slot] - a
            # Doubled average rank includes one unit from the key itself.
            mid, low, high = 2, 2, 2
            gap, small, big = 0.0, 0.0, 0.0
            for k in range(b - a):
                if k == j:
                    continue
                d = m[k] - m[j]
                inc = int(d >= 0.0) + int(d > 0.0)
                mid += inc
                gap = max(gap, d)
                if point:
                    continue
                bound = rx * abs(sx[k] - sx[j]) + ry * abs(sy[k] - sy[j])
                if d == 0.0 and bound == 0.0 and raw[k] == raw[j] and extra[k] == 0.0 and extra[j] == 0.0:
                    low += 1
                    high += 1
                    continue
                bound += guard[j] + guard[k]
                dmin, dmax = d - bound - extra[j], d + bound + extra[k]
                low += 2 * int(dmin > 0.0)
                high += 2 * int(dmax >= 0.0)
                small = max(small, dmin)
                big = max(big, dmax)
            out[0, 0, index] = -np.log(0.5 * mid)
            out[0, 1, index] = -np.log1p(gap)
            out[0, 2, index] = m[j]
            if not point:
                out[1, 0, index] = -np.log(0.5 * high)
                out[1, 1, index] = -np.log1p(big)
                out[1, 2, index] = m[j] - radius[j] - guard[j]
                out[2, 0, index] = -np.log(0.5 * low)
                out[2, 1, index] = -np.log1p(small)
                out[2, 2, index] = m[j] + radius[j] + extra[j] + guard[j]
    return slots, offset, out


@dataclass(frozen=True)
class Search:
    start: np.ndarray
    key: np.ndarray
    owner_start: np.ndarray
    raw_start: np.ndarray
    score: np.ndarray
    catalogue: np.ndarray
    likelihood: np.ndarray
    constant: np.ndarray
    coeff: np.ndarray

    def validate(self):
        m, n = len(self.key), len(self.start) - 1
        for idx, total in (
            (self.start, m),
            (self.owner_start, len(self.raw_start) - 1),
            (self.raw_start, len(self.score)),
        ):
            require(idx[0] == 0 and idx[-1] == total and np.all(np.diff(idx) > 0), "invalid row offset")
        require(
            len(self.owner_start) == n + 1
            and self.coeff.shape == (2, 3, m)
            and self.constant.shape == (2, m)
            and (self.coeff >= 0).all(),
            "invalid coefficient axes",
        )
        owner = np.repeat(np.arange(n), np.diff(self.start))
        has = self.key >= 0
        require(
            (self.key >= -1).all()
            and (self.key[has] >= self.owner_start[owner[has]]).all()
            and (self.key[has] < self.owner_start[owner[has] + 1]).all(),
            "key crosses owner",
        )
        require(
            self.catalogue.shape == self.likelihood.shape == self.score.shape
            and all(
                np.isfinite(v).all()
                for v in (self.score, self.likelihood, self.catalogue, self.coeff, self.constant)
            ),
            "invalid search inputs",
        )

    def issue(self, active, center=(0.0, 0.0), radius=(0.0, 0.0), raw=None):
        score = self.score if raw is None else raw
        slots, offsets, values = _features(
            active,
            self.start,
            self.key,
            self.owner_start,
            self.raw_start,
            score,
            self.catalogue,
            self.likelihood,
            *center,
            *radius,
        )
        cols = 3 if radius[0] or radius[1] else 1
        scores = self.constant[:, slots][None] + np.einsum(
            "pij,vij->vpj", self.coeff[:, :, slots], values[:cols]
        )
        if cols > 1:
            # A near rounding tie must widen the certified output interval.
            wiggle = (
                128
                * np.finfo(float).eps
                * (1 + np.max(np.abs(scores), axis=0) + np.abs(self.constant[:, slots]))
            )
            scores[1] -= wiggle
            scores[2] += wiggle
        return slots, offsets, scores


def issue_packets(data, meta, ids):
    selectors = (archive.library_folds(ids), archive.slate_judge_inputs.panel_folds(ids))
    terms, coeff = [], []
    q = data["owner"]
    fallback = ~np.logical_or.reduceat(data["channel"] != 0, data["start"])[q]
    for suffix, name, sel in zip(("_library", ""), PACKETS, selectors, strict=True):
        require(meta["selectors"][name] == prior.sha(sel.tobytes()), "wrong packet allocation")
        path = archive.arbitrate.ROOT / "direct_issue" / f"full_{name}.json"
        w = np.asarray(json.loads(checked(path, prior.PACKETS[name]).read_bytes())["direct"])
        fields = data["terms" + suffix]
        terms.append(fields[:, 2:].sum(1))
        coeff.append(np.vstack((w[sel[q], :2].T * (~fallback), fallback)))
    return np.stack(terms), np.stack(coeff)


def raw_inputs(data):
    """Bind a caller's existing prior arrays to the fixed primary projection."""
    return _raw_inputs(data, prior.receipt(METHOD))


def load_search():
    """Load prior and primary data once, retaining their matched metadata for the judge."""
    meta, data = prior.load_with_receipt(METHOD)
    return meta, data, *_raw_inputs(data, meta)


def _raw_inputs(data, meta):
    """Authenticate the full primary projection and bind every retained search slot."""
    from scripts.posterior import prepare

    ids, census, keys, _, _ = archive.choice_inputs.inputs()
    uid = ids.gather(data["owner"])
    slots = pl.DataFrame({"uid": uid, "mk": keys[census.retain]})
    require(
        archive.choice_observations.slot_hash(slots["uid"], slots["mk"]) == meta["slots"]
        and prior.sha("\n".join(ids).encode()) == meta["owners"],
        "wrong score support",
    )
    search = (
        pl.scan_parquet(checked(Path("data/tmp") / prepare.CANON, prepare.INPUTS[prepare.CANON]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select(*archive.KEY, "mk", "is_c3", "score")
        .collect()
    )
    comp = pl.read_parquet(
        checked(Path("data/tmp") / archive.PRIMARY, prior.PRIMARY),
        columns=[*archive.KEY, "score", "is_c3", *prior.SEARCH],
    )
    raw = search.join(comp, on=archive.KEY, how="left", validate="1:1", suffix="_signed").sort(
        "uid", "mk", "metric_key"
    )
    require(
        not any(raw.null_count().row(0))
        and raw["score"].equals(raw["score_signed"])
        and raw["is_c3"].cast(pl.Boolean).equals(raw["is_c3_signed"]),
        "incomplete canonical coverage",
    )
    keys = raw.group_by("uid", "mk", maintain_order=True).len().with_row_index("key")
    key = (
        slots.join(keys, on=["uid", "mk"], how="left", maintain_order="left", validate="1:1")["key"]
        .cast(pl.Int64)
        .fill_null(-1)
        .to_numpy()
    )
    table = keys.group_by("uid", maintain_order=True).len()
    require(
        ids.equals(table["uid"])
        and np.array_equal(key >= 0, data["is_search"])
        and len(keys) + (key < 0).sum() == 429665,
        "inconsistent primary competition set",
    )
    start = np.r_[data["start"], len(key)]
    owner_start = np.r_[0, table["len"].to_numpy().astype(np.int64).cumsum()]
    raw_start = np.r_[0, keys["len"].to_numpy().astype(np.int64).cumsum()]
    scores, cat, ll, c1, channel = (
        raw[k].to_numpy() for k in ("score", "log_pi", "ll_E", "c1_term", "channel_term")
    )
    np.testing.assert_allclose(scores, ll + c1 + cat + channel, rtol=0, atol=1e-11)
    c = np.where(raw["is_c3_signed"].to_numpy(), 0.0, cat)
    fixed, coef = issue_packets(data, meta, ids)
    search = Search(start, key, owner_start, raw_start, scores, c, ll, fixed, coef)
    search.validate()
    controls = dict(
        baseline=scores,
        clear=ll + c1,
        no_prior=ll + c1 + channel,
        no_generated=scores - (cat - c),
        no_channel=ll + c1 + cat,
    )
    return (
        search,
        controls,
        dict(C=c, G=cat - c, H=channel, L=ll, c1=c1, generated=raw["is_c3_signed"].to_numpy()),
    )


def rr_bounds(truth, offsets, scores):
    """Expected RR bounds over intervals of Direct scores, including canonical ties."""
    hits = np.flatnonzero(truth)
    require(
        len(hits) == len(offsets)
        and (hits >= offsets).all()
        and (hits < np.r_[offsets[1:], len(truth)]).all(),
        "wrong truth positions",
    )
    index = np.repeat(hits, np.diff(np.r_[offsets, len(truth)]))
    # Both truth + eps*scale and truth - eps*scale are monotone in truth.
    # Worst RR uses every rival at its upper bound and truth at its lower bound.
    out = []
    for i, j in ((0, 0), (2, 1), (1, 2)):
        answer = scores[j][:, index]
        change = scores[i] - answer
        eps = TIE_RTOL * np.maximum(1.0, np.abs(answer))
        better = np.add.reduceat((change > eps) & ~truth, offsets, axis=1)
        ties = np.add.reduceat((np.abs(change) <= eps) & ~truth, offsets, axis=1)
        out.append(expected_rr(better, ties))
    require((out[1] <= out[0] + 1e-12).all() and (out[0] <= out[2] + 1e-12).all(), "invalid bounds")
    return np.array(out)


def optimize(search, truth, weights, axes, initial, tolerance=5e-5, budget=1000, min_width=0.0):
    # One tree and shared feature extrema for both external coefficient packets.
    active = np.flatnonzero(np.logical_or.reduceat(truth, search.start[:-1]))
    best = initial.copy()
    retired = best.copy()
    queue = []
    sequence = count()
    visits = 0

    def push(ids, fixed, center, width):
        nonlocal visits, best
        slots, offsets, score = search.issue(ids, center, width)
        visits += len(ids)
        mid, low, high = rr_bounds(truth[slots], offsets, score)
        best = np.maximum(best, fixed + mid @ weights[ids])
        uncertain = np.any(low != high, axis=0)
        if not uncertain.any():
            return
        upper = fixed + high @ weights[ids]
        if (upper > best).any():
            constant = fixed + mid[:, ~uncertain] @ weights[ids[~uncertain]]
            heapq.heappush(
                queue,
                (
                    -float(np.max(upper - best)),
                    next(sequence),
                    ids[uncertain],
                    constant,
                    center,
                    width,
                    upper,
                ),
            )

    push(active, np.zeros(2), np.zeros(2), np.asarray(axes, dtype=float))
    steps = 0
    while queue and steps < budget:
        _, serial, use, fixed, c, w, upper = heapq.heappop(queue)
        if (upper <= best + tolerance).all() or w.max() <= min_width:
            # Keep residual upper bound of discarded nodes until final reporting.
            retired = np.maximum(retired, upper)
            continue
        # Reprice lazily after either packet finds a stronger witness.
        priority = -float(np.max(upper - best))
        if queue and priority > queue[0][0]:
            heapq.heappush(queue, (priority, serial, use, fixed, c, w, upper))
            continue
        k = int(w.argmax())
        half = w.copy()
        half[k] *= 0.5
        for sign in (-1, 1):
            point = c.copy()
            point[k] += sign * half[k]
            push(use, fixed, point, half)
        steps += 1
    limit = np.maximum(best, retired)
    for *_, upper in queue:
        limit = np.maximum(limit, upper)
    return dict(
        lower=best.tolist(),
        upper=limit.tolist(),
        width=(limit - best).tolist(),
        splits=steps,
        owner_visits=visits,
        active_boxes=len(queue),
        budget=budget,
        tolerance=tolerance,
        min_width=min_width,
    )


def analyze():
    meta, data, search, controls, _ = load_search()
    loaded = {}
    active = np.arange(len(data["start"]))
    for key, scores in controls.items():
        loaded[key] = search.issue(active, raw=scores)[2][0]
    for name in ("baseline", "clear"):
        for p, suffix in enumerate(("_library", "")):
            original = data[("direct" if name == "baseline" else "direct_clear") + suffix]
            np.testing.assert_allclose(loaded[name][p], original, rtol=0, atol=1e-11)
    for label, k in (("catalogue", 0), ("ll_E", 1)):
        for factor in (0.0, 0.5, 1.5, 2.0):
            center = np.zeros(2)
            center[k] = factor - 1
            loaded[f"{label}_{factor:g}"] = search.issue(active, center=center)[2][0]
    from scripts.v34.slate_judge_reference import reference

    c = reference()
    require(
        c.slots == meta["slots"] and np.array_equal(c.owner, data["owner"]),
        "changed judgement slots",
    )
    rr = {
        k: np.array([np.nan_to_num(grouped_rr(c.start, c.truth, s)) for s in scores])
        for k, scores in loaded.items()
    }
    np.testing.assert_array_equal(rr["baseline"][1], c.outcomes["direct"])
    names, weights, _ = downstream.groups(c, meta)
    summary = {}
    for p, packet in enumerate(PACKETS):
        observed = {k: v[p] for k, v in rr.items()}
        cells = dict(v13_C1C2=c.cells["v13_C1C2"], c3=c.cells["c3"], v13_C3=c.cells["c3"])
        comparisons = paired(
            c.family, cells, observed, [(k, "baseline") for k in observed if k != "baseline"], draws=4096
        )
        result = {k: dict(zip(names, (v @ weights).tolist(), strict=True)) for k, v in observed.items()}
        summary[packet] = dict(
            controls=result, contrasts={k: v["exact"] for k, v in comparisons["contrasts"].items()}
        )
    bounds = {}
    for key, axes in (("catalogue", (1, 0)), ("ll_E", (0, 1)), ("joint", (1, 1))):
        fixed = [
            rr["baseline"],
            *[
                v
                for name, v in rr.items()
                if (axes[0] and name.startswith("catalogue_")) or (axes[1] and name.startswith("ll_E_"))
            ],
        ]
        initial = np.max(np.asarray(fixed) @ c.weight, axis=0)
        bound = optimize(search, c.truth, c.weight, axes, initial)
        bounds[key] = bound
        print(key, bound, flush=True)
    return dict(
        oracle_only=True,
        allow_promotion=False,
        packets=PACKETS,
        source=prior.sha(Path(__file__).read_bytes()),
        prior=METHOD,
        raw_drawings=len(search.score),
        primary_keys=int(search.owner_start[-1]),
        intervals=bounds,
        measured=summary,
    )


def main():
    require(not OUTPUT.exists(), "already graded")
    with Scope() as scope:
        result = analyze()
    result.update(usage=process(), scope=scope.report())
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(OUTPUT, prior.sha(OUTPUT.read_bytes()), result["usage"])


if __name__ == "__main__":
    main()
