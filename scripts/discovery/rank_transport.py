"""Stress archived paired comparisons against two disjoint rank-moment probes.

Run via cpujob with python -m scripts.discovery.rank_transport. No training,
grade writes or public predictions. Output aggregate JSON on stdout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection

from casmi.eval import acquisition_replay, cumulative, deltas, transfer
from casmi.eval.replay import require
from casmi.usage import process
from scripts.discovery import target_premise as premise
from scripts.discovery.target_premise_shift import decode_rr

DATA = Path("data")
BANDS = ("head", "second", "3-5", "6-10", "11-25", "miss")
LOW = np.tile([1, 1 / 2, 1 / 5, 1 / 10, 1 / 25, 0], 2)
HIGH = np.tile([1, 1 / 2, 1 / 3, 1 / 6, 1 / 11, 0], 2)
MASK = np.repeat([0, 1], len(BANDS))
MODES = ("order", "no_entry", "half_entry", "full")
PARTS = ("order", "entry", "exit", "entry_frequency", "exit_frequency")
EPS = 1e-9


@dataclass(frozen=True)
class Pair:
    name: str
    trial: np.ndarray
    control: np.ndarray
    public: float | None = None
    endpoints: tuple[str, ...] = ()


def archive():
    """Reconstruct each endpoint, checking the entire registered initial menu."""
    from scripts.posterior import leaderboard as board
    from scripts.posterior.selection import ROOT

    h, panel, masks, values, _ = deltas.archive(DATA)
    metadata = acquisition_replay.frozen(DATA, panel)
    design, seed, maxima = cumulative.load_design(DATA / cumulative.ROOT / cumulative.PREFIX)
    require(not board._census(ROOT), "incomplete registered posterior census")
    ledger, judge, groups, cells, v32, _ = board._panel(DATA, ROOT)
    runs, choices, aliases = board._tapes(ROOT, ledger, judge, cells)
    keep = cells["v13_C1C2"] | cells["c3"]
    observed = cumulative.Design.build(panel["uid"].to_list(), groups, cells["v13_C1C2"][keep])
    require(
        design.roster == observed.roster
        and np.array_equal(design.families, observed.families)
        and np.array_equal(design.member, observed.member)
        and np.array_equal(design.member, masks["v13_C1C2"])
        and len(choices) == 40
        and len(aliases) == 41
        and all(v["report_sha256"] for v in runs.values()),
        "different registered design",
    )
    posterior = []
    full, clear = choices[board.CONTROL]
    for name, (a, b) in choices.items():
        posterior.append(Pair(name + " vs v32", a[keep], v32[keep]))
        if name != board.CONTROL:
            posterior.append(Pair(name + " vs source", a[keep], full[keep]))
            posterior.append(Pair(name + " vs source cleared", b[keep], clear[keep]))
    require(
        len(posterior) == len(seed) == 118
        and {p.name: cumulative.grade(p.trial - p.control) for p in posterior}
        == {k: v["grade"] for k, v in seed.items()},
        "missing, changed, or misaligned posterior contrast",
    )
    historical = [
        Pair(
            f"{h.names[j]} vs {h.names[i]}",
            values[:, j],
            values[:, i],
            float(h.public[j] - h.public[i]),
            (h.names[j], h.names[i]),
        )
        for i, j in combinations(range(len(h.names)), 2)
        if h.family[i] == h.family[j]
    ]
    require(len(historical) == 40, "missing historical pairs")
    ranks = {name: decode_rr(values[:, h.names.index(name)]) for name in ("W1", "v7-fix")}
    return posterior + historical, ranks, masks, metadata, seed, float(np.quantile(maxima, 0.95))


def mechanism(trial, control):
    """RR units over the original denominator. Credit-positive is an event."""
    require(
        trial.shape == control.shape
        and np.all((trial >= 0) & (trial <= 1))
        and np.all((control >= 0) & (control <= 1)),
        "invalid paired scores",
    )
    enter = (trial > 0) & (control == 0)
    leave = (trial == 0) & (control > 0)
    order = (trial - control) * ((trial > 0) & (control > 0))
    parts = np.stack([order, trial * enter, control * leave, enter, leave], axis=-1)
    np.testing.assert_allclose(order + parts[..., 1] - parts[..., 2], trial - control, atol=1e-13)
    return parts


def modes(parts):
    order, gained, lost = np.moveaxis(parts[..., :3], -1, 0)
    return np.stack((order, order - lost, order - lost + gained / 2, order - lost + gained), axis=-1)


def buckets(rank, masked):
    """Projected probabilities over two classes and six rank bins."""
    require(rank.shape == (len(masked), 25) and masked.dtype == bool, "invalid cohort")
    require(np.all(rank >= 0) and np.all(rank.sum(axis=1) <= 1 + EPS), "invalid rank law")
    z = np.add.reduceat(rank, [0, 1, 2, 5, 10], axis=1)
    z = np.column_stack([z, np.maximum(0, 1 - z.sum(axis=1))])
    out = np.column_stack([z * (~masked)[:, None], z * masked[:, None]])
    np.testing.assert_allclose(out.sum(axis=1), 1, atol=EPS)
    return out


@dataclass(frozen=True)
class Moments:
    """Public intervals for head proportion, RR, reach and hypothetical masked share."""

    head: tuple[float, float]
    rr: tuple[float, float]
    reach: tuple[float, float]
    masked: tuple[float, float]

    def constraints(self, supported):
        """The interval of possible within-bin RR must intersect the probe interval."""
        eq, rhs = [np.ones_like(LOW)], [1.0]
        a, b = [LOW, -HIGH], [self.rr[1], -self.rr[0]]
        for vector, (lo, hi) in ((LOW == 1, self.head), (LOW > 0, self.reach), (MASK, self.masked)):
            require(0 <= lo <= hi <= 1, "invalid moment")
            v = vector.astype(float)
            if lo == hi:
                eq.append(v)
                rhs.append(lo)
            elif lo > 0 or hi < 1:
                a.extend([v, -v])
                b.extend([hi, -lo])
        return (np.asarray(a)[:, supported], np.asarray(b), np.asarray(eq)[:, supported], np.asarray(rhs))

    def vertices(self, supported):
        """Enumerate the feasible vertices once, then apply all contrasts at once.

        Remove structural zeros, project out exact moments and find a strictly
        interior point by maximizing the radius of an inscribed ball.
        """
        a, b, eq, rhs = self.constraints(supported)
        origin = np.linalg.lstsq(eq, rhs, rcond=None)[0]
        require(np.max(abs(eq @ origin - rhs)) < EPS, "infeasible equalities")
        basis = null_space(eq)
        walls = np.vstack([a, -np.eye(len(origin))])
        limits = np.r_[b, np.zeros(len(origin))]
        c, d = walls @ basis, limits - walls @ origin
        length = np.linalg.norm(c, axis=1)
        require(np.all(d[length < EPS] >= -EPS), "infeasible rank distribution")
        if basis.shape[1] == 0:
            return origin[None, :]
        active = length >= EPS
        c, d, length = c[active], d[active], length[active]
        center = linprog(
            np.r_[np.zeros(basis.shape[1]), -1],
            np.column_stack([c, length]),
            d,
            bounds=(None, None),
        )
        require(center.success and center.x[-1] > EPS, "empty or singular rank distribution")
        if basis.shape[1] == 1:
            v = c[:, 0]
            ends = d / v
            corners = np.array([[ends[v < 0].max()], [ends[v > 0].min()]])
        else:
            corners = HalfspaceIntersection(np.column_stack([c, -d]), center.x[:-1]).intersections
        result = origin + corners @ basis.T
        require(
            np.max(result @ walls.T - limits) < EPS and np.max(abs(result @ eq.T - rhs)) < EPS,
            "invalid rank vertex",
        )
        return result


def populations():
    """Never combine the two historical public populations as if paired."""
    rank, route = (
        json.loads(transfer.checked(path, premise.PINS[path]).read_bytes())
        for path in (premise.PROBES / "score-receipt.json", premise.PROBES / "channel-submission.json")
    )
    v7 = premise.scenarios(rank, route)
    w1 = transfer.FAMILIES["w1"]["W1"]
    for label, mix in (("fixed", (0.15, 0.15)), ("free", (0.15, 0.39))):
        yield "W1", "w1_" + label, Moments((0.4165, 0.4175), (w1 - 0.0005, w1 + 0.0005), (0.0, 1.0), mix)
        for key, pop in v7.items():
            reach, rr, head, _ = zip(pop.lo, pop.hi, strict=True)
            yield "v7-fix", "v7_" + key + "_" + label, Moments(head, rr, reach, mix)


def shift_fraction(baseline, adverse, favorable, targets):
    """Least within-bin replacement needed for the requested interval.

    For fixed f, each directional endpoint is an extremum of a linear
    function on the rank polytope, attained at some vertex. As f grows
    the interval expands monotonically from its initial extent. Invert
    each vertex's affine endpoint and take the earliest crossing.
    """
    low, high = targets.T
    require(
        np.all(low <= high) and np.all(adverse <= baseline + EPS) and np.all(favorable >= baseline - EPS),
        "invalid replacement bounds",
    )
    result = np.zeros_like(low, dtype=float)
    for start, end, target in ((baseline, favorable, low), (-baseline, -adverse, -high)):
        outside = start.max(axis=0) < target - EPS
        if outside.any():
            needed = target[outside] - start[:, outside]
            room = end[:, outside] - start[:, outside]
            crossing = np.divide(needed, room, out=np.full_like(needed, np.inf), where=room > 0)
            result[outside] = crossing.min(axis=0)
    return [float(min(1, x)) if x <= 1 + EPS else None for x in result]


def boundary(parts):
    """Envelopes when boundary credit is attenuated, then flexibly repriced."""
    order, gain, loss, new, out = np.moveaxis(parts, -1, 0)
    return np.stack((order - loss, order + gain, order - out, order + new), axis=-1)


def residual(interval, target):
    """Closest discrepancy over individual scenarios, even for disjoint intervals."""
    a = np.asarray(interval)
    return np.maximum(0, np.maximum(a[..., 0] - target[:, 1], target[:, 0] - a[..., 1])).min(axis=0)


def bounds(pop, cells, contributions, *, parts=None, targets=None):
    """Sharp means for the stated grouped model. Verify objectives independently."""
    counts = cells.sum(axis=0)
    support = counts > EPS
    means = cells[:, support].T @ contributions.reshape(len(cells), -1) / counts[support, None]
    vertices = pop.vertices(support)
    z = vertices @ means
    low, high = z.min(axis=0), z.max(axis=0)
    # A small independent set of LPs checks the vertex calculation.
    for j in np.unique(np.linspace(0, z.shape[1] - 1, 5, dtype=int)):
        for sign, expected in ((1, low[j]), (-1, high[j])):
            out = linprog(sign * means[:, j], *pop.constraints(support))
            require(out.success and abs(out.fun - sign * expected) < EPS, "rank extremum mismatch")
    design = dict(cells=counts.tolist(), vertices=len(vertices), concentration=float(vertices.max()))
    if parts is not None:
        x = contributions[:, :, -1]
        assignments = cells[:, support].T
        low_cell = np.stack([x[mask > 0].min(axis=0) for mask in assignments])
        high_cell = np.stack([x[mask > 0].max(axis=0) for mask in assignments])
        design["replacement"] = shift_fraction(
            z.reshape(len(vertices), *contributions.shape[1:])[:, :, -1],
            vertices @ low_cell,
            vertices @ high_cell,
            targets,
        )
        moments = vertices @ ((assignments / counts[support, None]) @ boundary(parts).reshape(len(cells), -1))
        moments = moments.reshape(len(vertices), len(targets), 4)
        design["attenuated"] = np.column_stack([moments[:, :, 0].min(axis=0), moments[:, :, 1].max(axis=0)])
        design["repriced"] = np.column_stack([moments[:, :, 2].min(axis=0), moments[:, :, 3].max(axis=0)])
    return np.stack([low, high], axis=1).reshape(*contributions.shape[1:], 2), design


def fraction_to_erase(point, interval):
    """Earliest interpolation toward any allowed target that can erase the sign."""
    if abs(point) <= EPS:
        return 0.0
    worst = interval[0] if point > 0 else -interval[1]
    if worst > EPS:
        return None
    return float(abs(point) / (abs(point) - min(0, worst)))


def contamination(interval):
    """Amount of fully adverse unsupported mass needed to erase a robust sign."""
    margin = max(0.0, interval[0], -interval[1])
    return float(margin / (1 + margin))


def union(*intervals):
    """Envelope for a decision required to hold under each stress separately."""
    a = np.asarray(intervals)
    return np.stack([a[..., 0].min(axis=0), a[..., 1].max(axis=0)], axis=-1)


def summarize(rows, local, public, keep):
    low, high = rows[keep].T
    trial, observed = local[keep], public[keep]
    calls = (low > EPS).astype(int) - (high < -EPS).astype(int)
    chosen = calls != 0
    positive = trial > EPS
    known = bool(np.isfinite(observed).all())
    require(known or np.isnan(observed).all(), "mixed public and development summary")
    return {
        "n": len(trial),
        "positive": int(positive.sum()),
        "positive_robust": int((positive & (low > EPS)).sum()),
        "positive_no_possible_gain": int((positive & (high <= EPS)).sum()),
        "possible_gain": int((high > EPS).sum()),
        "possible_gain_01": int((high >= 0.01).sum()),
        "identified": int(chosen.sum()),
        "wrong_public": int((calls * observed < 0).sum()) if known else None,
        "wrong_local_same_calls": int((chosen & (trial * observed < 0)).sum()) if known else None,
        "wrong_local": int((trial * observed < 0).sum()) if known else None,
        "median_width": float(np.median(high - low)),
        "survive_one_percent_unknown": int((np.maximum(low, -high) > 0.01 / 0.99).sum()),
    }


def analyze(pairs, rank, masks, metadata, seed, critical):
    k = len(pairs)
    masked = masks["c3"]
    weights = {
        "exact": 0.85 / 607 * ~masked + 0.15 / 238 * masked,
        "masked39": 0.61 / 607 * ~masked + 0.39 / 238 * masked,
        **{name: metadata[name].to_numpy() for name in ("eligible", "host")},
        **{name: masks[name] / masks[name].sum() for name in ("pub", "v13_C1C2", *transfer.CELLS)},
    }
    parts = mechanism(np.column_stack([p.trial for p in pairs]), np.column_stack([p.control for p in pairs]))
    changes = modes(parts)
    presets = {}
    for key, w in weights.items():
        require(np.all(w >= 0) and abs(w.sum() - 1) < EPS, "invalid preset")
        presets[key] = (w @ parts.reshape(len(w), -1)).reshape(k, -1)
    local = modes(presets["exact"])[:, -1]
    np.testing.assert_allclose(
        local[: len(seed)], [seed[p.name]["delta"] for p in pairs[: len(seed)]], atol=1e-12, rtol=0
    )
    public = np.array([p.public if p.public is not None else np.nan for p in pairs])
    historical = np.isfinite(public)
    cells = {key: buckets(y, masked) for key, y in rank.items()}
    fits, designs, stress, turnover = {}, {}, {}, {}
    targets = np.where(historical[:, None], public[:, None] + np.array([-0.001, 0.001]), 0.0)
    for anchor, label, pop in populations():
        extra = {}
        if label in ("w1_free", "v7_jitter_free"):
            extra = dict(parts=parts, targets=targets)
        fits[label], designs[label] = bounds(pop, cells[anchor], changes, **extra)
        if extra:
            turnover[label] = designs[label].pop("replacement")
            stress[label] = {k: designs[label].pop(k) for k in ("attenuated", "repriced")}
    ranges = {
        f"{label}/{mode}": values[:, j] for label, values in fits.items() for j, mode in enumerate(MODES)
    }
    combined = union(ranges["w1_free/full"], ranges["v7_jitter_free/full"])
    robust = union(combined, ranges["w1_free/half_entry"], ranges["v7_jitter_free/half_entry"])
    ranges.update(both=combined, both_half=robust)
    distances = {"original": residual([ranges[a + "/full"] for a in stress], targets)}
    for key in ("attenuated", "repriced"):
        intervals = [v[key] for v in stress.values()]
        ranges["both_" + key] = union(*intervals)
        distances[key] = residual(intervals, targets)
    for key in ("exact", "masked39", "eligible", "host", "pub"):
        y = modes(presets[key])
        for j, mode in enumerate(MODES):
            ranges[f"{key}/{mode}"] = np.repeat(y[:, j, None], 2, axis=1)
    ranges["both_half_metadata"] = union(
        robust, ranges["eligible/full"], ranges["host/full"], ranges["pub/full"]
    )
    flags = {name: np.array([name in p.endpoints for p in pairs]) for name in ("W1", "v7-fix", "v13_shipped")}
    valid = historical & ~flags["W1"] & ~flags["v7-fix"]
    groups = {
        "posterior": ~historical,
        "historical_excluding_anchors": valid,
        "historical_excluding_anchors_v13": valid & ~flags["v13_shipped"],
    }
    for suffix in ("v32", "source", "source cleared"):
        groups[f"posterior_{suffix}"] = np.array([p.name.endswith(" vs " + suffix) for p in pairs])
    aggregate = {
        label: {name: summarize(x, local, public, keep) for name, x in ranges.items()}
        for label, keep in groups.items()
        if keep.any()
    }
    adjacent = {
        name: summarize(x, local, public, historical & ~flags["W1" if name.startswith("w1_") else "v7-fix"])
        for name, x in ranges.items()
        if historical.any() and name.startswith(("w1_", "v7_"))
    }
    records = {}
    for j, pair in enumerate(pairs):
        order, gain, loss, *_ = presets["exact"][j]
        interval = combined[j]
        row = seed.get(pair.name)
        records[pair.name] = {
            "public": pair.public,
            "anchor_overlap": bool(flags["W1"][j] or flags["v7-fix"][j]),
            "fitted_v13": bool(flags["v13_shipped"][j]),
            "delta": float(local[j]),
            "seed_se": row["se"] if row else None,
            "minimum_discrepancy": {key: float(x[j]) for key, x in distances.items()},
            "replacement_to_public_or_tie": {key: x[j] for key, x in turnover.items()},
            "retention_for_tie": float((loss - order) / gain) if gain > EPS else None,
            "fraction_to_erase_both": fraction_to_erase(local[j], interval),
            "adverse_contamination_both": contamination(interval),
            "mechanism": {
                key: dict(zip(PARTS, values[j].tolist(), strict=True)) for key, values in presets.items()
            },
            "ranges": {name: x[j].tolist() for name, x in ranges.items()},
        }
    return {
        "scope": "Adaptive development diagnostics. Conditional transport only. No estimate of absolute score.",
        "allow_promotion": False,
        "seed_digest": cumulative.PREFIX_SHA,
        "seed_critical": critical,
        "order": "trial minus control",
        "bands": [kind + "/" + band for kind in ("member", "masked") for band in BANDS],
        "designs": designs,
        "preset_masked_share": {key: float(w @ masked) for key, w in weights.items()},
        "aggregate": aggregate,
        "historical_excluding_respective_anchor": adjacent,
        "rows": records,
        "usage": process(),
    }


if __name__ == "__main__":
    print(json.dumps(analyze(*archive()), allow_nan=False, indent=2))
