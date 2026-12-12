"""Exact leader-plus-three geometry and ambiguity, without answer labels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v35 import rival_geometry_inputs as inputs

T_BOUNDS = np.array([0.2, 0.35, 0.5, 0.65, 0.8])
EFFECTIVE = np.array([2, 2.5, 3, 3.5, 3.8])
B = len(T_BOUNDS) + 1
PATTERNS = np.asarray(list(combinations_with_replacement(range(B), 3)))


def ways(n):
    """Ordered sample counts grouped by the sorted histogram of the three bins."""
    a, b, c = PATTERNS.T
    multiplicity = np.where(a == c, 1, np.where((a == b) | (b == c), 3, 6))
    return n[:, a] * (n[:, b] - (a == b)) * (n[:, c] - (a == c) - (b == c)) * multiplicity


def expected_size(count, histogram, t, squared):
    """16 / expected squared Frobenius norm, conditional on each T histogram.

    Use unordered pair means within bins and between-bin Cartesian means.
    """
    single = np.einsum("ni,nij->nj", t * t, histogram) / np.maximum(count, 1)
    totals = histogram.swapaxes(1, 2) @ (squared @ histogram)
    sizes = count[:, :, None] * count[:, None, :]
    d = np.arange(B)
    totals[:, d, d] -= count
    sizes[:, d, d] -= count
    pairs = totals / np.maximum(sizes, 1)
    a, b, c = PATTERNS.T
    known = single[:, a] + single[:, b] + single[:, c]
    other = pairs[:, a, b] + pairs[:, b, c] + pairs[:, a, c]
    return 16 / (4 + 2 * (known + other))


def grouped(t, mask, safe, squared):
    """Exact probabilities and first two structure moments in each attainable stratum."""
    n = mask.sum(1)
    require(
        (n >= 3).all() and t.shape == mask.shape == safe.shape and squared.shape == (*t.shape, t.shape[1]),
        "missing or invalid competition",
    )
    bins = np.searchsorted(T_BOUNDS, t, side="right")
    h = ((bins[:, :, None] == np.arange(B)) & mask[:, :, None]).astype(float)
    count = h.sum(1)
    clear = (h * safe[:, :, None]).sum(1)
    den = (n * (n - 1) * (n - 2))[:, None]
    mass = ways(count) / den
    amb = mass - ways(clear) / den
    size = expected_size(count, h, t, squared)
    require(
        np.allclose(mass.sum(1), 1)
        and (amb >= -1e-12).all()
        and ((mass == 0) | ((size >= 1 - 1e-10) & (size <= 4 + 1e-10))).all(),
        "bad conditional sampling law",
    )
    return mass, amb, size


@dataclass
class Results:
    """Sparse histogram of a scan uniform draw followed by a rival triple."""

    mass: np.ndarray
    ambiguous: np.ndarray
    pattern: np.ndarray
    effective: np.ndarray
    domain: np.ndarray
    charge: np.ndarray
    query: np.ndarray

    def codes(self, level):
        parts = [self.pattern]
        if level >= 1:
            parts.append(np.searchsorted(EFFECTIVE, self.effective.round(9), side="right"))
        if level >= 2:
            parts.extend((self.domain, self.charge))
        return np.column_stack(parts)


def standardize(reference, target, level):
    values = np.vstack((reference.codes(level), target.codes(level)))
    _, ids = np.unique(values, axis=0, return_inverse=True)
    size = ids.max() + 1
    labels = (ids[: len(reference.mass)], ids[len(reference.mass) :])

    def by(idx, z):
        return np.bincount(idx, weights=z, minlength=size)

    pooled = [by(i, d.mass) for i, d in zip(labels, (reference, target), strict=True)]
    common = np.minimum(*pooled)
    overlap = common.sum()
    require(overlap > 0, "no chemical overlap")
    out = []
    for idx, d, prior in zip(labels, (reference, target), pooled, strict=True):
        scale = common[idx] / (prior[idx] * overlap)
        weights = d.mass * scale
        per_scan = np.bincount(d.query, weights=weights)
        out.extend(
            (float(d.ambiguous @ scale), float(d.effective @ weights), float(1 / (per_scan @ per_scan)))
        )
    return np.round([overlap, *out, out[3] - out[0]], 6).tolist()


def anchor_top3(order, eligible, safe):
    """Probability of a ≤1 nat rival among the three highest prescores, averaging boundary ties."""
    top = np.partition(np.where(eligible, order, -np.inf), -3, axis=1)[:, -3]
    require(np.isfinite(top).all(), "fewer than three ordered rivals")
    must = eligible & (order > top[:, None])
    ties = eligible & (order == top[:, None])
    draw = 3 - must.sum(1)
    enough = ties.sum(1)
    good = (ties & safe).sum(1)
    clear = np.all(~must | safe, axis=1).astype(float)
    for j in range(3):
        clear *= np.where(draw > j, np.maximum(good - j, 0) / np.maximum(enough - j, 1), 1.0)
    return 1 - clear


def weighted_median(x, w):
    order = np.argsort(x)
    return x[order[np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]]


def selections(menu, q, anchor):
    out = {}
    ok = np.isfinite(menu.score[q])
    ok[np.arange(len(q)), anchor] = False
    out["all"] = ok
    if not menu.fields:
        return out
    group = menu.group[q]

    def value(name):
        return menu.fields[name][group]

    def same(name):
        return value(name) == menu.fields[name][group, anchor, None]

    def unseen(name):
        return value(name) & menu.fields[name][group, anchor, None]

    formula = ok & same("formula")
    same_gen = same("generated")
    skeleton = unseen("forward_endpoint")
    out.update(
        formula=formula,
        same_channel=formula & same_gen,
        other_channel=formula & ~same_gen,
        catalogue=formula & same_gen & ~value("generated"),
        generated=formula & same_gen & value("generated"),
        same_route=formula & same("route"),
        unseen=formula & skeleton,
        unseen_formula=formula & unseen("forward_endpoint_formula"),
        unseen_both=formula & skeleton & unseen("response_endpoint_skeleton"),
        same_unseen=formula & same_gen & skeleton,
    )
    return out


def process_choice(name, menu, q, anchor, weight, mask):
    active = mask.sum(1) >= 3
    if not active.any():
        print(name, "empty")
        return None
    q, anchor, mask, weight = (x[active] for x in (q, anchor, mask, weight))
    total = weight.sum()
    weight = weight / total
    group = menu.group[q]
    gap = menu.score[q, anchor, None] - menu.score[q]
    # Both inputs were rounded to millinats. Compare as integer differences.
    gap = np.rint(gap * 1000) / 1000
    safe = gap > 1
    nearest = np.where(mask, gap, np.inf).min(1)
    t = menu.t[group, anchor]
    tied = mask & (gap == nearest[:, None])
    t_second = (t * tied).sum(1) / tied.sum(1)
    n = mask.sum(1)
    n_clear = (mask & safe).sum(1)
    exact = 1 - (n_clear * (n_clear - 1) * (n_clear - 2)) / (n * (n - 1) * (n - 2))

    def mean(v):
        return float(v @ weight)

    print(
        "selection",
        name,
        "scans",
        len(np.unique(q)),
        "weight",
        round(total, 2),
        "K gap T12 Tmax P1 P4",
        np.round(
            [
                mean(n + 1),
                weighted_median(nearest, weight),
                mean(t_second),
                mean(np.where(mask, t, 0).max(1)),
                mean(nearest <= 1),
                mean(exact),
            ],
            6,
        ).tolist(),
    )
    if menu.fields and name in ("all", "formula", "same_channel", "unseen"):
        for key, order in (
            ("direct", menu.fields["direct"][group]),
            ("inverse", menu.fields["inverse"][group]),
            ("nearest", t),
        ):
            print("ranked", name, key, round(mean(anchor_top3(order, mask, safe)), 6))
    records = []
    for a in range(0, len(q), 512):
        s = slice(a, a + 512)
        mass, amb, eff = grouped(t[s], mask[s], safe[s], menu.t[group[s]] ** 2)
        require(np.allclose(amb.sum(1), exact[s]), "leader thinning mismatch")
        i, j = np.nonzero(mass)
        scan = q[s][i]
        w = weight[s][i]
        records.append(
            (mass[i, j] * w, amb[i, j] * w, j, eff[i, j], menu.domain[scan], menu.charge[scan], scan)
        )
    return Results(*(np.concatenate(v) for v in zip(*records, strict=True)))


def describe(name, menu, reference=None):
    score = np.sort(menu.score, axis=1)
    k = np.isfinite(menu.score).sum(1)
    energy = np.einsum("gij,gij->g", menu.t, menu.t)[menu.group]
    best = menu.score == score[:, [-1]]
    q, anchor = np.nonzero(best)
    print(
        "population",
        name,
        len(menu.score),
        "median width effective gap ties",
        np.median(k),
        np.median(k * k / energy),
        np.median(score[:, -1] - score[:, -2]),
        int((best.sum(1) > 1).sum()),
    )
    weight = 1.0 / best.sum(1)[q]
    full = None
    for key, mask in selections(menu, q, anchor).items():
        result = process_choice(name + "." + key if reference is None else key, menu, q, anchor, weight, mask)
        if key == "all":
            full = result
        if result is None:
            continue
        print("four-effective", key, round(float(result.effective @ result.mass), 6))
        for label, take in (
            ("distant", PATTERNS[result.pattern, -1] < 3),
            ("near", PATTERNS[result.pattern, 0] >= 3),
        ):
            if take.any():
                print(
                    "subset",
                    key,
                    label,
                    round(result.mass[take].sum(), 6),
                    round(result.ambiguous[take].sum() / result.mass[take].sum(), 6),
                )
        if reference is not None:
            for level in range(3):
                print("overlap", key, level, standardize(reference, result, level))
    return full


def nearest_energy(t, eligible, square):
    """Expected kernel energy for the three nearest rivals, including boundary ties."""

    def cross(x, y):
        return np.einsum("ni,nij,nj->n", x, square, y)

    top = np.sort(np.where(eligible, t, -np.inf), axis=1)[:, -3:]
    require(np.isfinite(top).all(), "incomplete nearest profile")
    must = eligible & (t > top[:, :1])
    tie = eligible & (t == top[:, :1])
    nr = must.sum(1)
    draw = 3 - nr
    n = tie.sum(1)
    pairs = cross(must, must) - nr
    pairs += 2 * (draw / n) * cross(must, tie)
    pairs += (draw * (draw - 1) / np.maximum(1, n * (n - 1))) * (cross(tie, tie) - n)
    effective = 16 / (4 + 2 * (top**2).sum(1) + pairs)
    energy = 1 + 2 * ((t**2) * eligible).sum(1) + cross(eligible, eligible)
    complete = (1 + eligible.sum(1)) ** 2 / energy
    require(((effective >= 1 - 1e-10) & (effective <= 4 + 1e-10)).all(), "invalid effective size")
    return np.column_stack((top, effective, np.log(complete)))


def observed(menu, distant):
    raw = menu.score
    lead = np.argmax(raw, axis=1)
    q = np.arange(len(raw))
    t = menu.t[menu.group, lead]
    use = np.isfinite(raw)
    use[q, lead] = False
    if distant:
        use &= t < 0.5
    if menu.fields:
        formula = menu.fields["formula"][menu.group]
        use &= formula == formula[q, lead, None]
    condition = menu.condition
    unique = (raw == raw[q, lead, None]).sum(1) == 1
    valid = (condition[:, 0] >= 0) & (condition[:, 2] > 0) & (condition[:, 3] > 0)
    keep = (use.sum(1) >= 3) & unique & valid
    q, lead, use, t = q[keep], lead[keep], use[keep], t[keep]
    cond = condition[keep]
    gap = np.rint((raw[q, lead, None] - raw[keep]) * 1000)
    amb = anchor_top3(t, use, gap > 1000)
    profile = []
    for i in range(0, len(q), 512):
        sl = slice(i, i + 512)
        profile.append(nearest_energy(t[sl], use[sl], menu.t[menu.group[q[sl]]] ** 2))
    geom = np.vstack(profile)
    # Categorical coordinates must agree exactly at distance <= 1.
    exact = 2 * np.column_stack((menu.domain[keep], menu.charge[keep], cond[:, 0]))
    scale = np.array([np.log(1.1), 5, 8, 0.10, 0.10, 0.10, 0.35, np.log(1.5)])
    values = np.column_stack((cond[:, 1:], geom))
    return np.column_stack((exact, values / scale)), amb, geom, menu.cluster[keep]


def distinct_matches(x, y, fit_cluster, owner):
    """Choose one edge per component and owner, maximizing coverage before proximity."""
    edge = cKDTree(y).sparse_distance_matrix(cKDTree(x), 1 + 1e-9, p=np.inf, output_type="coo_matrix")
    query, ref = edge.row, edge.col
    if not len(query):
        return ref, query
    u, a = np.unique(owner[query], return_inverse=True)
    v, b = np.unique(fit_cluster[ref], return_inverse=True)
    key = a * len(v) + b
    # Keep the nearest scan pair per eligible owner/component edge.
    order = np.lexsort((ref, query, edge.data, key))
    keys, first = np.unique(key[order], return_index=True)
    i = order[first]
    dummy = np.arange(len(u))
    # Even one more real match beats any possible change in summed distances.
    cost = np.r_[edge.data[i] + 1e-8, np.full(len(u), len(u) + 2.0)]
    graph = csr_matrix(
        (cost, (np.r_[a[i], dummy], np.r_[b[i], dummy + len(v)])), shape=(len(u), len(u) + len(v))
    )
    rows, cols = min_weight_full_bipartite_matching(graph)
    selected = (rows * len(v) + cols)[cols < len(v)]
    choice = i[np.searchsorted(keys, selected)]
    require(np.array_equal(key[choice], selected), "assignment outside overlap")
    return ref[choice], query[choice]


def compare_profiles(reference, target):
    for distant in (False, True):
        x, fit, ref_geometry, cluster = observed(reference, distant)
        y, test, obs_geometry, owner = observed(target, distant)
        for match_width in (False, True):
            columns = slice(None, None if match_width else -1)
            distance, ids = cKDTree(x[:, columns]).query(y[:, columns], p=np.inf)
            accept = distance <= 1 + 1e-9
            hits = ids[accept]
            if not hits.size:
                print("matched", distant, match_width, "empty")
                continue
            use = np.bincount(hits)
            a, b = fit[hits].mean(), test[accept].mean()
            print(
                "matched",
                distant,
                match_width,
                len(x),
                len(y),
                len(hits),
                np.count_nonzero(use),
                use.max(),
                round(len(hits) ** 2 / (use @ use), 3),
                np.round([a, b, b - a], 6).tolist(),
                np.round(ref_geometry[hits].mean(0), 4).tolist(),
                np.round(obs_geometry[accept].mean(0), 4).tolist(),
            )
            src, dst = distinct_matches(x[:, columns], y[:, columns], cluster, owner)
            a, b = fit[src].mean(), test[dst].mean()
            print(
                "distinct",
                distant,
                match_width,
                len(src),
                np.round([a, b, b - a], 6).tolist(),
                np.round(ref_geometry[src].mean(0), 4).tolist(),
                np.round(obs_geometry[dst].mean(0), 4).tolist(),
            )


def run():
    fit = inputs.fit()
    reference = describe("fit", fit)
    print("fit done", process())
    direct = inputs.direct()
    describe("W1", direct, reference)
    compare_profiles(fit, direct)


if __name__ == "__main__":
    with Scope() as scope, threadpool_limits(limits=1):
        run()
    print(process(), scope.report())
