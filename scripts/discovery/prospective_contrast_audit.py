"""Inspect fixed public menu discrimination. Emit only aggregate measurements."""

from __future__ import annotations

import json
from collections import defaultdict
from time import process_time

import numpy as np

from casmi import usage
from scripts.discovery import prospective_contrast as contrast
from scripts.discovery import prospective_contrast_shadow as shadow
from scripts.discovery.prospective_frame import require, sha

incidence = shadow.incidence
reference = incidence.reference
CONTROLS = "47958d8aa352e9e4c8b4d33afce6f6eb44dd3431ffe0c05bc888250bb8ed5bea"
PRICE = "e71a904497000f597b92c6d3529de69653b43e11b6337daa68e9efc56d739cf3"
OUT = shadow.ROOT / "receipt.json"
BUDGETS = (1, 4, 8, 16, 32, 96)
RANK_TOL = 1e-10


def binding():
    return dict(
        **incidence.prior.DENY,
        role="descriptive discrimination of 400 visible menus",
        audit=sha(__file__),
        selector=sha(contrast.__file__),
        source=shadow.binding(),
        price=PRICE,
        control=CONTROLS,
    )


def controls():
    doc = shadow.OUT / "receipt.json"
    require(sha(doc) == CONTROLS, "different controls")
    proof = json.loads(doc.read_bytes())
    require(proof["binding"] == shadow.binding(), "control geometry changed")
    output = {}
    for key in ("positive", "negative", "eligible"):
        path = shadow.OUT / (key + ".npy")
        require(sha(path) == proof["files"][key], "control array changed")
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        if key == "eligible":
            require(arr.dtype == bool and arr.shape == (3976, 96), "invalid eligibility")
        else:
            require(arr.dtype == np.uint8 and arr.shape == (3976, 128, 2, 12), "invalid shadow")
        output[key] = arr
    return output


def scores():
    x, _, t = incidence.measurements()
    v, _, groups = incidence.drawings(x)
    doc = reference.old.load(reference.ROOT / "authority.json", PRICE)
    require(
        doc["control"] == reference.AUTHORITY and doc["secondary"] == incidence.SECONDARY,
        "different deployed observation",
    )
    issued = reference.old.load(reference.ROOT / "authority.npz", doc["prices"])
    pre, post = issued["scores"], issued["final"]
    require(
        np.array_equal(v.source.sid[v.source.index], issued["sid"])
        and np.array_equal(pre + issued["delta"], post)
        and pre.shape == post.shape == groups.shape
        and np.isfinite(pre).all()
        and np.isfinite(post).all(),
        "scores not on same physical menu",
    )
    return t, groups, pre, post


def marks(packed):
    bits = np.unpackbits(packed, axis=-1, bitorder="little")
    wide = bits[:, :, 0] + 2 * bits[:, :, 1]
    return wide.transpose(1, 0, 2).reshape(wide.shape[1], -1)


def raw_gram(group, marks):
    """Subtract an arbitrary row in each group to remove exact constants before rounding."""
    _, first, index = np.unique(group, return_index=True, return_inverse=True)
    a = np.column_stack((marks & 1, marks >> 1)).astype(np.float64)
    a -= a[first[index]]
    return a @ a.T


def centered(group, p, raw):
    """Trace equals sum p_i p_j ||x_i - x_j||² over unordered within-group pairs."""
    weights = (group[:, None] == group[None, :]) * p[None, :]
    total = weights.sum(axis=1)
    weights /= np.where(total > 0, total, 1)[:, None]
    M = (np.eye(len(p)) - weights) * np.sqrt(p * total)[:, None]
    return tuple(M @ g @ M.T for g in raw)


def geometry(group, p, raw):
    a, b = centered(group, p, raw)
    eig, vec = np.linalg.eigh(a)
    U = vec[:, eig > RANK_TOL * max(0, eig[-1])]
    both = np.linalg.eigvalsh(a + b)
    full = both > RANK_TOL * max(0, both[-1])

    def eff(x):
        norm = (x * x).sum()
        return x.sum() ** 2 / norm if norm else 0.0

    residual = np.trace(b) - ((b @ U) * U).sum()
    require(residual >= -1e-8 * max(1, np.trace(b)), "negative residual")
    return np.array([U.shape[1], full.sum(), eff(eig), eff(both), np.trace(a), np.trace(b), max(0, residual)])


def rank_mass(menu, tie, p):
    ranking = np.argsort(-p, kind="stable")
    rank = np.argsort(ranking)
    low = np.maximum(rank[menu.i], rank[menu.j])
    result = dict()
    for cutoff in [2, 25, len(p)]:
        within = low < cutoff
        hit = tie & within
        result[str(cutoff)] = np.column_stack((hit.sum(axis=1), hit @ menu.mass))
    return result


def refinement(menu, extra, order):
    """How many initial ties do the first b queried marks actually break?"""
    i, j = menu.i[menu.tie], menu.j[menu.tie]
    live = extra[:, order[: BUDGETS[-1]]]
    hit = live[i] != live[j]
    split = np.zeros((len(BUDGETS), len(i)), bool)
    for idx, budget in enumerate(BUDGETS):
        split[idx] = hit[:, :budget].any(axis=1)
    return np.column_stack((split.sum(axis=1), split @ menu.mass[menu.tie]))


def alternative(menu, pos, left, right):
    """Local and global swaps must preserve selected slots and negate only swapped contrasts."""

    def select(first, second):
        return menu.choose(pos, first, BUDGETS[-1], shadow=second)

    chosen = select(left, right)
    diff = chosen.left - chosen.right
    for mask in (((pos * np.int64(2654435761)) >> 15) & 1 != 0, np.ones(len(pos), bool)):
        other = select(np.where(mask, right, left), np.where(mask, left, right))
        require(
            other.refinements == chosen.refinements
            and np.array_equal(chosen.order, other.order)
            and np.array_equal(other.left - other.right, np.where(mask, -diff, diff)),
            "selection changed after paired swap",
        )
    return chosen


def signed_difference(pair, denom, order):
    signed = (pair.left[order] - pair.right[order]) / denom
    return np.array([signed[:b].mean() for b in BUDGETS])


def gaps(values):
    x = np.stack(values)
    return dict(
        owners=len(x),
        mean=x.mean(axis=0).tolist(),
        owner_se=(x.std(axis=0, ddof=1) / np.sqrt(len(x))).tolist(),
        positive=(x > 0).sum(axis=0).tolist(),
    )


def measure(real, shadows, t, groups, pre, post):
    n, k = groups.shape
    owner, positions = incidence.tail.pages(t)
    require(
        len(positions) == len(real) - n and np.array_equal(positions[positions >= 0], t.extra),
        "changed occurrence axis",
    )
    edges = np.searchsorted(owner, np.arange(n + 1))
    coverage, pricing = defaultdict(list), defaultdict(list)
    rank, stats, select, controls = (defaultdict(list) for _ in range(4))
    refinements = []
    setup = process_time()
    selection_cost = 0
    for q, g in enumerate(groups):
        block = slice(edges[q], edges[q + 1])
        valid = positions[block].ravel() >= 0
        pos = positions[block].ravel()[valid]
        head = marks(real[q : q + 1])
        tail = np.ascontiguousarray(marks(real[n:][block])[:, valid])
        allowed = shadows["eligible"][block].ravel()
        require(not np.any(allowed & ~valid), "shadow includes padding")
        keep = allowed[valid]
        plus, minus = (
            np.ascontiguousarray(marks(shadows[name][block])[:, allowed]) for name in ("positive", "negative")
        )
        prefix = [contrast.classes(g, head[:, :j]) for j in (0, 24, 48, 72, 96)]
        prefix.append(contrast.classes(prefix[-1], tail))
        prefix = np.stack(prefix)
        raw = raw_gram(g, head), raw_gram(g, tail)
        policies = dict(
            uniform=np.full(k, 1.0 / k),
            pre=contrast.probability(pre[q]),
            softer=contrast.probability(post[q], temperature=2),
            post=contrast.probability(post[q]),
        )
        for name, p in policies.items():
            menu = contrast.Slate(g, head, p)
            ties = prefix[:, menu.i] == prefix[:, menu.j]
            require(np.array_equal(ties[4], menu.tie), "head mismatch")
            for key, values in rank_mass(menu, ties, p).items():
                coverage[name + "/" + key].append(values)
            pricing[name].append((p.max(), np.sort(p)[-25:].sum(), 1 / (p @ p)))
            rank[name].append(geometry(g, p, raw))
            d, base, full = (ties @ menu.mass)[[0, 4, 5]]
            stats[name].append((d, base, full))
        # Only the post-path T=1 weights drive the acquisition policies below.
        start = process_time()
        policy = menu.choose(pos, tail, k - 1)
        if q:
            selection_cost += process_time() - start
        r = policy.refinements
        split = contrast.classes(menu.prefix, tail[:, policy.order[:r]])
        require(
            len(np.unique(split)) == len(np.unique(prefix[-1]))
            and np.array_equal(split[menu.i] == split[menu.j], ties[-1])
            and r <= len(np.unique(prefix[-1])) - len(np.unique(menu.prefix)),
            "incomplete class refinement",
        )
        refinements.append(r)
        select["priority"].append(refinement(menu, tail, np.arange(tail.shape[1])))
        select["real"].append(refinement(menu, tail, policy.order))
        actual = np.ascontiguousarray(tail[:, keep])
        addr = pos[keep]
        baseline = menu.choose(addr, actual, BUDGETS[-1])
        positive = menu.choose(addr, plus, BUDGETS[-1])
        measured = alternative(menu, addr, actual, plus)
        shifted = alternative(menu, addr, plus, minus)
        select["eligible_real"].append(refinement(menu, actual, baseline.order))
        select["eligible_paired"].append(refinement(menu, actual, measured.order))
        if d > 0 and len(addr):
            for role, pair, one in [("control", shifted, positive), ("real", measured, baseline)]:
                for key, order in (
                    ("priority", np.arange(len(addr))),
                    ("single", one.order),
                    ("paired", pair.order),
                ):
                    controls[role + "/" + key].append(signed_difference(pair, d, order))
        if q in (0, 63):
            print("Profile", q + 1, process_time() - setup, usage.process(), flush=True)
    hist = np.bincount(refinements)
    return dict(
        tied_count_weight={name: np.sum(a, axis=0).tolist() for name, a in coverage.items()},
        owners_base_mass_ge_point01={
            name: sum(bool(b >= 0.01 * d and d > 0) for d, b, _ in a) for name, a in stats.items()
        },
        top1_top25_ess={name: np.mean(a, axis=0).tolist() for name, a in pricing.items()},
        rank_fullrank_eff_fulleff_prefix_tail_new={
            name: np.mean(a, axis=0).tolist() for name, a in rank.items()
        },
        budgets=list(BUDGETS),
        count_weight_split={name: np.sum(a, axis=0).tolist() for name, a in select.items()},
        paired_gap={name: gaps(a) for name, a in controls.items()},
        refinements=hist.tolist(),
        selector_cpu_s_after_first=selection_cost,
        audit_cpu_s=process_time() - setup,
    )


def run(scope):
    proof = binding()
    require(not OUT.exists(), "already issued")
    result = measure(shadow.support(), controls(), *scores())
    counts = result["tied_count_weight"]["post/128"]
    require(
        counts[0][0] == 2912962 and counts[4][0] == 27297 and counts[4][0] - counts[5][0] == 8378,
        "earlier census not reproduced",
    )
    require(binding() == proof, "different source")
    doc = dict(binding=proof, summary=result, process=usage.process(), scope=scope.report())
    with OUT.open("x") as target:
        target.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUT), doc["process"], doc["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
