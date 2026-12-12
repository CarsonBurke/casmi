"""Portable odds allocator. All positions and evidence precede the final reranker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K = 25
ROUTES = ("search", "writer", "inverse")
RANK_NAMES = tuple(f"{r}_{c}" for r in ROUTES for c in ("first", "advantage"))
EXTRA_NAMES = ("search_gap", "inverse_gap", *(f"{a}_at_{b}" for a in ROUTES for b in ROUTES if a != b))


@dataclass(frozen=True)
class Evidence:
    mixed: bool
    ranks: np.ndarray
    extra: np.ndarray
    leaders: tuple[tuple[int, int], ...]
    release: float
    geometric: float

    def design(self):
        return np.concatenate((self.ranks, self.extra))


def before(keys, generated, search, search_rank, writer_rank, inverse):
    """Canonical key arrays. Infinite ranks denote an absent route, including writer-only rows."""
    n = len(keys)
    if (
        not n
        or len(set(keys)) != n
        or any(v.shape != (n,) for v in (generated, search, search_rank, writer_rank, inverse))
        or generated.dtype != bool
        or not np.isfinite(inverse).all()
        or not np.array_equal(np.isfinite(search), np.isfinite(search_rank))
        or not np.all(np.isfinite(search_rank) | np.isfinite(writer_rank))
        or not np.all(search_rank >= 1)
        or not np.all(writer_rank >= 1)
    ):
        raise ValueError("malformed leader inputs")
    if generated.all() or not generated.any():
        return Evidence(False, np.zeros(len(RANK_NAMES)), np.zeros(len(EXTRA_NAMES)), (), 0.0, 0.0)
    inv_order = np.lexsort((keys, -inverse))
    inv_rank = np.empty(n)
    inv_rank[inv_order] = np.arange(1, n + 1)
    methods = (search_rank, writer_rank, inv_rank)
    # The full-slate rank survives the retained support cut. Missingness is
    # represented separately from a low score through the unavailable leader.
    support = [
        np.log(np.where(np.isfinite(r), r, cap)) for r, cap in zip(methods, (50.0, 17.0, n + 1), strict=True)
    ]
    leaders, ranks, liquid = [], [], []
    for r, log_r in zip(methods, support, strict=True):
        pair = []
        for mask in (~generated, generated):
            candidates = np.flatnonzero(mask & np.isfinite(r))
            if not len(candidates):
                pair.append(-1)
            else:
                pair.append(int(candidates[np.lexsort((keys[candidates], r[candidates]))[0]]))
        m, g = pair
        leaders.append((m, g))
        first = float(g >= 0 and (m < 0 or r[g] < r[m]))
        valid = m >= 0 and g >= 0
        gap = float(np.clip(log_r[m] - log_r[g], -3.0, 3.0)) if valid else 0.0
        ranks.extend((first, gap))
        if valid:
            liquid.append(gap)
    diff = []
    for i, raw in ((0, search), (2, inverse)):
        m, g = leaders[i]
        diff.append(np.arcsinh((raw[g] - raw[m]) / 4.0) if min(m, g) >= 0 else 0.0)
    for j, log_r in enumerate(support):
        for i, (m, g) in enumerate(leaders):
            if i != j:
                gap = log_r[m] - log_r[g] if min(m, g) >= 0 else 0.0
                diff.append(np.clip(gap, -3.0, 3.0))
    m, g = leaders[0]
    advantage = np.clip(
        np.log(search_rank[m] if m >= 0 else 50) - np.log(search_rank[g] if g >= 0 else 50), -3.0, 3.0
    )
    # Literal historical rank terms, held fixed before this comparison.
    release = 0.33596653562888035 + 1.0437150522053862 * ranks[0] + 0.539728851761548 * advantage
    return Evidence(
        True, np.array(ranks), np.array(diff), tuple(leaders), float(release), float(np.mean(liquid))
    )


def head_odds(scores, generated):
    """Implicit log odds under the reranker. A single-channel score is never changed."""
    if not np.isfinite(scores).all() or len(scores) != len(generated):
        raise ValueError("invalid recipient logits")
    if not generated.any() or generated.all():
        return 0.0

    def head(x):
        v = np.partition(x, len(x) - K)[-K:] if len(x) > K else x
        return np.logaddexp.reduce(v)

    return float(head(scores[generated]) - head(scores[~generated]))


@dataclass(frozen=True)
class Allocator:
    names: tuple[str, ...]
    coef: tuple[float, ...]

    def odds(self, base, evidence):
        if len(self.coef) != len(self.names) + 2 or evidence.shape != (len(self.names),):
            raise ValueError("coefficient dimension mismatch")
        out = self.coef[0] + self.coef[1] * base + np.asarray(self.coef[2:]) @ evidence
        if not np.isfinite(out):
            raise ValueError("invalid price")
        return float(out)

    def apply(self, scores, generated, evidence):
        base = head_odds(scores, generated)
        if not generated.any() or generated.all():
            return scores.copy()
        return scores + generated * (self.odds(base, evidence) - base)


def fit(base, x, target, names, *, prevalence=None):
    """Training only. Unit ridge centered on the unchanged recipient. Positive temperature."""
    from scipy.optimize import minimize
    from scipy.special import expit

    if x.shape != (len(target), len(names)) or set(np.unique(target)) != {0, 1}:
        raise ValueError("empty training channel or mismatched features")
    design = np.column_stack((np.ones(len(base)), base, x))
    if not np.isfinite(design).all():
        raise ValueError("invalid train evidence")
    initial = np.zeros(design.shape[1])
    initial[1] = 1.0
    weight = np.ones(len(base))
    if prevalence is not None:
        if not 0 < prevalence < 1:
            raise ValueError("invalid prevalence")
        rate = target.mean()
        weight = np.where(target, prevalence / rate, (1 - prevalence) / (1 - rate))

    def fun(beta):
        z = design @ beta
        diff = beta - initial
        loss = weight @ (np.logaddexp(0.0, z) - z * target) + 0.5 * (diff @ diff)
        return loss, design.T @ (weight * (expit(z) - target)) + diff

    result = minimize(
        fun,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (0.0, None)] + [(None, None)] * len(names),
        options={"ftol": 1.0e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"fit failed {result.message}")
    return Allocator(tuple(names), tuple(result.x.tolist()))
