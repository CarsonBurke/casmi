"""Choose one query-observable regime for a family-held, frozen engine ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import polars as pl
from scipy.stats import rankdata

from scripts.frontier_autopsy.ranking import ENGINES, Layout

# Include the frontier grid and the boundary, where an inadmissible or unhelpful head can be dropped.
WEIGHTS = np.unique(np.array(
    [w for w in product(range(5), repeat=4) if sum(w) == 4]
    + [tuple(v / 2 for v in w) for w in product(range(1, 6), repeat=4) if sum(w) == 8],
    dtype=np.float64,
) / 4., axis=0)
# Equal weights get the first deterministic tie-break.
WEIGHTS = WEIGHTS[np.argsort(np.sum((WEIGHTS - .25) ** 2, axis=1), kind="stable")]
MIN_BRANCH = 12
MIN_FAMILIES = 8
PENALTY = 2.
PERM_CAP = .100
RHO_CAP = .25
SCALES = (0., .125, .25, .5, 1.)
REGIMES = ("heavy_550", "sodium_or_chloride", "negative", "no_ce", "low_two_cut", "top_disagree", "high_entropy")


@dataclass(frozen=True)
class Policy:
    global_arm: int
    regime: int = -1
    local_arm: int = -1

    def row_choices(self, flags: np.ndarray) -> np.ndarray:
        if self.regime < 0:
            return np.full(len(flags), self.global_arm, dtype=np.int32)
        return np.where(flags[:, self.regime], self.local_arm, self.global_arm)

    def describe(self) -> dict:
        def weights(i: int) -> dict:
            return dict(zip(ENGINES, WEIGHTS[i].tolist(), strict=True))

        return {
            "global": weights(self.global_arm),
            "regime": None if self.regime < 0 else REGIMES[self.regime],
            "local": None if self.regime < 0 else weights(self.local_arm),
        }


class Slate:
    """One query index and competition-key factorization for the native physical rows."""

    def __init__(self, rows: pl.DataFrame, queries: pl.DataFrame):
        self.rows = rows.sort("qid", "ik14")
        self.queries = queries.sort("qid")
        self.layout = Layout.from_rows(self.rows, self.queries)
        self.q = np.searchsorted(self.queries["qid"].to_numpy(), self.rows["qid"].to_numpy())
        self.key = (
            self.rows.select("qid", pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")).alias("key"))
            .unique().sort("qid", "key")
        )
        self.key_q = np.searchsorted(self.queries["qid"].to_numpy(), self.key["qid"].to_numpy())
        via_rows = self.rows.select(pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14"))).to_series()
        if (len(self.key) != len(self.layout.truth)
                or not np.array_equal(self.key["key"].to_numpy()[self.layout.codes], via_rows.to_numpy())):
            raise ValueError("competition-key identities differ from the exact rank layout")
        self.raw = self.rows.select(ENGINES).to_numpy().astype(np.float64, copy=False)
        present = np.isfinite(self.raw)
        self.present = present @ (1 << np.arange(len(ENGINES), dtype=np.uint16))
        self.center = np.zeros_like(self.raw)
        self.spread = np.zeros((len(self.queries), len(ENGINES)))
        for i, col in enumerate(self.raw.T):
            good = present[:, i]
            q = self.q[good]
            scores = col[good]
            n = np.bincount(q, minlength=len(self.queries))
            sums = np.bincount(q, weights=scores, minlength=len(self.queries))
            centered = scores - sums[q] / n[q]
            self.center[good, i] = centered
            variance = np.bincount(q, weights=centered**2, minlength=len(self.queries))
            self.spread[:, i] = np.sqrt(variance / np.maximum(n, 1))

    def normalize(self, floor: np.ndarray) -> np.ndarray:
        scale = np.maximum(self.spread, floor[None, :])
        divisor = scale[self.q]
        return np.divide(self.center, divisor, out=np.zeros_like(self.center), where=divisor > 0)

    def keyed(self, values: np.ndarray) -> np.ndarray:
        scores = np.full(len(self.key), -np.inf)
        np.maximum.at(scores, self.layout.codes, np.where(np.isfinite(values), values, -np.inf))
        return scores


def gates(slate: Slate) -> np.ndarray:
    """Read acquisition physics and agreement of the same two unquarantined engines."""
    n = len(slate.queries)
    tops = np.full((n, 2), -1, dtype=np.int64)
    entropy = np.full((n, 2), np.nan)
    bounds = np.searchsorted(slate.key_q, np.arange(n + 1))
    for j, head in enumerate(("e2e", "forward")):
        x = slate.keyed(slate.raw[:, ENGINES.index(head)])
        for q, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            loc = lo + np.flatnonzero(np.isfinite(x[lo:hi]))
            if len(loc) < 2:
                continue
            scores = x[loc]
            tops[q, j] = loc[int(scores.argmax())]
            spread = scores.std()
            logits = (scores - scores.max()) / spread if spread > 0 else np.zeros_like(scores)
            p = np.exp(logits)
            p /= p.sum()
            entropy[q, j] = -np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(len(loc))
    q = slate.queries
    base = q.select(
        pl.col("physical_neutral_mass") >= 550.,
        pl.col("has_na") | pl.col("has_cl"),
        pl.col("has_negative"),
        ~pl.col("ce_present"),
        pl.col("max_two_cut_hit") < .80,
    ).fill_null(False).to_numpy()
    return np.column_stack((
        base, (tops[:, 0] >= 0) & (tops[:, 1] >= 0) & (tops[:, 0] != tops[:, 1]),
        np.mean(entropy, axis=1) > .85,
    ))


def spread_floor(slate: Slate, train: np.ndarray) -> np.ndarray:
    return np.array([
        np.median(x[train & (x > 0)]) if np.any(train & (x > 0)) else 0.
        for x in slate.spread.T
    ])


def row_scores(slate: Slate, scaled: np.ndarray, arms: np.ndarray) -> np.ndarray:
    """Apply fit weights with neutral missing-head contributions and explicit abstention."""
    by_row = arms[slate.q]
    scores = np.full(len(by_row), np.nan)
    engine_bits = 1 << np.arange(len(ENGINES), dtype=np.uint16)
    for i in np.unique(by_row):
        weight = WEIGHTS[i]
        use = (by_row == i) & ((slate.present & ((weight > 0) @ engine_bits)) != 0)
        scores[use] = np.einsum("ij,j->i", scaled[use], weight)
    return scores


def grid_reads(slate: Slate, z: np.ndarray, *, need_keyed: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    rr = np.empty((len(WEIGHTS), len(slate.queries)))
    keyed = np.empty((len(WEIGHTS), len(slate.key))) if need_keyed else None
    engine_bits = 1 << np.arange(len(ENGINES), dtype=np.uint16)
    buffer = np.empty(len(z))
    for i, weight in enumerate(WEIGHTS):
        # Avoid materializing the [candidate, engine] weights on every fixed grid arm.
        np.einsum("ij,j->i", z, weight, out=buffer)
        active = (slate.present & ((weight > 0) @ engine_bits)) != 0
        buffer[~active] = np.nan
        rr[i] = slate.layout.rr(buffer)
        if keyed is not None:
            keyed[i] = slate.keyed(buffer)
    return rr, keyed


def _rank_groups(values: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    masks = np.isfinite(values)
    _, assignment = np.unique(np.packbits(masks, axis=1), axis=0, return_inverse=True)
    return [(ix, masks[ix[0]]) for group in np.unique(assignment) if len(ix := np.flatnonzero(assignment == group))]


def _rank_unit(x: np.ndarray) -> np.ndarray:
    ranks = rankdata(x, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(ranks, axis=1)
    return np.divide(ranks, norm[:, None], out=np.full_like(ranks, np.nan), where=norm[:, None] > 0)


def rho_grid(right: Slate, swap: Slate, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Exact finite-key Spearman for any pair of weight arms in one query."""
    common = right.key.with_row_index("a").join(swap.key.with_row_index("b"), on=["qid", "key"], validate="1:1")
    common = common.sort("qid", "key")
    out = np.full((len(r), len(s), len(right.queries)), np.nan)
    qids = right.queries["qid"].to_numpy()
    for part in common.partition_by("qid"):
        q = np.searchsorted(qids, part["qid"][0])
        a, b = r[:, part["a"].to_numpy()], s[:, part["b"].to_numpy()]
        for ii, u in _rank_groups(a):
            for jj, v in _rank_groups(b):
                both = u & v
                if both.sum() >= 2:
                    ranks_a = _rank_unit(a[np.ix_(ii, both)])
                    ranks_b = _rank_unit(b[np.ix_(jj, both)])
                    out[:, :, q][np.ix_(ii, jj)] = ranks_a @ ranks_b.T
    return out


def physical_train_mask(right: pl.DataFrame, swap: pl.DataFrame, hold: np.ndarray) -> np.ndarray:
    """Veto train rows whose right or swap acquisition reads any outer held physical scan."""
    scans = [set(a) | set(b) for a, b in zip(right["spectra"], swap["spectra"], strict=True)]
    held = set.union(set(), *(s for s, yes in zip(scans, hold, strict=True) if yes))
    return np.array([not yes and not held.intersection(s) for yes, s in zip(hold, scans, strict=True)])


@dataclass(frozen=True)
class SwapGuard:
    rr: np.ndarray
    rho: np.ndarray
    swap_flags: np.ndarray

    def read(self, right: np.ndarray, swap: np.ndarray, take: np.ndarray) -> dict:
        q = np.flatnonzero(take)
        rr = float(self.rr[swap[q], q].mean())
        rho = self.rho[right[q], swap[q], q]
        finite = np.isfinite(rho)
        median = float(np.median(rho[finite])) if finite.any() else None
        return {"perm_mrr": rr, "rho": median, "rho_queries": int(finite.sum()),
                "passes": rr <= PERM_CAP and median is not None and median <= RHO_CAP}


def fit(
    rr: np.ndarray, flags: np.ndarray, families: np.ndarray, train: np.ndarray, guard: SwapGuard | None,
) -> tuple[Policy, Policy, dict]:
    """Select both policies entirely on the eligible training family cells."""
    if not train.any():
        raise ValueError("family outer fold has no physically disjoint training rows")
    total = rr[:, train].sum(axis=1)
    train_order = np.argsort(-total, kind="stable")

    def guard_read(policy: Policy) -> dict:
        if guard is None:
            return {"passes": True}
        return guard.read(policy.row_choices(flags), policy.row_choices(guard.swap_flags), train)

    options = [Policy(int(i)) for i in train_order]
    globals_and_guards = [(p, guard_read(p)) for p in options]
    feasible = [(p, info) for p, info in globals_and_guards if info["passes"]]
    if feasible:
        global_policy, global_gate = feasible[0]
    else:
        global_policy, global_gate = min(globals_and_guards, key=lambda p: p[1]["perm_mrr"])
    base = global_policy.global_arm
    best = global_policy
    best_gain = 0.
    penalty = PENALTY * .5 * np.sum(np.abs(WEIGHTS - WEIGHTS[base]), axis=1)
    for regime, flag in enumerate(flags.T):
        a, b = train & flag, train & ~flag
        if min(int(a.sum()), int(b.sum())) < MIN_BRANCH:
            continue
        if min(len(np.unique(families[a])), len(np.unique(families[b]))) < MIN_FAMILIES:
            continue
        gain = rr[:, a].sum(axis=1) - rr[base, a].sum() - penalty
        order = np.argsort(-gain, kind="stable")
        for i in order:
            if gain[i] <= best_gain + 1.e-12:
                break
            proposal = Policy(base, regime, int(i))
            if guard_read(proposal)["passes"]:
                best, best_gain = proposal, float(gain[i])
                break
    return global_policy, best, {
        "global_feasible": len(feasible), "global_guard": global_gate, "regime_guard": guard_read(best),
        "penalized_rr_sum_gain": best_gain, "training_queries": int(train.sum()),
    }
