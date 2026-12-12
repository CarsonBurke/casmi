"""A low-capacity, convex stage-2 combiner on a frozen shortlist: can about a thousand parameters replace the bag?

Stage 2 is an 8-fit LightGBM lambdarank bag over about 140 hand-built features, trained on about 2,750
simulated queries; single fits spread by SD .003–.01, so component effects under about .01 cannot be read
in one fit. An earlier linear conditional logit on 25 raw features recovered all but .015 of the GBM
(ABLATIONS "Stage-2 combiner", 2026-10-04): what it lacked was the query-relative, rank-based and
formula-group reads, plus nonlinearity.

This model keeps the per-query softmax and adds exactly those, while staying linear in its parameters:

    s(row) = sum_j f_j(x_j(row)) + sum_b w_b * b(row)

Each continuous feature x_j (an evidence score read within its query: z-score, gap to the formula's best,
descending rank fraction; or a database prior) gets a piecewise-linear function f_j on a fixed knot grid; b are
binary flags and one-hot kinds. The weighted per-query log-likelihood of the true rows is then convex in the
parameters (a log-sum-exp of linear functions), so the optimum is unique: no seeds, no bags, no refit variance.
Penalties: second differences of each f_j (smoothness) and an L2 ridge. Each f_j is parametrised by its slope
and its second differences (`RAMPS`), not by its knot values: a constant shift of f_j cancels in the softmax, and
with knot values that null direction plus a heavy smoothness penalty left L-BFGS ill-conditioned (no convergence
in 3000 iterations at smooth 3). In this basis the smoothness penalty is a plain ridge on the curvature terms.

Objective and readout follow the headline exactly: query weights `wh` (np/pub, obscurity 1), expected-tie
MRR@25, and 0.22 of each query's RR with its truths' NP annotations cleared (`casmi.rank.as_non_np`); the loss
mixes the as-is and cleared lists at the same 0.78/0.22. Clearing touches only truth rows' own columns, none of
which enters a query-relative feature here (asserted), so the cleared list is the as-is list with the truth rows
re-featurised. Folds are the stage-2 query folds of the A3 bag (`fold_map.parquet`), so the comparison with
A3's out-of-fold `rank_score` is paired on identical queries and rows. Rows outside the shortlist rank below it
in A3 too, so RR over the shortlist is the full-list RR.

    uv run python -m casmi.studies.poe [--out DIR] [--drop PREFIX ...] [--only SCORE ...] [--extra TABLE ...] [--smooth S ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange
from scipy.optimize import minimize

from casmi.eval.report import NON_NP_SHARE
from casmi.metric import expected_rr
from casmi.rank import NP_DB, as_non_np

ROOT = Path(__file__).resolve().parents[4]
GATE = ROOT / "data/tmp/repair_top_20261025/gate"
SHORT = GATE / "a3_short.parquet"
FOLDS = GATE / "fold_map.parquet"
QUERIES = ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet"

# Evidence scores, each read three ways within its query.
EVIDENCE = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max",
            "fwd_ll", "fwd_explained", "fwd_readout",
            "lib_sim_max", "lib_sim_mean", "lib_frag_max",
            "ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1",
            "env_ratio", "env_np", "env_np_min"]
# Database priors and provenance, read as they are (log counts where they are counts).
LOG_COUNTS = ["pc_n_cids", "pc_literature", "pc_patents", "pc_synonyms", "coconut_organisms", "coconut_collections",
              "lotus_organisms", "seed_organisms", "seed_literature", "n_routes", "guided_seed_literature",
              "guided_routes", "lib_n", "env_seen"]
PLAIN = ["np_likeness", "seed_np_likeness", "guided_sim"]
FLAGS = ["in_pubchem", "in_coconut", "in_lotus", "in_library", "generated", "guided"]
# Curated-database memberships (host-allowed since October 17), read as flags when an --extra table supplies them.
EXT_FLAGS = ["in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"]
KINDS = ["edit_kind", "guided_kind"]
CLIP = 5.0
# Membership columns of a database candidate; every other row was only generated.
DB_FLAGS = ["in_pubchem", "in_coconut", "in_lotus"]
# Mass error in ppm clipped to the retrieval scale: rows hundreds of ppm off otherwise set the standardising SD.
PPM_CLIP = 20.0
# The LB calibration's class mix over reachable test mass (ABLATIONS "LB calibration refit with W0 and W1").
LB_MIX = {"C1": 0.20, "C2": 0.61, "C3": 0.19}
KNOTS = 17          # on [-CLIP, CLIP] after standardisation with training statistics: spacing 0.625 SD
# Knot values of f_j from its coordinates u: column 0 a centred unit-range slope, column m the ramp max(0, k - m)
# whose second difference is 1 at knot m (m = 1 .. KNOTS - 2).
_k = np.arange(KNOTS, dtype=np.float64)
RAMPS = np.column_stack([(_k - (KNOTS - 1) / 2) / ((KNOTS - 1) / 2)]
                        + [np.maximum(0.0, _k - m) for m in range(1, KNOTS - 1)])


def finite(x: pl.Expr) -> pl.Expr:
    return pl.when(x.is_finite()).then(x)


def features(t: pl.DataFrame, evidence: list[str], dbgap: list[str] = (), absolute: list[str] = ()) -> pl.DataFrame:
    """Continuous features (nulls kept) and flags for each row of `t` (sorted by qid).

    `dbgap` evidence is also read as `<e>.dbgap`: a generated-only row's value minus the query's best database
    candidate's, in query SDs (null on database rows). A database-membership intercept alone can only trade C2
    against C3 (ABLATIONS November 8); this lets a generated row win only by out-explaining every known structure.

    `absolute` evidence (calibrated scales such as spectral similarities) is also read on its own scale: `<e>.raw`
    and `<e>.top`, the shortfall from the query's best. Query-relative reads cannot tell a near-exact match from
    the best of weak ones."""
    q, f = ["qid"], ["qid", "formula"]
    ex = []
    # Membership comes from `_db` when the caller fixed it on the as-is table: clearing a truth's NP annotations
    # must not move the other rows' gaps (serving reads the as-is flags, as here without `_db`).
    db = pl.col("_db") if "_db" in t.columns else pl.any_horizontal([pl.col(c).fill_null(False) for c in DB_FLAGS])
    for e in dbgap:
        x = pl.col(e).cast(pl.Float64)
        gap = (x - pl.when(db).then(x).max().over(q)) / x.std().over(q)
        ex.append(pl.when(~db).then(finite(gap)).alias(f"{e}.dbgap"))
    for e in absolute:
        x = pl.col(e).cast(pl.Float64)
        ex += [finite(x).alias(f"{e}.raw"), finite(x - x.max().over(q)).alias(f"{e}.top")]
    for e in evidence:
        x = pl.col(e).cast(pl.Float64)
        sd = x.std().over(q)
        # A query whose values are all equal has sd 0 but may differ from its mean by rounding: z is then
        # +-inf, which is missing information like the 0/0 NaN, not an extreme.
        ex += [finite((x - x.mean().over(q)) / sd).alias(f"{e}.z"),
               finite((x - x.max().over(f)) / sd).alias(f"{e}.fgap"),
               (x.rank("average", descending=True).over(q) / x.count().over(q)).alias(f"{e}.pct"),
               x.is_null().alias(f"{e}.missing")]
    ex += [pl.col(c).cast(pl.Float64).log1p().alias(f"{c}.log") for c in LOG_COUNTS]
    ex += [pl.col(c).cast(pl.Float64).alias(c) for c in PLAIN]
    ppm = (pl.col("mono") - pl.col("query_mass")) / pl.col("query_mass") * 1e6
    dppm = ppm.clip(-PPM_CLIP, PPM_CLIP)
    ex += [ppm.alias("ppm"), ppm.abs().alias("abs_ppm"), dppm.alias("dppm"), dppm.abs().alias("abs_dppm"),
           (pl.len().over(f) / pl.len().over(q)).alias("formula_share"),
           pl.col("pc_literature").cast(pl.Float64).log1p().sum().over(f).alias("formula_literature.log")]
    ex += [pl.col(c).fill_null(False).cast(pl.Boolean).alias(c) for c in FLAGS + [c for c in EXT_FLAGS if c in t.columns]]
    for k in KINDS:
        for v in sorted(x for x in t[k].unique().to_list() if x is not None):
            ex.append((pl.col(k) == v).fill_null(False).alias(f"{k}={v}"))
    return t.select("qid", "is_true", *ex)


# ---------------------------------------------------------------- hat-basis kernels
@njit(parallel=True, cache=True)
def score_rows(theta, idx, frac, flags, rows, flag_off):
    """s[i] = sum_j hat interpolation of theta at (idx, frac)[rows[i], j] + flags[rows[i]] . theta[flag_off:]."""
    n, F = len(rows), idx.shape[1]
    B = flags.shape[1]
    s = np.empty(n)
    for i in prange(n):
        r = rows[i]
        acc = 0.0
        for j in range(F):
            k, f = idx[r, j], frac[r, j]
            acc += theta[k] * (1.0 - f) + theta[k + 1] * f
        for b in range(B):
            if flags[r, b]:
                acc += theta[flag_off + b]
        s[i] = acc
    return s


GTOL = 1e-7  # gradient tolerance of `Combiner.fit`: its optimum is reached when max |grad| is within it
GRAD_BLOCK = 1 << 14  # rows per partial sum of `grad_rows`: fixed, so the sum's order is the thread count's no more


def grad_rows(g, idx, frac, flags, rows, flag_off, n_params):
    """The transpose of `score_rows`: d loss / d theta from d loss / d s. Partial sums over fixed blocks of rows,
    added in block order (numpy, outside the parallel kernel): the same bits whatever the thread count."""
    return _grad_parts(g, idx, frac, flags, rows, flag_off, n_params, GRAD_BLOCK).sum(0)


@njit(parallel=True, cache=True)
def _grad_parts(g, idx, frac, flags, rows, flag_off, n_params, block):
    n, F = len(rows), idx.shape[1]
    B = flags.shape[1]
    T = (n + block - 1) // block
    part = np.zeros((T, n_params))
    chunk = block
    for t in prange(T):
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            r, gi = rows[i], g[i]
            if gi == 0.0:
                continue
            for j in range(F):
                k, f = idx[r, j], frac[r, j]
                part[t, k] += gi * (1.0 - f)
                part[t, k + 1] += gi * f
            for b in range(B):
                if flags[r, b]:
                    part[t, flag_off + b] += gi
    return part


def list_nll(s, start, true, w, g):
    """sum_q w_q (−log P(true | list q)) over the flat lists start[q]:start[q+1] of `s`; d/ds written to g.
    Queries without a truth row (or with zero weight) contribute nothing. The per-query losses are summed by numpy,
    outside the parallel kernel, whose own `sum` reduces in an order that varies from call to call."""
    return _list_nll(s, start, true, w, g).sum()


@njit(parallel=True, cache=True)
def _list_nll(s, start, true, w, g):
    Q = len(start) - 1
    loss = np.zeros(Q)
    for q in prange(Q):
        a, b = start[q], start[q + 1]
        m, mt = -np.inf, -np.inf
        for i in range(a, b):
            m = max(m, s[i])
            if true[i]:
                mt = max(mt, s[i])
        if mt == -np.inf or w[q] == 0.0:
            g[a:b] = 0.0
            continue
        z, zt = 0.0, 0.0
        for i in range(a, b):
            z += np.exp(s[i] - m)
            if true[i]:
                zt += np.exp(s[i] - mt)
        lse, lse_t = m + np.log(z), mt + np.log(zt)
        loss[q] = w[q] * (lse - lse_t)
        for i in range(a, b):
            p = np.exp(s[i] - lse)
            if true[i]:
                p -= np.exp(s[i] - lse_t)
            g[i] = w[q] * p
    return loss


def list_rank_loss(s, start, true, w, tau, kind, g):
    """`_list_rank_loss`, its per-query losses summed by numpy (see `list_nll`)."""
    return _list_rank_loss(s, start, true, w, tau, kind, g).sum()


@njit(parallel=True, cache=True)
def _list_rank_loss(s, start, true, w, tau, kind, g):
    """sum_q w_q f(r_q), r_q = 1 + sum over non-truth rows of sigmoid((s_i - s_t) / tau) the smooth rank of the
    query's best truth row t; f = log r (kind 0) or 1 - 1/r (kind 1, smooth RR). d/ds written to g.

    Unlike the list softmax, a rival far above the truth saturates, so a list whose truth cannot reach the top 25
    (worth nothing to MRR@25) adds a bounded loss and little gradient."""
    Q = len(start) - 1
    loss = np.zeros(Q)
    for q in prange(Q):
        a, b = start[q], start[q + 1]
        t, st = -1, -np.inf
        for i in range(a, b):
            g[i] = 0.0
            if true[i] and s[i] > st:
                t, st = i, s[i]
        if t < 0 or w[q] == 0.0:
            continue
        r = 1.0
        for i in range(a, b):
            if not true[i]:
                r += 1.0 / (1.0 + np.exp(-(s[i] - st) / tau))
        if kind == 0:
            loss[q], df = w[q] * np.log(r), w[q] / r
        else:
            loss[q], df = w[q] * (1.0 - 1.0 / r), w[q] / (r * r)
        acc = 0.0
        for i in range(a, b):
            if not true[i]:
                p = 1.0 / (1.0 + np.exp(-(s[i] - st) / tau))
                d = df * p * (1.0 - p) / tau
                g[i] = d
                acc += d
        g[t] = -acc
    return loss


@njit(parallel=True, cache=True)
def list_hvp(s, z, start, true, w, c):
    """Row coefficients c of the Hessian-vector product of `list_nll` at scores s along score direction z:
    c_i = w (p_i (z_i − E_p z) − pt_i (z_i − E_pt z)), p the list softmax and pt its restriction to the truths."""
    Q = len(start) - 1
    for q in prange(Q):
        a, b = start[q], start[q + 1]
        m, mt = -np.inf, -np.inf
        for i in range(a, b):
            m = max(m, s[i])
            if true[i]:
                mt = max(mt, s[i])
        if mt == -np.inf or w[q] == 0.0:
            c[a:b] = 0.0
            continue
        z0, zt0, ez, ezt = 0.0, 0.0, 0.0, 0.0
        for i in range(a, b):
            e = np.exp(s[i] - m)
            z0 += e
            ez += e * z[i]
            if true[i]:
                et = np.exp(s[i] - mt)
                zt0 += et
                ezt += et * z[i]
        ez, ezt = ez / z0, ezt / zt0
        for i in range(a, b):
            v = np.exp(s[i] - m) / z0 * (z[i] - ez)
            if true[i]:
                v -= np.exp(s[i] - mt) / zt0 * (z[i] - ezt)
            c[i] = w[q] * v


class Design:
    """One table's features as hat-basis coordinates: idx (flat index into theta of the lower knot), frac."""

    def __init__(self, feats: pl.DataFrame, cont: list[str], flags: list[str], stats: dict[str, tuple[float, float]]):
        n = feats.height
        self.idx = np.empty((n, len(cont)), np.int32)
        self.frac = np.empty((n, len(cont)), np.float32)
        for j, c in enumerate(cont):
            m, s = stats[c]
            x = feats[c].cast(pl.Float64).fill_nan(None).fill_null(m).to_numpy()
            u = (np.clip((x - m) / s, -CLIP, CLIP) + CLIP) / (2 * CLIP) * (KNOTS - 1)
            lo = np.minimum(np.floor(u), KNOTS - 2)
            self.idx[:, j] = j * KNOTS + lo.astype(np.int32)
            self.frac[:, j] = u - lo
        self.flags = feats.select(flags).to_numpy().astype(np.uint8)
        self.flag_off = len(cont) * KNOTS
        self.n_params = self.flag_off + len(flags)


class Lists:
    """The queries `qsel` as padded softmax lists: positions of rows and of truth rows."""

    def __init__(self, qid: np.ndarray, true: np.ndarray, qsel: np.ndarray):
        keep = np.isin(qid, qsel)
        self.rows = np.flatnonzero(keep)
        q = qid[self.rows]
        self.qids, start, counts = np.unique(q, return_index=True, return_counts=True)
        self.qi = np.repeat(np.arange(len(self.qids)), counts)
        self.pos = np.arange(len(q)) - np.repeat(start, counts)
        self.shape = (len(self.qids), int(counts.max()))
        self.true = np.zeros(self.shape, bool)
        self.true[self.qi, self.pos] = true[self.rows]
        self.mask = np.zeros(self.shape, bool)
        self.mask[self.qi, self.pos] = True
        self.found = self.true.any(1)
        t = true[self.rows]
        self.true_rows, self.true_qi, self.true_pos = self.rows[t], self.qi[t], self.pos[t]
        # The same lists flat (rows are sorted by query): offsets, truth mask, positions of the truth rows.
        self.start = np.concatenate([[0], np.cumsum(counts)])
        self.flat_true = t
        self.true_flat = np.flatnonzero(t)

    def pad(self, s: np.ndarray) -> np.ndarray:
        S = np.full(self.shape, -np.inf)
        S[self.qi, self.pos] = s
        return S


def expected_tie_rr(S: np.ndarray, L: Lists) -> np.ndarray:
    best = np.where(L.true, S, -np.inf).max(1)[:, None]
    neg = L.mask & ~L.true
    out = expected_rr(((best < S) & neg).sum(1), ((best == S) & neg).sum(1))
    out[~L.found] = 0.0
    return out


class Combiner:
    """`share[q]` is query q's cleared-list share (`NON_NP_SHARE`, or 0 where clearing is not applied), indexed
    by position in the sorted query ids `qids`; without them every query uses `NON_NP_SHARE`."""

    def __init__(self, asis: Design, cleared: Design, smooth: float, ridge: float, n_cont: int,
                 qids: np.ndarray | None = None, share: np.ndarray | None = None,
                 readout_share: np.ndarray | None = None, rank_loss: str | None = None, tau: float = 1.0):
        self.a, self.c, self.smooth, self.ridge, self.F = asis, cleared, smooth, ridge, n_cont
        self.qids, self.share = qids, share
        self.readout_share = share if readout_share is None else readout_share
        # Optional rank objective, fitted from the convex list-softmax optimum (it is not convex).
        self.rank_loss, self.tau = rank_loss, tau
        self.n_coef = n_cont * (KNOTS - 1) + (asis.n_params - n_cont * KNOTS)
        self._hvp_cache: tuple[Lists, np.ndarray, np.ndarray, np.ndarray] | None = None

    def theta(self, u: np.ndarray) -> np.ndarray:
        """Knot values and flag weights from the coordinates u (slopes, curvatures, flag weights)."""
        F = self.F * (KNOTS - 1)
        return np.concatenate([(u[:F].reshape(self.F, KNOTS - 1) @ RAMPS.T).ravel(), u[F:]])

    def cleared_share(self, L: Lists) -> np.ndarray | float:
        return NON_NP_SHARE if self.share is None else self.share[np.searchsorted(self.qids, L.qids)]

    def scores(self, theta: np.ndarray, L: Lists) -> tuple[np.ndarray, np.ndarray]:
        """Padded (as-is, cleared) score matrices for the lists L."""
        a, c = self.a, self.c
        S = L.pad(score_rows(theta, a.idx, a.frac, a.flags, L.rows, a.flag_off))
        Sc = S.copy()
        Sc[L.true_qi, L.true_pos] = score_rows(theta, c.idx, c.frac, c.flags, L.true_rows, c.flag_off)
        return S, Sc

    def objective(self, u: np.ndarray, L: Lists, w: np.ndarray) -> tuple[float, np.ndarray]:
        a, c = self.a, self.c
        theta = self.theta(u)
        s = score_rows(theta, a.idx, a.frac, a.flags, L.rows, a.flag_off)
        sc = s.copy()
        sc[L.true_flat] = score_rows(theta, c.idx, c.frac, c.flags, L.true_rows, c.flag_off)
        ga, gc = np.empty_like(s), np.empty_like(s)
        cs = self.cleared_share(L)
        la = list_nll(s, L.start, L.flat_true, (1 - cs) * w, ga)
        lc = list_nll(sc, L.start, L.flat_true, cs * w, gc)
        # Non-truth rows are shared by both lists; truth rows of the cleared list are the cleared design's.
        grad = grad_rows(ga + np.where(L.flat_true, 0.0, gc), a.idx, a.frac, a.flags, L.rows, a.flag_off, a.n_params)
        grad += grad_rows(gc[L.true_flat], c.idx, c.frac, c.flags, L.true_rows, c.flag_off, c.n_params)
        norm = w.sum()
        loss = (la + lc) / norm
        F, Kc = self.F, KNOTS - 1
        gu = self.to_u(grad) / norm
        curv = np.zeros_like(u)
        curv[: F * Kc].reshape(F, Kc)[:, 1:] = u[: F * Kc].reshape(F, Kc)[:, 1:]
        loss += self.smooth * float(curv @ curv) + self.ridge * float(u @ u)
        gu += 2 * self.smooth * curv + 2 * self.ridge * u
        return loss, gu

    def to_u(self, g_theta: np.ndarray) -> np.ndarray:
        """The transpose of `theta`: a knot-value gradient as a coordinate gradient."""
        F = self.F
        return np.concatenate([(g_theta[: F * KNOTS].reshape(F, KNOTS) @ RAMPS).ravel(), g_theta[F * KNOTS:]])

    def hessp(self, u: np.ndarray, v: np.ndarray, L: Lists, w: np.ndarray) -> np.ndarray:
        """Exact Hessian of `objective` at u times v (scores are linear in u, so H = J^T H_s J + penalties)."""
        a, c = self.a, self.c
        # Krylov products vary v repeatedly at the same u. Keep the original
        # score arithmetic, and copy u because the optimizer may reuse its array.
        cached = self._hvp_cache
        if cached is None or cached[0] is not L or not np.array_equal(cached[1], u):
            theta = self.theta(u)
            s = score_rows(theta, a.idx, a.frac, a.flags, L.rows, a.flag_off)
            sc = s.copy()
            sc[L.true_flat] = score_rows(theta, c.idx, c.frac, c.flags, L.true_rows, c.flag_off)
            cached = (L, u.copy(), s, sc)
            self._hvp_cache = cached
        _, _, s, sc = cached
        dv = self.theta(v)
        z = score_rows(dv, a.idx, a.frac, a.flags, L.rows, a.flag_off)
        zc = z.copy()
        zc[L.true_flat] = score_rows(dv, c.idx, c.frac, c.flags, L.true_rows, c.flag_off)
        ca, cc = np.empty_like(s), np.empty_like(s)
        cs = self.cleared_share(L)
        list_hvp(s, z, L.start, L.flat_true, (1 - cs) * w, ca)
        list_hvp(sc, zc, L.start, L.flat_true, cs * w, cc)
        h = grad_rows(ca + np.where(L.flat_true, 0.0, cc), a.idx, a.frac, a.flags, L.rows, a.flag_off, a.n_params)
        h += grad_rows(cc[L.true_flat], c.idx, c.frac, c.flags, L.true_rows, c.flag_off, c.n_params)
        F, Kc = self.F, KNOTS - 1
        curv = np.zeros_like(v)
        curv[: F * Kc].reshape(F, Kc)[:, 1:] = v[: F * Kc].reshape(F, Kc)[:, 1:]
        return self.to_u(h) / w.sum() + 2 * self.smooth * curv + 2 * self.ridge * v

    def fit(self, L: Lists, w: np.ndarray, u0: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Coordinates of the unique optimum by trust-region Newton (Krylov) on the exact Hessian; `u0` (e.g. the
        neighbouring penalty's optimum) only changes the path. Converged: the gradient is within `GTOL`, whether or
        not the optimizer said so (at the float floor trust-krylov can stop on "a bad approximation" after reaching
        it, and which happens turns on the last bits of the sums)."""
        self._hvp_cache = None
        x0 = np.zeros(self.n_coef) if u0 is None else u0
        r = minimize(self.objective, x0, args=(L, w), jac=True, hessp=self.hessp, method="trust-krylov",
                     options={"maxiter": 200, "gtol": GTOL})
        if self.rank_loss is not None:
            r = minimize(self.rank_objective, r.x, args=(L, w), jac=True, method="L-BFGS-B",
                         options={"maxiter": 500, "gtol": GTOL})
        grad_max = float(np.abs(r.jac).max())
        return r.x, {"loss": float(r.fun), "iters": int(r.nit), "converged": bool(r.success) or grad_max <= GTOL,
                     "message": str(r.message), "grad_max": grad_max}

    def rank_objective(self, u: np.ndarray, L: Lists, w: np.ndarray) -> tuple[float, np.ndarray]:
        """`objective` with the list softmax replaced by `list_rank_loss` (same penalties and normalisation)."""
        a, c = self.a, self.c
        theta = self.theta(u)
        s = score_rows(theta, a.idx, a.frac, a.flags, L.rows, a.flag_off)
        sc = s.copy()
        sc[L.true_flat] = score_rows(theta, c.idx, c.frac, c.flags, L.true_rows, c.flag_off)
        ga, gc = np.empty_like(s), np.empty_like(s)
        cs = self.cleared_share(L)
        kind = {"logrank": 0, "rr": 1}[self.rank_loss]
        la = list_rank_loss(s, L.start, L.flat_true, (1 - cs) * w, self.tau, kind, ga)
        lc = list_rank_loss(sc, L.start, L.flat_true, cs * w, self.tau, kind, gc)
        grad = grad_rows(ga + np.where(L.flat_true, 0.0, gc), a.idx, a.frac, a.flags, L.rows, a.flag_off, a.n_params)
        grad += grad_rows(gc[L.true_flat], c.idx, c.frac, c.flags, L.true_rows, c.flag_off, c.n_params)
        norm = w.sum()
        F, Kc = self.F, KNOTS - 1
        curv = np.zeros_like(u)
        curv[: F * Kc].reshape(F, Kc)[:, 1:] = u[: F * Kc].reshape(F, Kc)[:, 1:]
        loss = (la + lc) / norm + self.smooth * float(curv @ curv) + self.ridge * float(u @ u)
        return loss, self.to_u(grad) / norm + 2 * self.smooth * curv + 2 * self.ridge * u

    def rr(self, u: np.ndarray, L: Lists) -> np.ndarray:
        S, Sc = self.scores(self.theta(u), L)
        cs = (NON_NP_SHARE if self.readout_share is None
              else self.readout_share[np.searchsorted(self.qids, L.qids)])
        return (1 - cs) * expected_tie_rr(S, L) + cs * expected_tie_rr(Sc, L)


def a3_rr(t: pl.DataFrame, L: Lists, share: np.ndarray | float = NON_NP_SHARE) -> np.ndarray:
    """A3's own expected-tie RR on the same lists (its out-of-fold bag scores), with per-query cleared share."""
    a = L.pad(t["rank_score"].to_numpy()[L.rows])
    c = L.pad(t["rank_score_non_np"].to_numpy()[L.rows])
    return (1 - share) * expected_tie_rr(a, L) + share * expected_tie_rr(c, L)


def lb_mix(q: pl.DataFrame) -> pl.DataFrame:
    """`q` with `wh` rescaled so the classes carry the LB calibration's reachable mix (`LB_MIX`), pools kept
    in their headline proportions within each class."""
    share = pl.col("wh").sum().over("cls") / pl.col("wh").sum()
    target = pl.col("cls").replace_strict(LB_MIX, return_dtype=pl.Float64)
    return q.with_columns(wh=(pl.col("wh") * target / share).fill_nan(0.0))


def readout(q: pl.DataFrame, rr: np.ndarray, ref: np.ndarray, nboot: int = 4000, lb: bool = True) -> dict:
    """Headline (sum of wh x RR), paired difference to `ref` with a (pool, cls)-stratified bootstrap, per cell
    and per novelty bin; and, under `lb_mix`, the same headline, difference and interval."""
    wh = q["wh"].to_numpy()
    d = rr - ref
    rng = np.random.default_rng(0)
    cells = (q["pool"] + "/" + q["cls"]).to_numpy()
    boots = np.zeros(nboot)
    for c in np.unique(cells):
        i = np.flatnonzero((cells == c) & (wh > 0))
        if len(i):
            draw = i[rng.integers(0, len(i), (nboot, len(i)))]
            boots += (wh[draw] * d[draw]).sum(1) / wh[draw].sum(1) * wh[i].sum()

    def by(col: pl.Expr) -> dict:
        g = q.with_columns(rr=rr, ref=ref, key=col).filter(pl.col("wh") > 0).group_by("key").agg(
            mass=pl.col("wh").sum(), arm=(pl.col("wh") * pl.col("rr")).sum() / pl.col("wh").sum(),
            ref=(pl.col("wh") * pl.col("ref")).sum() / pl.col("wh").sum())
        return {k: {"mass": m, "arm": a, "ref": r, "delta": a - r} for k, m, a, r in g.sort("key").iter_rows()}

    return {"headline": float(wh @ rr), "ref_headline": float(wh @ ref), "delta": float(wh @ d),
            "delta_ci90": [float(x) for x in np.quantile(boots, [0.05, 0.95])], "p_gt0": float((boots > 0).mean()),
            "cells": by(pl.col("pool") + "/" + pl.col("cls")), "novelty": by(pl.col("nbin")),
            "changed_queries": int((np.abs(d) > 1e-12).sum())} | (
        {"lb_mix": {k: v for k, v in readout(lb_mix(q), rr, ref, nboot, lb=False).items()
                    if k in ("headline", "ref_headline", "delta", "delta_ci90", "p_gt0")}} if lb else {})


def training_weights(q: pl.DataFrame, train_mix: str = "headline", e180: float = 0.0) -> np.ndarray:
    """Per-query training weights (`q` sorted by qid): headline `wh`, optionally rescaled to the LB class mix, plus
    e180 C1/C2 queries (zero in the headline) at `e180` times the mean positive weight. Readouts keep `wh`."""
    wt = (lb_mix(q) if train_mix == "lb" else q)["wh"].to_numpy().copy()
    if e180:
        e = ((q["pool"] == "e180") & (q["cls"] != "C3")).to_numpy()
        wt[e] = e180 * wt[wt > 0].mean()
    return wt


def cleared_shares(q: pl.DataFrame, clear: str = "all", readout: bool = False) -> np.ndarray:
    """Per-query share of the NP-cleared list: everywhere, or only where the truth is a database member.

    `none` trains on as-is lists only (real non-NP truths, e180, stand in for the cleared copies, whose nulled
    annotations mark the truth); its readout keeps the members' share so arms stay comparable."""
    if clear == "all":
        return np.full(q.height, NON_NP_SHARE)
    if clear == "none" and not readout:
        return np.zeros(q.height)
    return np.where((q["cls"] != "C3").to_numpy(), NON_NP_SHARE, 0.0)


def designs(t: pl.DataFrame, evidence: list[str], dbgap: list[str] = (),
            absolute: list[str] = ()) -> tuple[pl.DataFrame, pl.DataFrame]:
    """As-is and NP-cleared feature tables, with database membership fixed on the as-is rows."""
    t = t.with_columns(_db=pl.any_horizontal([pl.col(c).fill_null(False) for c in DB_FLAGS]))
    return features(t, evidence, dbgap, absolute), features(as_non_np(t), evidence, dbgap, absolute)


def route_count(t: pl.DataFrame, qids: np.ndarray) -> np.ndarray:
    """Plain plus guided generation routes of each query's truth (max over its truth rows; −1 without a truth)."""
    r = (t.filter("is_true").group_by("qid")
         .agg((pl.col("n_routes").fill_null(0) + pl.col("guided_routes").fill_null(0)).max().alias("r")))
    out = np.full(len(qids), -1, np.int64)
    out[np.searchsorted(qids, r["qid"].to_numpy())] = r["r"].to_numpy()
    return out


def strata(q: pl.DataFrame, routes: np.ndarray, rr: np.ndarray, ref: np.ndarray) -> dict:
    """Unweighted mean RR by pool, class and whether the truth is regenerated (>= 2 routes), including the
    zero-weight e180 pool: the test's truths need not have the eval truths' many routes (ABLATIONS November 8)."""
    d = q.select("pool", "cls").with_columns(rr=rr, ref=ref, many=routes >= 2, found=routes >= 0).filter("found")
    g = d.group_by("pool", "cls", "many").agg(n=pl.len(), arm=pl.col("rr").mean(), ref=pl.col("ref").mean())
    return {f"{p}/{c}/{'many' if m else 'few'}_routes": {"n": k, "arm": a, "ref": r, "delta": a - r}
            for p, c, m, k, a, r in g.sort("pool", "cls", "many").iter_rows()}


def resume_digest(paths: list[Path], recipe: dict) -> str:
    """Bind finished fits to their exact inputs, implementation and penalty path."""
    inputs = []
    for path in paths:
        with path.open("rb") as stream:
            inputs.append((str(path.resolve()), hashlib.file_digest(stream, "sha256").hexdigest()))
    return hashlib.sha256(json.dumps({"inputs": inputs, "recipe": recipe}, sort_keys=True).encode()).hexdigest()


def checkpoint_fit(comb: Combiner, L: Lists, w: np.ndarray, u0: np.ndarray | None,
                   path: Path, binding: str, fold: int, smooth: float, penalty: int = 0) -> tuple[np.ndarray, dict, bool]:
    """Reuse completed coordinates, never partial optimizer work; save atomically after fitting.

    Restoring coordinates (rather than knot values) preserves the next penalty's
    warm start exactly. Held-out ranks are recomputed by the ordinary caller.
    """
    if path.exists():
        try:
            saved = json.loads(path.read_text())
            if (saved["binding"], saved["fold"], saved["smooth"], saved["penalty"]) != (binding, fold, smooth, penalty):
                raise ValueError("inputs, recipe, fold or penalty changed")
            if not isinstance(saved["u"], list) or any(type(x) not in (int, float) for x in saved["u"]):
                raise ValueError("coordinates must be a vector of numbers")
            u = np.asarray(saved["u"], dtype=np.float64)
            info = saved["fit"]
            if u.shape != (comb.n_coef,) or not np.isfinite(u).all():
                raise ValueError("invalid coordinate vector")
            if (not isinstance(info["converged"], bool) or not isinstance(info["message"], str)
                    or type(info["iters"]) is not int or info["iters"] < 0
                    or any(type(info[c]) not in (int, float) for c in ("loss", "grad_max"))
                    or not np.isfinite([info["loss"], info["grad_max"]]).all() or info["grad_max"] < 0):
                raise ValueError("invalid fit information")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"cannot resume {path}: {exc}") from exc
        return u, info, True
    u, info = comb.fit(L, w, u0)
    if u.shape != (comb.n_coef,) or not np.isfinite(u).all():
        raise ValueError("refusing to checkpoint invalid fitted coordinates")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps({"binding": binding, "fold": fold, "smooth": smooth, "penalty": penalty,
                                     "u": u.tolist(), "fit": info}, allow_nan=False) + "\n")
    temporary.replace(path)
    return u, info, False


def assert_clearing_unchanged(asis: pl.DataFrame, cleared: pl.DataFrame,
                            names: list[str], is_true: pl.Series) -> None:
    """Compare one column pair at a time with the original Float64/sentinel semantics."""
    nontruth = ~is_true
    changed = False
    for name in names:
        left = asis[name].cast(pl.Float64).fill_null(-1e300).fill_nan(-1e300)
        right = cleared[name].cast(pl.Float64).fill_null(-1e300).fill_nan(-1e300)
        # Process every column, even after a difference, retaining strict casts
        # on truth rows as well as non-truth rows.
        changed |= bool((left != right).filter(nontruth).any())
    if is_true.null_count():
        raise TypeError("cannot invert a truth mask containing null")
    assert not changed, "clearing changed a non-truth row's features"


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/poe_20261105")
    ap.add_argument("--shortlist", type=Path, default=SHORT,
                    help="candidate table; defaults to the frozen A3 shortlist")
    ap.add_argument("--smooth", type=float, nargs="+", default=[1e-3])
    ap.add_argument("--ridge", type=float, default=1e-5)
    ap.add_argument("--drop", nargs="*", default=[], help="feature-name prefixes to leave out")
    ap.add_argument("--only", nargs="*", default=[], help="keep only these evidence scores (priors kept)")
    ap.add_argument("--extra", type=Path, nargs="*", default=[],
                    help="(qid, ik14, score ...) tables whose scores join the evidence (left join on the shortlist)")
    ap.add_argument("--tag", default="poe")
    ap.add_argument("--resume", action="store_true", help="save/reuse completed fold fits with exact input/recipe bindings")
    ap.add_argument("--train-mix", choices=["headline", "lb"], default="headline",
                    help="training query weights: the headline's, or rescaled to the LB calibration's class mix")
    ap.add_argument("--e180", type=float, default=0.0,
                    help="training weight of e180 C1/C2 queries (zero in the headline), as a multiple of the mean "
                         "positive training weight")
    ap.add_argument("--dppm", action="store_true",
                    help=f"read the mass error clipped to +-{PPM_CLIP:g} ppm (dppm, abs_dppm) instead of raw ppm/abs_ppm")
    ap.add_argument("--dbgap", nargs="*", default=[], help="evidence scores also read as gaps to the best database row")
    ap.add_argument("--rank-loss", choices=["logrank", "rr"],
                    help="refit from the list-softmax optimum on a smooth-rank objective: log rank, or 1 - RR")
    ap.add_argument("--tau", type=float, default=1.0, help="smooth-rank sigmoid temperature, in score nats")
    ap.add_argument("--absolute", nargs="*", default=[],
                    help="evidence also read on its own scale (.raw) and as shortfall from the query's best (.top)")
    ap.add_argument("--clear", choices=["all", "members", "none"], default="all",
                    help="apply the NP-cleared list to every query, or only where the truth is a database member "
                         "(C1/C2): clearing a C3 truth resets its generation provenance, which no test truth gets; "
                         "none trains without cleared lists (readout as members)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    t = pl.read_parquet(args.shortlist).sort("qid", "ik14")
    assert not t.select(pl.struct("qid", "ik14").is_duplicated().any()).item(), "shortlist repeats a key"
    n, extra = t.height, []
    for path in args.extra:
        x = pl.read_parquet(path)
        cols = [c for c in x.columns if c not in ("qid", "ik14")]
        assert not set(cols) & set(t.columns), f"{path} repeats a shortlist column"
        extra += [c for c in cols if c not in EXT_FLAGS]
        t = t.join(x.with_columns(pl.col("qid").cast(t.schema["qid"])), on=["qid", "ik14"], how="left")
        print(f"{path}: null share " + ", ".join(f"{c} {t[c].null_count() / n:.4f}" for c in cols), flush=True)
    t = t.sort("qid", "ik14")
    assert t.height == n, "an --extra table repeats a key"
    q = (pl.read_parquet(QUERIES).with_columns(pl.col("wh").fill_null(0.0))
         .join(pl.read_parquet(FOLDS), on="qid", how="inner").sort("qid"))
    assert t["qid"].unique().sort().equals(q["qid"])
    evidence = [e for e in EVIDENCE + extra if not args.only or e in args.only]
    assert set(args.absolute) <= set(evidence), "absolute reads need retained evidence"
    asis, cleared = designs(t, evidence, args.dbgap, args.absolute)
    mass = {"ppm", "abs_ppm"} if args.dppm else {"dppm", "abs_dppm"}
    names = [c for c in asis.columns if c not in ("qid", "is_true", *mass) and not any(c.startswith(p) for p in args.drop)]
    flags = [c for c in names if asis.schema[c] == pl.Boolean]
    cont = [c for c in names if c not in flags]
    # Clearing may change truth rows only: the cleared list reuses every other row of the as-is design.
    assert_clearing_unchanged(asis, cleared, names, t["is_true"])
    assert set(NP_DB) & set(t.columns)
    print(f"{len(cont)} continuous x {KNOTS} knots + {len(flags)} flags = {len(cont) * KNOTS + len(flags)} parameters; "
          f"features {time.time() - t0:.0f}s", flush=True)

    qid, true = t["qid"].to_numpy(), t["is_true"].to_numpy()
    fold = q["fold"].to_numpy()
    qids = q["qid"].to_numpy()
    full = Lists(qid, true, qids)
    assert (full.qids == qids).all()
    share, readout_share = cleared_shares(q, args.clear), cleared_shares(q, args.clear, readout=True)
    ref = a3_rr(t, full, readout_share)
    truth_routes = route_count(t, qids)
    wt = training_weights(q, args.train_mix, args.e180)
    e180 = ((q["pool"] == "e180") & (q["cls"] != "C3")).to_numpy()
    print("training mass: " + ", ".join(f"{c} {wt[(q['cls'] == c).to_numpy()].sum() / wt.sum():.3f}"
                                         for c in ("C1", "C2", "C3")) + f", e180 C1/C2 {wt[e180].sum() / wt.sum():.3f}",
          flush=True)
    res = {"shortlist": str(args.shortlist), "rows": n, "train_mix": args.train_mix, "e180": args.e180, "clear": args.clear,
           "dbgap": args.dbgap, "dppm": args.dppm, "absolute": args.absolute,
           "rank_loss": args.rank_loss, "tau": args.tau,
           "parameters": len(cont) * KNOTS + len(flags), "continuous": cont, "flags": flags, "drop": args.drop,
           "only": args.only, "extra": [str(p) for p in args.extra], "ridge": args.ridge, "arms": {}}
    # Folds outer, penalties inner (descending): each fit starts from the next-smoother optimum of its fold.
    grid = sorted(args.smooth, reverse=True)
    binding = None
    if args.resume:
        binding = resume_digest([args.shortlist, QUERIES, FOLDS, *args.extra, Path(__file__),
                                 ROOT / "src/casmi/pipeline/rank.py", ROOT / "src/casmi/core/metric.py",
                                 ROOT / "src/casmi/core/eval/report.py"],
                                {"smooth": grid, "ridge": args.ridge, "drop": args.drop, "only": args.only}
                                | ({"train_mix": args.train_mix, "e180": args.e180, "clear": args.clear,
                                    "dbgap": args.dbgap, "dppm": args.dppm}
                                   if (args.train_mix, args.e180, args.clear, args.dbgap, args.dppm)
                                   != ("headline", 0.0, "all", [], False)
                                   else {})
                                | ({"absolute": args.absolute} if args.absolute else {})
                                | ({"rank_loss": args.rank_loss, "tau": args.tau} if args.rank_loss else {}))
    oof, fits = {sm: np.zeros(len(q)) for sm in grid}, {sm: [] for sm in grid}
    for k in range(5):
        train_q = qids[(fold != k) & (wt > 0)]
        tr_rows = np.isin(qid, train_q)
        stats = {}
        for c in cont:
            x = asis[c].filter(tr_rows).cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
            stats[c] = (float(x.mean()), float(x.std()) or 1.0) if len(x) else (0.0, 1.0)
        comb = Combiner(Design(asis, cont, flags, stats), Design(cleared, cont, flags, stats), 0.0, args.ridge, len(cont),
                        qids, share, readout_share, args.rank_loss, args.tau)
        L = Lists(qid, true, train_q)
        Lt = Lists(qid, true, qids[fold == k])
        u = None
        for penalty, smooth in enumerate(grid):
            comb.smooth = smooth
            t1 = time.time()
            if args.resume:
                path = args.out / f"{args.tag}_resume_f{k}_p{penalty}_{smooth:g}.json"
                u, info, reused = checkpoint_fit(comb, L, wt[np.searchsorted(qids, L.qids)], u,
                                                 path, binding, k, smooth, penalty)
                if reused:
                    print(f"resumed fold {k} smooth {smooth:g}", flush=True)
            else:
                u, info = comb.fit(L, wt[np.searchsorted(qids, L.qids)], u)
            oof[smooth][np.searchsorted(qids, Lt.qids)] = comb.rr(u, Lt)
            fits[smooth].append(info)
            np.save(args.out / f"{args.tag}_theta_{smooth:g}_f{k}.npy", comb.theta(u))
            print(f"fold {k} smooth {smooth:g}: {info} {time.time() - t1:.0f}s", flush=True)
    for smooth in grid:
        arm = (readout(q, oof[smooth], ref) | {"smooth": smooth, "fits": fits[smooth]}
               | {"strata": strata(q, truth_routes, oof[smooth], ref)})
        res["arms"][f"{smooth:g}"] = arm
        print(f"== smooth {smooth:g}: headline {arm['headline']:.4f} vs A3 {arm['ref_headline']:.4f}: {arm['delta']:+.4f} "
              f"[{arm['delta_ci90'][0]:+.4f}, {arm['delta_ci90'][1]:+.4f}] P {arm['p_gt0']:.2f}", flush=True)
        m = arm["lb_mix"]
        print(f"   LB mix: {m['headline']:.4f} vs A3 {m['ref_headline']:.4f}: {m['delta']:+.4f} "
              f"[{m['delta_ci90'][0]:+.4f}, {m['delta_ci90'][1]:+.4f}] P {m['p_gt0']:.2f}", flush=True)
        for group in ("cells", "novelty"):
            for c, v in arm[group].items():
                print(f"   {c:10s} mass {v['mass']:.3f} arm {v['arm']:.4f} A3 {v['ref']:.4f} {v['delta']:+.4f}")
        for c, v in arm["strata"].items():
            print(f"   {c:22s} n {v['n']:4d} arm {v['arm']:.4f} A3 {v['ref']:.4f} {v['delta']:+.4f}")
        np.save(args.out / f"{args.tag}_oof_{smooth:g}.npy", oof[smooth])
    (args.out / f"{args.tag}.json").write_text(json.dumps(res, indent=1))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
