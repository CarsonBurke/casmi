"""T-P (toy-prior): popularity-free structure priors among spectrally confusable same-formula near isomers.

Integer keys throughout. A database structure is its isomer-store row (`casmi.e2s.isomers`), always an identity's
representative (`ident[r] == r`); a corpus structure is its mol id, mapped to the store by `anchors.own` (-1 when the
database lacks it, as for every novel_z truth). Nothing here parses a SMILES.

Pieces:
- `key_u64`: a 14-letter key as uint64 (the same map as `casmi.aligned.pack.key_ids`), for joins on InChIKey14.
- `window`: a truth's same-formula rivals (every other identity of its formula group) with their Tanimoto to it.
- `series_mask`, `neighbour_profile`: exact Tanimoto neighbourhoods of candidates in a reference set (the
  catalogue's natural products), with the query's truth and, optionally, the truth's series removed.
- `pb_rr`: expected reciprocal rank when rivals beat the truth independently with probabilities p (the
  toy-observe confusion model), and `prior_rr` / `won_mass`: what a prior does on the same rivals.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange, types
from numba.extending import intrinsic

from casmi.e2s.isomers import _bits, _popcount
from casmi.metric import MAX_RANK, expected_rr

NP_FLAGS = np.uint8(2 | 4)  # in_coconut | in_lotus (`isomers/meta.json` flags)
EDGES = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])  # neighbour-count thresholds of `neighbour_profile`


def key_u64(keys: np.ndarray) -> np.ndarray:
    """14-letter keys (S14 bytes or str) as uint64: base-26 digits modulo 2^64, as `aligned.pack.key_ids`."""
    a = np.asarray(keys).astype("S14")
    digits = np.frombuffer(a.tobytes(), np.uint8).reshape(-1, 14).astype(np.uint64) - np.uint64(65)
    out = np.zeros(len(a), np.uint64)
    for column in digits.T:
        out = out * np.uint64(26) + column
    return out


@njit(inline="always")
def _tan(a, a_bits, b):
    inter, bits = np.uint64(0), np.uint64(0)
    for w in range(a.shape[0]):
        inter += _popcount(a[w] & b[w])
        bits += _popcount(b[w])
    union = a_bits + bits - inter
    return inter / union if union else 0.0


@njit(parallel=True, cache=True)
def _window(fp, group_off, group_rep, t_fp, t_group, t_row, off, rows, tan):
    for i in prange(len(t_group)):
        g = t_group[i]
        lo, n = group_off[g], group_rep[g]
        a = t_fp[i]
        ab = _bits(a)
        k = off[i]
        for r in range(lo, lo + n):
            if r == t_row[i]:
                continue
            rows[k] = r
            tan[k] = _tan(a, ab, fp[r])
            k += 1


def window(
    fp: np.ndarray,
    group_off: np.ndarray,
    group_rep: np.ndarray,
    t_fp: np.ndarray,
    t_group: np.ndarray,
    t_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per truth i (packed fingerprint `t_fp[i]`, formula group `t_group[i]`, own store row `t_row[i]` or -1), every
    representative of its group other than itself, with its Tanimoto to the truth: CSR (off, rows, tan). The
    representatives of group g are rows group_off[g] : group_off[g] + group_rep[g]."""
    t_group, t_row = np.asarray(t_group, np.int64), np.asarray(t_row, np.int64)
    n = group_rep[t_group] - (t_row >= 0)
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    rows, tan = np.empty(off[-1], np.int64), np.empty(off[-1], np.float32)
    _window(fp, group_off, group_rep, np.ascontiguousarray(t_fp), t_group, t_row, off, rows, tan)
    return off, rows, tan


def series_mask(t_fp, ref_fp, tau):
    """Per reference row, whether any truth has Tanimoto >= tau to it (the truths' series). Truths are sorted by bit
    count: a pair can reach tau only if min/max of the bit counts >= tau, so each row scans one slice of them."""
    tb = np.bitwise_count(t_fp).sum(1, dtype=np.int64)
    order = np.argsort(tb)
    return _series_mask(np.ascontiguousarray(t_fp[order]), tb[order], np.ascontiguousarray(ref_fp), tau)


@njit(parallel=True, cache=True)
def _series_mask(ts, tbs, ref_fp, tau):
    out = np.zeros(len(ref_fp), np.bool_)
    for j in prange(len(ref_fp)):
        b = _bits(ref_fp[j])
        lo = np.searchsorted(tbs, np.ceil(tau * b))
        hi = np.searchsorted(tbs, np.floor(b / tau), side="right")
        for i in range(lo, hi):
            if _tan(ts[i], np.uint64(tbs[i]), ref_fp[j]) >= tau:
                out[j] = True
                break
    return out


@intrinsic
def _ctpop(typingctx, x):
    """The hardware population count (LLVM ctpop) of a uint64."""
    sig = types.uint64(types.uint64)

    def codegen(context, builder, signature, args):
        return builder.call(builder.module.declare_intrinsic("llvm.ctpop", [args[0].type]), args)

    return sig, codegen


@njit(parallel=True, cache=True)
def _profile(q_off, c_fp, c_row, t_fp, t_row, ref_fp, ref_row, ref_bits, tau, edges, counts, top):
    """References sorted by bit count: a pair can reach Tanimoto e only if min/max of the bit counts >= e. Each query
    streams the reference slice its candidates can reach once, and compares every candidate against each reference
    while it is in cache (the scan is otherwise memory-bound); per pair, the bit-count bound is checked first."""
    nq = len(q_off) - 1
    ne = len(edges)
    e0 = edges[0]
    for q in prange(nq):
        c0, c1 = q_off[q], q_off[q + 1]
        nc = c1 - c0
        a = t_fp[q]
        ab = np.uint64(0)
        for w in range(a.shape[0]):
            ab += _ctpop(a[w])
        s_lo, s_hi = np.ceil(tau * ab), np.floor(ab / tau)
        cb = np.empty(nc, np.uint64)
        c_lo, c_hi = np.empty(nc), np.empty(nc)
        lo_all, hi_all = np.inf, -np.inf
        for i in range(nc):
            n = np.uint64(0)
            for w in range(c_fp.shape[1]):
                n += _ctpop(c_fp[c0 + i, w])
            cb[i] = n
            c_lo[i], c_hi[i] = np.ceil(e0 * n), np.floor(n / e0)
            lo_all, hi_all = min(lo_all, c_lo[i]), max(hi_all, c_hi[i])
        if nc == 0:
            continue
        lo = np.searchsorted(ref_bits, np.uint64(lo_all))
        hi = np.searchsorted(ref_bits, np.uint64(hi_all), side="right")
        for j in range(lo, hi):
            r = ref_row[j]
            if r == t_row[q]:
                continue  # the query's own truth is never in the catalogue
            rb = ref_bits[j]
            ser = False
            if s_lo <= rb <= s_hi:
                inter = np.uint64(0)
                for w in range(a.shape[0]):
                    inter += _ctpop(a[w] & ref_fp[j, w])
                ser = inter >= tau * (ab + rb - inter)
            for i in range(nc):
                c = c0 + i
                if rb < c_lo[i] or rb > c_hi[i] or (r >= 0 and r == c_row[c]):
                    continue  # out of reach, or the candidate itself
                inter = np.uint64(0)
                for w in range(c_fp.shape[1]):
                    inter += _ctpop(c_fp[c, w] & ref_fp[j, w])
                union = cb[i] + rb - inter
                sim = inter / union if union else 0.0
                if sim < e0:
                    continue
                for v in range(2):
                    if v == 1 and ser:
                        continue
                    if sim > top[c, v]:
                        top[c, v] = sim
                    for e in range(ne):
                        if sim >= edges[e]:
                            counts[c, v, e] += 1


def neighbour_profile(
    q_off: np.ndarray,
    c_fp: np.ndarray,
    c_row: np.ndarray,
    t_fp: np.ndarray,
    t_row: np.ndarray,
    ref_fp: np.ndarray,
    ref_row: np.ndarray,
    tau: float,
    edges: np.ndarray = EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact neighbourhoods of each query's candidates (CSR `q_off` over `c_fp`/`c_row`; truth `t_fp[q]`,
    `t_row[q]`) in a reference set (`ref_fp`, its store rows `ref_row`). The query's truth row is removed from the
    reference for all of its candidates (it plays an unlisted structure) and no candidate counts itself.
    Variant 0 keeps the rest; variant 1 also removes the truth's series (reference rows at Tanimoto >= tau to the
    truth), as for a truth whose series the database lacks. Returns counts (n, 2, len(edges)) of reference rows at
    Tanimoto >= each edge and the top similarity (n, 2), 0 where none reaches edges[0]. Needs tau >= edges[0]."""
    assert tau >= edges[0]
    ref_fp = np.ascontiguousarray(ref_fp)
    bits = _bit_count(ref_fp, len(ref_fp)).astype(np.uint64)
    order = np.argsort(bits, kind="stable")
    n = len(c_fp)
    counts = np.zeros((n, 2, len(edges)), np.int32)
    top = np.zeros((n, 2), np.float32)
    _profile(
        np.asarray(q_off, np.int64),
        np.ascontiguousarray(c_fp),
        np.asarray(c_row, np.int64),
        np.ascontiguousarray(t_fp),
        np.asarray(t_row, np.int64),
        np.ascontiguousarray(ref_fp[order]),
        np.asarray(ref_row, np.int64)[order],
        bits[order],
        float(tau),
        np.asarray(edges, np.float64),
        counts,
        top,
    )
    return counts, top


@njit(cache=True)
def _pb_rr(off, p, kmax, rr, top1):
    dist = np.empty(kmax)
    for q in range(len(off) - 1):
        dist[:] = 0.0
        dist[0] = 1.0
        for i in range(off[q], off[q + 1]):
            x = p[i]
            if x <= 0.0:
                continue
            for k in range(kmax - 1, 0, -1):
                dist[k] = dist[k] * (1.0 - x) + dist[k - 1] * x
            dist[0] *= 1.0 - x
        s = 0.0
        for k in range(kmax):
            s += dist[k] / (k + 1)
        rr[q] = s
        top1[q] = dist[0]


def pb_rr(off: np.ndarray, p: np.ndarray, kmax: int = MAX_RANK) -> tuple[np.ndarray, np.ndarray]:
    """Per query (CSR `off` over rivals), E[1/rank] when rival i is placed above the truth independently with
    probability p[i] (0 beyond rank kmax, the metric's cut), and P(rank 1). Equal to toy-observe's `npex.pb_rr`
    when kmax covers the mass."""
    nq = len(off) - 1
    rr, top1 = np.zeros(nq), np.zeros(nq)
    _pb_rr(np.asarray(off, np.int64), np.asarray(p, np.float64), kmax, rr, top1)
    return rr, top1


def above(t_score: np.ndarray, r_score: np.ndarray) -> np.ndarray:
    """P(the prior places a rival above its truth): 1 above, 1/2 tied (an order unrelated to the truth), 0 below.
    NaN scores (unscored) count as ties."""
    t, r = np.asarray(t_score, np.float64), np.asarray(r_score, np.float64)
    out = np.where(r > t, 1.0, np.where(r < t, 0.0, 0.5))
    return np.where(np.isnan(t) | np.isnan(r), 0.5, out)


def prior_rr(
    off: np.ndarray, t_score: np.ndarray, r_score: np.ndarray, keep: np.ndarray | None = None
) -> np.ndarray:
    """Per query, the expected reciprocal rank of the truth ordered by the prior alone among its rivals (CSR `off`;
    `t_score` per query, `r_score` per rival; `keep` restricts the rivals). Ties by `casmi.metric.expected_rr`."""
    q = np.repeat(np.arange(len(off) - 1), np.diff(off))
    a = above(t_score[q], r_score)
    k = np.ones(len(a), bool) if keep is None else np.asarray(keep, bool)
    better = np.bincount(q[k], weights=(a[k] == 1.0), minlength=len(off) - 1).astype(np.int64)
    tied = np.bincount(q[k], weights=(a[k] == 0.5), minlength=len(off) - 1).astype(np.int64)
    return expected_rr(better, tied)


def won_mass(p: np.ndarray, a: np.ndarray, keep: np.ndarray | None = None) -> float:
    """The share of the expected confusions (sum of p) a prior resolves for the truth: sum p (1 - a) / sum p."""
    k = np.ones(len(p), bool) if keep is None else np.asarray(keep, bool)
    return float((p[k] * (1 - a[k])).sum() / max(p[k].sum(), 1e-300))


# --- RDKit NP-likeness (Ertl et al. 2008, RDKit Contrib NP_Score): the published structure-only NP score ----------

_NP_MODEL = None


def np_score_chunk(smiles: list[str]) -> list[tuple]:
    """(NP-likeness,) per SMILES; NaN when RDKit cannot parse it."""
    global _NP_MODEL
    import os
    import sys

    from rdkit import Chem, RDLogger
    from rdkit.Chem import RDConfig

    RDLogger.DisableLog("rdApp.*")
    sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer

    if _NP_MODEL is None:
        _NP_MODEL = npscorer.readNPModel(os.path.join(RDConfig.RDContribDir, "NP_Score", "publicnp.model.gz"))
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        out.append((float(npscorer.scoreMol(mol, _NP_MODEL)) if mol is not None else float("nan"),))
    return out


def np_scores(smiles: list[str], workers: int = 8):
    """NP-likeness per distinct SMILES from the keyed cache `np_score_rdkit` (computed once ever per structure)."""
    import polars as pl

    from casmi.cache import CACHE, cached_values

    return cached_values(
        CACHE / "np_score_rdkit", smiles, np_score_chunk, {"np_score": pl.Float64}, workers=workers, chunk=512
    )


# --- within-formula contrast training data (D4, D6) -----------------------------------------------------------------

FOLDS = 4


def fold_of(group: np.ndarray) -> np.ndarray:
    """Cross-fitting fold of a formula group (splitmix64 of the group index, mod FOLDS): a truth, its rivals and every
    training row of its formula share one fold, so each scored row comes from a model that never saw its formula."""
    z = np.asarray(group, np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) % np.uint64(FOLDS)).astype(np.int8)


@njit(cache=True)
def _splitmix(state):
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(parallel=True, cache=True)
def draw_negatives(fp, group_off, group_rep, eligible, pos, pos_group, n_draw, n_near, n_rand, seed, out):
    """Per positive row, negatives from its formula group's representatives with `eligible[row]`: `n_draw` uniform
    draws (all eligible ones when fewer), of which the `n_near` most similar by Tanimoto and `n_rand` of the rest
    (in draw order) are kept; `out` (len(pos), n_near + n_rand) is -1 past what the group holds."""
    k = n_near + n_rand
    for i in prange(len(pos)):
        g = pos_group[i]
        lo, n = group_off[g], group_rep[g]
        state = np.array([np.uint64(seed) * np.uint64(1000003) + np.uint64(i)], np.uint64)
        cand = np.empty(n_draw, np.int64)
        m = 0
        n_el = 0
        if n <= 4 * n_draw:
            for r in range(lo, lo + n):
                n_el += eligible[r]
        if n <= 4 * n_draw and n_el <= n_draw:
            for r in range(lo, lo + n):
                if eligible[r]:
                    cand[m] = r
                    m += 1
        else:
            tries = 0
            while m < n_draw and tries < 8 * n_draw:
                r = lo + np.int64(_splitmix(state) % np.uint64(n))
                tries += 1
                if not eligible[r]:
                    continue
                dup = False
                for j in range(m):
                    if cand[j] == r:
                        dup = True
                        break
                if not dup:
                    cand[m] = r
                    m += 1
        a = fp[pos[i]]
        ab = _bits(a)
        sims = np.empty(m)
        for j in range(m):
            sims[j] = _tan(a, ab, fp[cand[j]])
        order = np.argsort(-sims)
        for j in range(k):
            out[i, j] = -1
        t = 0
        for j in range(min(n_near, m)):
            out[i, t] = cand[order[j]]
            t += 1
        used = np.zeros(m, np.bool_)
        for j in range(min(n_near, m)):
            used[order[j]] = True
        for j in range(m):
            if t >= k:
                break
            if not used[j]:
                out[i, t] = cand[j]
                t += 1


@njit(parallel=True, cache=True)
def _bit_count(fp, n):
    out = np.zeros(len(fp), np.int64)
    for i in prange(len(fp)):
        out[i] = _bits(fp[i])
    return out


@njit(parallel=True, cache=True)
def _bit_fill(fp, off, out):
    for i in prange(len(fp)):
        k = off[i]
        for w in range(fp.shape[1]):
            x = fp[i, w]
            b = 0
            while x:
                if x & np.uint64(1):
                    out[k] = w * 64 + b
                    k += 1
                x >>= np.uint64(1)
                b += 1


def bit_lists(fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """On-bit indices of packed fingerprints as CSR (off, idx int16), in the bit order of `np.unpackbits` of the
    uint8 view (`casmi.chem.pack_morgan`): word w, bit b of the little-endian uint64 is byte 8w + b // 8, whose
    big-endian bit is 7 - b % 8, so the Morgan bit is 64 w + 8 (b // 8) + 7 - b % 8."""
    fp = np.ascontiguousarray(fp)
    n = _bit_count(fp, len(fp))
    off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
    raw = np.empty(off[-1], np.int64)
    _bit_fill(fp, off, raw)
    w, b = raw // 64, raw % 64
    idx = (64 * w + 8 * (b // 8) + 7 - b % 8).astype(np.int16)
    return off, idx
