"""The yardstick's arithmetic, encoder-free: the probe's edit scores from sparse bit rows, each round's on-path
percentile, and the table by split. Each function is the statistic of genrank's stage 0
(data/tmp/gen_20261122/far/adraw/stage0/score.py and probe.py), written over arrays.

Rows are a round table's candidates (a round's on-path child and its sampled products). A row's switch fingerprint
(2048 bits) is a CSR row of its on bits (`Bits`), and its edit from the parent a CSR row of the changed bits with
their sign (+1 gained, -1 lost). The probe's logits are one 2048-vector per query, so every edit score is a gather
and a segmented sum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

BITS = 2048
RUNGS = (0.1, 0.2, 0.3, 0.4)
# score.py's guides, in its order: the bootstrap draws follow it
GUIDES = ("oracle", "noisy0.4", "noisy0.3", "noisy0.2", "noisy0.1", "refs", "inv_mean_own", "joint_mean_own", "b_edit",
          "b_nb", "b_soft", "b_edit_pmi", "b_nb_pmi", "b_edit_prior")
SPLITS = ("depth1", "depth>=2", "all", "truth_step", "inner", "inner_depth>=2")


@dataclass(frozen=True)
class Bits:
    """CSR rows of bit indices, with an optional sign per entry."""
    ptr: np.ndarray  # int64, rows + 1
    idx: np.ndarray  # uint16
    sgn: np.ndarray | None = None  # int8

    @property
    def rows(self) -> int:
        return len(self.ptr) - 1

    def counts(self) -> np.ndarray:
        return np.diff(self.ptr)


def csr_from_dense(dense: np.ndarray, signed: bool = False) -> Bits:
    """(rows, BITS) of 0/1 (or -1/0/1 with `signed`) as CSR, entries in bit order."""
    r, c = np.nonzero(dense)
    ptr = np.zeros(len(dense) + 1, np.int64)
    np.cumsum(np.bincount(r, minlength=len(dense)), out=ptr[1:])
    return Bits(ptr, c.astype(np.uint16), dense[r, c].astype(np.int8) if signed else None)


def concat(parts: list[Bits]) -> Bits:
    ptrs, off = [np.zeros(1, np.int64)], 0
    for p in parts:
        ptrs.append(p.ptr[1:] + off)
        off += int(p.ptr[-1])
    sgn = np.concatenate([p.sgn for p in parts]) if parts and parts[0].sgn is not None else None
    return Bits(np.concatenate(ptrs), np.concatenate([p.idx for p in parts]), sgn)


def segment_sum(bits: Bits, values: np.ndarray, qi: np.ndarray, chunk: int = 1 << 16) -> np.ndarray:
    """Per row r: the sum over its entries j of values[qi[r], j] (times the entry's sign), in float64.
    `values` is (queries, BITS), or (BITS,) for one vector shared by every row."""
    out = np.zeros(bits.rows, np.float64)
    shared = values.ndim == 1
    for a in range(0, bits.rows, chunk):
        b = min(a + chunk, bits.rows)
        lo, hi = bits.ptr[a], bits.ptr[b]
        if hi == lo:
            continue
        row = np.repeat(np.arange(a, b), np.diff(bits.ptr[a : b + 1]))
        col = bits.idx[lo:hi].astype(np.int64)
        v = values[col] if shared else values[qi[row], col]
        v = v.astype(np.float64)
        if bits.sgn is not None:
            v *= bits.sgn[lo:hi]
        out[a:b] = np.bincount(row - a, weights=v, minlength=b - a)
    return out


def edit_scores(L: np.ndarray, L0: np.ndarray, qi: np.ndarray, child: Bits, diff: Bits) -> dict[str, np.ndarray]:
    """score.py's probe guides per row. L: the probe's logits per query (queries, BITS), qi: each row's query in L,
    L0: the prior's logits (the training bit frequencies'). child: the row's bits; diff: child minus parent, signed.
        b_edit       (c - p) . L            b_nb      c . L
        b_edit_pmi   (c - p) . (L - L0)     b_nb_pmi  c . (L - L0)
        b_edit_prior (c - p) . L0           b_soft    soft Tanimoto of c to sigmoid(L)
    """
    L = np.asarray(L, np.float32)
    L0 = np.asarray(L0, np.float32)
    pmi = L - L0[None]
    prob = (1 / (1 + np.exp(-L))).astype(np.float32)
    inter = segment_sum(child, prob, qi)
    soft = inter / (child.counts() + prob.sum(1, dtype=np.float64)[qi] - inter)
    out = {"b_edit": segment_sum(diff, L, qi), "b_nb": segment_sum(child, L, qi), "b_soft": soft,
           "b_edit_pmi": segment_sum(diff, pmi, qi), "b_nb_pmi": segment_sum(child, pmi, qi),
           "b_edit_prior": segment_sum(diff, L0, qi)}
    return {k: v.astype(np.float32) for k, v in out.items()}


def popcount_rows(packed: np.ndarray) -> np.ndarray:
    """On bits per row of a (rows, BITS / 8) uint8 array."""
    return np.unpackbits(packed, axis=1).sum(1, dtype=np.int64) if packed.size else np.zeros(len(packed), np.int64)


def tanimoto_packed(rows: np.ndarray, target: np.ndarray) -> np.ndarray:
    """score.py's noisy-rung Tanimoto, it / max(|c| + |T| - it, 1) in float32, of packed rows to packed targets
    (one per row, or one for all)."""
    it = popcount_rows(rows & target)
    c, t = popcount_rows(rows), popcount_rows(np.broadcast_to(target, rows.shape).copy())
    return (it.astype(np.float32) / np.maximum(c + t - it, 1).astype(np.float32)).astype(np.float32)


def auc_per_bit(y: np.ndarray, s: np.ndarray, min_pos: int = 5) -> np.ndarray:
    """probe.py's: ROC AUC of each bit over rows (rank form, ties averaged); NaN where a bit has < min_pos positives
    or negatives."""
    from scipy.stats import rankdata
    out = np.full(y.shape[1], np.nan)
    pos = y.sum(0)
    for b in np.flatnonzero((pos >= min_pos) & (len(y) - pos >= min_pos)):
        r = rankdata(s[:, b])
        p = y[:, b].astype(bool)
        out[b] = (r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
    return out


def auc_report(auc: dict[str, np.ndarray], flips: np.ndarray) -> dict:
    """score.py's AUC summary: the mean over read bits, the flip-weighted mean, and the flips' share on read bits."""
    rep = {}
    for n, a in auc.items():
        ok = np.isfinite(a)
        rep[n] = {"mean_over_bits": round(float(a[ok].mean()), 3),
                  "flip_weighted": round(float((a[ok] * flips[ok]).sum() / flips[ok].sum()), 3),
                  "share_of_flips_on_read_bits": round(float(flips[ok].sum() / flips.sum()), 3)}
    return rep


def round_table(rows: pl.DataFrame, guides=GUIDES) -> pl.DataFrame:
    """One row per round (qid, depth): the on-path child's percentile among the round's sampled products for each
    guide (ties half), recall@1% (`_r1`) and estimated recall@64 (`_r64`), as score.py; None where the child has no
    finite value or the round no finite sample. `rows` has qid, depth, kind ("path"/"sample"), n_round, final and
    the guides' columns. Rounds come out sorted by (qid, depth)."""
    rows = rows.with_row_index("_i").sort("qid", "depth", "_i")
    q, d = rows["qid"].to_numpy(), rows["depth"].to_numpy()
    start = np.flatnonzero(np.r_[True, (q[1:] != q[:-1]) | (d[1:] != d[:-1])])
    end = np.r_[start[1:], len(rows)]
    is_path = (rows["kind"] == "path").to_numpy()
    n_round, final = rows["n_round"].to_numpy(), rows["final"].to_numpy()
    cols = {k: rows[k].cast(pl.Float64).fill_null(np.nan).to_numpy() for k in guides}
    recs = []
    for a, b in zip(start, end):
        p = a + int(np.flatnonzero(is_path[a:b])[0])
        samp = np.flatnonzero(~is_path[a:b]) + a
        n = int(n_round[p])
        r = {"qid": int(q[a]), "depth": int(d[a]), "n": n, "final": int(final[p])}
        for k in guides:
            v, s = cols[k][p], cols[k][samp]
            s = s[np.isfinite(s)]
            if not np.isfinite(v) or len(s) == 0:
                r[k] = r[k + "_r1"] = r[k + "_r64"] = None
                continue
            above, tie = (s > v).mean(), (s == v).mean()
            r[k] = 1 - above - tie / 2
            r[k + "_r1"] = float(above + tie / 2 < .01)
            r[k + "_r64"] = float((above + tie / 2) * n < 64)
        recs.append(r)
    return pl.DataFrame(recs, infer_schema_length=None)


def ci(x: np.ndarray, rng: np.random.Generator, b: int = 2000) -> list[float]:
    """score.py's 95% bootstrap interval of the mean over rounds."""
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (b, len(x)))].mean(1)
    return [round(float(np.quantile(m, .025)), 3), round(float(np.quantile(m, .975)), 3)]


def split_of(R: pl.DataFrame, name: str) -> pl.DataFrame:
    d, f = pl.col("depth"), pl.col("final")
    return {"depth1": lambda: R.filter(d == 1), "depth>=2": lambda: R.filter(d >= 2), "all": lambda: R,
            "truth_step": lambda: R.filter(d == f),  # the on-path child is the truth
            "inner": lambda: R.filter(d < f),  # it is an intermediate node
            "inner_depth>=2": lambda: R.filter((d < f) & (d >= 2))}[name]()


def aggregate(R: pl.DataFrame, guides=GUIDES, seed: int = 0) -> dict:
    """score.py's table: per split, per guide, the mean percentile with its bootstrap interval, recall@1% and
    recall@64 (est). One generator (seed 0) draws every interval in split-then-guide order, as score.py's module
    rng does, so on the same round order the intervals are score.py's to the digit."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in SPLITS:
        sub = split_of(R, name)
        row = {"rounds": sub.height}
        for k in guides:
            if k not in sub.columns:
                continue
            x = sub[k].drop_nulls().to_numpy()
            if len(x) == 0:
                continue
            row[k] = {"percentile": round(float(x.mean()), 3), "ci": ci(x, rng),
                      "recall@1%": round(float(sub[k + "_r1"].drop_nulls().mean()), 3),
                      "recall@64_est": round(float(sub[k + "_r64"].drop_nulls().mean()), 3), "rounds": len(x)}
        out[name] = row
    return out
