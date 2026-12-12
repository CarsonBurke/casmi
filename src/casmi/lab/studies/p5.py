"""List-conditional forward evidence (P5): which candidate explains each peak better than its rivals do?

The forward score of a candidate is a weighted sum of per-peak log likelihoods, so subtracting a per-peak
list mixture from it shifts every candidate of the list by the same constant: an additive likelihood ratio
against the list cannot reorder it. Explaining away has to be non-additive. Within each (query, formula)
group of the shortlist (rows with cached peaks only; the decision is same-formula ordering, and isomers
reach almost the same peaks, ABLATIONS "Same-formula losses: representation or intensity?") each candidate
i gets, from its per-peak log likelihood L[i, p] and the peak weights w (summing to one per spectrum):

    resp_u   sum_p w_p * M * exp(L[i,p] - logsumexp_j L[j,p]) / W      share of each peak i claims, uniform prior
    resp_f   sum_p w_p * r[i,p] / W, r = posterior responsibilities with prior pi ∝ exp(sum_p w_p L[i,p])
    borda    sum_p w_p * (rank of L[i,p] among the group, 0 worst .. 1 best, ties averaged) / W

with M the group size and W the summed weight (the number of spectra). L is the cached fwd-v2 density
against uniform (`write_peaks` of the W1 tree's `casmi.forward.score`, `data/tmp/fcp_transfer_v3/w1_source`;
it saves no noise gate) mixed with one global noise share eps: L = log(eps + (1 - eps) exp(dens)),
unreached peaks log(eps). fwd-v2's gate depends on the candidate and the spectrum, so groups where no
candidate reaches any peak, which `fwd_ll` still orders through the gate, get identical features here. eps is
the grid value whose sum best tracks the cached `fwd_ll` within (query, formula) groups. Singleton groups get
resp 1 and borda 1. The standalone readout is each score's expected-tie RR@25 of the best-scored truth
within its formula group (groups with rivals), unweighted over queries.

    CUDA_VISIBLE_DEVICES= uv run python -m casmi.studies.p5 [--out data/tmp/p5_20261106/p5.parquet]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.metric import expected_rr, place_expr

ROOT = Path(__file__).resolve().parents[4]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
PEAKS = ROOT / "data/tmp/w2_p1_20261022/peaks/fwd_v2_union"
EPS_GRID = (0.03, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95)
COLUMNS = ("p5_resp_u", "p5_resp_f", "p5_borda")


@njit(inline="always")
def _ll(d, log_eps, log_keep):
    return np.logaddexp(log_eps, log_keep + d) if np.isfinite(d) else log_eps


@njit(parallel=True, cache=True)
def loglik(dens, w, poff, qoff, npk, eps):
    """sum_p w_p L[i, p] per row (nan without peaks)."""
    log_eps, log_keep = np.log(eps), np.log1p(-eps)
    out = np.full(len(poff), np.nan)
    for i in prange(len(poff)):
        if npk[i] <= 0:
            continue
        acc = 0.0
        for p in range(npk[i]):
            acc += w[qoff[i] + p] * _ll(dens[poff[i] + p], log_eps, log_keep)
        out[i] = acc
    return out


@njit(parallel=True, cache=True)
def group_features(dens, w, starts, poff, qoff, npk, eps):
    """The `COLUMNS` per row; rows sorted by group, `starts` the group boundaries (all rows of a group share
    their query's peak layout)."""
    log_eps, log_keep = np.log(eps), np.log1p(-eps)
    out = np.full((len(poff), 3), np.nan)
    for g in prange(len(starts) - 1):
        a, b = starts[g], starts[g + 1]
        M, P, qo = b - a, npk[a], qoff[a]
        if P <= 0:
            continue
        L = np.empty((M, P))
        for i in range(M):
            for p in range(P):
                L[i, p] = _ll(dens[poff[a + i] + p], log_eps, log_keep)
        W = 0.0
        for p in range(P):
            W += w[qo + p]
        # Forward posterior over the group.
        lpi = np.zeros(M)
        for i in range(M):
            for p in range(P):
                lpi[i] += w[qo + p] * L[i, p]
        lpi -= lpi.max()
        lpi -= np.log(np.exp(lpi).sum())
        ru, rf, bo = np.zeros(M), np.zeros(M), np.zeros(M)
        col = np.empty(M)
        for p in range(P):
            wp = w[qo + p]
            for i in range(M):
                col[i] = L[i, p]
            mu = col.max()
            su = np.log(np.exp(col - mu).sum()) + mu
            mf = (col + lpi).max()
            sf = np.log(np.exp(col + lpi - mf).sum()) + mf
            for i in range(M):
                ru[i] += wp * M * np.exp(col[i] - su)
                rf[i] += wp * np.exp(col[i] + lpi[i] - sf)
            if M > 1:
                order = np.argsort(col)
                k = 0
                while k < M:  # average ranks over ties
                    e = k
                    while e + 1 < M and col[order[e + 1]] == col[order[k]]:
                        e += 1
                    r = 0.5 * (k + e) / (M - 1)
                    for t in range(k, e + 1):
                        bo[order[t]] += wp * r
                    k = e + 1
            else:
                bo[0] += wp
        for i in range(M):
            out[a + i, 0] = ru[i] / W
            out[a + i, 1] = rf[i] / W
            out[a + i, 2] = bo[i] / W
    return out


def within_group_corr(t: pl.DataFrame, x: np.ndarray) -> float:
    """Mean Pearson correlation of `x` with the cached `fwd_ll` within (query, formula) groups."""
    d = t.select("qid", "formula", "fwd_ll").with_columns(pl.Series("x", x).fill_nan(None)).drop_nulls()
    c = d.group_by("qid", "formula").agg(r=pl.corr("fwd_ll", "x"))["r"]
    return float(c.filter(c.is_finite()).to_numpy().mean())


def standalone(t: pl.DataFrame, scores: list[str]) -> dict[str, float]:
    """Each score's same-formula expected-tie RR@25 of the truth (see the module docstring)."""
    g = ["qid", "formula"]
    t = t.filter(pl.col("is_true").any().over(g) & (pl.len().over(g) > 1))
    neg = ~pl.col("is_true")
    out: dict[str, float] = {}
    for c in scores:
        x = pl.col(c).cast(pl.Float64).fill_null(-np.inf)
        above, level = place_expr(x, x.filter(pl.col("is_true")).max())
        r = (t.group_by(g).agg(better=(above & neg).sum(), tied=(level & neg).sum())
             .sort("better").group_by("qid").first())  # a query's truths in several formula groups: the best one
        out[c] = float(expected_rr(r["better"].to_numpy(), r["tied"].to_numpy()).mean())
    out["queries"] = t["qid"].n_unique()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/p5_20261106/p5.parquet")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cands = pl.read_parquet(PEAKS / "cands.parquet")
    queries = pl.read_parquet(PEAKS / "queries.parquet").select(
        pl.col("qid").cast(pl.UInt32), pl.col("peak_off").alias("qoff"), pl.col("n_peaks").alias("qn"))
    t = pl.read_parquet(SHORT, columns=["qid", "ik14", "formula", "is_true", "fwd_ll", "fwd_readout", "rank_score"])
    n = t.height
    t = (t.join(cands, on=["qid", "ik14"], how="left").join(queries, on="qid", how="left")
         .with_columns(has=pl.col("n_peaks").is_not_null()).sort("qid", "formula", "has", "ik14"))
    assert t.height == n, "a peak table repeats a key"
    assert t["qoff"].null_count() == 0, "a shortlist query has no peaks entry"
    has = t["has"]
    assert (t.filter(has)["n_peaks"] == t.filter(has)["qn"]).all(), "a candidate's peaks differ from its query's"
    poff = t["peak_off"].fill_null(0).to_numpy()
    npk = t["n_peaks"].fill_null(0).to_numpy()
    qoff = t["qoff"].to_numpy()
    # The few rows the forward model could not score form their own groups, left null like their `fwd_ll`.
    gid = t.select(pl.struct("qid", "formula", "has").rank("dense") - 1).to_series().to_numpy()
    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1], True])
    dens = np.load(PEAKS / "dens.npy", mmap_mode="r").astype(np.float32)
    w = np.load(PEAKS / "w.npy").astype(np.float64)
    print(f"{len(t)} rows, {has.sum()} with peaks, {len(starts) - 1} groups; load {time.time() - t0:.0f}s", flush=True)

    corr = {eps: within_group_corr(t, loglik(dens, w, poff, qoff, npk, eps)) for eps in EPS_GRID}
    eps = max(corr, key=lambda e: corr[e])
    print("eps -> within-group corr with fwd_ll:", {k: round(v, 4) for k, v in corr.items()}, "chosen", eps, flush=True)

    f = group_features(dens, w, starts, poff, qoff, npk, eps)
    out = t.select("qid", "ik14").with_columns(pl.Series(c, f[:, k]).fill_nan(None) for k, c in enumerate(COLUMNS))
    out.write_parquet(args.out)
    print(out.describe(), flush=True)
    scores = ["fwd_ll", "fwd_readout", "rank_score", *COLUMNS]
    print("same-formula expected-tie RR@25:", {k: round(v, 4) for k, v in
                                                standalone(pl.concat([t, out.drop("qid", "ik14")], how="horizontal"),
                                                           scores).items()}, flush=True)
    print(f"wrote {args.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
