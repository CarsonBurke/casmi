"""Ranking metrics for candidate tables: MRR@25 per pool and class, and the class-mix headline.

Query weights. Every query starts with its pool's weight shared equally within its (pool, class)
cell, and each class is then scaled to its test share, so the headline is a class-mix-weighted MRR
over pool-balanced queries. C2 queries are also reweighted by the truth's literature count. A test
C2 structure has no public spectra by definition, and such structures are far less studied than
eval C2 truths, which are simulated by withholding the spectra of structures that have them. Among
COCONUT/LOTUS structures with no library spectra, literature counts are 0 / 1-2 / 3-9 / 10-99 / 100+
in 47 / 24 / 21 / 8 / 1 % of cases. Eval C2 truths have median counts of 6 (`pub`) and ~500 (`np`),
so a popularity prior looks far stronger on the eval than it can be on the test. `c2_obscurity` = a
moves the C2 literature-bin distribution a fraction a of the way toward that no-spectra
distribution (importance weight 1 - a + a * target / share).

The bin shares are those of the pool-balanced C2 queries of all pools together, not per pool. The
`np` pool has no C2 truth with fewer than 3 papers, so per-pool importance weights would hand the
70 % of the target in those bins to the `np` cell's 2 least-studied queries (effective sample size
4 of 113). Pooled, the obscure bins are represented by the pools that do sample them (`pub`, and
`e180` in training), which assumes that how a method fares on an obscure structure does not depend
on the pool. The other C2 queries of a pool lose weight accordingly, so C2 is not pool-balanced at
a > 0.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.metric import MAX_RANK

HEADLINE_POOLS = {"np": 0.5, "pub": 0.5}
TRAIN_POOLS = {"np": 1.0, "pub": 1.0, "e180": 1.0}
LIT_EDGES = (0.0, 1.0, 3.0, 10.0, 100.0)  # left edges of the literature-count bins
NO_SPECTRA_LIT_SHARE = (0.467, 0.237, 0.208, 0.079, 0.008)
C2_OBSCURITY = 1.0  # calibrated: the prior-only leaderboard probe (0.119) matches the a = 1 prediction (0.148) within noise


def truth_literature(cands: pl.DataFrame) -> pl.DataFrame:
    """(qid, truth_lit): PubChem literature count of each query's true candidate (max over true rows)."""
    if "pc_literature" not in cands.columns:
        return pl.DataFrame(schema={"qid": cands.schema["qid"], "truth_lit": pl.Float64})
    return (cands.filter(pl.col("is_true")).group_by("qid")
            .agg(pl.col("pc_literature").fill_null(0).max().cast(pl.Float64).alias("truth_lit")))


def query_weights(queries: pl.DataFrame, truth_lit: pl.DataFrame | None = None, c2_obscurity: float = C2_OBSCURITY,
                  pools: dict[str, float] = HEADLINE_POOLS) -> pl.DataFrame:
    """(qid, w) for queries in `pools`; each class's weights sum to its test share (see module docstring).

    C2 queries are importance-weighted by their truth's literature bin, with bin shares pooled across
    pools; queries whose truth is not among the candidates (unknown literature) keep their weight.
    """
    q = queries.filter(pl.col("pool").is_in(list(pools))).select("qid", "pool", "cls")
    q = q.join(truth_lit, on="qid", how="left") if truth_lit is not None else q.with_columns(truth_lit=pl.lit(None, pl.Float64))
    b = pl.col("truth_lit").cut(list(LIT_EDGES[1:]), labels=[str(i) for i in range(len(LIT_EDGES))], left_closed=True)
    q = q.with_columns(bin=b.cast(pl.String).cast(pl.Int32),
                       base=pl.col("pool").replace_strict(pools, return_dtype=pl.Float64) / pl.len().over("pool", "cls"))
    known = pl.col("bin").is_not_null()
    share = pl.col("base").sum().over("cls", "bin") / pl.when(known).then(pl.col("base")).sum().over("cls")
    target = pl.col("bin").replace_strict(dict(enumerate(NO_SPECTRA_LIT_SHARE)), default=0.0)
    iw = pl.when((pl.col("cls") == "C2") & known).then(1 - c2_obscurity + c2_obscurity * target / share).otherwise(1.0)
    q = q.with_columns(w=pl.col("base") * iw)
    return q.select("qid", (pl.col("cls").replace_strict(CLASS_MIX, return_dtype=pl.Float64)
                            * pl.col("w") / pl.col("w").sum().over("cls")).alias("w"))


def true_ranks(cands: pl.DataFrame, score: str | pl.Expr) -> pl.DataFrame:
    """Rank of the true structure per query (ties count half); queries without it are absent.

    `cands` has a boolean `is_true` column; several rows may be true (tautomeric forms of the answer
    under different standard InChIKeys). The best-scored true row counts, and other true rows never
    push it down, as in a submission where tautomers are merged.
    """
    expr = pl.col(score) if isinstance(score, str) else score
    scored = cands.select("qid", "is_true", expr.cast(pl.Float64).fill_nan(None).fill_null(-float("inf")).alias("s"))
    truth = scored.filter(pl.col("is_true")).group_by("qid").agg(pl.col("s").max().alias("s_true"))
    return (
        scored.filter(~pl.col("is_true"))
        .join(truth, on="qid", how="right")
        .group_by("qid")
        .agg((1 + (pl.col("s") > pl.col("s_true")).sum() + 0.5 * (pl.col("s") == pl.col("s_true")).sum()).alias("rank"))
    )


def report(cands: pl.DataFrame, queries: pl.DataFrame, score: str | pl.Expr,
           c2_obscurity: float = C2_OBSCURITY) -> tuple[pl.DataFrame, float]:
    """Per (pool, class): MRR@25 (plain and reweighted), top-1, candidate recall and the effective
    number of queries; plus the headline, the weighted MRR over the headline pools.

    `queries` has qid, pool, cls. Queries without the true structure among candidates score 0. The
    per-cell reweighted MRR uses the weights of all pools at equal weight; the headline those of the
    headline pools.
    """
    ranks = true_ranks(cands, score)
    lit = truth_literature(cands)
    w = query_weights(queries, lit, c2_obscurity, pools={p: 1.0 for p in queries["pool"].unique()})
    q = queries.select("qid", "pool", "cls").join(ranks, on="qid", how="left").join(w, on="qid").with_columns(
        rr=pl.when(pl.col("rank") <= MAX_RANK).then(1.0 / pl.col("rank")).otherwise(0.0),
        top1=(pl.col("rank") <= 1).fill_null(False),
        found=pl.col("rank").is_not_null(),
    )
    table = (
        q.group_by("pool", "cls")
        .agg(pl.len().alias("n"), (pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).alias("n_eff"),
             pl.col("rr").mean().alias("mrr"), ((pl.col("w") * pl.col("rr")).sum() / pl.col("w").sum()).alias("mrr_w"),
             pl.col("top1").mean(), pl.col("found").mean().alias("recall"))
        .sort("pool", "cls")
    )
    hw = query_weights(queries, lit, c2_obscurity)
    headline = q.select("qid", "rr").join(hw, on="qid").select((pl.col("w") * pl.col("rr")).sum()).item()
    return table, headline


def headlines(cands: pl.DataFrame, queries: pl.DataFrame, score: str | pl.Expr) -> dict[float, float]:
    """Headline at C2 obscurity 0 (eval as sampled), 0.5 (default) and 1 (no-spectra literature)."""
    return {a: report(cands, queries, score, a)[1] for a in (0.0, 0.5, 1.0)}


def bootstrap(cands: pl.DataFrame, queries: pl.DataFrame, scores: list[str], n: int = 2000,
              c2_obscurity: float = C2_OBSCURITY, seed: int = 0) -> pl.DataFrame:
    """Headline with 90 % bootstrap intervals per score, and paired differences to the first score.

    Queries are resampled with replacement within each (pool, class) cell (cells keep their total
    weight in the headline), the same resample for every score, so differences are paired.
    """
    q = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls")
    w = query_weights(queries, truth_literature(cands), c2_obscurity)
    for s in scores:
        r = true_ranks(cands, s).select("qid", (pl.when(pl.col("rank") <= MAX_RANK).then(1.0 / pl.col("rank"))
                                                .otherwise(0.0)).alias(s))
        q = q.join(r, on="qid", how="left")
    q = q.join(w, on="qid").with_columns(pl.col(scores).fill_null(0.0)).sort("qid")
    rng = np.random.default_rng(seed)
    total = np.zeros((n, len(scores)))
    point = np.zeros(len(scores))
    for _, cell in q.group_by("pool", "cls", maintain_order=True):
        wq = cell["w"].to_numpy()
        rr = cell.select(scores).to_numpy()
        point += wq @ rr
        idx = rng.integers(0, len(wq), (n, len(wq)))
        ws = wq[idx]  # (n, len)
        total += wq.sum() * np.einsum("bq,bqs->bs", ws, rr[idx]) / ws.sum(1, keepdims=True)
    lo, hi = np.quantile(total, [0.05, 0.95], axis=0)
    diff = total - total[:, :1]
    dlo, dhi = np.quantile(diff, [0.05, 0.95], axis=0)
    return pl.DataFrame({"score": scores, "headline": point, "ci90_lo": lo, "ci90_hi": hi,
                         "diff": point - point[0], "diff_ci90_lo": dlo, "diff_ci90_hi": dhi,
                         "p_better": (diff > 0).mean(0)})
