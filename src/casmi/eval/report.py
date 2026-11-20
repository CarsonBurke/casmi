"""Ranking metrics for candidate tables: MRR@25 per pool and class, and the class-mix headline.

Query weights. Every query starts with its pool's weight shared equally within its (pool, class)
cell, and each class is then scaled to its test share, so the headline is a class-mix-weighted MRR
over pool-balanced queries.

Unseen queries (C2, C3) are also importance-weighted toward the structures a test query can have.
A test C2 structure has no public spectra by definition, whereas eval C2/C3 truths are simulated by
withholding the spectra of structures that have them. Such structures are far better known, and they
come in deposited series whose other members stay in the library, so analog evidence and the inverse
model know their neighbourhood. The reference is the COCONUT/LOTUS structures without library spectra
(`casmi.studies.c2_reference`), over two variables:

* popularity, `prior_score` (PubChem literature, patents and synonyms) of the truth, `POPULARITY_EDGES`
  bins: 59 % of the reference in the lowest bin against 17 % of `pub` and 0 % of `np` C2 truths;
* library coverage, `nn_lib` of the query (`casmi.eval.coverage`: Tanimoto of the truth to its nearest
  other library structure), `COVERAGE_EDGES` bins: reference median 0.52 against 0.80 (`np`) and 0.74
  (`pub`) for C2 and C3 truths.

C2 queries are weighted by the joint (coverage, popularity) cell (`NO_SPECTRA_SHARE`); C3 truths are in
no database, so C3 queries are weighted by coverage alone, toward the reference's coverage marginal (a
novel structure is, if anything, further from the library than a known one without spectra, so this is
still optimistic). `obscurity` = a moves the distribution a fraction a of the way toward the reference
(importance weight 1 - a + a * target / share). Reference cells without eval queries drop out (the
class's weights are renormalised).

The cell shares are those of the pool-balanced queries of all pools together, not per pool. The `np`
pool has almost no obscure C2 truths, so per-pool importance weights would hand most of the target to
its few least-known queries. Pooled, the obscure cells are represented by the pools that do sample them,
which assumes that how a method fares on an obscure structure does not depend on the pool. The other
queries of a pool lose weight accordingly, so classes are not pool-balanced at a > 0.

Popularity alone recalibrated the prior-only leaderboard probe (0.119 against 0.148 predicted at a = 1)
but left the full pipeline 0.22 above its leaderboard score (0.545 against 0.325); coverage closes about
half of that (0.449).

Truths outside the NP databases. After reweighting, 99 % of eval C1/C2 truths are COCONUT/LOTUS members
(`pub` is drawn from them). The hidden test's are not: ranking NP-database members first gains 0.050 on
the leaderboard over the prior alone (0.169 against 0.119) but 0.094 offline, which fits a share
`NON_NP_SHARE` of hidden C1/C2 truths that are PubChem compounds as popular as the eval's but in neither
database. A ranker's table (`casmi.rank`) carries `{score}_non_np`, its out-of-fold score with each
query's truths stripped of their NP-database annotations, and a query's reciprocal rank mixes the two
(`reciprocal_ranks`). The prior reads no NP annotation and is unaffected.

Ties. A query's reciprocal rank has two definitions (`TIES`), which differ only when its truth is tied:
"expected", the canonical one (`casmi.metric.expected_rr`: the expectation over tie orders, what a submission
scores), and "midrank", 1 / (1 + above + tied / 2), which understates it (a two-way tie at the top scores 0.667
against 0.75). Every function here defaults to "midrank": the offline headlines recorded through 2026-10-24 and
the frozen gates that call these functions (W2's `gate.py`) use it, and keep it. The posterior judge and LB
calibration (`casmi.studies.query_rr`) have always used "expected". New reporting names its definition
(`casmi.rank` prints both).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.metric import MAX_RANK, expected_rr, key_counts

HEADLINE_POOLS = {"np": 0.5, "pub": 0.5}
# Share of hidden C1/C2 truths outside COCONUT and LOTUS, from the prior and np-prior leaderboard probes
# (np-prior with truths cleared scores 0.012 offline: 0.169 = (1 - f) * 0.213 + f * 0.012). Weakly
# identified: about [0, 0.43] at 90 % (paired LB noise, offline intervals), and the probes cannot place
# the non-members in C1 or C2, nor rule out unpopular non-members instead (about 0.3 within noise).
NON_NP_SHARE = 0.22
NP_FREE_SCORES = ("prior",)  # scores that read no NP-database annotation, unchanged for cleared truths
TIES = ("midrank", "expected")  # definitions of a tied truth's reciprocal rank (module docstring)
TRAIN_POOLS = {"np": 1.0, "pub": 1.0}  # e180 (synthetic chemistry) in training costs 0.024 [0.009, 0.042]
POPULARITY_EDGES = (0.0, 1.5, 4.5, 8.0)  # left edges of the prior_score bins
COVERAGE_EDGES = (0.0, 0.5, 0.6, 0.7, 0.8)  # left edges of the nn_lib bins
# Joint shares of the reference (casmi.studies.c2_reference): rows coverage bins, columns popularity bins.
NO_SPECTRA_SHARE = np.array([
    [0.3216, 0.1036, 0.0234, 0.0120],
    [0.1135, 0.0470, 0.0129, 0.0095],
    [0.0718, 0.0432, 0.0128, 0.0092],
    [0.0436, 0.0389, 0.0103, 0.0078],
    [0.0376, 0.0666, 0.0089, 0.0064],
])
OBSCURITY = 1.0


def prior_score() -> pl.Expr:
    """Database popularity from PubChem literature, patent and synonym counts."""
    return (pl.col("pc_literature").cast(pl.Float64).fill_null(0).log1p()
            + pl.col("pc_patents").cast(pl.Float64).fill_null(0).log1p()
            + 0.5 * pl.col("pc_synonyms").cast(pl.Float64).fill_null(0).log1p())


def _bin(x: pl.Expr, edges: tuple[float, ...]) -> pl.Expr:
    return x.cut(list(edges[1:]), labels=[str(i) for i in range(len(edges))], left_closed=True).cast(pl.String).cast(pl.Int32)


def popularity_bin(x: pl.Expr) -> pl.Expr:
    """Index of the `POPULARITY_EDGES` bin."""
    return _bin(x, POPULARITY_EDGES)


def coverage_bin(x: pl.Expr) -> pl.Expr:
    """Index of the `COVERAGE_EDGES` bin."""
    return _bin(x, COVERAGE_EDGES)


def truth_popularity(cands: pl.DataFrame) -> pl.DataFrame:
    """(qid, truth_pop): `prior_score` of each query's true candidate (max over true rows)."""
    if "pc_literature" not in cands.columns:
        return pl.DataFrame(schema={"qid": cands.schema["qid"], "truth_pop": pl.Float64})
    return cands.filter(pl.col("is_true")).group_by("qid").agg(prior_score().max().alias("truth_pop"))


def query_weights(queries: pl.DataFrame, truth_pop: pl.DataFrame, obscurity: float = OBSCURITY,
                  pools: dict[str, float] = HEADLINE_POOLS, class_mix: dict[str, float] = CLASS_MIX) -> pl.DataFrame:
    """(qid, w) for queries in `pools`; each class's weights sum to its test share `class_mix` (see module
    docstring).

    `queries` has qid, pool, cls and nn_lib; `truth_pop` is `truth_popularity`. C2 queries are
    importance-weighted by their (coverage, popularity) cell, C3 queries by their coverage bin, with cell
    shares pooled across pools; C2 queries whose truth is not among the candidates (unknown popularity)
    keep their weight.
    """
    n_pop = len(POPULARITY_EDGES)
    target = {c * n_pop + p: float(NO_SPECTRA_SHARE[c, p]) for c in range(len(COVERAGE_EDGES)) for p in range(n_pop)}
    target |= {-1 - c: float(s) for c, s in enumerate(NO_SPECTRA_SHARE.sum(1))}  # C3 cells: -1 - coverage bin
    q = (queries.filter(pl.col("pool").is_in(list(pools))).select("qid", "pool", "cls", "nn_lib")
         .join(truth_pop, on="qid", how="left"))
    cov, pop = coverage_bin(pl.col("nn_lib")), popularity_bin(pl.col("truth_pop"))
    q = q.with_columns(cell=pl.when(pl.col("cls") == "C2").then(cov * n_pop + pop).when(pl.col("cls") == "C3").then(-1 - cov),
                       base=pl.col("pool").replace_strict(pools, return_dtype=pl.Float64) / pl.len().over("pool", "cls"))
    cells = (q.filter(pl.col("cell").is_not_null())
             .group_by("cls", "cell").agg(pl.col("base").sum().alias("mass"))
             .with_columns(share=pl.col("mass") / pl.col("mass").sum().over("cls"),
                           target=pl.col("cell").replace_strict(target, return_dtype=pl.Float64))
             .with_columns(target=pl.col("target") / pl.col("target").sum().over("cls")))  # over the occupied cells
    q = q.join(cells.select("cls", "cell", "share", "target"), on=["cls", "cell"], how="left")
    iw = (1 - obscurity + obscurity * pl.col("target") / pl.col("share")).fill_null(1.0)
    q = q.with_columns(w=pl.col("base") * iw)
    return q.select("qid", (pl.col("cls").replace_strict(class_mix, return_dtype=pl.Float64)
                            * pl.col("w") / pl.col("w").sum().over("cls")).alias("w"))


KEY_COLUMNS = ("mkey", "smiles")  # where `tie_counts` reads a row's metric key: given, or of its SMILES (cached)


def tie_counts(cands: pl.DataFrame, score: str | pl.Expr, workers: int = 8) -> pl.DataFrame:
    """(qid, better, tied): the negatives scored above and equal to each query's true structure, one per metric key;
    queries without it are absent.

    `cands` has a boolean `is_true` column and the rows' metric keys (`casmi.chem.metric_key`), given as `mkey` or
    read from `smiles` through the key cache (`casmi.eval.candidates.metric_keys`). The list is read as issued: a
    rival counts once however many drawings (InChIKey-14s) of it the table holds, at its best-scored one, and a row of
    the truth's key is the truth (`casmi.metric.key_counts`; keys are asked only for the rows at or above the truth).
    Several rows may be true (tautomeric forms of the answer under different standard InChIKeys): the best-scored
    true row counts, and other true rows never push it down. NaN and null scores rank last.
    """
    column = next((c for c in KEY_COLUMNS if c in cands.columns), None)
    if column is None:
        raise ValueError(f"tie_counts reads the rows' metric keys from one of {KEY_COLUMNS}; the table has neither "
                         "(docs/validation.md, Readouts: rivals count once per metric key)")
    expr = pl.col(score) if isinstance(score, str) else score
    t = cands.select("qid", "is_true", expr.cast(pl.Float64).fill_nan(None).fill_null(-float("inf")).alias("s"),
                     pl.col(column).alias("k"))
    t = t.filter(pl.col("is_true").any().over("qid")).sort("qid", maintain_order=True)
    if t.height == 0:
        return pl.DataFrame(schema={"qid": cands.schema["qid"], "better": pl.UInt32, "tied": pl.UInt32})
    qid = t["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])

    def keys_of(rows: np.ndarray) -> list[str | None]:
        k = t["k"].gather(rows)
        if column == "smiles":
            from casmi.eval.candidates import metric_keys

            k = k.to_frame("smiles").join(metric_keys(k.drop_nulls().unique().to_list(), workers), on="smiles",
                                          how="left", maintain_order="left")["key"]
        return k.to_list()

    _, better, tied, _ = key_counts(starts, t["is_true"].to_numpy(), t["s"].to_numpy(), keys_of)
    return pl.DataFrame({"qid": qid[starts], "better": better, "tied": tied},
                        schema={"qid": cands.schema["qid"], "better": pl.UInt32, "tied": pl.UInt32})


def true_ranks(cands: pl.DataFrame, score: str | pl.Expr) -> pl.DataFrame:
    """Rank of the true structure per query (ties count half: the midrank); queries without it are absent.
    The best-scored of several true rows counts (`tie_counts`)."""
    return tie_counts(cands, score).select("qid", (1 + pl.col("better") + 0.5 * pl.col("tied")).alias("rank"))


def reciprocal_ranks(cands: pl.DataFrame, score: str | pl.Expr, ties: str = "midrank") -> pl.DataFrame:
    """(qid, rr): each query's MRR@25 term, under the tie definition `ties` (`TIES`; "midrank", the historical
    default, or "expected", the canonical one); queries without the true structure are absent.

    With a `{score}_non_np` column (`casmi.rank`: the score with the query's truths outside the NP
    databases), the term mixes in `NON_NP_SHARE` of that case's reciprocal rank.
    """
    assert ties in TIES, f"ties is one of {TIES}, not {ties!r}"

    def rr(s: str | pl.Expr) -> pl.DataFrame:
        counts = tie_counts(cands, s)
        if ties == "expected":
            return counts.select("qid", pl.Series("rr", expected_rr(counts["better"].to_numpy(), counts["tied"].to_numpy())))
        rank = 1 + pl.col("better") + 0.5 * pl.col("tied")
        return counts.select("qid", pl.when(rank <= MAX_RANK).then(1.0 / rank).otherwise(0.0).alias("rr"))

    out = rr(score)
    if isinstance(score, str) and f"{score}_non_np" in cands.columns:
        alt = rr(f"{score}_non_np").rename({"rr": "rr_non_np"})
        out = out.join(alt, on="qid").select(
            "qid", ((1 - NON_NP_SHARE) * pl.col("rr") + NON_NP_SHARE * pl.col("rr_non_np")).alias("rr"))
    return out


def report(cands: pl.DataFrame, queries: pl.DataFrame, score: str | pl.Expr,
           obscurity: float = OBSCURITY, ties: str = "midrank") -> tuple[pl.DataFrame, float]:
    """Per (pool, class): MRR@25 (plain and reweighted), top-1, candidate recall and the effective
    number of queries; plus the headline, the weighted MRR over the headline pools. A tied truth counts
    under `ties` (`TIES`; under "expected", top-1 is the chance a tie order puts it first).

    `queries` has qid, pool, cls. Queries without the true structure among candidates score 0. The
    per-cell reweighted MRR uses the weights of all pools at equal weight; the headline those of the
    headline pools.
    """
    counts = tie_counts(cands, score).join(reciprocal_ranks(cands, score, ties), on="qid")
    top1 = (pl.col("better") == 0) & (pl.col("tied") == 0) if ties == "midrank" else \
        pl.when(pl.col("better") == 0).then(1 / (1 + pl.col("tied"))).otherwise(0.0)
    pop = truth_popularity(cands)
    w = query_weights(queries, pop, obscurity, pools={p: 1.0 for p in queries["pool"].unique()})
    q = queries.select("qid", "pool", "cls").join(counts, on="qid", how="left").join(w, on="qid").with_columns(
        pl.col("rr").fill_null(0.0),
        top1=top1.fill_null(False),
        found=pl.col("better").is_not_null(),
    )
    table = (
        q.group_by("pool", "cls")
        .agg(pl.len().alias("n"), (pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).alias("n_eff"),
             pl.col("rr").mean().alias("mrr"), ((pl.col("w") * pl.col("rr")).sum() / pl.col("w").sum()).alias("mrr_w"),
             pl.col("top1").mean(), pl.col("found").mean().alias("recall"))
        .sort("pool", "cls")
    )
    hw = query_weights(queries, pop, obscurity)
    headline = q.select("qid", "rr").join(hw, on="qid").select((pl.col("w") * pl.col("rr")).sum()).item()
    return table, headline


def headlines(cands: pl.DataFrame, queries: pl.DataFrame, score: str | pl.Expr,
              ties: str = "midrank") -> dict[float, float]:
    """Headline at obscurity 0 (eval as sampled), 0.5 and 1 (the no-spectra reference; default)."""
    return {a: report(cands, queries, score, a, ties)[1] for a in (0.0, 0.5, 1.0)}


def bootstrap(cands: pl.DataFrame, queries: pl.DataFrame, scores: list[str], n: int = 2000,
              obscurity: float = OBSCURITY, seed: int = 0, ties: str = "midrank") -> pl.DataFrame:
    """Headline with 90 % bootstrap intervals per score, and paired differences to the first score, a tied
    truth counting under `ties` (`TIES`).

    Queries are resampled with replacement within each (pool, class) cell (cells keep their total
    weight in the headline), the same resample for every score, so differences are paired.
    """
    mixed = {s for s in scores if s not in NP_FREE_SCORES and f"{s}_non_np" in cands.columns}
    assert mixed in (set(), set(scores) - set(NP_FREE_SCORES)), \
        f"paired scores must all carry cleared-truth scores (`_non_np`) or none: {sorted(mixed)} of {scores}"
    q = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls")
    w = query_weights(queries, truth_popularity(cands), obscurity)
    for s in scores:
        q = q.join(reciprocal_ranks(cands, s, ties).rename({"rr": s}), on="qid", how="left")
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
