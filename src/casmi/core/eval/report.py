from __future__ import annotations

import numpy as np
import polars as pl

from casmi.core.data.splits import CLASS_MIX
from casmi.core.metric import MAX_RANK, expected_rr, key_counts

HEADLINE_POOLS = {"np": 0.5, "pub": 0.5}
NON_NP_SHARE = 0.22
NP_FREE_SCORES = ("prior",)
TIES = ("midrank", "expected")
TRAIN_POOLS = {"np": 1.0, "pub": 1.0}
POPULARITY_EDGES = (0.0, 1.5, 4.5, 8.0)
COVERAGE_EDGES = (0.0, 0.5, 0.6, 0.7, 0.8)
NO_SPECTRA_SHARE = np.array([
    [0.3216, 0.1036, 0.0234, 0.0120],
    [0.1135, 0.0470, 0.0129, 0.0095],
    [0.0718, 0.0432, 0.0128, 0.0092],
    [0.0436, 0.0389, 0.0103, 0.0078],
    [0.0376, 0.0666, 0.0089, 0.0064],
])
OBSCURITY = 1.0


def prior_score() -> pl.Expr:
    return (pl.col("pc_literature").cast(pl.Float64).fill_null(0).log1p()
            + pl.col("pc_patents").cast(pl.Float64).fill_null(0).log1p()
            + 0.5 * pl.col("pc_synonyms").cast(pl.Float64).fill_null(0).log1p())


def _bin(x: pl.Expr, edges: tuple[float, ...]) -> pl.Expr:
    return x.cut(list(edges[1:]), labels=[str(i) for i in range(len(edges))], left_closed=True).cast(pl.String).cast(pl.Int32)


def popularity_bin(x: pl.Expr) -> pl.Expr:
    return _bin(x, POPULARITY_EDGES)


def coverage_bin(x: pl.Expr) -> pl.Expr:
    return _bin(x, COVERAGE_EDGES)


def truth_popularity(cands: pl.DataFrame) -> pl.DataFrame:
    if "pc_literature" not in cands.columns:
        return pl.DataFrame(schema={"qid": cands.schema["qid"], "truth_pop": pl.Float64})
    return cands.filter(pl.col("is_true")).group_by("qid").agg(prior_score().max().alias("truth_pop"))


def query_weights(queries: pl.DataFrame, truth_pop: pl.DataFrame, obscurity: float = OBSCURITY,
                  pools: dict[str, float] = HEADLINE_POOLS, class_mix: dict[str, float] = CLASS_MIX) -> pl.DataFrame:
    n_pop = len(POPULARITY_EDGES)
    target = {c * n_pop + p: float(NO_SPECTRA_SHARE[c, p]) for c in range(len(COVERAGE_EDGES)) for p in range(n_pop)}
    target |= {-1 - c: float(s) for c, s in enumerate(NO_SPECTRA_SHARE.sum(1))}
    q = (queries.filter(pl.col("pool").is_in(list(pools))).select("qid", "pool", "cls", "nn_lib")
         .join(truth_pop, on="qid", how="left"))
    cov, pop = coverage_bin(pl.col("nn_lib")), popularity_bin(pl.col("truth_pop"))
    q = q.with_columns(cell=pl.when(pl.col("cls") == "C2").then(cov * n_pop + pop).when(pl.col("cls") == "C3").then(-1 - cov),
                       base=pl.col("pool").replace_strict(pools, return_dtype=pl.Float64) / pl.len().over("pool", "cls"))
    cells = (q.filter(pl.col("cell").is_not_null())
             .group_by("cls", "cell").agg(pl.col("base").sum().alias("mass"))
             .with_columns(share=pl.col("mass") / pl.col("mass").sum().over("cls"),
                           target=pl.col("cell").replace_strict(target, return_dtype=pl.Float64))
             .with_columns(target=pl.col("target") / pl.col("target").sum().over("cls")))
    q = q.join(cells.select("cls", "cell", "share", "target"), on=["cls", "cell"], how="left")
    iw = (1 - obscurity + obscurity * pl.col("target") / pl.col("share")).fill_null(1.0)
    q = q.with_columns(w=pl.col("base") * iw)
    return q.select("qid", (pl.col("cls").replace_strict(class_mix, return_dtype=pl.Float64)
                            * pl.col("w") / pl.col("w").sum().over("cls")).alias("w"))


KEY_COLUMNS = ("mkey", "smiles")


def tie_counts(cands: pl.DataFrame, score: str | pl.Expr, workers: int = 8) -> pl.DataFrame:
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
            from casmi.core.eval.candidates import metric_keys

            k = k.to_frame("smiles").join(metric_keys(k.drop_nulls().unique().to_list(), workers), on="smiles",
                                          how="left", maintain_order="left")["key"]
        return k.to_list()

    _, better, tied, _ = key_counts(starts, t["is_true"].to_numpy(), t["s"].to_numpy(), keys_of)
    return pl.DataFrame({"qid": qid[starts], "better": better, "tied": tied},
                        schema={"qid": cands.schema["qid"], "better": pl.UInt32, "tied": pl.UInt32})


def true_ranks(cands: pl.DataFrame, score: str | pl.Expr) -> pl.DataFrame:
    return tie_counts(cands, score).select("qid", (1 + pl.col("better") + 0.5 * pl.col("tied")).alias("rank"))


def reciprocal_ranks(cands: pl.DataFrame, score: str | pl.Expr, ties: str = "midrank") -> pl.DataFrame:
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
    return {a: report(cands, queries, score, a, ties)[1] for a in (0.0, 0.5, 1.0)}


def bootstrap(cands: pl.DataFrame, queries: pl.DataFrame, scores: list[str], n: int = 2000,
              obscurity: float = OBSCURITY, seed: int = 0, ties: str = "midrank") -> pl.DataFrame:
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
        ws = wq[idx]
        total += wq.sum() * np.einsum("bq,bqs->bs", ws, rr[idx]) / ws.sum(1, keepdims=True)
    lo, hi = np.quantile(total, [0.05, 0.95], axis=0)
    diff = total - total[:, :1]
    dlo, dhi = np.quantile(diff, [0.05, 0.95], axis=0)
    return pl.DataFrame({"score": scores, "headline": point, "ci90_lo": lo, "ci90_hi": hi,
                         "diff": point - point[0], "diff_ci90_lo": dlo, "diff_ci90_hi": dhi,
                         "p_better": (diff > 0).mean(0)})
