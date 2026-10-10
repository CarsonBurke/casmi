"""Where a two-stage system loses headline MRR, and what beats the truth when it is outranked.

The headline is a weighted mean of per-query reciprocal ranks (`casmi.eval.report.query_weights`), so its
gap to 1 splits exactly over queries. Each query is scored twice, as in the headline: with its truth as
an NP-database member (`rank_score`) and as a PubChem-only compound (`rank_score_non_np`), mixed by
`NON_NP_SHARE`. All numbers are headline points (query weight x world share x loss) unless marked as a
rate.

Two commands:

`stages` charges each query's loss to one cause, given the stage-1 table and its stage-2 rerank:
  absent     the true structure is not among the candidates (retrieval and generation)
  cut        it is, but stage 1 ranks it beyond the shortlist, which stage 2 never sees
  ranked     it is in the shortlist; the loss is 1 - RR of the final order, split by the final rank
Reciprocal ranks here are the expected term under a random tie break (`casmi.studies.query_rr`). The
`oracle` column is the headline if stage 2 put every shortlisted truth first; `s1` is the stage-1
order's own loss on the same queries.

`errors` reads stage-2 tables only (their shortlist is recoverable: `casmi.rank.above_shortlist` lifts
the shortlisted rows above every other row of the query) and, for each system:
  budget      loss by (pool, class) x cause (absent, cut, truth rank band), with the headline reproduced
              exactly by `casmi.eval.report.report` (ties count half a rank, as the headline does)
  winners     for outranked truths, the top-ranked wrong candidate against the truth: same formula or
              not, Morgan Tanimoto band, more popular (`prior_score`) or not
  removal     the headline if one kind of competitor ranked above the truth were removed (other
              formulas, same formula, Tanimoto >= 0.7, more popular): which confusions cost the most
  formula     formula-level against within-formula ranking: the truth formula's rank among the
              shortlist's formulas, the truth's rank among its isomers, and how many isomers it has
  paired      per pair of systems, the headline difference split by the control's state of each query
              (cause and winner kind) and by transition (gained or lost a first place), with 90 %
              intervals from the headline's cell bootstrap (`casmi.eval.report.bootstrap`)
  forward     forward-model scores alone on the shortlist's isomer sets (truth plus same-formula
              candidates): the eval-distribution counterpart of the joint runs' `fwd_val_hard_mrr`

    CUDA_VISIBLE_DEVICES= .venv/bin/python -m casmi.studies.loss_budget stages [--stage1 ...] [--stage2 ...]
    CUDA_VISIBLE_DEVICES= .venv/bin/python -m casmi.studies.loss_budget errors [--systems name=path ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import morgan_cache, pack_morgan
from casmi.eval.report import (
    HEADLINE_POOLS,
    NON_NP_SHARE,
    prior_score,
    query_weights,
    report,
    truth_popularity,
)
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.studies.query_rr import expected_rr

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "data/eval_v2"
BANDS = ((1, 1, "r1"), (2, 5, "r2_5"), (6, 25, "r6_25"), (26, None, "r26+"))

# --- `errors` -------------------------------------------------------------------------------------------

WORLDS = (("rank_score", 1 - NON_NP_SHARE), ("rank_score_non_np", NON_NP_SHARE))
SYSTEMS = {
    "rank_comb_s2": EVAL / "ranked_rank_comb_s2.parquet",
    "mt_noclip_s2": EVAL / "ranked_mt_noclip_s2.parquet",
    "noclip_fwdrankcomb_s2": EVAL / "ranked_noclip_fwdrankcomb_s2.parquet",
    "v3_frag_s2_rerun": EVAL / "ranked_v3_frag_s2_rerun.parquet",
}
# Splitting a difference by the control's state favours "gains where the control erred, losses where it
# was first" even for pure churn (regression to the mean); the first-place transitions are symmetric.
# (`ranked_v3_frag_s2` and its rerun give identical per-query RRs, so they are no noise floor.)
PAIRS = (("rank_comb_s2", "mt_noclip_s2"), ("noclip_fwdrankcomb_s2", "mt_noclip_s2"),
         ("v3_frag_s2_rerun", "rank_comb_s2"))
# Forward score tables on a system's shortlist: (system whose shortlist they score, name, path, column).
FORWARD = (
    ("mt_noclip_s2", "noclip fwd_ll", EVAL / "scores/fwd_mt_noclip.parquet", "fwd_ll"),
    ("mt_noclip_s2", "rank_comb fwd_ll", EVAL / "scores/fwd_rankcomb_on_noclip.parquet", "fwd_ll"),
    ("mt_noclip_s2", "rank_comb fwd_score", EVAL / "scores/fwd_rankcomb_on_noclip.parquet", "fwd_score"),
    ("rank_comb_s2", "rank_comb fwd_ll (own shortlist)", EVAL / "scores/fwd_rank_comb.parquet", "fwd_ll"),
    ("rank_comb_s2", "rank_comb fwd_score (own shortlist)", EVAL / "scores/fwd_rank_comb.parquet", "fwd_score"),
)
RANK_BANDS = ((2.0, "2"), (3.0, "3-5"), (6.0, "6-20"), (21.0, ">20"))  # left edges of outranked bands
TC_EDGES = (0.4, 0.6, 0.8)  # Tanimoto bands below 1; exactly 1 (Morgan-identical) is its own band
TC_CLOSE = 0.7


def _score(c: str) -> pl.Expr:
    return pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(-np.inf)


def shortlist_rows(ranked: Path, top: int) -> pl.DataFrame:
    """(qid, ik14, is_true, rank_score, rank_score_non_np, short): a stage-2 table's shortlist plus its
    true rows. The shortlist is the top `top` by `rank_score` (stage 2 lifted exactly those rows), and
    every row outside it ranks below all of it, so these rows determine every reciprocal rank."""
    lf = (pl.scan_parquet(ranked).select("qid", "ik14", "is_true", _score("rank_score").alias("rank_score"),
                                         _score("rank_score_non_np").alias("rank_score_non_np"))
          .with_columns(short=pl.col("rank_score").rank("ordinal", descending=True).over("qid") <= top))
    return lf.filter(pl.col("short") | pl.col("is_true")).collect()


def annotate(keys: pl.DataFrame, pool: Path, queries: pl.DataFrame, workers: int) -> pl.DataFrame:
    """(qid, ik14, prior, same, tc): each candidate's popularity, whether it has the truth's formula,
    and its Morgan Tanimoto to the closest of the query's true rows (1 for those)."""
    keys = keys.select("qid", "ik14").unique()
    ann = (pl.scan_parquet(pool).select("qid", "ik14", "formula", "smiles", "pc_literature", "pc_patents", "pc_synonyms")
           .join(keys.lazy(), on=["qid", "ik14"], how="semi")
           .with_columns(prior=prior_score())
           .join(queries.lazy().select("qid", pl.col("formula").alias("t_formula")), on="qid")
           .select("qid", "ik14", "smiles", "prior", same=pl.col("formula") == pl.col("t_formula"))
           .collect())
    truth = pl.scan_parquet(pool).filter(pl.col("is_true")).select("qid", "smiles").collect()
    cache = morgan_cache()
    rows = cache.rows(pl.concat([ann["smiles"], truth["smiles"]]), workers)
    idx, _, off = cache.arrays()
    ann = ann.with_columns(fp=pl.Series(rows[:len(ann)])).drop("smiles")
    truth = truth.with_columns(t_fp=pl.Series(rows[len(ann):])).drop("smiles")
    pairs = ann.select("qid", "ik14", "fp").join(truth, on="qid")
    tc = np.empty(len(pairs))
    a_all, b_all = pairs["fp"].to_numpy(), pairs["t_fp"].to_numpy()
    for lo in range(0, len(pairs), 200_000):
        a = pack_morgan(idx, off, a_all[lo:lo + 200_000])
        b = pack_morgan(idx, off, b_all[lo:lo + 200_000])
        inter = np.bitwise_count(a & b).sum(1, dtype=np.int32)
        union = np.bitwise_count(a).sum(1, dtype=np.int32) + np.bitwise_count(b).sum(1, dtype=np.int32) - inter
        tc[lo:lo + 200_000] = inter / np.maximum(union, 1)
    best = pairs.select("qid", "ik14").with_columns(tc=pl.Series(tc)).group_by("qid", "ik14").agg(pl.col("tc").max())
    return ann.drop("fp").join(best, on=["qid", "ik14"], how="left")


def _rr(above: pl.Expr, tied: pl.Expr) -> pl.Expr:
    """The headline's term: rank 1 + above + tied / 2 (`casmi.eval.report.true_ranks`), 0 beyond MAX_RANK."""
    rank = 1 + above + 0.5 * tied
    return pl.when(rank <= MAX_RANK).then(1.0 / rank).otherwise(0.0)


def tc_band(x: pl.Expr) -> pl.Expr:
    labels = [f"<{TC_EDGES[0]}", *(f"{a}-{b}" for a, b in zip(TC_EDGES, TC_EDGES[1:], strict=False)), f">={TC_EDGES[-1]}"]
    return pl.when(x >= 1.0).then(pl.lit("=1")).otherwise(x.cut(list(TC_EDGES), labels=labels, left_closed=True).cast(pl.String))


def rank_band(rank: pl.Expr) -> pl.Expr:
    out = pl.lit("1")
    for edge, label in RANK_BANDS:
        out = pl.when(rank >= edge).then(pl.lit(label)).otherwise(out)
    return out


def world_states(rows: pl.DataFrame, ann: pl.DataFrame, score: str) -> pl.DataFrame:
    """Per query with a true row, in one truth world: the truth's rank and RR, whether it is shortlisted,
    the winner (best wrong candidate) and its kind, counterfactual RRs without each kind of competitor,
    and the formula-level / within-formula ranks."""
    c = rows.select("qid", "ik14", "is_true", "short", pl.col(score).alias("s")).join(ann, on=["qid", "ik14"], how="left")
    truth = (c.filter(pl.col("is_true")).sort("s", descending=True).group_by("qid").first()
             .select("qid", "ik14", st="s", t_short="short", t_prior="prior").rename({"ik14": "t_ik14"}))
    neg = c.filter(~pl.col("is_true") & pl.col("short")).join(truth, on="qid")
    above, tied = pl.col("s") > pl.col("st"), pl.col("s") == pl.col("st")
    kinds = {"other_formula": ~pl.col("same"), "same_formula": pl.col("same"),
             "close": pl.col("tc").fill_null(0) >= TC_CLOSE, "more_popular": pl.col("prior") > pl.col("t_prior")}
    agg = neg.group_by("qid").agg(
        above=above.sum(), tied=tied.sum(), n_same=pl.col("same").sum(), n_short=pl.len(),
        n_same_above=(above & pl.col("same")).sum(),
        **{f"above_{k}": (above & e).sum() for k, e in kinds.items()},
        **{f"tied_{k}": (tied & e).sum() for k, e in kinds.items()},
    )
    winner = (neg.sort("s", descending=True).group_by("qid").first()
              .select("qid", w_ik14="ik14", w_same="same", w_tc="tc", w_more_popular=pl.col("prior") > pl.col("t_prior")))
    q = truth.join(agg, on="qid", how="left").join(winner, on="qid", how="left").with_columns(
        pl.col("above", "tied", "n_same", "n_short", "n_same_above", *(f"{p}_{k}" for p in ("above", "tied") for k in kinds))
        .fill_null(0))
    rank = 1 + pl.col("above") + 0.5 * pl.col("tied")
    return q.with_columns(
        rank=pl.when(pl.col("t_short")).then(rank),
        rr=pl.when(pl.col("t_short")).then(_rr(pl.col("above"), pl.col("tied"))).otherwise(0.0),
        iso_rr=pl.when(pl.col("t_short")).then(1.0 / (1 + pl.col("n_same_above")
                                                      + 0.5 * pl.col("tied_same_formula"))).otherwise(0.0),
        **{f"rr_wo_{k}": pl.when(pl.col("t_short")).then(_rr(pl.col("above") - pl.col(f"above_{k}"),
                                                             pl.col("tied") - pl.col(f"tied_{k}"))).otherwise(0.0)
           for k in kinds},
    ).with_columns(
        status=pl.when(~pl.col("t_short")).then(pl.lit("cut")).when(pl.col("rank") < 2).then(pl.lit("top1"))
        .otherwise(pl.lit("outranked")),
        band=pl.when(pl.col("t_short")).then(rank_band(pl.col("rank"))),
        winner=pl.when(pl.col("t_short") & (pl.col("rank") >= 2)).then(
            pl.when(pl.col("w_same")).then(pl.lit("same formula")).otherwise(pl.lit("other formula"))),
        w_tc_band=pl.when(pl.col("t_short") & (pl.col("rank") >= 2)).then(tc_band(pl.col("w_tc").fill_null(0))),
    )


def formula_ranks(rows: pl.DataFrame, pool: Path, score: str, queries: pl.DataFrame) -> pl.DataFrame:
    """(qid, formula_rank, n_formulas): the truth formula's rank among the shortlist's formulas, each
    formula scored by its best candidate (ties half), for queries whose truth is shortlisted."""
    short = rows.filter(pl.col("short")).select("qid", "ik14", "is_true", pl.col(score).alias("s"))
    f = (pl.scan_parquet(pool).select("qid", "ik14", "formula").join(short.lazy(), on=["qid", "ik14"])
         .join(queries.lazy().select("qid", pl.col("formula").alias("t_formula")), on="qid").collect())
    best = f.group_by("qid", "formula").agg(pl.col("s").max(), (pl.col("formula") == pl.col("t_formula")).first().alias("t"))
    tf = best.filter("t").select("qid", ts="s")
    return (best.filter(~pl.col("t")).join(tf, on="qid", how="right")
            .group_by("qid").agg(formula_rank=1 + (pl.col("s") > pl.col("ts")).sum() + 0.5 * (pl.col("s") == pl.col("ts")).sum(),
                                 n_formulas=1 + pl.col("s").is_not_null().sum()))


def system_states(rows: pl.DataFrame, ann: pl.DataFrame, pool: Path, queries: pl.DataFrame) -> pl.DataFrame:
    """Both truth worlds stacked (column `world`, `share`), over the headline pools' queries; queries
    without a true row get status `absent`."""
    base = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls")
    parts = []
    for score, share in WORLDS:
        s = world_states(rows, ann, score).join(formula_ranks(rows, pool, score, queries), on="qid", how="left")
        parts.append(base.join(s, on="qid", how="left").with_columns(
            world=pl.lit(score), share=pl.lit(share), rr=pl.col("rr").fill_null(0.0),
            status=pl.col("status").fill_null("absent"),
            **{c: pl.col(c).fill_null(0.0) for c in s.columns if c.startswith("rr_wo_") or c == "iso_rr"}))
    return pl.concat(parts, how="diagonal_relaxed")


def cell_bootstrap(q: pl.DataFrame, cols: list[str], n: int = 2000, seed: int = 0) -> np.ndarray:
    """(n, len(cols)) resampled headline-point totals of per-query values `cols` (each query's term is
    w x value), resampling queries within (pool, class) cells as `casmi.eval.report.bootstrap` does."""
    rng = np.random.default_rng(seed)
    total = np.zeros((n, len(cols)))
    for _, cell in q.sort("qid").group_by("pool", "cls", maintain_order=True):
        wq = cell["w"].to_numpy()
        v = cell.select(cols).to_numpy()
        idx = rng.integers(0, len(wq), (n, len(wq)))
        ws = wq[idx]
        total += wq.sum() * np.einsum("bq,bqs->bs", ws, v[idx]) / ws.sum(1, keepdims=True)
    return total


def with_ci(q: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Point totals (headline points) of `cols` with 90 % cell-bootstrap intervals."""
    boot = cell_bootstrap(q, cols)
    point = q.select((pl.col(c) * pl.col("w")).sum() for c in cols).row(0)
    lo, hi = np.quantile(boot, [0.05, 0.95], axis=0)
    return pl.DataFrame({"term": cols, "points": point, "ci90_lo": lo, "ci90_hi": hi, "p_pos": (boot > 0).mean(0)})


def per_query(st: pl.DataFrame, value: pl.Expr, name: str) -> pl.DataFrame:
    """(qid, name): `value` mixed over the truth worlds by their shares."""
    return st.group_by("qid").agg((pl.col("share") * value).sum().alias(name))


def bucket() -> pl.Expr:
    """A query-world's state: cause, or for outranked truths the winner's formula and Tanimoto kind."""
    return (pl.when(pl.col("status") != "outranked").then(pl.col("status"))
            .otherwise(pl.concat_str(pl.lit("out: "), pl.col("winner"), pl.lit(", tc "), pl.col("w_tc_band"))))


def summarize(name: str, st: pl.DataFrame, w: pl.DataFrame) -> None:
    s = st.join(w, on="qid").with_columns(pts=pl.col("w") * pl.col("share"))
    headline = s.select((pl.col("pts") * pl.col("rr")).sum()).item()
    print(f"\n=== {name}: headline {headline:.4f}, loss {1 - headline:.4f} (headline points) ===")
    loss = pl.col("pts") * (1 - pl.col("rr"))
    cause = pl.when(pl.col("status") == "outranked").then(pl.concat_str(pl.lit("rank "), pl.col("band"))).otherwise(pl.col("status"))
    t = (s.with_columns(cause=cause).group_by("pool", "cls", "cause").agg(loss.sum().alias("loss"))
         .pivot("cause", index=["pool", "cls"], values="loss").fill_null(0.0))
    order = [c for c in ("absent", "cut", "top1", "rank 2", "rank 3-5", "rank 6-20", "rank >20") if c in t.columns]
    t = t.select("pool", "cls", *order).sort("pool", "cls")
    cell = s.group_by("pool", "cls").agg(pl.col("pts").sum().alias("w"), (pl.col("pts") * pl.col("rr")).sum().alias("headline"),
                                         (pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).alias("n_eff"),
                                         pl.col("qid").n_unique().alias("n"))
    t = t.join(cell, on=["pool", "cls"]).sort("pool", "cls")
    tot = t.select(pl.lit("all").alias("pool"), pl.lit("").alias("cls"), *(pl.col(c).sum() for c in t.columns[2:]))
    print("budget: loss by cause (top1 = the half-rank loss of ties at the top)")
    print(pl.concat([t, tot], how="vertical_relaxed").drop("n_eff"))

    out = s.filter(pl.col("status") == "outranked")
    print(f"winners: outranked truths, loss by the top wrong candidate's kind (outranked loss {out.select(loss.sum()).item():.4f})")
    for keys in (["winner"], ["winner", "w_tc_band"], ["winner", "w_more_popular"], ["cls", "winner"], ["band", "winner"]):
        print(out.group_by(keys).agg(pl.len().alias("n_qw"), pl.col("pts").sum().alias("weight"),
                                     loss.sum().alias("loss"), (loss.sum() / pl.col("pts").sum()).alias("loss_rate"))
              .sort(keys))

    print("removal: headline if competitors of one kind ranked above the truth were removed (gain over the headline)")
    rm = {k: (pl.col("pts") * (pl.col(f"rr_wo_{k}") - pl.col("rr"))).sum()
          for k in ("other_formula", "same_formula", "close", "more_popular")}
    print(s.group_by("cls").agg(**rm).sort("cls"))
    print(s.select(**rm))

    found = s.filter(pl.col("status") != "absent")
    print("formula: truth-formula rank among shortlist formulas, and within-formula (isomer) RR, found truths")
    print(found.filter(pl.col("status") != "cut").group_by("cls").agg(
        pl.col("pts").sum().alias("weight"),
        ((pl.col("formula_rank") < 2).cast(pl.Float64) * pl.col("pts")).sum().truediv(pl.col("pts").sum()).alias("formula_top1"),
        ((1 / pl.col("formula_rank")) * pl.col("pts")).sum().truediv(pl.col("pts").sum()).alias("formula_mrr"),
        (pl.col("iso_rr") * pl.col("pts")).sum().truediv(pl.col("pts").sum()).alias("isomer_mrr"),
        ((pl.col("n_same") == 0).cast(pl.Float64) * pl.col("pts")).sum().truediv(pl.col("pts").sum()).alias("no_isomers"),
        pl.col("n_same").median().alias("n_iso_median"), pl.col("n_same").quantile(0.9).alias("n_iso_p90"),
        pl.col("n_formulas").median().alias("n_formulas_median"),
    ).sort("cls"))
    print("formula: weighted share of shortlisted-truth queries by isomer count in the shortlist")
    print(found.filter(pl.col("status") != "cut").with_columns(
        iso=pl.col("n_same").cut([1, 5, 20, 100], labels=["0", "1-4", "5-19", "20-99", "100+"], left_closed=True))
        .group_by("iso").agg(pl.len().alias("n_qw"), pl.col("pts").sum().alias("weight"), loss.sum().alias("loss"),
                             (pl.col("pts") * (pl.col("rr_wo_other_formula") - pl.col("rr"))).sum().alias("gain_wo_other"),
                             (pl.col("pts") * (pl.col("rr_wo_same_formula") - pl.col("rr"))).sum().alias("gain_wo_same"))
        .sort("iso"))


def paired(a: str, b: str, sa: pl.DataFrame, sb: pl.DataFrame, w: pl.DataFrame, queries: pl.DataFrame) -> None:
    """The headline difference a - b split by b's state of each query, with cell-bootstrap intervals."""
    print(f"\n=== paired: {a} - {b} ===")
    j = (sb.select("qid", "world", "share", "status", "winner", "w_tc_band", "w_more_popular", "rank", "band", "rr", "n_same")
         .join(sa.select("qid", "world", pl.col("rr").alias("rr_a"), pl.col("status").alias("status_a"),
                         pl.col("winner").alias("winner_a"), pl.col("rank").alias("rank_a")), on=["qid", "world"])
         .with_columns(d=pl.col("rr_a") - pl.col("rr")))
    base = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls").join(w, on="qid")

    def split(label: str, key: pl.Expr) -> None:
        jj = j.with_columns(k=key)
        names = sorted(jj["k"].drop_nulls().unique().to_list())
        cols = jj.group_by("qid").agg(*((pl.col("share") * pl.col("d") * (pl.col("k") == n).cast(pl.Float64)).sum().alias(n) for n in names))
        q = base.join(cols, on="qid", how="left").fill_null(0.0)
        q = q.with_columns(total=pl.sum_horizontal(names))
        size = jj.join(w, on="qid").group_by("k").agg(pl.len().alias("n_qw"), (pl.col("w") * pl.col("share")).sum().alias("weight"),
                                                     (pl.col("d") != 0).sum().alias("n_changed"))
        print(f"by {label}:")
        print(with_ci(q, [*names, "total"]).join(size.rename({"k": "term"}), on="term", how="left"))

    split(f"{b}'s state", bucket())
    split(f"{b}'s winner and popularity", pl.when(pl.col("status") == "outranked").then(
        pl.concat_str(pl.col("winner"), pl.when(pl.col("w_more_popular")).then(pl.lit(", more popular")).otherwise(pl.lit(", less popular"))))
        .otherwise(pl.col("status")))
    top1, top1_a = pl.col("rank") < 2, pl.col("rank_a") < 2
    split("transition (first place)", pl.when(top1 & top1_a).then(pl.lit("both top1"))
          .when(top1 & ~top1_a.fill_null(False)).then(pl.lit("lost top1"))
          .when(~top1.fill_null(False) & top1_a).then(pl.lit("gained top1"))
          .otherwise(pl.lit("neither top1")))
    split("class", pl.col("qid").replace_strict(dict(zip(base["qid"], base["cls"], strict=True)), default=None))


def forward_isomers(rows: dict[str, pl.DataFrame], ann: pl.DataFrame, w: pl.DataFrame, queries: pl.DataFrame) -> None:
    """Forward scores alone on each shortlisted truth's isomer set (truth plus its same-formula shortlist
    candidates; queries with at least one): headline-weighted MRR, paired against the first entry."""
    print("\n=== forward: isomer-set MRR of forward scores alone, NP world, queries with >= 1 isomer in the shortlist ===")
    base = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls").join(w, on="qid")
    vals = {}
    for system, name, path, col in [*FORWARD, *((s, f"{s} rank_score", None, "rank_score") for s in ("mt_noclip_s2", "rank_comb_s2"))]:
        r = rows[system].filter(pl.col("short")).join(ann.select("qid", "ik14", "same"), on=["qid", "ik14"])
        r = r.filter(pl.col("is_true") | pl.col("same"))
        if path is not None:
            r = r.join(pl.read_parquet(path, columns=["qid", "ik14", col]), on=["qid", "ik14"], how="left")
        r = r.with_columns(s=_score(col))
        t = r.filter("is_true").group_by("qid").agg(pl.col("s").max().alias("st"))
        rr = (r.filter(~pl.col("is_true")).join(t, on="qid").group_by("qid")
              .agg(rr=1.0 / (1 + (pl.col("s") > pl.col("st")).sum() + 0.5 * (pl.col("s") == pl.col("st")).sum())))
        vals[(system, name)] = rr
    for system in ("mt_noclip_s2", "rank_comb_s2"):
        names = [n for s, n in vals if s == system]
        q = base
        for n in names:
            q = q.join(vals[(system, n)].rename({"rr": n}), on="qid", how="inner")
        q = q.with_columns(w=pl.col("w") / pl.col("w").sum())  # a weighted mean over these queries
        print(f"shortlist of {system}: {len(q)} queries, n_eff {q.select(pl.col('w').sum() ** 2 / (pl.col('w') ** 2).sum()).item():.0f}")
        ref = names[0]
        q = q.with_columns(*(pl.col(n).sub(pl.col(ref)).alias(f"{n} - {ref}") for n in names[1:]))
        print(with_ci(q, [*names, *(f"{n} - {ref}" for n in names[1:])]))
        print("by class:", q.group_by("cls").agg(*((pl.col(n) * pl.col("w")).sum() / pl.col("w").sum() for n in names)).sort("cls"))


def forward_pairs(states: dict[str, pl.DataFrame], rows: dict[str, pl.DataFrame], ann: pl.DataFrame,
                  w: pl.DataFrame, queries: pl.DataFrame, control: str = "mt_noclip_s2") -> None:
    """Do the forward heads order the confusions that cost headline? NP world, the control's stage-2
    order. Per query whose truth stage 2 outranks with a same-formula winner, weighted by w x loss:
      winner      the forward head scores the truth above the stage-2 winner (ties half)
      above_set   share of the same-formula candidates stage 2 ranks above the truth that the forward
                  head scores below it
    and, per control state (first or outranked), the forward head's isomer-set RR (untruncated): whether
    its gains fall where stage 2 already ranks the truth first."""
    print(f"\n=== forward on {control}'s confusions (NP world) ===")
    st = states[control].filter(pl.col("world") == "rank_score")
    base = queries.filter(pl.col("pool").is_in(list(HEADLINE_POOLS))).select("qid", "pool", "cls").join(w, on="qid")
    r = (rows[control].filter(pl.col("short")).select("qid", "ik14", "is_true", s2=pl.col("rank_score"))
         .join(ann.select("qid", "ik14", "same"), on=["qid", "ik14"]).filter(pl.col("is_true") | pl.col("same")))
    heads = [(name, path, col) for system, name, path, col in FORWARD if system == control]
    for name, path, col in heads:
        r = r.join(pl.read_parquet(path, columns=["qid", "ik14", col]).rename({col: name}), on=["qid", "ik14"], how="left")
    r = r.with_columns(_score(n).alias(n) for n, _, _ in heads)
    truth = st.filter(pl.col("t_short")).select("qid", "t_ik14", "w_ik14", "w_same", "status", "rr")
    t = r.join(truth, left_on=["qid", "ik14"], right_on=["qid", "t_ik14"]).select("qid", pl.col("s2").alias("s2_t"), *(pl.col(n).alias(f"t:{n}") for n, _, _ in heads))
    wn = r.join(truth, left_on=["qid", "ik14"], right_on=["qid", "w_ik14"]).select("qid", *(pl.col(n).alias(f"w:{n}") for n, _, _ in heads))
    neg = r.filter(~pl.col("is_true")).join(t, on="qid")
    agg = neg.group_by("qid").agg(
        *((pl.col(n) < pl.col(f"t:{n}")).filter(pl.col("s2") > pl.col("s2_t")).mean().alias(f"above_set:{n}")
          for n, _, _ in heads),
        *((1.0 / (1 + (pl.col(n) > pl.col(f"t:{n}")).sum() + 0.5 * (pl.col(n) == pl.col(f"t:{n}")).sum())).alias(f"iso_rr:{n}")
          for n, _, _ in heads))
    q = (base.join(truth, on="qid").join(t.drop("s2_t"), on="qid", how="left").join(wn, on="qid", how="left")
         .join(agg, on="qid", how="left"))
    q = q.with_columns(*(((pl.col(f"t:{n}") > pl.col(f"w:{n}")).cast(pl.Float64)
                          + 0.5 * (pl.col(f"t:{n}") == pl.col(f"w:{n}")).cast(pl.Float64)).alias(f"winner:{n}") for n, _, _ in heads))
    conf = q.filter((pl.col("status") == "outranked") & pl.col("w_same")).with_columns(w=pl.col("w") * (1 - pl.col("rr")))
    conf = conf.with_columns(w=pl.col("w") / pl.col("w").sum())
    ref = heads[0][0]
    cols = [f"{m}:{n}" for m in ("winner", "above_set") for n, _, _ in heads]
    conf = conf.with_columns(pl.col(cols).fill_null(0.0))
    diffs = {f"{m}:{n} - {ref}": pl.col(f"{m}:{n}") - pl.col(f"{m}:{ref}") for m in ("winner", "above_set") for n, _, _ in heads[1:]}
    conf = conf.with_columns(**diffs)
    print(f"outranked by a same-formula winner: {len(conf)} queries, loss-weighted means (truth beats winner / beats the isomers above it)")
    print(with_ci(conf, [*cols, *diffs]))
    print("forward isomer-set RR (untruncated) by the control's state, w-weighted mean:")
    iso = [f"iso_rr:{n}" for n, _, _ in heads]
    print(q.filter(pl.col("status").is_in(["top1", "outranked"])).group_by("status").agg(
        pl.len().alias("n"), *((pl.col(c) * pl.col("w")).sum() / pl.col("w").filter(pl.col(c).is_not_null()).sum() for c in iso)))
    for status in ("top1", "outranked"):
        qq = q.filter(pl.col("status") == status).with_columns(pl.col(iso).fill_null(1.0))
        qq = qq.with_columns(w=pl.col("w") / pl.col("w").sum(), d=pl.col(iso[1]) - pl.col(iso[0]),
                             d_score=pl.col(iso[-1]) - pl.col(iso[0]))
        print(f"  {status}: {heads[1][0]} - {ref}, {heads[-1][0]} - {ref}")
        print(with_ci(qq, ["d", "d_score"]))


def errors(args: argparse.Namespace) -> None:
    queries = read_queries(args.queries)
    systems = dict(s.split("=", 1) for s in args.systems) if args.systems else {k: str(v) for k, v in SYSTEMS.items()}
    rows = {name: shortlist_rows(Path(p), args.top) for name, p in systems.items()}
    ann = annotate(pl.concat([r.select("qid", "ik14") for r in rows.values()]), args.pool, queries, args.workers)
    pop = truth_popularity(pl.scan_parquet(args.pool).filter(pl.col("is_true"))
                           .select("qid", "is_true", "pc_literature", "pc_patents", "pc_synonyms").collect())
    w = query_weights(queries, pop)
    states = {}
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=250, fmt_str_lengths=60):
        for name, r in rows.items():
            # The exact headline, as `casmi.eval.report` computes it (shortlist plus true rows suffice:
            # a truth outside the shortlist is below `top` > MAX_RANK rows).
            cands = r.join(pl.scan_parquet(args.pool).filter(pl.col("is_true"))
                           .select("qid", "ik14", "pc_literature", "pc_patents", "pc_synonyms").collect(), on=["qid", "ik14"], how="left")
            print(f"{name}: report() headline {report(cands, queries, 'rank_score')[1]:.4f}")
            states[name] = system_states(r, ann, args.pool, queries)
            summarize(name, states[name], w)
        for a, b in PAIRS:
            if a in states and b in states:
                paired(a, b, states[a], states[b], w, queries)
        if {"mt_noclip_s2", "rank_comb_s2"} <= rows.keys():
            forward_isomers(rows, ann, w, queries)
            forward_pairs(states, rows, ann, w, queries)


# --- `stages` -------------------------------------------------------------------------------------------


def true_position(ranked: Path, score: str) -> pl.DataFrame:
    """(qid, better, tied): negatives scored above / equal to each query's best true row."""
    t = pl.scan_parquet(ranked).select("qid", "is_true", pl.col(score).fill_nan(None).fill_null(-np.inf).alias("s"))
    truth = t.filter(pl.col("is_true")).group_by("qid").agg(pl.col("s").max().alias("st"))
    return (t.filter(~pl.col("is_true")).join(truth, on="qid")
            .group_by("qid").agg(better=(pl.col("s") > pl.col("st")).sum(), tied=(pl.col("s") == pl.col("st")).sum())
            .collect())


def world(stage1: Path, stage2: Path, score: str, top: int) -> pl.DataFrame:
    """Per query with its truth among the candidates: stage-1 and final position, and the final RR."""
    s1, s2 = true_position(stage1, score), true_position(stage2, score)
    out = s1.join(s2, on="qid", suffix="_2").with_columns(
        s1_rank=pl.col("better") + 1 + pl.col("tied") / 2, rank=pl.col("better_2") + 1 + pl.col("tied_2") / 2)
    rr = {k: expected_rr(out[f"better{s}"].to_numpy(), out[f"tied{s}"].to_numpy()) for k, s in (("rr_s1", ""), ("rr", "_2"))}
    # Stage-1 rank beyond the shortlist: ties straddling the cut count by their expected position.
    return out.with_columns(**{k: pl.Series(v) for k, v in rr.items()}, short=pl.col("s1_rank") <= top)


def budget(w: pl.DataFrame, worlds: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Per (pool, cls) and overall: the headline loss by cause, mixed over the two truth worlds."""
    parts = []
    for share, d in worlds.values():
        q = w.join(d, on="qid", how="left").with_columns(found=pl.col("rank").is_not_null())
        loss = 1 - pl.col("rr").fill_null(0)
        cols = {
            "absent": (~pl.col("found")).cast(pl.Float64),
            "cut": (pl.col("found") & ~pl.col("short")).cast(pl.Float64) * loss,
            **{b: (pl.col("found") & pl.col("short") & (pl.col("rank") >= lo)
                   & (pl.col("rank") <= (hi if hi else np.inf))).cast(pl.Float64) * loss for lo, hi, b in BANDS},
            "headline": pl.col("rr").fill_null(0),
            "oracle": (pl.col("found") & pl.col("short")).cast(pl.Float64)
                      + (pl.col("found") & ~pl.col("short")).cast(pl.Float64) * pl.col("rr").fill_null(0),
            "s1": pl.col("rr_s1").fill_null(0),
        }
        parts.append(q.select("qid", "pool", "cls", "w", *((share * e).alias(k) for k, e in cols.items())))
    keys = list(parts[0].columns[4:])
    q = pl.concat(parts).group_by("qid", "pool", "cls", "w").agg(pl.col(k).sum() for k in keys)
    by = (q.group_by("pool", "cls").agg(pl.len().alias("n"), pl.col("w").sum(), *((pl.col(k) * pl.col("w")).sum() for k in keys))
          .sort("pool", "cls"))
    total = by.select(pl.lit("all").alias("pool"), pl.lit("").alias("cls"), pl.col("n").sum(), *(pl.col(k).sum() for k in ["w", *keys]))
    # Loss columns are headline points (sum to 1 - headline within the weight); the per-class rate is col / w.
    return pl.concat([by, total])


def stages(args: argparse.Namespace) -> None:
    queries = read_queries(args.queries)
    pop = truth_popularity(pl.scan_parquet(args.pool).filter(pl.col("is_true")).collect())
    w = query_weights(queries, pop).join(queries.select("qid", "pool", "cls"), on="qid")
    worlds = {s: (share, world(args.stage1, args.stage2, s, args.top)) for s, share in WORLDS}
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=250):
        table = budget(w, worlds)
        print(table)
        print("rates within each cell (loss / weight):")
        print(table.with_columns(pl.exclude("pool", "cls", "n", "w") / pl.col("w")))
        np_world = worlds["rank_score"][1]
        print("NP world, found truths: stage-1 rank quantiles", np_world["s1_rank"].quantile(0.5),
              np_world["s1_rank"].quantile(0.9), "| share beyond top", f"{(~np_world['short']).mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=EVAL / "pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--top", type=int, default=500, help="stage-2 shortlist size per query")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("stages", help="loss by cause across the two stages of one chain")
    st.add_argument("--stage1", type=Path, default=EVAL / "ranked_v3_frag_hn_nosid.parquet")
    st.add_argument("--stage2", type=Path, default=EVAL / "ranked_v3_frag_s2.parquet")
    er = sub.add_parser("errors", help="what outranks the truth in stage-2 tables, per system and paired")
    er.add_argument("--systems", nargs="*", default=None, help="name=path stage-2 tables (default: SYSTEMS)")
    er.add_argument("--workers", type=int, default=8, help="processes for fingerprints missing from the cache")
    args = ap.parse_args()
    (stages if args.cmd == "stages" else errors)(args)


if __name__ == "__main__":
    main()
