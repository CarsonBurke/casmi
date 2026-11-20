"""Where a two-stage system loses database truths, and how its stage-1 cut treats database rows by popularity.

The never-listed term of the hidden-like loss budget is split into truths that are in a structure database but
cut by stage 1, and truths absent from every database (ABLATIONS.md, "toy-unlisted"). Eval truths alone cannot
measure the first part for the hidden set: an eval truth exists because it was measured, while a hidden DB
truth may have no spectra anywhere. So the cut is read two ways.

* Truths: each query's true rows ranked under every score of the system (stage 1, the final order, their
  NP-cleared copies, inverse evidence alone, the popularity prior alone).
* Pseudo-truths: every non-true database row is a structure the stage-1 ranker scores without a spectrum of
  its own. Their survival of the shortlist cut, by popularity bin, NP membership and window crowding, bounds a
  database truth's from below (a wrong row explains the spectrum no better than the truth would).

`fate` streams the row-aligned tables in query chunks and writes two tables under OUT:

  truth.parquet  per query with a true row: for each score, the count of non-true rows strictly above the best
                 true row and tied with it (`casmi.metric.expected_rr` reads them); who outranks the truth in the
                 final order (NP members, generated non-members, other database rows); the deep-tail probe's
                 counts (rows past the stage-1 cut, NP members ordered first, each part by inverse joint
                 evidence); the attributes of the true row with the best stage-1 score.
  rows.parquet   per (query, popularity bin, NP member, generated) over non-true rows: rows, rows in the
                 stage-1 shortlist, rows in the final top 25.

`report` prints the tables the ABLATIONS entry cites. C2 figures are given raw and reweighted to the
no-spectra reference (`casmi.eval.report.query_weights`, restricted to C2).

Input rows must be sorted by qid and aligned across tables (same (qid, ik14) at every row; asserted on qid per
chunk). Ranks within a query are midranks for survival (1 + above + tied / 2 <= shortlist size) and expected
reciprocal ranks for RR.

    python -m casmi.studies.unlisted fate --out OUT [--pool ... --stage1 ... --final ... --inverse ...]
    python -m casmi.studies.unlisted report --out OUT [--arms c2_decomp.parquet]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import NO_SPECTRA_SHARE, coverage_bin, popularity_bin, prior_score, query_weights
from casmi.metric import MAX_RANK, expected_rr
from casmi.queries import read_queries
from casmi.usage import Scope, process

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "data/eval_v2g"
TOP = 500  # stage-1 shortlist (`casmi.rank.shortlist`)
CHUNK = 250  # queries per streamed chunk
SCORES = ("s1", "s1c", "fin", "finc", "joint", "xe", "prior")
CROWD_EDGES = (50, 100, 200)  # NP-member rows in the window


def segment_starts(qid: np.ndarray) -> np.ndarray:
    """Index of each query's first row; `qid` must be sorted."""
    return np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])


def above_tied(score: np.ndarray, true: np.ndarray, mask: np.ndarray | None, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query: non-true rows selected by `mask` scored strictly above, and equal to, the best true row.
    Queries without a true row compare against -inf."""
    sizes = np.diff(np.r_[starts, len(score)])
    best = np.maximum.reduceat(np.where(true, score, -np.inf), starts)
    t = np.repeat(best, sizes)
    sel = ~true if mask is None else mask & ~true
    return (np.add.reduceat(sel & (score > t), starts).astype(np.int32),
            np.add.reduceat(sel & (score == t), starts).astype(np.int32))


def ordinal_rank(score: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """1-based rank of each row by descending `score` within its query, ties broken by row order."""
    n = len(score)
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    order = np.lexsort((-score, seg))
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    return (pos - np.repeat(starts, np.diff(np.r_[starts, n])) + 1).astype(np.int32)


def _score(c: str) -> pl.Expr:
    return pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(-np.inf)


def read_chunk(paths: dict[str, Path], lo: int, hi: int) -> pl.DataFrame:
    rng = (pl.col("qid") >= lo) & (pl.col("qid") < hi)
    pool = pl.scan_parquet(paths["pool"]).filter(rng).select(
        "qid", "is_true", prior_score().alias("prior"), (pl.col("in_coconut") | pl.col("in_lotus")).alias("np"),
        "in_pubchem", "generated", "guided", "in_library").collect()
    s1 = pl.scan_parquet(paths["stage1"]).filter(rng).select(
        pl.col("qid").alias("q1"), _score("rank_score").alias("s1"), _score("rank_score_non_np").alias("s1c")).collect()
    fin = pl.scan_parquet(paths["final"]).filter(rng).select(
        pl.col("qid").alias("q2"), _score("rank_score").alias("fin"), _score("rank_score_non_np").alias("finc")).collect()
    inv = pl.scan_parquet(paths["inverse"]).filter(rng).select(
        pl.col("qid").alias("q3"), _score("joint_mean").alias("joint"), _score("xe_mean").alias("xe")).collect()
    d = pl.concat([pool, s1, fin, inv], how="horizontal")
    assert d.select(((pl.col("qid") == pl.col("q1")) & (pl.col("qid") == pl.col("q2")) & (pl.col("qid") == pl.col("q3"))).all()).item()
    return d.drop("q1", "q2", "q3")


def chunk_fate(d: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(truth, rows) tables of one chunk (module docstring)."""
    qid = d["qid"].to_numpy()
    assert (np.diff(qid.astype(np.int64)) >= 0).all(), "rows must be sorted by qid"
    starts = segment_starts(qid)
    true, npm, gen = (d[c].to_numpy() for c in ("is_true", "np", "generated"))
    col = {c: d[c].to_numpy() for c in SCORES}
    r1, rf = ordinal_rank(col["s1"], starts), ordinal_rank(col["fin"], starts)
    out: dict[str, np.ndarray] = {"qid": qid[starts]}
    for c in SCORES:
        out[f"{c}_above"], out[f"{c}_tied"] = above_tied(col[c], true, None, starts)
    out["s1_np_above"], out["s1_np_tied"] = above_tied(col["s1"], true, npm, starts)
    out["joint_np_above"], out["joint_np_tied"] = above_tied(col["joint"], true, npm, starts)
    # Who outranks the truth in the final order.
    for name, mask in (("np", npm), ("gen", gen & ~npm), ("db", ~gen & ~npm)):
        out[f"up_{name}"] = above_tied(col["fin"], true, mask, starts)[0]
    # Deep-tail probe: rows past the stage-1 cut, NP members first, each part by inverse joint evidence.
    tail = r1 > TOP
    out["tail_np"] = np.add.reduceat(tail & npm & ~true, starts).astype(np.int32)
    out["tail_np_above"], out["tail_np_tied"] = above_tied(col["joint"], true, tail & npm, starts)
    out["tail_other_above"], out["tail_other_tied"] = above_tied(col["joint"], true, tail & ~npm, starts)
    out["n"] = np.diff(np.r_[starts, len(qid)]).astype(np.int32)
    out["n_db"] = np.add.reduceat(~gen, starts).astype(np.int32)
    out["n_np"] = np.add.reduceat(npm, starts).astype(np.int32)
    attrs = (d.select("qid", "is_true", "s1", "prior", "np", "generated", "guided", "in_pubchem").filter("is_true")
             .sort("qid", "s1", descending=[False, True]).group_by("qid", maintain_order=True).first()
             .select("qid", t_pop="prior", t_np="np", t_gen="generated", t_guided="guided", t_pc="in_pubchem"))
    truth = pl.DataFrame(out).join(attrs, on="qid", how="inner")
    rows = (pl.DataFrame({"qid": qid, "popbin": d.select(popularity_bin(pl.col("prior")))[:, 0].to_numpy().astype(np.int8),
                          "np": npm, "generated": gen, "in500": r1 <= TOP, "in25": rf <= MAX_RANK})
            .filter(pl.Series(~true))
            .group_by("qid", "popbin", "np", "generated").agg(pl.len().alias("rows"), pl.col("in500").sum(), pl.col("in25").sum()))
    return truth, rows


def fate(args: argparse.Namespace) -> None:
    paths = {"pool": args.pool, "stage1": args.stage1, "final": args.final, "inverse": args.inverse}
    n_q = pl.scan_parquet(args.pool).select(pl.col("qid").max()).collect().item() + 1
    truths, rows = [], []
    with Scope() as scope:
        for lo in range(0, n_q, CHUNK):
            t, r = chunk_fate(read_chunk(paths, lo, lo + CHUNK))
            truths.append(t)
            rows.append(r)
            print(lo, process()["peak_rss_gb"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pl.concat(truths).write_parquet(args.out / "truth.parquet")
    pl.concat(rows).write_parquet(args.out / "rows.parquet")
    usage = {"scope": scope.report(), "main": process()}
    (args.out / "fate.usage.json").write_text(json.dumps(usage, indent=1, default=str))
    print(json.dumps(usage, default=str))


def rr(score: str, prefix: str | None = None) -> pl.Expr:
    p = prefix or score
    return pl.struct(f"{p}_above", f"{p}_tied").map_batches(
        lambda s: pl.Series(expected_rr(s.struct.field(f"{p}_above").to_numpy(), s.struct.field(f"{p}_tied").to_numpy())),
        return_dtype=pl.Float64)


def midrank(prefix: str) -> pl.Expr:
    return 1 + pl.col(f"{prefix}_above") + 0.5 * pl.col(f"{prefix}_tied")


def report(args: argparse.Namespace) -> None:
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(260)
    queries = read_queries(args.queries)
    q = queries.select("qid", "pool", "cls", "nn_lib")
    t = pl.read_parquet(args.out / "truth.parquet").join(q, on="qid").with_columns(
        cov=coverage_bin(pl.col("nn_lib")), t_popbin=popularity_bin(pl.col("t_pop")),
        survives=midrank("s1") <= TOP, survives_clr=midrank("s1c") <= TOP,
        **{f"rr_{s}": rr(s) for s in ("fin", "finc", "joint", "prior")})
    rows = pl.read_parquet(args.out / "rows.parquet").join(q.select("qid", "pool"), on="qid")

    print(f"{t.height} queries with a true row of {queries.height}")
    print("== truths: stage-1 survival, final hit@25 and RR, by pool and class")
    print(t.group_by("pool", "cls").agg(pl.len(), pl.col("survives").mean(), (midrank("fin") <= MAX_RANK).mean().alias("hit25"),
                                        pl.col("rr_fin").mean(), pl.col("t_np").mean()).sort("pool", "cls"))
    cut = t.filter(~pl.col("survives"))
    probe = pl.when(pl.col("t_np")).then(midrank("tail_np")).otherwise(pl.col("tail_np") + midrank("tail_other"))
    print(f"== the {cut.height} truths stage 1 cuts, and their place in the deep-tail probe's list")
    print(cut.select("qid", "pool", "cls", "t_np", "t_popbin", "n_np", s1_rank=midrank("s1"), probe_rank=probe)
          .with_columns(probe_rr=pl.when(pl.col("probe_rank") <= MAX_RANK).then(1 / pl.col("probe_rank")).otherwise(0.0)).sort("pool", "qid"))

    print("== pseudo-truths (non-true rows): share in the stage-1 shortlist by popularity bin")
    print(rows.group_by("pool", "np", "generated", "popbin").agg((pl.col("in500").sum() / pl.col("rows").sum()).alias("survives"))
          .pivot(on="popbin", index=["pool", "np", "generated"], values="survives", sort_columns=True).sort("pool", "np", "generated"))
    crowd = pl.col("n_np").cut(list(CROWD_EDGES), left_closed=True).alias("np_rows")
    dark = (rows.filter(pl.col("np"), pl.col("popbin") == 0).group_by("qid").agg(pl.col("rows").sum(), pl.col("in500").sum())
            .join(t.select("qid", "n_np"), on="qid"))
    print("== dark (bin 0) NP pseudo-truths: survival by window crowding (NP-member rows in the window)")
    print(dark.group_by(crowd).agg(pl.len().alias("queries"), pl.col("rows").sum(),
                                   (pl.col("in500").sum() / pl.col("rows").sum()).alias("per_row"),
                                   (pl.col("in500") / pl.col("rows")).mean().alias("per_query")).sort("np_rows"))
    print("overall", dark.select(per_row=pl.col("in500").sum() / pl.col("rows").sum(), per_query=(pl.col("in500") / pl.col("rows")).mean()))

    c2 = t.filter(pl.col("cls") == "C2", pl.col("pool").is_in(["np", "pub"]))
    arms = {"W1": "rr_fin", "W1 cleared": "rr_finc", "prior only": "rr_prior", "inverse only": "rr_joint"}
    if args.arms is not None:
        extra = pl.read_parquet(args.arms).with_columns(pl.col("qid").cast(c2.schema["qid"]))
        named = {"served W1+2c2": "rank_score:canon@2", "c2 pmi@1": "rank_score:pmi@1", "c2 prior@2": "rank_score:prior@2"}
        c2 = c2.join(extra.select("qid", *named.values()), on="qid", how="left")
        arms |= named
    w = query_weights(queries, t.select("qid", truth_pop="t_pop")).join(c2.select("qid"), on="qid")
    c2 = c2.join(w.with_columns(w=pl.col("w") / pl.col("w").sum()), on="qid", how="left")
    n_eff = c2.select(pl.col("w").sum() ** 2 / (pl.col("w") ** 2).sum()).item()
    stats = {"survival": pl.col("survives"), "survival cleared": pl.col("survives_clr"),
             "hit25": midrank("fin") <= MAX_RANK, **{k: pl.col(v) for k, v in arms.items()}}
    print(f"== C2 np+pub ({c2.height} queries, reweighted n_eff {n_eff:.0f}): raw and reweighted to the no-spectra reference")
    print(pl.DataFrame({"stat": list(stats), "raw": [c2.select(e.cast(pl.Float64).mean()).item() for e in stats.values()],
                        "reweighted": [c2.select((e.cast(pl.Float64) * pl.col("w")).sum()).item() for e in stats.values()]}))
    by_rank = pl.col("prior_above").add(0.5 * pl.col("prior_tied")).add(1).cut([1.5, 5.5, 25.5, 100.5, 500.5],
                                                                               labels=["1", "2-5", "6-25", "26-100", "101-500", "500+"])
    for name, key in (("popularity bin", pl.col("t_popbin")), ("popularity rank in the pool", by_rank)):
        print(f"== C2 np+pub RR by the truth's {name}")
        print(c2.group_by(key.alias("key")).agg(pl.len(), *(pl.col(v).mean().alias(k) for k, v in arms.items())).sort("key"))
    darkest = c2.filter(pl.col("cov") == 0, pl.col("t_popbin") == 0)
    print(f"darkest reference cell (coverage bin 0, popularity bin 0): n {darkest.height}, survival {darkest['survives'].mean()}, "
          f"RR {darkest['rr_fin'].mean():.3f}, reference share {NO_SPECTRA_SHARE[0, 0]:.3f}")

    out = c2.filter(midrank("fin") >= 2, pl.col("survives"))
    up = pl.col("up_np") + pl.col("up_gen") + pl.col("up_db")
    print("== who outranks a non-first C2 truth in the final order: shares of the rows above it")
    print(out.group_by("pool", "t_popbin").agg(pl.len(), *((pl.col(c).sum() / up.sum()).alias(c) for c in ("up_np", "up_gen", "up_db")),
                                               midrank("fin").median().alias("median_rank")).sort("pool", "t_popbin"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fate")
    f.add_argument("--pool", type=Path, default=EVAL / "pool.parquet")
    f.add_argument("--stage1", type=Path, default=EVAL / "ranked_v3_frag_hn_nosid.parquet")
    f.add_argument("--final", type=Path, default=EVAL / "ranked_v3frag_g_s2.parquet")
    f.add_argument("--inverse", type=Path, default=EVAL / "scores/inv_v3_frag.parquet")
    r = sub.add_parser("report")
    r.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    r.add_argument("--arms", type=Path, default=None, help="per-query RRs of further systems (columns name:arm)")
    for p in (f, r):
        p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "fate":
        fate(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
