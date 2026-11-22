"""Where does the served chain place the truth, score by score and stage by stage, on identical rows?

The served chain (W1) ranks a query's pool by the stage-1 ranker, keeps 500 rows and reranks them by stage 2,
which reads the forward scores too. Here every query whose truth is in that shortlist is read on the same rows
under each score alone (the inverse model's joint score, the forward likelihood, its fixed-gate profile and,
with `--e2s`, the E2S ratios), after stage 1 and after stage 2: the truth's reciprocal rank and rank, the queries
a later stage rescues into the top 1 or 5 and those it loses, and the queries where stage 2 demotes a truth
that a single score had first.

Two row sets, the stages re-ranked within each: `shortlist`, all the query's shortlist rows, and `formula`,
those with the truth's formula (the retired E2S measure's population, but on the served shortlist: the E2S and
profile scores were made on the A3 system's shortlist, and `coverage` says what share of these rows they
have). A row without a score never outranks the truth; a query whose truth lacks one of the scores is left out
of every column (`queries` counts the rest), so the columns are read on identical queries. RR is unweighted and
expected over ties (`casmi.metric.expected_rr`); a rank is the midrank, so a truth tied for first is at 1.5 and
counts as neither top 1 nor first.

    python -m casmi.studies.stage_diagnostic --out data/tmp/serve_20261110/stage_diagnostic.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi.metric import MAX_RANK, expected_rr, place_expr
from casmi.studies.fgate_standalone import CELLS, PROFILE
from casmi.studies.mmp_reach import _markdown
from casmi.studies.poe import QUERIES, ROOT

EVAL = ROOT / "data/eval_v2g"
SINGLES = {"joint_mean": EVAL / "scores/inv_v3_frag.parquet", "fwd_ll": EVAL / "scores/fwd_v2_pk.parquet",
           "gf_ll_80": PROFILE}
E2S = ("e2s_lr", "e2s_tour_lr")
STAGES = ("stage1", "stage2")
TOPS = (1, 5)
KEYS = ["qid", "ik14"]


def table(shortlist: Path, stage1: Path, stage2: Path, singles: dict[str, Path], e2s: Path | None,
          score: str = "rank_score") -> pl.DataFrame:
    """The shortlist's rows (qid, ik14, formula) with the truth label, each single score and the two stages'
    `score`."""
    rows = pl.scan_parquet(shortlist).select(*KEYS, "formula")
    for name, path in (("stage1", stage1), ("stage2", stage2)):
        ranked = pl.scan_parquet(path).select(*KEYS, *(["is_true"] if name == "stage2" else []), pl.col(score).alias(name))
        rows = rows.join(ranked, on=KEYS, how="left")
    for name, path in singles.items():
        rows = rows.join(pl.scan_parquet(path).select(*KEYS, name), on=KEYS, how="left")
    if e2s is not None:
        have = [c for c in E2S if c in pl.scan_parquet(e2s).collect_schema().names()]
        rows = rows.join(pl.scan_parquet(e2s).select(*KEYS, *have), on=KEYS, how="left")
    out = rows.collect(engine="streaming")  # the ranked tables are the whole pool, 30 times the shortlist
    assert out["is_true"].null_count() == 0, "a shortlist row the stage-2 ranking lacks has no truth label"
    return out


def positions(rows: pl.DataFrame, scores: list[str]) -> pl.DataFrame:
    """Per query with a truth among `rows` and per score: the rows strictly better than the query's best truth
    row (`better`), those tied with it, its expected reciprocal rank and midrank. Null where the truth has no
    score; a row without one is neither better nor tied."""
    out = []
    for c in scores:
        x = pl.col(c).cast(pl.Float64).fill_nan(None)
        best = x.filter(pl.col("is_true")).max()
        above, level = place_expr(x, best)
        r = rows.group_by("qid").agg(truths=pl.col("is_true").sum(), best=best,
                                     better=(above & ~pl.col("is_true")).sum(),
                                     tied=(level & ~pl.col("is_true")).sum()).filter(pl.col("truths") > 0)
        rr = expected_rr(r["better"].to_numpy(), r["tied"].to_numpy())
        scored = pl.col("best").is_not_null()
        out.append(r.select("qid", score=pl.lit(c), rr=pl.when(scored).then(pl.Series(rr)),
                            rank=pl.when(scored).then(pl.col("better") + 1 + pl.col("tied") / 2)))
    return pl.concat(out)


def common(pos: pl.DataFrame) -> pl.DataFrame:
    """`pos` without the queries some score does not place."""
    return pos.filter(pl.col("rank").is_not_null().all().over("qid"))


def summary(pos: pl.DataFrame) -> pl.DataFrame:
    """Per cell and score: queries, mean RR, the shares with the truth in the top 1, 5 and `MAX_RANK`, and its
    median rank. `pos` carries the queries' `pool` and `cls`."""
    return pos.group_by("pool", "cls", "score", maintain_order=True).agg(
        queries=pl.len(), rr=pl.col("rr").mean(),
        **{f"top{k}": (pl.col("rank") <= k).mean() for k in (*TOPS, MAX_RANK)}, median_rank=pl.col("rank").median())


def transitions(pos: pl.DataFrame, earlier: str, later: str) -> pl.DataFrame:
    """Per cell: the queries `later` brings into the top 1 and top 5 that `earlier` had outside (`rescued`), those
    it puts out (`lost`), and the change in mean RR."""
    wide = pos.pivot("score", index=["qid", "pool", "cls"], values=["rank", "rr"])
    a, b = pl.col(f"rank_{earlier}"), pl.col(f"rank_{later}")
    moves = {f"{name}_top{k}": ((x > k) & (y <= k)).sum() for k in TOPS for name, x, y in (("rescued", a, b), ("lost", b, a))}
    return wide.group_by("pool", "cls", maintain_order=True).agg(
        queries=pl.len(), **moves, rr_change=(pl.col(f"rr_{later}") - pl.col(f"rr_{earlier}")).mean()).select(
        pl.lit(f"{earlier} -> {later}").alias("stages"), pl.all())


def demotions(pos: pl.DataFrame, singles: list[str], final: str) -> pl.DataFrame:
    """Per cell and single score: the queries that score alone has first, and how many of them `final` places
    below 1, below 5 and below `MAX_RANK`; `any` is the queries some single score has first."""
    wide = pos.pivot("score", index=["qid", "pool", "cls"], values="rank")
    firsts = {c: pl.col(c) <= 1 for c in singles} | {"any": pl.any_horizontal([pl.col(c) <= 1 for c in singles])}
    after = pl.col(final)
    return pl.concat([wide.group_by("pool", "cls", maintain_order=True).agg(
        first=first.sum(), **{f"then_below_{k}": (first & (after > k)).sum() for k in (*TOPS, MAX_RANK)},
        still_first=(first & (after <= 1)).sum()).select("pool", "cls", pl.lit(name).alias("single"), pl.exclude("pool", "cls"))
        for name, first in firsts.items()])


def coverage(rows: pl.DataFrame, scores: list[str]) -> pl.DataFrame:
    """Per score: the share of rows, and of truth rows, that have it."""
    return pl.DataFrame([{"score": c, "rows": rows[c].is_not_null().mean(),
                          "truth_rows": rows.filter("is_true")[c].is_not_null().mean()} for c in scores])


def read(rows: pl.DataFrame, scores: list[str], meta: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """The tables of one row set, on the queries every score places."""
    cells = pl.DataFrame(CELLS, schema=["pool", "cls"], orient="row").with_row_index("cell")
    every = positions(rows, scores).join(meta, on="qid")
    order = pl.DataFrame({"score": scores}).with_row_index("at")
    pos = common(every).join(cells, on=["pool", "cls"]).join(order, on="score").sort("cell", "at", "qid").drop("cell", "at")
    singles = [c for c in scores if c not in STAGES]
    placed = every.group_by("pool", "cls").agg(truth_in_rows=pl.col("qid").n_unique())
    kept = pos.group_by("pool", "cls", maintain_order=True).agg(queries=pl.col("qid").n_unique())
    return {"queries": kept.join(placed, on=["pool", "cls"], maintain_order="left"), "coverage": coverage(rows, scores), "placing": summary(pos),
            "rescues and losses": pl.concat([transitions(pos, a, b) for a, b in
                                             (("joint_mean", "stage1"), ("stage1", "stage2"), ("joint_mean", "stage2"))]),
            "stage 2 on truths a single score has first": demotions(pos, singles, "stage2")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shortlist", type=Path, default=EVAL / "shortlist_v3_frag_nosid_f.parquet")
    ap.add_argument("--stage1", type=Path, default=EVAL / "ranked_v3_frag_hn_nosid.parquet")
    ap.add_argument("--stage2", type=Path, default=EVAL / "ranked_v3frag_g_s2.parquet")
    ap.add_argument("--e2s", type=Path, help="an E2S scores.parquet (the retired casmi.e2s.score's)")
    ap.add_argument("--score", default="rank_score", help="the stages' column: rank_score has a database truth with its "
                    "natural-product annotations, rank_score_non_np without them (`casmi.rank.as_non_np`)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = table(args.shortlist, args.stage1, args.stage2, SINGLES, args.e2s, args.score)
    meta = pl.read_parquet(QUERIES).select("qid", "pool", "cls")
    served = [*SINGLES, *STAGES]
    e2s = [c for c in E2S if c in rows.columns]
    same = rows.filter((pl.col("formula") == pl.col("formula").filter(pl.col("is_true")).first().over("qid")).fill_null(False))
    sets = {"shortlist: every row, served scores": (rows, served), "formula: rows of the truth's formula, served scores": (same, served)}
    if e2s:
        sets["formula: rows of the truth's formula, with E2S (queries E2S places)"] = (same, [*SINGLES, *e2s, *STAGES])
    parts = [f"Served shortlist {args.shortlist.name}, stages by {args.score}: {rows.height} rows, {rows['qid'].n_unique()} queries, "
             f"{rows.filter('is_true')['qid'].n_unique()} with the truth in it. RR@{MAX_RANK} expected over ties, unweighted."]
    for title, (frame, scores) in sets.items():
        for name, result in read(frame, scores, meta).items():
            parts += [f"## {title}: {name}", _markdown(result)]
    text = "\n\n".join(parts) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
