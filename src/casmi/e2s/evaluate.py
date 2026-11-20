"""What a candidate scorer is worth in W1's place: W1's headline with its stage-2 ranking replaced, and the
scorer's standalone same-formula RR@25 beside the forward references.

    python -m casmi.e2s.evaluate --scores scores.parquet --out DIR      # writes DIR/evaluate.json
    python -m casmi.e2s.evaluate --self-check --out DIR                 # writes DIR/self_check.json

The scores table has qid, ik14, `score` and optionally `score_non_np` (the score had the query's truths been
outside the NP databases, `casmi.rank.as_non_np`; without it the twin is `score`). It may cover any part of W1's
stage-2 shortlist and of A3's. A candidate without a score, or with a NaN, ranks below every scored row it is
compared with and ties with the other unscored ones; an infinite score is refused (it would survive neither the
lift nor the centring below). Coverage is reported per table: scored rows of rows, scored truths of truths.

`replacement`: the score orders W1's shortlist (the top `TOP` of stage 1; every formula of a query competes) and
the shortlist is lifted above the rest of the pool exactly as W1's stage 2 is (`casmi.rank.above_stage1` over
`shortlist_view`, the calls `casmi.rank.main` makes). Read beside W1's served table on the same rows by the same
calls:
- the headline at obscurity 1 with the non-NP mix (`casmi.eval.report.report`), under midrank ties (the
  definition W1's recorded .5415 uses) and under expected ties, and the cell table under midrank ties;
- per query, the expected-tie RR without the mix, paired against the `W1` column of the held-out rehearsal's
  strata table (which the served table's own RR is checked to equal): mean difference per cell with a 90% query
  bootstrap interval.

`same_formula`: `casmi.studies.fgate_standalone.per_query` on the rows of (qid, formula) groups that hold a truth:
unweighted RR@25 among the truth's formula, expected over ties, 0 beyond rank 25. Two tables: A3's frozen shortlist
(`fgate_standalone.rows`; references `gf_ll_80`, `fwd_readout`) and W1's shortlist (truth labels from the served
table; references `fwd_ll`, `fwd_readout` of fwd-v2). Two things differ between them besides the rows: A3's
`fwd_readout` column is not fwd-v2's readout file (correlation .9986 on the shared rows, values differ), and only
A3's rows carry the recorded references. The references keep fgate_standalone's policy (an unsupported row is
neutral: the query's mean); the new score's unscored rows are last, as above. Each table is read over every
query ("all") and over the queries with a scored truth ("scored", the references on the same queries).

Recorded reference values on A3 and the population each belongs to: np/pub C2/C3 macro `gf_ll_80` .286 and
`fwd_readout` .329 are the 2,153 queries the first E2S scorers covered (`COVERED`: a truth within the largest atom
bucket); over all 2,212 queries they are .279 and .322. The e180 C2/C3 macros .741 / .759 are the same on both
(every e180 truth is covered). `--self-check` reproduces these and W1's .5415 from W1's own scores.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.report import NON_NP_SHARE, TIES, reciprocal_ranks, report
from casmi.queries import read_queries
from casmi.rank import KEYS, above_stage1, shortlist_view, stage2_shortlist
from casmi.studies.fgate_standalone import CELLS, PROFILE, QUERIES, ROOT, SHORT, per_query, rows

EVAL = ROOT / "data/eval_v2g"
POOL = EVAL / "pool.parquet"
STAGE1 = EVAL / "ranked_v3_frag_hn_nosid.parquet"
SERVED = EVAL / "ranked_v3frag_g_s2.parquet"  # W1
W1_SHORT = EVAL / "shortlist_v3_frag_nosid_f.parquet"
W1_FORWARD = {"fwd_ll": EVAL / "scores/fwd_v2_pk.parquet", "fwd_readout": EVAL / "scores/fwd_v2_readout.parquet"}
STRATA = ROOT / "data/tmp/heldout_rehearsal_20261108/strata/per_query.parquet"
SPLIT_QUERIES = ROOT / "data/splits/queries.parquet"
COVERED = ROOT / "data/tmp/e2s_20261109/j1/score/scores.parquet"  # the rows the first E2S scorers covered
TOP = 500
REFERENCES = {"A3": ("gf_ll_80", "fwd_readout"), "W1": ("fwd_ll", "fwd_readout")}
MACROS = {"np/pub C2/C3 macro": ("np", "pub"), "e180 C2/C3 macro": ("e180",)}
W1_HEADLINE = 0.5415  # midrank ties, non-NP mix, obscurity 1
A3_READOUT_MACRO = {"all": 0.322, "scored": 0.329}  # fwd_readout, np/pub C2/C3: 2,212 queries and `COVERED`'s 2,153
HEADLINE = "MRR@25 headline, obscurity 1, non-NP mix {share:g}, {ties} ties"
PER_QUERY = "per-query RR@25, expected ties, no non-NP mix"
SAME_FORMULA = "same-formula RR@25, unweighted, expected ties"


def read_scores(path: Path) -> pl.DataFrame:
    """(qid, ik14, score, score_non_np) of a scores table: NaN as missing, the twin `score` where the table has
    none."""
    twin = "score_non_np" if "score_non_np" in pl.read_parquet_schema(path) else "score"
    t = pl.read_parquet(path, columns=list({*KEYS, "score", twin})).select(
        pl.col("qid").cast(pl.UInt32), "ik14", pl.col("score").cast(pl.Float64).fill_nan(None),
        pl.col(twin).cast(pl.Float64).fill_nan(None).alias("score_non_np"))
    if t.select(pl.any_horizontal(pl.col("score", "score_non_np").is_infinite().any())).item():
        raise ValueError(f"{path} has infinite scores")
    return t


def attach(table: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """`table` with the scores of its candidates, in its order; a candidate the scores lack has nulls."""
    t = table.join(scores, on=KEYS, how="left", maintain_order="left")
    assert t.height == table.height, "the scores repeat a candidate"
    return t


def last(score: str) -> pl.Expr:
    """`score` with its missing values below every present one of the table (and tied with one another)."""
    low = pl.col(score).min()
    return pl.col(score).fill_null(low - low.abs() - 1).fill_null(0.0)


def coverage(t: pl.DataFrame) -> dict[str, int]:
    """Rows and truths (true rows) of an `attach`ed table, and how many of each carry a score."""
    scored, truth = pl.col("score").is_not_null(), pl.col("is_true")
    return t.select(rows=pl.len(), scored_rows=scored.sum(), truths=truth.sum(), scored_truths=(scored & truth).sum(),
                    queries=pl.col("qid").n_unique(),
                    scored_truth_queries=pl.col("qid").filter(scored & truth).n_unique()).row(0, named=True)


def replaced(stage1: pl.DataFrame, short: np.ndarray, scores: pl.DataFrame,
             bounds: dict[str, float] | None = None) -> tuple[pl.DataFrame, dict[str, int]]:
    """`stage1` with the scores in place of stage 2's on its `short` rows (`casmi.rank.above_stage1`; `bounds`
    with a `shortlist_view`), unscored rows last on the shortlist; and the shortlist's coverage."""
    s = attach(stage1.filter(short).select(*KEYS, "is_true"), scores)
    filled = s.select(last("score"), last("score_non_np"))
    return above_stage1(stage1, short, filled["score"].to_numpy(), filled["score_non_np"].to_numpy(), bounds), coverage(s)


def expected_rr(cands: pl.DataFrame) -> pl.DataFrame:
    """(qid, rr): `PER_QUERY` of a ranked table's `rank_score`; queries without a true row are absent."""
    return reciprocal_ranks(cands.select("qid", "is_true", "mkey", s=pl.col("rank_score")), "s", ties="expected")


def paired(d: pl.DataFrame, rng: np.random.Generator, draws: int = 2000) -> dict[str, dict]:
    """Mean of rr - rr_ref with its 90% query-bootstrap interval over the queries of `d` (qid, pool, cls, rr,
    rr_ref): all, each pool x class cell, and the pooled np/pub and e180 C2/C3 queries. Empty cells are left out."""
    c23 = pl.col("cls").is_in(["C2", "C3"])
    cells = {"all": pl.lit(True)} | {f"{p}/{k}": (pl.col("pool") == p) & (pl.col("cls") == k) for p, k in CELLS}
    cells |= {"np/pub C2/C3": pl.col("pool").is_in(["np", "pub"]) & c23, "e180 C2/C3": (pl.col("pool") == "e180") & c23}
    out = {}
    for name, where in cells.items():
        diff = d.filter(where).select(pl.col("rr") - pl.col("rr_ref")).to_series().to_numpy()
        if len(diff):
            boot = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(1)
            out[name] = {"n": len(diff), "diff": float(diff.mean()), "ci90": np.quantile(boot, [.05, .95]).tolist()}
    return out


def replacement(scores: pl.DataFrame) -> dict:
    """W1 with `scores` as its stage 2, beside W1 as served (module docstring)."""
    queries = read_queries(SPLIT_QUERIES)
    view, short, bounds = shortlist_view(*stage2_shortlist(POOL, STAGE1, TOP))
    new, cover = replaced(view, short, scores, bounds)
    served = pl.scan_parquet(SERVED).select(*KEYS, "rank_score", "rank_score_non_np").join(
        view.lazy().select(KEYS), on=KEYS, how="semi").collect()
    w1 = attach(view.drop("rank_score", "rank_score_non_np"), served)
    systems = {"new": new, "W1": w1}
    tables = {name: report(cands, queries, "rank_score", 1.0, "midrank")[0] for name, cands in systems.items()}
    cells = tables["new"].join(tables["W1"].select("pool", "cls", "mrr", "mrr_w", "top1"), on=["pool", "cls"], suffix="_W1")
    strata = pl.read_parquet(STRATA, columns=["qid", "pool", "cls", "W1"]).rename({"W1": "rr_ref"})
    rr = {name: strata.join(expected_rr(cands), on="qid", how="left").with_columns(pl.col("rr").fill_null(0.0))
          for name, cands in systems.items()}
    return {
        "shortlist": cover | {"truths_off_shortlist": view.filter(pl.col("is_true") & ~pl.Series(short)).height},
        "headline": {HEADLINE.format(share=NON_NP_SHARE, ties=ties): {
            name: report(cands, queries, "rank_score", 1.0, ties)[1] for name, cands in systems.items()} for ties in TIES},
        "cells": {"definition": f"midrank ties; mrr and mrr_w (obscurity 1) with the non-NP mix {NON_NP_SHARE:g}, top1 "
                                "without it; recall: the truth is a candidate",
                  "rows": cells.select("pool", "cls", "n", "n_eff", "recall", "mrr_W1", "mrr", "mrr_w_W1", "mrr_w",
                                       "top1_W1", "top1").to_dicts()},
        "paired": {"definition": f"new - W1, {PER_QUERY}; mean with a 90% query-bootstrap interval; a truth that is "
                                 "no candidate scores 0",
                   "served_table_vs_W1_column_max_abs": rr["W1"].select((pl.col("rr") - pl.col("rr_ref")).abs().max()).item(),
                   "cells": paired(rr["new"], np.random.default_rng(0))},
    }


def truth_groups(t: pl.DataFrame) -> pl.DataFrame:
    """The rows of the (qid, formula) groups that hold a truth: what a same-formula rank is read on."""
    return t.filter(pl.col("is_true").any().over("qid", "formula"))


def formula_rows(table: str) -> pl.DataFrame:
    """The truth-present formula groups of A3's or W1's shortlist with that table's `REFERENCES`."""
    if table == "A3":
        t = rows().drop("smiles")
        refs = {"fwd_readout": SHORT, "gf_ll_80": PROFILE}
    else:
        t = pl.read_parquet(W1_SHORT, columns=[*KEYS, "formula"])
        truth = pl.scan_parquet(SERVED).select(*KEYS, "is_true").join(t.lazy().select(KEYS), on=KEYS, how="semi").collect()
        t = truth_groups(t.join(truth, on=KEYS, how="left", maintain_order="left"))
        refs = W1_FORWARD
    for name, path in refs.items():
        t = t.join(pl.read_parquet(path, columns=[*KEYS, name]), on=KEYS, how="left", maintain_order="left")
    return t


def cells(r: pl.DataFrame) -> dict[str, dict]:
    """Query count and mean RR per cell of per-query `r` (qid, pool, cls, rr), and the equal-cell C2/C3 macros
    (None where a cell has no query)."""
    by = {"all": r, "e180": r.filter(pl.col("pool") == "e180")}
    by |= {f"{p}/{k}": r.filter((pl.col("pool") == p) & (pl.col("cls") == k)) for p, k in CELLS}
    out = {name: {"n": cell.height, "rr25": cell["rr"].mean()} for name, cell in by.items()}
    for name, pools in MACROS.items():
        values = [out[f"{p}/{k}"]["rr25"] for p in pools for k in ("C2", "C3")]
        out[name] = {"rr25": None if None in values else float(np.mean(values))}
    return out


def same_formula(t: pl.DataFrame, scores: pl.DataFrame, references: tuple[str, ...], meta: pl.DataFrame) -> dict:
    """`SAME_FORMULA` of the score and the `references` columns of `t` (qid, ik14, formula, is_true; its
    truth-present groups are read), per cell of `meta` (qid, pool, cls), over all queries and over those with a
    scored truth; and the score's paired differences to each reference."""
    t = attach(truth_groups(t), scores.select(*KEYS, "score"))
    out = {"definition": f"{SAME_FORMULA}; unscored rows of the score last, of a reference neutral", "coverage": coverage(t)}
    scored = t.filter(pl.col("is_true") & pl.col("score").is_not_null())["qid"].unique()
    t = t.with_columns(last("score"))
    rng = np.random.default_rng(0)
    for name, frame in (("all", t), ("scored", t.filter(pl.col("qid").is_in(scored.implode())))):
        if frame.height:
            rr = {c: per_query(frame, c).join(meta, on="qid") for c in (*references, "score")}
            out[name] = {"cells": {c: cells(r) for c, r in rr.items()},
                         "paired": {f"score - {c}": paired(rr["score"].join(rr[c].select("qid", rr_ref="rr"), on="qid"), rng)
                                    for c in references}}
    return out


def evaluate(scores: pl.DataFrame, tables: tuple[str, ...] = ("A3", "W1")) -> dict:
    meta = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"])
    return {"replacement": replacement(scores),
            "same_formula": {name: same_formula(formula_rows(name), scores, REFERENCES[name], meta) for name in tables}}


def show(result: dict) -> None:
    r = result["replacement"]
    s = r["shortlist"]
    print(f"\nreplacement: W1's shortlist reordered by the score. scored rows {s['scored_rows']:,}/{s['rows']:,}, scored "
          f"truths {s['scored_truths']:,}/{s['truths']:,} ({s['truths_off_shortlist']} truths off the shortlist)")
    for name, by in r["headline"].items():
        print(f"  {name}: new {by['new']:.4f}  W1 {by['W1']:.4f}  ({by['new'] - by['W1']:+.4f})")
    print(f"  cells ({r['cells']['definition']}):")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=160, tbl_hide_dataframe_shape=True,
                   tbl_hide_column_data_types=True):
        print(pl.DataFrame(r["cells"]["rows"]))
    print(f"  paired ({r['paired']['definition']}); the served table's RR differs from the W1 column by at most "
          f"{r['paired']['served_table_vs_W1_column_max_abs']:.1e}:")
    show_paired(r["paired"]["cells"])
    for table, by in result["same_formula"].items():
        c = by["coverage"]
        print(f"\nsame formula, {table} shortlist ({by['definition']}). scored rows {c['scored_rows']:,}/{c['rows']:,}, "
              f"scored truths {c['scored_truths']:,}/{c['truths']:,}, queries with a scored truth "
              f"{c['scored_truth_queries']:,}/{c['queries']:,}")
        for population in ("all", "scored"):
            if population in by:
                print(f"  {population} queries:")
                table = by[population]["cells"]
                width = {k: max(8, len(k)) for k in table["score"]}
                print(" " * 16 + " ".join(f"{k:>{w}}" for k, w in width.items()))
                for name, row in table.items():
                    print(f"    {name:<12}" + " ".join(
                        f"{row[k]['rr25'] if row[k]['rr25'] is not None else float('nan'):{w}.4f}" for k, w in width.items()))
                print(f"    {'n':<12}" + " ".join(f"{table['score'][k].get('n', ''):>{w}}" for k, w in width.items()))
                print("    score - fwd_readout (mean, 90% query bootstrap):")
                show_paired(by[population]["paired"]["score - fwd_readout"], indent=6)


def show_paired(diffs: dict[str, dict], indent: int = 4) -> None:
    for name, d in diffs.items():
        print(f"{' ' * indent}{name:<14} n {d['n']:>5}  {d['diff']:+.4f} [{d['ci90'][0]:+.4f}, {d['ci90'][1]:+.4f}]")


def self_check() -> dict:
    """W1's own scores through `replacement` give W1's headline and per-query RR back; A3's `fwd_readout` through
    `same_formula` gives its recorded macros, on all queries and on `COVERED`'s."""
    w1 = pl.scan_parquet(SERVED).join(pl.scan_parquet(W1_SHORT).select(KEYS), on=KEYS, how="semi").select(
        *KEYS, score="rank_score", score_non_np="rank_score_non_np").collect()
    r = replacement(w1)
    headline = r["headline"][HEADLINE.format(share=NON_NP_SHARE, ties="midrank")]
    a3 = formula_rows("A3")
    meta = pl.read_parquet(QUERIES, columns=["qid", "pool", "cls"])
    covered = pl.read_parquet(COVERED).filter(pl.col("e2s_judge").is_not_null()).select(KEYS)
    readout = a3.select(*KEYS, score=pl.col("fwd_readout").cast(pl.Float64))
    macro = "np/pub C2/C3 macro"
    by = {"all": same_formula(a3, readout, REFERENCES["A3"], meta)["all"]["cells"],
          "scored": same_formula(a3, readout.join(covered, on=KEYS, how="semi"), REFERENCES["A3"], meta)["scored"]["cells"]}
    checks = {
        f"replacement of W1 by itself, {HEADLINE.format(share=NON_NP_SHARE, ties='midrank')}":
            {"value": headline["new"], "expected": W1_HEADLINE, "ok": round(headline["new"], 4) == W1_HEADLINE},
        "the same from W1's served table":
            {"value": headline["W1"], "expected": headline["new"], "ok": abs(headline["W1"] - headline["new"]) < 1e-12},
        f"replacement of W1 by itself, largest |paired difference| ({PER_QUERY})":
            {"value": max(abs(c["diff"]) for c in r["paired"]["cells"].values()), "expected": 0.0,
             "ok": all(c["diff"] == 0 for c in r["paired"]["cells"].values())},
        f"served table against the strata W1 column, max |difference| ({PER_QUERY})":
            {"value": r["paired"]["served_table_vs_W1_column_max_abs"], "expected": 0.0,
             "ok": r["paired"]["served_table_vs_W1_column_max_abs"] == 0},
    }
    for population, cell in by.items():
        for column in ("fwd_readout", "score"):
            what = "reference column" if column == "fwd_readout" else "fed as the score"
            checks[f"A3 fwd_readout ({what}), {macro}, {population} queries (n {cell[column]['all']['n']}; {SAME_FORMULA})"] = {
                "value": cell[column][macro]["rr25"], "expected": A3_READOUT_MACRO[population],
                "ok": round(cell[column][macro]["rr25"], 3) == A3_READOUT_MACRO[population]}
    return {"checks": checks, "replacement": r, "A3 fwd_readout": by}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, help="(qid, ik14, score[, score_non_np]) parquet")
    ap.add_argument("--out", type=Path, required=True, help="directory of evaluate.json (self_check.json)")
    ap.add_argument("--self-check", action="store_true", help="reproduce W1's headline and A3's fwd_readout macro")
    args = ap.parse_args()
    if args.self_check == (args.scores is not None):
        ap.error("give --scores or --self-check")
    start = time.monotonic()
    if args.self_check:
        result = self_check()
        for name, c in result["checks"].items():
            print(f"{'ok  ' if c['ok'] else 'FAIL'} {name}: {c['value']:.6g} (expected {c['expected']:.6g})")
    else:
        result = {"scores": str(args.scores)} | evaluate(read_scores(args.scores))
        show(result)
    result |= {"seconds": time.monotonic() - start, "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ("self_check.json" if args.self_check else "evaluate.json")).write_text(json.dumps(result, indent=1) + "\n")
    print(f"\n{result['seconds']:.0f} s, peak RSS {result['peak_rss_gb']:.1f} GB", flush=True)
    if args.self_check and not all(c["ok"] for c in result["checks"].values()):
        raise SystemExit("self-check failed")


if __name__ == "__main__":
    main()
