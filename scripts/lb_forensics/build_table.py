"""One per-query table for LB forensics: every LB-scored system's expected RR (as-is and NP-cleared) on the
2750 eval queries, plus the truth attributes used as strata.

Sources are the saved per-query tables of the earlier judges (no rescoring):
  data/eval_v2/studies/query_rr.parquet           probes and Oct 2-5 systems, truth membership/popularity
  data/eval_v2/studies/{e7,v2base}_clr.parquet    cleared RR for the two v2 submissions
  data/tmp/v10_eval/query_rr_npv.parquet          npv_s2
  data/tmp/v10_redteam/probe_rr.parquet           W0 (pnov) and W1 (g_bag8)
  data/tmp/lb_diag_20261108/judge_arms.parquet    A3 (8-fit bag), P6full, P6rf
  data/tmp/v12/judge_check.parquet                W1fit: the shipped W1 single fit
  data/tmp/lb_diag_20261108/oof_query_rr.parquet  truth route counts / DB kind in A3's guided shortlist
Extra arms (`--arm NAME=per_query_parquet:col[:clr_col]`) are joined as further systems.

Writes data/tmp/lb_forensics_20261109/rr.parquet.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_forensics_20261109"

# LB system name -> (column, cleared column). Scores are the current public LB (lb_history_20261109.csv).
SYSTEMS = {
    "prior": ("prior", "prior_clr"),
    "np_prior": ("np_prior", "np_prior_clr"),
    "np_last": ("np_last", "np_last_clr"),
    "e7": ("e7", "e7_clr"),
    "v2base": ("v2base", "v2base_clr"),
    "k_np22": ("k_np22", "k_np22_clr"),
    "e7fix_k": ("e7fix_k", "k_np0_clr"),  # the judge's alias: e7fix_k's ranker is k_np0
    "joint_x2_hn": ("joint_x2_hn", "joint_x2_hn_clr"),
    "v3_frag_s2": ("v3_frag_s2", "v3_frag_s2_clr"),
    "v3_jepa_s2": ("v3_jepa_s2", "v3_jepa_s2_clr"),
    "s2_readout": ("s2_readout", "s2_readout_clr"),
    "npv_s2": ("npv_s2", "npv_s2_clr"),
    "pnov": ("pnov", "pnov_clr"),
    "W1": ("W1fit", "W1fit_clr"),  # the shipped single fit (ranker_v3frag_g_s2); W1bag is its 8-fit bag
    "W1bag": ("g_bag8", "g_bag8_clr"),
    "P6": ("P6full", "P6full_clr"),
    "A3bag": ("A3", "A3_clr"),  # the 8-fit bag of the judge; the release shipped fit 0 (A3fit, via --arm)
}
LB = {"prior": .121, "np_prior": .173, "np_last": .010, "e7": .322, "v2base": .320, "k_np22": .351,
      "e7fix_k": .355, "joint_x2_hn": .381, "v3_frag_s2": .465, "v3_jepa_s2": .451, "s2_readout": .458,
      "npv_s2": .454, "pnov": .074, "W1": .484, "P6": .408, "A3": .455, "v6n_s2": .434}
PROBES = ("prior", "np_prior", "np_last", "pnov")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=[], help="NAME=PATH:COL[:CLR_COL]")
    args = ap.parse_args()
    base = pl.read_parquet(ROOT / "data/eval_v2/studies/query_rr.parquet")
    df = base.select("qid", "pool", "cls", "nn_lib", "n_spectra", "truth_member", "truth_pop", "truth_generated",
                     "truth_in_library", "n_cands", "n_member", "found")
    tables = [base,
              pl.read_parquet(ROOT / "data/eval_v2/studies/e7_clr.parquet"),
              pl.read_parquet(ROOT / "data/eval_v2/studies/v2base_clr.parquet"),
              pl.read_parquet(ROOT / "data/tmp/v10_eval/query_rr_npv.parquet").select("qid", "npv_s2", "npv_s2_clr"),
              pl.read_parquet(ROOT / "data/tmp/v10_redteam/probe_rr.parquet"),
              pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/judge_arms.parquet"),
              pl.read_parquet(ROOT / "data/tmp/v12/judge_check.parquet").select("qid", "W1fit", "W1fit_clr")]
    cols: dict[str, pl.Series] = {}
    for t in tables:
        t = t.with_columns(pl.col("qid").cast(pl.Int64)).sort("qid")
        for c in t.columns:
            if c != "qid" and c not in cols:
                cols[c] = df.select(pl.col("qid").cast(pl.Int64)).join(t.select("qid", c), on="qid", how="left")[c]
    out = df.with_columns(pl.col("qid").cast(pl.Int64))
    for name, (c, cc) in SYSTEMS.items():
        a = cols[c]
        b = cols[cc] if cc in cols else a
        out = out.with_columns(a.fill_null(0.0).alias(name),
                               pl.coalesce(b, a).fill_null(0.0).alias(f"{name}_clr"))
    for spec in args.arm:
        name, rest = spec.split("=", 1)
        path, *cc = rest.split(":")
        t = pl.read_parquet(path).with_columns(pl.col("qid").cast(pl.Int64))
        c = cc[0]
        clr = cc[1] if len(cc) > 1 else c
        j = out.select("qid").join(t.select("qid", pl.col(c).alias("_a"), pl.col(clr).alias("_b")), on="qid", how="left")
        out = out.with_columns(j["_a"].fill_null(0.0).alias(name), pl.coalesce(j["_b"], j["_a"]).fill_null(0.0).alias(f"{name}_clr"))
    attrs = pl.read_parquet(ROOT / "data/tmp/lb_diag_20261108/oof_query_rr.parquet").select(
        pl.col("qid").cast(pl.Int64), "maxsim_train", "wh", "wa", "nbin", "truth_npdb", "truth_pc", "truth_gen",
        "truth_routes", "truth_kind")
    out = out.join(attrs, on="qid", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / "rr.parquet")
    print(out.shape)
    print(out.group_by("pool", "cls").agg(pl.len(), *[pl.col(s).mean().round(3) for s in SYSTEMS]).sort("pool", "cls"))


if __name__ == "__main__":
    main()
