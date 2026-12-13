from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, judge, roster

RUNS = ROOT / "runs/crossfit"
ARMS = ("likelihood", "train_mix", "np78", "np50")
MIXTURES = {"absent39_np78": (0.39, 0.78), "absent39_np50": (0.39, 0.50), "absent39_np20": (0.39, 0.20), "absent20_np78": (0.20, 0.78), "absent20_np20": (0.20, 0.20)}

def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    from scipy.stats import rankdata

    r = rankdata(np.r_[positive, negative])
    return float((r[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="scorer_v1")
    args = ap.parse_args()
    paths = sorted((RUNS / args.run).glob("fold*/oof.parquet"))
    oof = pl.concat([pl.read_parquet(p) for p in paths])
    table = roster.load()
    table = table.with_columns(roster.cell(table)).join(oof, on="bag", how="inner").sort("bag")
    cells, clusters = table["cell"].to_numpy(), table["cluster"].to_numpy()
    listed = table["listed"].to_numpy()
    rr = {a: judge.rr_of(table[f"better_{a}"].to_numpy(), table[f"tied_{a}"].to_numpy(), listed) for a in ARMS}
    extra = {a: judge.rr_of(table[f"better_{a}"].to_numpy(), table[f"tied_{a}"].to_numpy(), np.ones(len(listed), bool)) for a in ARMS}
    declared = {"absent|np|timstof": {a: 0.0 for a in ARMS}}
    mixtures = {k: judge.mixture(*v) for k, v in MIXTURES.items()}
    report = judge.headline(clusters, cells, rr, mixtures, declared, contrasts=(("np78", "likelihood"), ("train_mix", "likelihood")))
    report["folds"] = [p.parent.name for p in paths]
    report["listed_share"] = {r["cell"]: [r["len"], r["listed"]] for r in table.group_by("cell").agg(pl.len(), pl.col("listed").mean()).sort("cell").to_dicts()}
    unlisted = ~listed
    report["truth_as_extra_row"] = judge.headline(clusters[unlisted], cells[unlisted], {a: v[unlisted] for a, v in extra.items()}, {})["cells"]
    held = table.filter(pl.col("withheld_better_likelihood").is_not_null())
    held_rr = {a: judge.rr_of(held[f"withheld_better_{a}"].to_numpy(), held[f"withheld_tied_{a}"].to_numpy(), np.ones(held.height, bool)) for a in ARMS}
    report["withheld_truth_as_extra_row"] = judge.headline(held["cluster"].to_numpy(), held["cell"].to_numpy(), held_rr, {})["cells"]
    tims = table.filter(pl.col("domain") == "timstof")
    absent, natural = tims["absent"].to_numpy(), roster.natural(tims).to_numpy()
    null = tims["null_logp"].to_numpy()
    with_null = tims["withheld_null_logp"].to_numpy()
    report["not_listed"] = {
        "auc_genuine_absent_vs_present": auc(null[absent], null[~absent]),
        "auc_withheld_vs_plain_present": auc(with_null[~absent], null[~absent]),
        "auc_withheld_np_vs_plain_np": auc(with_null[~absent & natural], null[~absent & natural]) if (~absent & natural).any() else None,
        "mean_p_genuine_absent": float(np.exp(null[absent]).mean()), "mean_p_present": float(np.exp(null[~absent]).mean()),
        "mean_p_withheld": float(np.exp(with_null[~absent]).mean())}
    (RUNS / args.run / "headline.json").write_text(json.dumps(report, indent=1) + "\n")
    with pl.Config(tbl_rows=60, fmt_str_lengths=40, tbl_width_chars=220):
        print(judge.table(report))
    for key in ("listed_share", "truth_as_extra_row", "withheld_truth_as_extra_row", "not_listed", "contrasts"):
        print(key, json.dumps(report[key]))
