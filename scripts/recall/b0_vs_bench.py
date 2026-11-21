"""B0's exact A0 ranks next to bench's guard-clean catalogue read on the same bags (CPU).

Bench (`held-catalogue-inverse/catalogue-recall-dev`): the same guarded checkpoint, scored by `score.py`'s joint path
over each dev bag's catalogue rows in bench's raw mass window, off-formula rows sampled, ranks as hypergeometric
intervals (`rank_lower`..`rank_upper`, simultaneous 95%) per head (inv_mean = A0, xe_mean = A1, joint_mean).
B0: A0 exact over the served roster v2 (catalogue window, every formula, library-only rows). Three B0 ranks per bag:
served (truth in the roster, rank among all its rows), model (the truth's own embedding against the roster), and
catalogue-only (rank among the roster's catalogue rows, bench's row set up to the window).

Agreement check: B0's catalogue-only rank should fall inside bench's inv_mean interval wherever the two windows hold
the same catalogue rows; the population columns show where they do not.

    b0_vs_bench.py B0_DIR BENCH_DIR OUT.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

KS = (25, 500, 1000)
HEADS = ("inv_mean", "xe_mean", "joint_mean")


def main(b0: Path, bench: Path, out: Path) -> None:
    per = pl.read_parquet(b0 / "read_per_bag.parquet").with_columns(
        cat_rank=pl.col("mean_above_catalogue") + 1, cat_n=pl.col("n_catalogue"))
    ref = pl.read_parquet(bench / "per-query.parquet")
    wide = ref.pivot(on="head", index=["pop", "qid", "status", "population"],
                     values=["rank_estimate", "rank_lower", "rank_upper"])
    both = wide.join(per.select("qid", "truth_in_roster", "mean_rank", "cat_rank", "cat_n", "n", "band"), on="qid",
                     how="left")
    if both["mean_rank"].null_count():
        raise ValueError("a bench dev query is not a B0 bag")
    ranked = pl.col("status") == "ranked"
    res = {"regime": "strict, HELD_EXCLUDE, series-guard v2 (whole-source v2); dev bags of bench's read",
           "b0": str(b0), "bench": str(bench)}
    for (pop,), g in both.group_by("pop", maintain_order=True):
        r = {"queries": g.height, "bench_ranked": int(g.select(ranked.sum()).item()),
             "b0_truth_in_roster": int(g["truth_in_roster"].sum())}
        for k in KS:
            row = {}
            for h in HEADS:
                # Bench's estimate counts a query outside its mass window as a miss.
                est = g.select((ranked & (pl.col(f"rank_estimate_{h}") <= k)).mean()).item()
                lo = g.select((ranked & (pl.col(f"rank_upper_{h}") <= k)).mean()).item()
                hi = g.select((ranked & (pl.col(f"rank_lower_{h}") <= k)).mean()).item()
                row[f"bench_{h}"] = [round(est, 4), round(lo, 4), round(hi, 4)]
            row["b0_A0_served"] = round(g.select(pl.col("truth_in_roster") & (pl.col("mean_rank") <= k)).to_series().mean(), 4)
            row["b0_A0_served_catalogue_only"] = round(
                g.select(pl.col("truth_in_roster") & (pl.col("cat_rank") <= k)).to_series().mean(), 4)
            row["b0_A0_model"] = round(float((g["mean_rank"] <= k).mean()), 4)
            r[f"@{k}"] = row
        rk = g.filter(ranked & pl.col("truth_in_roster"))
        inside = (rk["cat_rank"] >= rk["rank_lower_inv_mean"]) & (rk["cat_rank"] <= rk["rank_upper_inv_mean"])
        r["agreement"] = {
            "both_ranked": rk.height,
            "b0_catalogue_rank_inside_bench_inv_interval": round(float(inside.mean()), 4),
            "population_equal_b0_catalogue_rows_plus_truth": round(float((rk["population"] == rk["cat_n"] + 1).mean()), 4),
            "median_population_ratio_bench_over_b0": round(float((rk["population"] / (rk["cat_n"] + 1)).median()), 4),
            "bench_outside_window_but_b0_in_roster": int(g.filter(~ranked & pl.col("truth_in_roster")).height),
            "bench_ranked_but_b0_not_in_roster": int(g.filter(ranked & ~pl.col("truth_in_roster")).height),
        }
        res[str(pop)] = r
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
