"""Paired power of channel-ablation submissions: .510 with one channel of W1's stage 2 removed, against .510.

Each arm is W1's own stage-2 recipe refitted without a feature group (rival-ranker's `w1_drop.py`, per-query RR on the
2,750 eval queries in `loo_perq_*.parquet`, the main boosters' score `rr_m`), paired against the served boosters
(`served`), which is what .510 issues. A query-conditional arm takes the refit's order only where a runtime rule
fires and the served order elsewhere. The board reads D = mean over its 133 molecules of d_i, with sigma as in
`lb_power.paired`, per hidden-mix scenario; the transfer factor k (offline to board, `lb_power` fit: .23 +- .16 for
near-incumbent changes, about .72 for large ones) turns an offline delta into a predicted public delta.

These are stage-2-only ablations. The channel still shapes stage 1 (the 500-row shortlist and its order), and the
.510 writer stage (c2 fusion within formula, inserts) sits on top, so the read on the board is the stage-2 channel
through the writer, not the channel everywhere.

    python scripts/kaggle/ablation_power.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from lb_power import DATA, load, mixes, paired  # noqa: E402

LOO = DATA / "tmp/aligned_20261116/agents/rival-ranker"
LIBRARY = DATA / "eval_v2/scores/library_k.parquet"
QUERIES = DATA / "splits/queries.parquet"
ROWS = DATA / "eval_lists/v1/rows.parquet"
ARMS = {"no_lit": "PubChem popularity and the prior score (membership kept)",
        "no_ana": "spectral analog features",
        "no_member": "catalogue membership (control: np_head says it transfers)",
        "no_prior": "popularity, membership and NP-likeness together"}
K_NEAR, K_NEAR_SD, K_LARGE = 0.23, 0.16, 0.72
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)


def per_query(arm: str) -> pl.DataFrame:
    return pl.read_parquet(LOO / f"loo_perq_{arm}.parquet", columns=["qid", "rr_m"]).rename({"rr_m": arm})


def c1_like() -> pl.DataFrame:
    """Per query, the best library match of any candidate (`lib_sim_max`): the runtime evidence that the truth is a
    library structure (C1). Queries without a library candidate read 0."""
    lib = pl.read_parquet(LIBRARY, columns=["qid", "lib_sim_max"]).group_by("qid").agg(lib_best=pl.col("lib_sim_max").max())
    q = pl.read_parquet(QUERIES, columns=["pool", "cls"]).with_row_index("qid").with_columns(pl.col("qid").cast(pl.UInt32))
    return q.join(lib.with_columns(pl.col("qid").cast(pl.UInt32)), on="qid", how="left").with_columns(
        pl.col("lib_best").fill_null(0.0))


def truth_np() -> pl.DataFrame:
    """Per query, whether its truth is an NP-database member (COCONUT or LOTUS), from the truth's row in the frozen
    eval lists; queries whose truth is on no list read null (their RR is zero in every arm)."""
    return (pl.scan_parquet(ROWS).filter(pl.col("is_true")).group_by("qid")
            .agg(truth_np=(pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False).any())
            .with_columns(pl.col("qid").cast(pl.UInt32)).collect())


def strata(frame: pl.DataFrame, arms: dict[str, np.ndarray]) -> pl.DataFrame:
    """Each arm's paired delta per stratum (pool x truth NP membership, and pool alone), with its query SE and 90%
    interval; no mixing across strata."""
    keyed = frame.with_columns(member=pl.when(pl.col("truth_np").is_null()).then(pl.lit("unlisted"))
                               .when(pl.col("truth_np")).then(pl.lit("np_member")).otherwise(pl.lit("not_member")))
    rows = []
    for arm, d in arms.items():
        x = keyed.with_columns(d=pl.Series(d)).filter(pl.col("d").is_not_nan())
        for by in (["pool"], ["pool", "member"], ["member"]):
            for key, g in x.group_by(by):
                v = g["d"].to_numpy()
                se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
                rows.append({"arm": arm, "pool": key[0] if "pool" in by else "all",
                             "member": key[-1] if "member" in by else "all", "queries": len(v),
                             "delta": float(v.mean()), "se": se, "lo90": float(v.mean()) - 1.645 * se,
                             "hi90": float(v.mean()) + 1.645 * se, "moved_.1": float((np.abs(v) >= 0.1).mean())})
    return pl.DataFrame(rows).sort("arm", "pool", "member")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261121/ablation_power")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df, _ = load()
    frame = df.select("qid", "pool", "cls", "rel510", "W1", "c2", "judge_weight")
    for arm in ("served", *ARMS):
        frame = frame.join(per_query(arm), on="qid", how="left", validate="1:1")
    frame = frame.join(c1_like().select("qid", "lib_best"), on="qid", how="left", validate="1:1")
    assert frame.null_count().select(pl.exclude("judge_weight", "W1", "c2")).sum_horizontal().item() == 0
    frame = frame.join(truth_np(), on="qid", how="left", validate="1:1")
    w_all = mixes(frame)

    # How well the runtime rule finds C1, per threshold (eval labels).
    rule = []
    for t in THRESHOLDS:
        fires = frame["lib_best"].to_numpy() >= t
        c1 = (frame["cls"] == "C1").to_numpy()
        rule.append({"threshold": t, "fires": float(fires.mean()), "recall_c1": float(fires[c1].mean()),
                     "precision_c1": float(c1[fires].mean()) if fires.any() else None,
                     "c1_share": float(c1.mean())})
    print(pl.DataFrame(rule))

    served = frame["served"].to_numpy()
    arms = {arm: frame[arm].to_numpy() - served for arm in ARMS}
    for t in THRESHOLDS:
        keep = frame["lib_best"].to_numpy() >= t
        arms[f"no_ana_unless_lib{t:g}"] = np.where(keep, 0.0, arms["no_ana"])
    # (c), already on the board: .510 against W1 issued and against the fused order without inserts.
    arms["no_c2"] = frame["W1"].to_numpy() - frame["rel510"].to_numpy()
    arms["no_insert"] = frame["c2"].to_numpy() - frame["rel510"].to_numpy()

    rows = []
    for arm, d in arms.items():
        for mix, w in w_all.items():
            r = paired(d, w)
            rows.append({"arm": arm, "mix": mix, **r, "public_near": K_NEAR * r["delta"],
                         "public_large": K_LARGE * r["delta"]})
    table = pl.DataFrame(rows)
    table.write_csv(args.out / "arms.csv")
    pl.DataFrame(rule).write_csv(args.out / "c1_rule.csv")
    by_stratum = strata(frame, arms)
    by_stratum.write_csv(args.out / "strata.csv")
    # Strongly touched molecules: per arm and pool, the share of queries whose RR moves by .1 or more, and by cell.
    strong = []
    for arm, d in arms.items():
        for (pool, cls), g in frame.with_columns(d=pl.Series(d)).group_by("pool", "cls"):
            strong.append({"arm": arm, "pool": pool, "cls": cls, "queries": g.height,
                           "moved_.1": float((g["d"].abs() >= 0.1).mean()), "mean_d": float(g["d"].mean()),
                           "help_.1": float((g["d"] >= 0.1).mean()), "hurt_.1": float((g["d"] <= -0.1).mean())})
    pl.DataFrame(strong).sort("arm", "pool", "cls").write_csv(args.out / "strong.csv")
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=4):
        print(table.filter(pl.col("mix").is_in(["pub", "np", "eval_uniform", "native_judge"]))
              .select("arm", "mix", "delta", "touched", "sd_public", "z", "public_near", "public_large", "mde80_one_sided"))
        print(by_stratum.filter(pl.col("arm").is_in(["no_lit", "no_ana", "no_member", "no_c2", "no_insert"])))
        print(pl.DataFrame(strong).filter(pl.col("arm").is_in(["no_lit", "no_ana_unless_lib0.6", "no_c2"]))
              .sort("arm", "pool", "cls"))
    (args.out / "receipt.json").write_text(json.dumps({"arms": ARMS, "k": [K_NEAR, K_NEAR_SD, K_LARGE]}, indent=1) + "\n")


if __name__ == "__main__":
    main()
