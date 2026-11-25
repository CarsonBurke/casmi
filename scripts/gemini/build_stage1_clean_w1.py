"""Build leak-free, cliff-free union-top64 Stage 1B score parquet over W1 + W1-rest (`1,371,319` rows) and audit it.

Every candidate across `w1 U w1-rest` is ranked by `omni-kin2` score within `qid` (completely blind to truth formula).
Rows with `union_rk <= 64` carry their exact `IsoFormer-1B` `(score, r_iso)`; rows with `union_rk > 64` carry `null`
(no artificial `-10.0` cliff, zero truth-formula missingness leak).
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
W1 = ROOT / "data/e2s/omni/w1"
W1_REST = ROOT / "data/e2s/omni/w1-rest"
STAGE1 = ROOT / "data/tmp/gemini_20261124/stage1"


def main() -> None:
    w1_t = pl.read_parquet(W1 / "table.parquet", columns=["qid", "ik14", "ok", "is_true"])
    w1_k = pl.read_parquet(W1 / "scores/omni-kin2.parquet", columns=["qid", "ik14", "score"]).rename({"score": "kin2"})
    w1_i = pl.read_parquet(STAGE1 / "1b_w1_k64.parquet", columns=["qid", "ik14", "score", "r_iso", "scored_by_iso"]).rename(
        {"score": "iso_score"}
    )
    d1 = (
        w1_t.join(w1_k, on=["qid", "ik14"], how="left")
        .join(w1_i, on=["qid", "ik14"], how="left")
        .with_columns(src=pl.lit("w1"))
    )

    wr_t = pl.read_parquet(W1_REST / "table.parquet", columns=["qid", "ik14", "ok", "is_true"])
    wr_k = pl.read_parquet(W1_REST / "scores/kin2ch.parquet", columns=["qid", "ik14", "score"]).rename({"score": "kin2"})
    wr_i = pl.read_parquet(STAGE1 / "1b_w1rest_fullctx.parquet", columns=["qid", "ik14", "score", "r_iso", "scored_by_iso"]).rename(
        {"score": "iso_score"}
    )
    dr = (
        wr_t.join(wr_k, on=["qid", "ik14"], how="left")
        .join(wr_i, on=["qid", "ik14"], how="left")
        .with_columns(src=pl.lit("w1-rest"))
    )

    u = pl.concat([d1, dr], how="vertical_relaxed").unique(subset=["qid", "ik14"], keep="first", maintain_order=True)
    # Rank strictly by omni-kin2 across ALL formulas of each qid (zero truth-formula information!)
    u = u.with_columns(
        _kfill=pl.col("kin2").fill_nan(-1e9).fill_null(-1e9),
    ).with_columns(
        union_rk=pl.col("_kfill").rank(method="ordinal", descending=True).over("qid"),
    )

    in_top64 = (pl.col("union_rk") <= 64) & pl.col("ok") & pl.col("scored_by_iso").fill_null(False)
    out = u.with_columns(
        score=pl.when(in_top64).then(pl.col("iso_score")).otherwise(None),
        r_iso=pl.when(in_top64).then(pl.col("r_iso")).otherwise(None),
    )

    # Audit leak & distribution parity between w1 and w1-rest inside union_rk <= 64
    top = out.filter(in_top64)
    w1_top = top.filter(pl.col("src") == "w1")
    wr_top = top.filter(pl.col("src") == "w1-rest")
    truth_all = u.filter(pl.col("is_true"))
    truth_in64 = top.filter(pl.col("is_true"))

    audit = {
        "total_unique_rows": int(out.height),
        "in_union_top64_ok": int(top.height),
        "w1_in_top64": int(w1_top.height),
        "w1_top64_null_score": int(w1_top["score"].is_null().sum() + w1_top["score"].is_nan().sum()),
        "w1rest_in_top64": int(wr_top.height),
        "w1rest_top64_null_score": int(wr_top["score"].is_null().sum() + wr_top["score"].is_nan().sum()),
        "truth_total": int(truth_all.height),
        "truth_in_top64": int(truth_in64.height),
        "truth_in_top64_frac": round(truth_in64.height / max(truth_all.height, 1), 4),
        "w1_top64_score_mean": round(float(w1_top["score"].mean()), 4),
        "w1_top64_score_std": round(float(w1_top["score"].std()), 4),
        "w1rest_top64_score_mean": round(float(wr_top["score"].mean()), 4),
        "w1rest_top64_score_std": round(float(wr_top["score"].std()), 4),
        "w1_top64_riso_mean": round(float(w1_top["r_iso"].mean()), 4),
        "w1_top64_riso_std": round(float(w1_top["r_iso"].std()), 4),
        "w1rest_top64_riso_mean": round(float(wr_top["r_iso"].mean()), 4),
        "w1rest_top64_riso_std": round(float(wr_top["r_iso"].std()), 4),
        "w1_top64_kin2_mean": round(float(w1_top["kin2"].mean()), 4),
        "w1rest_top64_kin2_mean": round(float(wr_top["kin2"].mean()), 4),
    }

    out_path = STAGE1 / "1b_w1_union_k64.parquet"
    out.select("qid", "ik14", "score", "r_iso").write_parquet(out_path)
    (STAGE1 / "1b_w1_union_k64_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    print(f"Wrote {out_path} ({out.height:,} rows)", flush=True)


if __name__ == "__main__":
    main()
