"""Pre-registration for the pending route-free repaired PoE submission (58169834, rf_lme_dppm_ext2).

Its saved OOF array (`stage2_repair_20261108/rf_lme_dppm_ext2_oof_0.03.npy`, sorted qid of truth_novelty x
fold_map, qid 910 absent) is already mixed: C1/C2 member-truth queries carry .78 as-is + .22 NP-cleared RR. To
compare like with like, the reference systems (A3 bag, W1, P6) are mixed the same way, and each basis's
calibrated weights are applied to the mixed arrays. Prediction = judge fit of A3 + (mixed rfx2 - mixed A3).
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_forensics_20261109"
q = (pl.read_parquet(ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet").select("qid")
     .join(pl.read_parquet(ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet").select("qid"), on="qid")
     .sort("qid"))
arr = np.load(ROOT / "data/tmp/stage2_repair_20261108/rf_lme_dppm_ext2_oof_0.03.npy")
assert len(arr) == q.height, (len(arr), q.height)
rf = q.with_columns(pl.col("qid").cast(pl.Int64), pl.Series("rfx2", arr))
df = pl.read_parquet(OUT / "rr.parquet").join(rf, on="qid", how="left").with_columns(pl.col("rfx2").fill_null(0.0))
memq = pl.col("pool").is_in(["np", "pub"]) & pl.col("cls").is_in(["C1", "C2"]) & (pl.col("truth_member").cast(pl.Float64).fill_null(0) == 1)
for s in ("A3bag", "W1", "P6", "W1bag"):
    df = df.with_columns(pl.when(memq).then(.78 * pl.col(s) + .22 * pl.col(f"{s}_clr")).otherwise(pl.col(s)).alias(f"{s}_m"))
# sanity: the mixed A3 bag should match poe's a3_rr reference on the same lists
print(df.select(pl.col("rfx2").mean(), pl.col("A3bag_m").mean(), pl.col("P6_m").mean(), pl.col("W1_m").mean()))
import sys
sys.path.insert(0, str(Path(__file__).parent))
from judge import BASES  # noqa: E402

res = json.loads((OUT / "judge.json").read_text())
out = {}
for b, r in res["bases"].items():
    w = np.array(r["w"])
    d = df.with_row_index("row")
    mu = {}
    for s in ("rfx2", "A3bag_m", "P6_m", "W1_m"):
        mu[s] = np.array([d.filter(cond)[s].mean() for cond, _ in BASES[b].values()] + [0.0]) @ w
    pred = r["fit"]["A3"] + mu["rfx2"] - mu["A3bag_m"]
    out[b] = {"rfx2_minus_A3": mu["rfx2"] - mu["A3bag_m"], "rfx2_minus_P6": mu["rfx2"] - mu["P6_m"],
              "rfx2_minus_W1": mu["rfx2"] - mu["W1_m"], "pred_from_A3_fit": pred,
              "pred_from_A3_LB": 0.455 + mu["rfx2"] - mu["A3bag_m"]}
    print(b, {k: round(v, 4) for k, v in out[b].items()})
(OUT / "rfx2_prediction.json").write_text(json.dumps(out, indent=1))
