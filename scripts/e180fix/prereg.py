"""LB pre-registration for fix-1 arms, by the method used for RFX2 (scripts/lb_forensics/rfx2_predict.py).

Each judge basis (scripts/lb_forensics/judge.py, weights in judge.json) maps eval cell means to an LB estimate.
An arm's prediction = W1's observed public LB (.484) + (calibrated arm - calibrated W1); the A3 anchor
(.455 + arm - A3 bag) is reported alongside. Plain RR on both sides (the LB has no NP-clearing mix), arms from
data/tmp/e180fix_20261109/per_query.parquet (written by evaluate.py).

    python scripts/e180fix/prereg.py ARM [ARM ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
LBF = ROOT / "data/tmp/lb_forensics_20261109"
O = ROOT / "data/tmp/e180fix_20261109"
sys.path.insert(0, str(ROOT / "scripts/lb_forensics"))
from judge import BASES  # noqa: E402

W1_LB, A3_LB = 0.484, 0.455
arms = sys.argv[1:]
df = (pl.read_parquet(LBF / "rr.parquet")
      .join(pl.read_parquet(O / "per_query.parquet").select(pl.col("qid").cast(pl.Int64), *arms), on="qid", how="left")
      .with_columns(pl.col(a).fill_null(0.0) for a in arms))
res = json.loads((LBF / "judge.json").read_text())
out = {}
for b, r in res["bases"].items():
    w = np.array(r["w"])
    mu = {s: np.array([df.filter(cond)[s].mean() for cond, _ in BASES[b].values()] + [0.0]) @ w
          for s in (*arms, "W1", "A3bag")}
    out[b] = {a: {"minus_W1": mu[a] - mu["W1"], "minus_A3bag": mu[a] - mu["A3bag"],
                  "pred_from_W1_LB": W1_LB + mu[a] - mu["W1"], "pred_from_A3_LB": A3_LB + mu[a] - mu["A3bag"]}
              for a in arms}
    for a in arms:
        print(b, a, {k: round(v, 4) for k, v in out[b][a].items()})
(O / "prereg.json").write_text(json.dumps(out, indent=1))
