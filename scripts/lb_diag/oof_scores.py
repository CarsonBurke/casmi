"""Held-out (OOF) row scores of the P6 full and route-free PoE artifacts on the frozen A3 shortlist.

Each query is scored by the fold model that did not train on it (`PoERanker.score_candidates(fold=k)`),
as-is features. Also writes the NP-cleared scores of truth rows (`as_non_np`) so the headline mix can be
reproduced. Output: data/tmp/lb_diag_20261108/oof_scores.parquet (qid, ik14, s_full, s_rf, s_full_c, s_rf_c).
"""
from pathlib import Path

import polars as pl

from casmi.poe import load_ranker
from casmi.rank import as_non_np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/lb_diag_20261108"
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
FOLDS = ROOT / "data/tmp/repair_top_20261025/gate/fold_map.parquet"
ARTS = {"full": ROOT / "data/tmp/poe_release_20261107/full/poe_artifact.json",
        "rf": ROOT / "data/tmp/poe_release_20261107/route_free/poe_artifact.json"}


def main() -> None:
    t = pl.read_parquet(SHORT).join(pl.read_parquet(FOLDS).select("qid", "fold"), on="qid").sort("qid", "ik14")
    c = as_non_np(t)
    parts = []
    for k in range(5):
        tk, ck = t.filter(pl.col("fold") == k), c.filter(pl.col("fold") == k)
        out = tk.select("qid", "ik14")
        for name, path in ARTS.items():
            r = load_ranker(path)
            cols = r.required_columns
            out = out.join(r.score_candidates(tk.select(cols), fold=k).rename({"poe_score": f"s_{name}"}), on=["qid", "ik14"])
            out = out.join(r.score_candidates(ck.select(cols), fold=k).rename({"poe_score": f"s_{name}_c"}), on=["qid", "ik14"])
        parts.append(out)
        print("fold", k, out.height, flush=True)
    pl.concat(parts).sort("qid", "ik14").write_parquet(OUT / "oof_scores.parquet")


if __name__ == "__main__":
    main()
