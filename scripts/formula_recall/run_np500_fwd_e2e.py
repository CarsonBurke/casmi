"""Score NP500 FormulaHead (±20 ppm) rescued vs baseline union with Forward-v4.0
on all 99 touched queries to measure exact NET end-to-end R@25 & MRR@25 lift
(including any displacement on the 87 already-covered queries).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.forward.score import forward_scores  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402

OUT_DIR = ROOT / "data/tmp/formula_recall_20261129"
FWD_CKPT = ROOT / "data/tmp/lead/h1e2e/run/tree/data/models/forward.pt"
NP500_BLIND = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-blind"
NP500_RANKED = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-right/ranked.parquet"


def main() -> None:
    t0 = time.perf_counter()
    with usage.Scope() as scope:
        resc_scored = pl.read_parquet(OUT_DIR / "np500_rescued_inv.parquet")
        np_q = pl.read_parquet(NP500_BLIND / "right/queries.parquet")
        np_sp = SpectrumStore(NP500_BLIND / "right/spectra_store")
        np_ranked = pl.read_parquet(NP500_RANKED, columns=["qid", "ik14", "smiles", "formula", "score"])

        rank_col = "joint_max" if "joint_max" in resc_scored.columns else "inv_max"
        touched_qids = resc_scored["qid"].unique().to_list()

        top_resc = (
            resc_scored.sort(["qid", rank_col, "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(128)
            .select(
                pl.col("qid").cast(pl.UInt32),
                "ik14",
                "smiles",
                "formula",
                pl.lit(True).alias("is_rescued"),
                pl.col("fh_rank").cast(pl.Int32),
                pl.col("fh_prob").cast(pl.Float64),
                pl.col(rank_col).cast(pl.Float64).alias("s1_spec"),
                pl.lit(None, pl.Float64).alias("base_score"),
            )
        )
        top_base = (
            np_ranked.filter(pl.col("qid").is_in(touched_qids))
            .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(128)
            .select(
                pl.col("qid").cast(pl.UInt32),
                "ik14",
                "smiles",
                "formula",
                pl.lit(False).alias("is_rescued"),
                pl.lit(None, pl.Int32).alias("fh_rank"),
                pl.lit(None, pl.Float64).alias("fh_prob"),
                pl.lit(None, pl.Float64).alias("s1_spec"),
                pl.col("score").cast(pl.Float64).alias("base_score"),
            )
        )
        union_cands = pl.concat([top_base, top_resc]).unique(["qid", "ik14"], keep="first").sort(["qid", "ik14"])
        q_sp_map = {
            int(q): list(sp)
            for q, sp in np_q.select(pl.col("qid").cast(pl.UInt32), "spectra")
            .filter(pl.col("qid").is_in(touched_qids))
            .iter_rows()
        }
        print(f"Scoring Forward-v4.0 on {union_cands.height:,} union rows across {len(touched_qids)}q...", flush=True)
        fwd_df = forward_scores(FWD_CKPT, union_cands.select("qid", "ik14", "smiles"), q_sp_map, np_sp, workers=4)
        out = union_cands.join(fwd_df, on=["qid", "ik14"], how="left", validate="1:1")
        out.write_parquet(OUT_DIR / "np500_rescued_fwd.parquet")
        dt = time.perf_counter() - t0
        print(f"Saved {out.height:,} rows in {dt:.2f}s", flush=True)

    receipt = {"sec": round(dt, 2), "rows": int(out.height), "queries": len(touched_qids), "scope": scope.as_dict()}
    (OUT_DIR / "np500_fwd_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("DONE:", json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
