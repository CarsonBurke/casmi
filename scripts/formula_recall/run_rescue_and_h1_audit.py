"""End-to-end NP500 FormulaHead (±20 ppm) rescue + lean H1 wide-to-shelf pure-spectral audit.

Strict zero-leak, zero-pc_sids, zero-H2 contract.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.forward.score import forward_scores  # noqa: E402
from casmi.inverse.score import load_inverse, score_candidates  # noqa: E402
from casmi.queries import read_queries  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v8_unify.formula_recall import select_window_rescue_formulas  # noqa: E402

OUT_DIR = ROOT / "data/tmp/formula_recall_20261129"
DB_STRUCTS = ROOT / "data/db/structures.parquet"
INV_CKPT = ROOT / "data/tmp/lead/h1e2e/run/tree/data/models/inverse.pt"
FWD_CKPT = ROOT / "data/tmp/lead/h1e2e/run/tree/data/models/forward.pt"

NP500_BLIND = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-blind"
NP500_RANKED = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-right/ranked.parquet"
NP500_TRUTH = ROOT / "data/bench/np-series/input-v1/answers.parquet"

H1_RANKED = ROOT / "data/tmp/lead/h1e2e/run/tree/writer/work/ranked.parquet"
H1_QUERIES = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test/queries.parquet"
H1_STORE = ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test/spectra_store"
H1_OWNERS = ROOT / "data/tmp/retrieval_tail_20261129/owners.parquet"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    with usage.Scope() as scope:
        # === PART A: NP500 End-to-End FormulaHead (±20 ppm) Rescue ===
        print("[1/3] NP500 FormulaHead (±20 ppm) rescue candidates...", flush=True)
        np_q = pl.read_parquet(NP500_BLIND / "right/queries.parquet")
        np_sp = SpectrumStore(NP500_BLIND / "right/spectra_store")
        np_ranked = pl.read_parquet(NP500_RANKED, columns=["qid", "ik14", "smiles", "formula", "score"])
        existing_np = np_ranked.select("qid", "formula").unique()
        fh_r = pl.read_parquet(OUT_DIR / "fh_np500_right.parquet")

        # Select rescued (qid, formula) under top_k=3, min_prob=0.05 (also covers top_k=1,2)
        resc_qf = select_window_rescue_formulas(fh_r, existing_np, top_k=3, min_prob=0.05)
        # Fetch DB structures ONLY for these exact rescued formulas!
        uniq_f = resc_qf["formula"].unique().to_list()
        db_sub = (
            pl.scan_parquet(DB_STRUCTS)
            .filter(pl.col("formula").is_in(uniq_f))
            .select("ik14", "smiles", "formula", "in_pubchem", "in_coconut", "in_lotus")
            .unique("ik14")
            .collect()
        )
        resc_cands = (
            resc_qf.select(pl.col("qid").cast(np_ranked.schema["qid"]), "formula", "fh_rank", "fh_prob", "fh_logp")
            .join(db_sub, on="formula", how="inner")
            .sort(["qid", "ik14"])
        )
        print(
            f"  Rescued DB pool (top_k=3, min_prob=0.05): {resc_cands.height:,} rows across "
            f"{resc_cands['qid'].n_unique()} queries ({resc_qf.height} qid-formulas)",
            flush=True,
        )

        # Score rescued DB pool with inv_v3_frag (Stage-1 pure spectral)
        t_inv = time.perf_counter()
        inv_model, inv_cfg = load_inverse(INV_CKPT, device, unseen_lib="unknown")
        np_q_cast = np_q.select(pl.col("qid").cast(np_ranked.schema["qid"]), "spectra")
        resc_inv = score_candidates(
            inv_model, inv_cfg,
            resc_cands.select("qid", "ik14", "smiles", "formula"),
            np_q_cast, np_sp, device, workers=4,
        )
        resc_scored = resc_cands.join(resc_inv, on=["qid", "ik14"], how="left", validate="1:1")
        resc_scored.write_parquet(OUT_DIR / "np500_rescued_inv.parquet")
        dt_np_inv = time.perf_counter() - t_inv
        print(f"  NP500 rescued inv_v3_frag scored in {dt_np_inv:.2f}s", flush=True)

        # === PART B: Lean H1 Wide-to-Shelf Pure-Spectral inv_v3_frag Audit ===
        print("[2/3] H1 lean wide-pool (top-1000 all + top-6000 for 9 off_shelf) inv_v3_frag...", flush=True)
        t_h1 = time.perf_counter()
        h1_owners = pl.read_parquet(H1_OWNERS).filter(pl.col("panel") == "H1")
        off_qids = h1_owners.filter(pl.col("bin") == "off_shelf")["qid"].to_list()
        h1_ranked = pl.read_parquet(H1_RANKED)
        h1_r = h1_ranked.with_columns(
            pl.col("score").rank("ordinal", descending=True).over("qid").alias("wide_rk")
        )
        h1_lean = h1_r.filter(
            (pl.col("wide_rk") <= 1000) | (pl.col("qid").is_in(off_qids) & (pl.col("wide_rk") <= 6000))
        ).sort(["qid", "ik14"])
        h1_q = read_queries(H1_QUERIES).sort("qid").cast({"qid": h1_lean.schema["qid"]})
        h1_sp = SpectrumStore(H1_STORE)
        h1_inv = score_candidates(
            inv_model, inv_cfg,
            h1_lean.select("qid", "ik14", "smiles", "formula"),
            h1_q, h1_sp, device, workers=4,
        )
        h1_lean.join(h1_inv, on=["qid", "ik14"], how="left", validate="1:1").write_parquet(
            OUT_DIR / "h1_lean_inv_v3.parquet"
        )
        dt_h1 = time.perf_counter() - t_h1
        print(f"  H1 lean ({h1_lean.height:,} rows) inv_v3_frag scored in {dt_h1:.2f}s", flush=True)

        del inv_model
        torch.cuda.empty_cache()

        # === PART C: NP500 Forward-v4.0 End-to-End Scoring on Touched Queries (top-128 rescued U top-128 base) ===
        print("[3/3] NP500 Forward-v4.0 end-to-end scoring on rescued queries...", flush=True)
        t_fwd = time.perf_counter()
        # Pick top-128 per query from rescued (by joint_max if present else inv_max) and top-128 from baseline
        rank_col = "inv_joint_max" if "inv_joint_max" in resc_scored.columns else (
            "inv_max" if "inv_max" in resc_scored.columns else [c for c in resc_inv.columns if c not in ("qid", "ik14")][0]
        )
        touched_qids = resc_scored["qid"].unique().to_list()
        top_resc = (
            resc_scored.sort(["qid", rank_col, "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(128)
            .select("qid", "ik14", "smiles", "formula", pl.lit(True).alias("is_rescued"), "fh_rank", "fh_prob", pl.col(rank_col).alias("s1_spec"))
        )
        top_base = (
            np_ranked.filter(pl.col("qid").is_in(touched_qids))
            .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
            .group_by("qid", maintain_order=True)
            .head(128)
            .select("qid", "ik14", "smiles", "formula", pl.lit(False).alias("is_rescued"), pl.lit(None, pl.Int32).alias("fh_rank"), pl.lit(None, pl.Float64).alias("fh_prob"), pl.lit(None, pl.Float64).alias("s1_spec"))
        )
        union_cands = pl.concat([top_base, top_resc]).unique(["qid", "ik14"], keep="first")
        q_sp_map = {int(q): list(sp) for q, sp in np_q_cast.filter(pl.col("qid").is_in(touched_qids)).iter_rows()}
        fwd_df = forward_scores(FWD_CKPT, union_cands.select("qid", "ik14", "smiles"), q_sp_map, np_sp, workers=4)
        union_cands.join(fwd_df, on=["qid", "ik14"], how="left", validate="1:1").write_parquet(
            OUT_DIR / "np500_rescued_fwd.parquet"
        )
        dt_fwd = time.perf_counter() - t_fwd
        print(f"  NP500 Forward-v4.0 ({union_cands.height:,} rows across {len(touched_qids)}q) in {dt_fwd:.2f}s", flush=True)

    summary = {
        "total_sec": round(time.perf_counter() - t0, 2),
        "scope": scope.as_dict(),
        "np500_rescued_rows": int(resc_cands.height),
        "np500_inv_sec": round(dt_np_inv, 2),
        "h1_lean_rows": int(h1_lean.height),
        "h1_inv_sec": round(dt_h1, 2),
        "np500_fwd_rows": int(union_cands.height),
        "np500_fwd_sec": round(dt_fwd, 2),
    }
    (OUT_DIR / "rescue_and_h1_receipt.json").write_text(json.dumps(summary, indent=2))
    print("DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
