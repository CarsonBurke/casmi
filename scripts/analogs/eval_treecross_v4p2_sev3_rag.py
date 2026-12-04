"""Zero-shot `TreeCross-v4.2c` RAG H2H: `SpecEmbed-v3` Union RAG vs `SpecEmbed-v2` Union RAG (`H1-k128` & `NP500-k128`).

Strictly unsealed panels ONLY (`H1-k128` 154q, `NP500-k128` 500q, `NP500-k128` RAG-SwapGuard).
Extracts frozen `TreeCross-v4.2c` trunk `h_base` ONCE per panel, then runs the identical RAG head on
`SpecEmbed-v2` Union RAG sidecars vs `SpecEmbed-v3` Union RAG sidecars with 5,000-draw paired family bootstraps.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.isoformer.c1_sidecar import C1CandidateStore  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar  # noqa: E402
from casmi.specuni.eval import mrr25_per_query, paired_family_bootstrap  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.eval import _mrr25_denom, score_panel_with_cache  # noqa: E402
from casmi.usage import Scope  # noqa: E402
from scripts.treecross.eval_v3_sev2_rag import (  # noqa: E402
    _apply_rag_from_cached,
    _load_tc,
    _rag_shift_diagnostics,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    ap.add_argument("--tc-ckpt", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/runs/treecross/v4p2_zerobias_rag/ema_best.pt"))
    ap.add_argument("--sev2-sidecars", type=Path, default=None)
    ap.add_argument("--sev3-sidecars", type=Path, required=True)
    ap.add_argument("--c1-min-prob", type=float, default=0.80)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    data = check_unsealed(args.data_root.resolve())
    fp_root = check_unsealed(data / "tmp/gemini_20261125/fp_sidecars")
    pf3_c1_cache = check_unsealed(data / "tmp/specuni_stage2b_pf3_cache")
    sev2_sidecars = check_unsealed(args.sev2_sidecars.resolve() if args.sev2_sidecars else data / "tmp/specuni_stage2b_sev2_406k_20261202/sidecars")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    h1_in = check_unsealed(data / "tmp/iso_rag_20261125/wide-donors/h1-k128-input")
    h1_ev = check_unsealed(data / "tmp/iso_unified_20261124/eval/h1-k128")
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_h1 = h1_lbl_b["bag_id"].implode()
    h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet").filter(pl.col("bag_id").is_in(prim_h1))
    if "formula" not in h1_c.columns:
        h1_f = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        h1_c = h1_c.join(h1_f.cast({"qid": h1_c.schema["qid"], "row": h1_c.schema["row"]}), on=["qid", "row"], how="left")
    h1_c = h1_c.join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))
    h1_c1 = C1CandidateStore.load(pf3_c1_cache / "h1_c1_scores.parquet", min_prob=args.c1_min_prob)

    np_in = check_unsealed(data / "tmp/iso_rag_20261125/wide-donors/np500-k128-input")
    np_ev = check_unsealed(data / "tmp/iso_unified_20261124/eval/np500-k128")
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_np = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(prim_np))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(prim_np))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    if "formula" not in np_c.columns:
        np_f = pl.read_parquet(np_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(["qid", "row"])
        np_c = np_c.join(np_f.cast({"qid": np_c.schema["qid"], "row": np_c.schema["row"]}), on=["qid", "row"], how="left")
    np_c1 = C1CandidateStore.load(pf3_c1_cache / "np500_c1_scores.parquet", min_prob=args.c1_min_prob)

    with Scope() as scope:
        model = _load_tc(args.tc_ckpt, device)
        eval_s, eval_p = max(8, model.cfg.s_max), max(128, model.cfg.p_max)
        use_c1 = bool(model.lib_readout is not None and model.lib_readout.use_c1_readout)

        adducts_p = check_unsealed(data / "corpus/spectra_store/adducts.txt")
        h1_base_df, h1_hb, h1_bp = score_panel_with_cache(
            model, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", fp_root / "h1-k128",
            device, id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True, adducts_path=adducts_p,
        )
        np_base_df, np_hb, np_bp = score_panel_with_cache(
            model, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", fp_root / "np500",
            device, id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True, adducts_path=adducts_p,
        )
        b_sorted = np_b.sort("bag_id")
        sp_ord = b_sorted["spectra"].to_list()
        np_b_perm = pl.DataFrame({"bag_id": b_sorted["bag_id"].to_list(), "spectra": sp_ord[1:] + sp_ord[:1]})
        np_perm_df, np_perm_hb, _ = score_panel_with_cache(
            model, np_b_perm, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", fp_root / "np500",
            device, id_col="bag_id", chunk_cands=64, batch_queries=8, eval_s_max=eval_s, eval_p_max=eval_p,
            sort_scans=True, return_h_base=True, adducts_path=adducts_p,
        )
        assert h1_hb is not None and np_hb is not None and np_perm_hb is not None

        h1_norag = round(_mrr25_denom(h1_base_df, "bag_id", "is_true", "tc_score", h1_lbl_b.height), 5)
        np_norag = round(_mrr25_denom(np_base_df, "bag_id", "is_true", "tc_score", np_lbl_b.height), 5)

        out_arms: dict[str, dict] = {}
        dfs: dict[str, dict[str, pl.DataFrame]] = {}
        for name, sc_root in (("sev2_union", sev2_sidecars), ("sev3_union", args.sev3_sidecars)):
            h1_lib = LibrarySidecar.open(sc_root / "h1", h1_in, h1_in / "read-table/spectra", h1_in / "read-table/packed", donor_readout=True, flash_analog=True)
            np_lib = LibrarySidecar.open(sc_root / "np500", np_in, np_in / "read-table/spectra", np_in / "read-table/packed", donor_readout=True, flash_analog=True)

            h1_rg = _apply_rag_from_cached(model, h1_base_df, h1_hb, h1_bp, h1_lib, h1_c1 if use_c1 else None, device, eval_p_max=eval_p)
            h1_df = h1_base_df.with_columns(pl.Series("tc_rag_score", h1_rg))
            np_rg = _apply_rag_from_cached(model, np_base_df, np_hb, np_bp, np_lib, np_c1 if use_c1 else None, device, eval_p_max=eval_p)
            np_df = np_base_df.with_columns(pl.Series("tc_rag_score", np_rg))
            np_rg_p = _apply_rag_from_cached(
                model, np_perm_df, np_perm_hb, np_bp, np_lib, np_c1 if use_c1 else None, device,
                eval_p_max=eval_p, perm_donors=True, src_bag_peaks=np_bp,
            )
            np_p_df = np_perm_df.with_columns(pl.Series("tc_rag_score", np_rg_p))

            sg_r = _mrr25_denom(np_df, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height)
            sg_p = _mrr25_denom(np_p_df, "bag_id", "is_true", "tc_rag_score", np_lbl_b.height)
            rp = np_df.select("bag_id", "row", pl.col("tc_rag_score").alias("rt")).join(
                np_p_df.select("bag_id", "row", pl.col("tc_rag_score").alias("pm")), on=["bag_id", "row"], how="inner"
            )
            rhos = [
                float(spearmanr(g["rt"].to_numpy(), g["pm"].to_numpy()).statistic)
                for _, g in rp.group_by("bag_id")
                if g.height >= 3
            ]
            rhos = [r for r in rhos if np.isfinite(r)]
            med_rho = float(np.median(rhos)) if rhos else 0.0

            h1_mrr = round(_mrr25_denom(h1_df, "bag_id", "is_true", "tc_rag_score", h1_lbl_b.height), 5)
            np_mrr = round(sg_r, 5)
            out_arms[name] = {
                "h1_k128": {"norag": h1_norag, "rag": h1_mrr, "rag_lift": round(h1_mrr - h1_norag, 5), "diag": _rag_shift_diagnostics(h1_df, "bag_id")},
                "np500_k128": {"norag": np_norag, "rag": np_mrr, "rag_lift": round(np_mrr - np_norag, 5), "diag": _rag_shift_diagnostics(np_df, "bag_id")},
                "rag_swapguard": {"right": np_mrr, "perm": round(sg_p, 5), "med_rho": round(med_rho, 5), "pass": bool(sg_p <= 0.100 and med_rho <= 0.250)},
            }
            dfs[name] = {"h1": h1_df, "np500": np_df}
            print(f"[{name}] H1={h1_mrr:.5f} (nr={h1_norag:.5f}) | NP500={np_mrr:.5f} (nr={np_norag:.5f}) | RAG-SG={out_arms[name]['rag_swapguard']}", flush=True)

        # Paired 5,000-draw family-cluster bootstraps (sev3_union vs sev2_union)
        boots: dict[str, dict] = {}
        for pname, lbl_b in (("h1", h1_lbl_b), ("np500", np_lbl_b)):
            m_v2 = mrr25_per_query(dfs["sev2_union"][pname], "bag_id", "is_true", "tc_rag_score")
            m_v3 = mrr25_per_query(dfs["sev3_union"][pname], "bag_id", "is_true", "tc_rag_score")
            fam_col = "family" if "family" in lbl_b.columns else "bag_id"
            j = (
                lbl_b.select("bag_id", pl.col(fam_col).cast(pl.String).alias("fam"))
                .join(m_v2.rename({"mrr25": "rr_v2"}), on="bag_id", how="left")
                .join(m_v3.rename({"mrr25": "rr_v3"}), on="bag_id", how="left")
                .with_columns(pl.col("rr_v2").fill_null(0.0), pl.col("rr_v3").fill_null(0.0))
            )
            boots[pname] = paired_family_bootstrap(
                j["rr_v3"].to_numpy(), j["rr_v2"].to_numpy(), j["fam"].to_numpy(), draws=5000, seed=42
            )
            print(f"[bootstrap {pname} sev3 vs sev2]", json.dumps(boots[pname]), flush=True)

    res = {
        "tc_ckpt": str(args.tc_ckpt),
        "c1_min_prob": args.c1_min_prob,
        "arms": out_arms,
        "paired_bootstraps": boots,
        "wall_s": round(time.monotonic() - t0, 2),
        "usage": scope.report(),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Wrote {args.out_json} in {res['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
