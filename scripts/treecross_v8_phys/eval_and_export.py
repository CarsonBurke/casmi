"""Score, evaluate (with paired family-bootstrap 95% CIs vs v7b-rag / v7b-TTA / v8b-rag), and export TreeCross-v8-phys."""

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

from casmi.isoformer.library_data import LibrarySidecar
from casmi.metric import grouped_rr
from casmi.treecross.data import ROOT
from casmi.treecross.eval import score_panel_with_cache
from casmi.treecross.model import TreeCrossConfig, TreeCrossFormer
from casmi.usage import Scope

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DATA = ROOT / "data"
WIDE_DIR = DATA / "tmp/iso_rag_20261125/wide-donors"
FLASH_ROOT = DATA / "tmp/iso_rag_20261125/v4-flash-sidecars"
FP_ROOT = DATA / "tmp/gemini_20261125/fp_sidecars"
EVAL_DIR = DATA / "tmp/iso_unified_20261124/eval"
V7B_DIR = DATA / "tmp/gemini_20261125/treecross_v7/gate_v7b"
V7B_W1_DIR = DATA / "tmp/gemini_20261125/treecross_v7/gate_v7b_w1"
V7B_TTA_DIR = DATA / "tmp/e2e_tta_20261129/export/treecross_tta"
V8B_DIR = ROOT / "runs/treecross/v8b-rag/eval"


def _df_grouped_rr(
    df: pl.DataFrame,
    id_col: str,
    score_col: str,
    true_col: str = "is_true",
    key_col: str | None = "ik14",
) -> pl.DataFrame:
    sub_cols = [id_col, score_col, true_col] + ([key_col] if (key_col and key_col in df.columns) else [])
    s = df.select(sub_cols).sort(id_col)
    ids = s[id_col].to_numpy()
    if len(ids) == 0:
        return pl.DataFrame({id_col: pl.Series([], dtype=s.schema[id_col]), "rr": pl.Series([], dtype=pl.Float64)})
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.concatenate([[0], change])
    uniq_ids = ids[starts]
    keys = s[key_col].to_list() if (key_col and key_col in s.columns) else None
    rr = grouped_rr(starts, s[true_col].to_numpy().astype(bool), s[score_col].to_numpy().astype(np.float64), keys=keys)
    rr = np.where(np.isfinite(rr), rr, 0.0)
    return pl.DataFrame({id_col: pl.Series(uniq_ids, dtype=s.schema[id_col]), "rr": rr})


def _load_model(ckpt_path: Path, device: torch.device) -> TreeCrossFormer:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = dict(ck["model_config"])
    mc["grad_checkpoint_layers"] = False
    mcfg = TreeCrossConfig.from_checkpoint(mc)
    model = TreeCrossFormer(mcfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _load_panel_inputs(panel: str):
    if panel == "h1-k128":
        h1_in = WIDE_DIR / "h1-k128-input"
        h1_ev = EVAL_DIR / "h1-k128"
        b_df = pl.read_parquet(h1_in / "bags.parquet")
        c_df = pl.read_parquet(h1_in / "lists_s3.parquet")
        if "formula" not in c_df.columns:
            h1_f = pl.read_parquet(h1_in / "read-table/table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
            c_df = c_df.join(h1_f.cast({"qid": c_df.schema["qid"], "row": c_df.schema["row"]}), on=["qid", "row"], how="left")
        lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        b_df = b_df.filter(pl.col("bag_id").is_in(p_ids))
        c_df = (
            c_df.filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        return (
            b_df, c_df, h1_in / "read-table/spectra", h1_in / "read-table/packed",
            FP_ROOT / "h1-k128", "bag_id", (FLASH_ROOT / "h1-k128-r25", h1_in),
        )
    if panel == "np500-k128":
        np_in = WIDE_DIR / "np500-k128-input"
        np_ev = EVAL_DIR / "np500-k128"
        b_df = pl.read_parquet(np_in / "bags.parquet")
        c_df = pl.read_parquet(np_in / "lists_s3.parquet")
        lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        p_ids = lbl_b["bag_id"].implode()
        b_df = b_df.filter(pl.col("bag_id").is_in(p_ids))
        c_df = (
            c_df.filter(pl.col("bag_id").is_in(p_ids))
            .join(lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        return (
            b_df, c_df, np_in / "read-table/spectra", np_in / "read-table/packed",
            FP_ROOT / "np500", "bag_id", (FLASH_ROOT / "np500-k128-r25", np_in),
        )
    if panel in ("np500-table", "np500-table_perm"):
        sub = "table" if panel == "np500-table" else "table_perm"
        tdir = DATA / "tmp/verifier_20261122/np500" / sub
        b_df = pl.read_parquet(tdir / "queries.parquet")
        tbl = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet", columns=["qid", "ik14", "score"]).rename({"score": "prop_score"})
        c_df = (
            tbl.join(prop, on=["qid", "ik14"], how="left")
            .with_columns(pl.col("prop_score").fill_nan(-1e9).fill_null(-1e9))
            .with_columns(pl.col("prop_score").rank(method="ordinal", descending=True).over("qid").alias("_rk"))
            .filter((pl.col("_rk") <= 64) & pl.col("ok"))
            .sort(["qid", "_rk", "ik14"])
        )
        return b_df, c_df, tdir / "spectra", tdir / "packed", FP_ROOT / "np500", "qid", None
    if panel == "w1":
        w1_in = WIDE_DIR / "w1-input"
        w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
        b_df = pl.read_parquet(w1_in / "bags.parquet")
        c_df = pl.read_parquet(w1_in / "lists_s3.parquet")
        if "formula" not in c_df.columns:
            rt_f = pl.read_parquet(w1_pk / "table.parquet", columns=["qid", "row", "formula"]).unique(subset=["qid", "row"])
            c_df = c_df.join(rt_f.cast({"qid": c_df.schema["qid"], "row": c_df.schema["row"]}), on=["qid", "row"], how="left")
        return (
            b_df, c_df, w1_pk / "spectra", w1_pk / "packed",
            FP_ROOT / "w1", "bag_id", (FLASH_ROOT / "w1-r25", w1_in),
        )
    raise ValueError(f"Unknown panel: {panel}")


def run_score(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with Scope() as scope:
        model = _load_model(args.ckpt, device)
        has_rag = model.lib_readout is not None
        print(
            f"Loaded {args.ckpt} | has_rag={has_rag} | eval_s_max={args.eval_s_max} "
            f"| eval_p_max={args.eval_p_max} | grass_tau={model.cfg.grass_tau} "
            f"| dead_veto={model.cfg.use_dead_scan_veto} | stepped={model.cfg.use_stepped_flag}",
            flush=True,
        )
        summary = {}
        for panel in args.panels:
            t0 = time.monotonic()
            b_df, c_df, sp_dir, pk_dir, fp_dir, id_col, lib_info = _load_panel_inputs(panel)
            lib = None
            if has_rag and args.rag and lib_info is not None:
                lib_path, table_root = lib_info
                lib = LibrarySidecar.open(lib_path, table_root, sp_dir, pk_dir, donor_readout=True, flash_analog=True)
            scored, _, _ = score_panel_with_cache(
                model,
                b_df,
                c_df,
                sp_dir,
                pk_dir,
                fp_dir,
                device,
                id_col=id_col,
                row_col="row",
                chunk_cands=64,
                batch_queries=16,
                eval_s_max=args.eval_s_max,
                eval_p_max=args.eval_p_max,
                sort_scans=True,
                library_sidecar=lib,
            )
            out_path = args.out_dir / f"{panel}.parquet"
            scored.write_parquet(out_path)
            dt = time.monotonic() - t0
            mrr_nr = (
                float(_df_grouped_rr(scored, id_col, "tc_score", "is_true", key_col="ik14")["rr"].mean())
                if "is_true" in scored.columns
                else float("nan")
            )
            mrr_rag = (
                float(_df_grouped_rr(scored, id_col, "tc_rag_score", "is_true", key_col="ik14")["rr"].mean())
                if ("is_true" in scored.columns and "tc_rag_score" in scored.columns)
                else float("nan")
            )
            summary[panel] = {"rows": scored.height, "sec": round(dt, 1), "mrr25_norag": round(mrr_nr, 5), "mrr25_rag": round(mrr_rag, 5)}
            print(f"[{panel}] rows={scored.height:,} sec={dt:.1f}s norag={mrr_nr:.5f} rag={mrr_rag:.5f}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Quick SwapGuard summary if both table & table_perm were scored
        if "np500-table" in summary and "np500-table_perm" in summary:
            t_df = pl.read_parquet(args.out_dir / "np500-table.parquet")
            p_df = pl.read_parquet(args.out_dir / "np500-table_perm.parquet")
            sg = _compute_swapguard(t_df, p_df, "tc_score")
            summary["swapguard_norag"] = sg
            print(f"[SwapGuard norag] {json.dumps(sg)}", flush=True)

        tot = scope.report()
        vram_gb = torch.cuda.max_memory_reserved(device) / (1024**3) if device.type == "cuda" else 0.0
        summary["usage"] = {"anon_gib": round(float(tot.get("anon_peak_gb", 0.0)), 2), "vram_gib": round(vram_gb, 2)}
        (args.out_dir / "score_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def _compute_swapguard(t_df: pl.DataFrame, p_df: pl.DataFrame, col: str) -> dict:
    rr_r = _df_grouped_rr(t_df, "qid", col, "is_true", key_col="ik14")
    rr_p = _df_grouped_rr(p_df, "qid", col, "is_true", key_col="ik14")
    j = t_df.select("qid", "ik14", pl.col(col).alias("sr")).join(
        p_df.select("qid", "ik14", pl.col(col).alias("sp")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _, grp in j.group_by("qid"):
        sr = grp["sr"].to_numpy()
        sp = grp["sp"].to_numpy()
        if len(sr) >= 3 and np.std(sr) > 1e-12 and np.std(sp) > 1e-12:
            r = spearmanr(sr, sp).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    m_r = float(rr_r["rr"].mean())
    m_p = float(rr_p["rr"].mean())
    med_rho = float(np.median(rhos)) if rhos else 0.0
    return {
        "right": round(m_r, 5),
        "perm": round(m_p, 5),
        "median_rho": round(med_rho, 5),
        "pass": bool(m_p <= 0.100 and med_rho <= 0.25),
    }


def _paired_summary(rr_df: pl.DataFrame, cand_col: str, ref_cols: list[str], fam_col: str, draws: int) -> dict:
    from scripts.iso_unified.evaluate import paired

    fam = rr_df[fam_col].to_numpy()
    c_arr = rr_df[cand_col].to_numpy()
    out = {"n": int(rr_df.height), "mrr25": round(float(c_arr.mean()), 5), "vs": {}}
    for r in ref_cols:
        if r not in rr_df.columns:
            continue
        r_arr = rr_df[r].to_numpy()
        p = paired(c_arr - r_arr, fam, draws=draws)
        out["vs"][r] = {
            "ref_mrr25": round(float(r_arr.mean()), 5),
            "delta": round(float(p["delta"]), 5),
            "ci95": [round(float(v), 5) for v in p["ci95"]],
        }
    return out


def _eval_cols_rr(df: pl.DataFrame, q_df: pl.DataFrame, id_col: str, score_cols: list[str], key_col: str = "ik14") -> pl.DataFrame:
    out = q_df
    for sc in score_cols:
        rr = _df_grouped_rr(df, id_col, sc, "is_true", key_col=key_col).rename({"rr": f"rr_{sc}"})
        out = out.join(rr.select(id_col, f"rr_{sc}"), on=id_col, how="left").with_columns(pl.col(f"rr_{sc}").fill_null(0.0))
    return out


def _export_panel(df: pl.DataFrame, out_path: Path, score_map: dict[str, str]) -> dict:
    cols = [pl.col("qid").cast(pl.Int64).alias("qid"), pl.col("ik14").cast(pl.String).alias("ik14")]
    for src, dst in score_map.items():
        if src in df.columns:
            cols.append(pl.col(src).cast(pl.Float64).alias(dst))
    exp = df.select(cols)
    # Verify uniqueness on (qid, ik14)
    n_tot = exp.height
    n_uniq = exp.select("qid", "ik14").unique().height
    if n_tot != n_uniq:
        exp = exp.group_by(["qid", "ik14"]).agg([pl.col(c).max() for c in exp.columns if c not in ("qid", "ik14")])
    # Verify zero NaNs / nulls / Infs / pc_sids
    for c in exp.columns:
        assert "pc_sid" not in c.lower(), f"Forbidden pc_sid column: {c}"
        assert exp[c].null_count() == 0, f"Nulls in {out_path.name}:{c}"
        if c not in ("qid", "ik14"):
            arr = exp[c].to_numpy()
            assert np.isfinite(arr).all(), f"Non-finite values in {out_path.name}:{c}"
    exp = exp.sort(["qid", "ik14"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    exp.write_parquet(out_path)
    return {"path": str(out_path), "rows": exp.height, "columns": exp.columns}


def run_report(args: argparse.Namespace) -> None:
    from scripts.e2e_tta.eval_e2e_tta import _bag_meta_for_panel
    from scripts.w1_autopsy.inputs import load as load_w1_archive

    draws = args.draws
    scores_dir = args.scores_dir
    export_dir = args.export_dir
    report: dict = {"scores_dir": str(scores_dir), "draws": draws, "panels": {}, "exports": {}}

    # 1. SwapGuard K64
    t_path = scores_dir / "np500-table.parquet"
    p_path = scores_dir / "np500-table_perm.parquet"
    if t_path.is_file() and p_path.is_file():
        t_df = pl.read_parquet(t_path)
        p_df = pl.read_parquet(p_path)
        v7_t = pl.read_parquet(V7B_DIR / "np500_table_k64.parquet", columns=["qid", "ik14", "tc_score"]).rename({"tc_score": "v7_norag"})
        v7_p = pl.read_parquet(V7B_DIR / "np500_table_perm_k64.parquet", columns=["qid", "ik14", "tc_score"]).rename({"tc_score": "v7_norag"})
        tta_t = pl.read_parquet(V7B_TTA_DIR / "np500-table-k64.parquet", columns=["qid", "ik14", "tc_norag"]).rename({"tc_norag": "v7_tta"})
        tta_p = pl.read_parquet(V7B_TTA_DIR / "np500-table_perm-k64.parquet", columns=["qid", "ik14", "tc_norag"]).rename({"tc_norag": "v7_tta"})
        v8_t = pl.read_parquet(V8B_DIR / "np500_table_k64.parquet", columns=["qid", "ik14", "tc_score"]).rename({"tc_score": "v8_norag"})
        v8_p = pl.read_parquet(V8B_DIR / "np500_table_perm_k64.parquet", columns=["qid", "ik14", "tc_score"]).rename({"tc_score": "v8_norag"})
        t_j = t_df.join(v7_t, on=["qid", "ik14"], how="left").join(tta_t, on=["qid", "ik14"], how="left").join(v8_t, on=["qid", "ik14"], how="left")
        p_j = p_df.join(v7_p, on=["qid", "ik14"], how="left").join(tta_p, on=["qid", "ik14"], how="left").join(v8_p, on=["qid", "ik14"], how="left")

        q_fam = (
            t_df.select("qid").unique()
            .join(t_df.filter("is_true").group_by("qid").agg(pl.col("ik14").first().alias("family")), on="qid", how="left")
            .with_columns(pl.coalesce("family", pl.col("qid").cast(pl.String)).alias("family"))
        )
        rr_t = _eval_cols_rr(t_j, q_fam, "qid", ["tc_score", "v7_norag", "v7_tta", "v8_norag"])
        report["panels"]["swapguard_k64"] = {
            "v8_phys_norag": _compute_swapguard(t_j, p_j, "tc_score"),
            "v7_norag": _compute_swapguard(t_j, p_j, "v7_norag"),
            "v7_tta": _compute_swapguard(t_j, p_j, "v7_tta"),
            "v8_comp_norag": _compute_swapguard(t_j, p_j, "v8_norag"),
            "paired_right": _paired_summary(rr_t, "rr_tc_score", ["rr_v7_norag", "rr_v7_tta", "rr_v8_norag"], "family", draws),
        }
        if export_dir is not None:
            smap = {"tc_score": "tc_v8_phys_norag", "tc_bi": "tc_v8_phys_bi"}
            report["exports"]["sg_right"] = _export_panel(t_df, export_dir / "sg_right.parquet", smap)
            report["exports"]["sg_perm"] = _export_panel(p_df, export_dir / "sg_perm.parquet", smap)

    # 2. H1-K128
    h1_path = scores_dir / "h1-k128.parquet"
    if h1_path.is_file():
        h1_df = pl.read_parquet(h1_path)
        has_rag = "tc_rag_score" in h1_df.columns
        v7 = pl.read_parquet(V7B_DIR / "h1_k128.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v7_norag", "tc_rag_score": "v7_rag"})
        tta = pl.read_parquet(V7B_TTA_DIR / "h1-k128.parquet", columns=["bag_id", "qid", "ik14", "tc_rag", "tc_norag"]).rename({"tc_rag": "v7_tta_rag", "tc_norag": "v7_tta_norag"})
        v8 = pl.read_parquet(V8B_DIR / "h1_k128.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v8_norag", "tc_rag_score": "v8_rag"})
        j = h1_df.join(v7, on=["bag_id", "qid", "ik14"], how="left").join(tta, on=["bag_id", "qid", "ik14"], how="left").join(v8, on=["bag_id", "qid", "ik14"], how="left")
        lbl_b = pl.read_parquet(EVAL_DIR / "h1-k128/bags.parquet").filter(pl.col("variant") == "primary").select("bag_id", "family", "mass")
        scols = ["tc_score", "v7_norag", "v7_tta_norag", "v8_norag"] + (["tc_rag_score", "v7_rag", "v7_tta_rag", "v8_rag"] if has_rag else [])
        rr = _eval_cols_rr(j, lbl_b, "bag_id", scols)
        h1_out = {
            "all_norag": _paired_summary(rr, "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
            "heavy550_norag": _paired_summary(rr.filter(pl.col("mass") >= 550), "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
        }
        if has_rag:
            h1_out["all_rag"] = _paired_summary(rr, "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
            h1_out["heavy550_rag"] = _paired_summary(rr.filter(pl.col("mass") >= 550), "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
        report["panels"]["h1-k128"] = h1_out
        if export_dir is not None:
            smap = {"tc_score": "tc_v8_phys_norag", "tc_bi": "tc_v8_phys_bi"}
            if has_rag:
                smap["tc_rag_score"] = "tc_v8_phys_rag"
            report["exports"]["h1"] = _export_panel(h1_df, export_dir / "h1.parquet", smap)

    # 3. NP500-K128
    np_path = scores_dir / "np500-k128.parquet"
    if np_path.is_file():
        np_df = pl.read_parquet(np_path)
        has_rag = "tc_rag_score" in np_df.columns
        v7 = pl.read_parquet(V7B_DIR / "np500_k128.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v7_norag", "tc_rag_score": "v7_rag"})
        tta = pl.read_parquet(V7B_TTA_DIR / "np500-k128.parquet", columns=["bag_id", "qid", "ik14", "tc_rag", "tc_norag"]).rename({"tc_rag": "v7_tta_rag", "tc_norag": "v7_tta_norag"})
        v8 = pl.read_parquet(V8B_DIR / "np500_k128.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v8_norag", "tc_rag_score": "v8_rag"})
        j = np_df.join(v7, on=["bag_id", "qid", "ik14"], how="left").join(tta, on=["bag_id", "qid", "ik14"], how="left").join(v8, on=["bag_id", "qid", "ik14"], how="left")
        lbl_b = pl.read_parquet(EVAL_DIR / "np500-k128/bags.parquet").filter(pl.col("variant") == "primary").select("bag_id", "family", "mass")
        meta_df, _ = _bag_meta_for_panel("np500-k128")
        lbl_b = lbl_b.join(meta_df, on="bag_id", how="left")
        scols = ["tc_score", "v7_norag", "v7_tta_norag", "v8_norag"] + (["tc_rag_score", "v7_rag", "v7_tta_rag", "v8_rag"] if has_rag else [])
        rr = _eval_cols_rr(j, lbl_b, "bag_id", scols)
        np_out = {
            "all_norag": _paired_summary(rr, "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
            "qtof_norag": _paired_summary(rr.filter(pl.col("dom_cat") == "qtof"), "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
            "timstof_norag": _paired_summary(rr.filter(pl.col("dom_cat") == "timstof"), "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
            "heavy650_norag": _paired_summary(rr.filter(pl.col("mass") >= 650), "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws),
        }
        if has_rag:
            np_out["all_rag"] = _paired_summary(rr, "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
            np_out["qtof_rag"] = _paired_summary(rr.filter(pl.col("dom_cat") == "qtof"), "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
            np_out["timstof_rag"] = _paired_summary(rr.filter(pl.col("dom_cat") == "timstof"), "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
            np_out["heavy650_rag"] = _paired_summary(rr.filter(pl.col("mass") >= 650), "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
        report["panels"]["np500-k128"] = np_out
        if export_dir is not None:
            smap = {"tc_score": "tc_v8_phys_norag", "tc_bi": "tc_v8_phys_bi"}
            if has_rag:
                smap["tc_rag_score"] = "tc_v8_phys_rag"
            report["exports"]["np500"] = _export_panel(np_df, export_dir / "np500.parquet", smap)

    # 4. W1 (strict_2736, disjoint_1713, locked_1181, enveda-np-examples all 250 + disjoint_1713 71)
    w1_path = scores_dir / "w1.parquet"
    if w1_path.is_file():
        w1_df = pl.read_parquet(w1_path)
        has_rag = "tc_rag_score" in w1_df.columns
        v7 = pl.read_parquet(V7B_W1_DIR / "w1.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v7_norag", "tc_rag_score": "v7_rag"})
        tta = pl.read_parquet(V7B_TTA_DIR / "w1.parquet", columns=["bag_id", "qid", "ik14", "tc_rag", "tc_norag"]).rename({"tc_rag": "v7_tta_rag", "tc_norag": "v7_tta_norag"})
        v8 = pl.read_parquet(V8B_DIR / "w1.parquet", columns=["bag_id", "qid", "ik14", "tc_score", "tc_rag_score"]).rename({"tc_score": "v8_norag", "tc_rag_score": "v8_rag"})

        pack = load_w1_archive(DATA, include_v3=True)
        w1_meta_df, _ = _bag_meta_for_panel("w1")
        w1_q = pack.queries.join(w1_meta_df, on="bag_id", how="left")
        scols = ["tc_score", "v7_norag", "v7_tta_norag", "v8_norag"] + (["tc_rag_score", "v7_rag", "v7_tta_rag", "v8_rag"] if has_rag else [])
        w1_j = (
            pack.rows.select("bag_id", "qid", "ik14", "key", "formula", "is_true")
            .join(w1_df.select(["bag_id", "qid", "ik14", "tc_score"] + (["tc_rag_score"] if has_rag else [])).unique(subset=["bag_id", "qid", "ik14"]), on=["bag_id", "qid", "ik14"], how="left")
            .join(v7.unique(subset=["bag_id", "qid", "ik14"]), on=["bag_id", "qid", "ik14"], how="left")
            .join(tta.unique(subset=["bag_id", "qid", "ik14"]), on=["bag_id", "qid", "ik14"], how="left")
            .join(v8.unique(subset=["bag_id", "qid", "ik14"]), on=["bag_id", "qid", "ik14"], how="left")
        )
        rr_w1 = _eval_cols_rr(w1_j, w1_q, "bag_id", scols, key_col="key")
        strict = rr_w1.filter("guarded")
        disj = strict.filter(~pl.col("any_candidate_identity_donor"))
        np_all = rr_w1.filter(pl.col("pool") == "np")
        np_disj = disj.filter(pl.col("pool") == "np")

        # Locked W1 1,181 same-formula
        sf_rows = w1_j.join(
            w1_q.select("bag_id", "truth_formula", "guarded", "any_candidate_identity_donor", "pool", "ce_cat", "dom_cat", "family"),
            on="bag_id", how="inner",
        ).filter(pl.col("formula") == pl.col("truth_formula"))
        locked_sf = sf_rows.filter(
            pl.col("guarded") & (~pl.col("any_candidate_identity_donor"))
            & pl.col("is_true").any().over("bag_id")
            & (~pl.col("is_true")).any().over("bag_id")
        )
        locked_q = locked_sf.select("bag_id", "family", "pool", "ce_cat", "dom_cat").unique()
        rr_locked = _eval_cols_rr(locked_sf, locked_q, "bag_id", scols, key_col="key")

        def _pack_slice(sub: pl.DataFrame) -> dict:
            d = {"norag": _paired_summary(sub, "rr_tc_score", ["rr_v7_norag", "rr_v7_tta_norag", "rr_v8_norag"], "family", draws)}
            if has_rag:
                d["rag"] = _paired_summary(sub, "rr_tc_rag_score", ["rr_v7_rag", "rr_v7_tta_rag", "rr_v8_rag"], "family", draws)
            return d

        report["panels"]["w1"] = {
            "strict_2736": _pack_slice(strict),
            "disjoint_1713": _pack_slice(disj),
            "locked_1181": _pack_slice(rr_locked),
            "locked_1181_stepped": _pack_slice(rr_locked.filter(pl.col("ce_cat") == "stepped")),
            "locked_1181_all_nan": _pack_slice(rr_locked.filter(pl.col("ce_cat") == "all_nan")),
            "locked_1181_qtof": _pack_slice(rr_locked.filter(pl.col("dom_cat") == "qtof")),
            "locked_1181_orbitrap": _pack_slice(rr_locked.filter(pl.col("dom_cat") == "orbitrap")),
            "locked_1181_timstof": _pack_slice(rr_locked.filter(pl.col("dom_cat") == "timstof")),
            "enveda_np_all250": _pack_slice(np_all),
            "enveda_np_disjoint_1713": _pack_slice(np_disj),
            "enveda_np_stepped": _pack_slice(np_all.filter(pl.col("ce_cat") == "stepped")),
            "enveda_np_single": _pack_slice(np_all.filter(pl.col("ce_cat") == "single")),
        }
        if export_dir is not None:
            smap = {"tc_score": "tc_v8_phys_norag", "tc_bi": "tc_v8_phys_bi"}
            if has_rag:
                smap["tc_rag_score"] = "tc_v8_phys_rag"
            report["exports"]["w1"] = _export_panel(w1_df, export_dir / "w1.parquet", smap)

    out_json = args.report_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["score", "report"], required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--panels", nargs="+", default=["np500-table", "np500-table_perm", "h1-k128", "np500-k128"])
    ap.add_argument("--out-dir", type=Path, default=DATA / "tmp/treecross_v8_phys_20261129/scores")
    ap.add_argument("--eval-s-max", type=int, default=12)
    ap.add_argument("--eval-p-max", type=int, default=160)
    ap.add_argument("--rag", action="store_true")
    ap.add_argument("--scores-dir", type=Path, default=DATA / "tmp/treecross_v8_phys_20261129/scores")
    ap.add_argument("--export-dir", type=Path, default=DATA / "tmp/treecross_v8_phys_20261129/v8_export")
    ap.add_argument("--report-json", type=Path, default=DATA / "tmp/treecross_v8_phys_20261129/report.json")
    ap.add_argument("--draws", type=int, default=5000)
    args = ap.parse_args()
    if args.mode == "score":
        assert args.ckpt is not None, "--ckpt required for --mode score"
        run_score(args)
    else:
        run_report(args)


if __name__ == "__main__":
    main()
