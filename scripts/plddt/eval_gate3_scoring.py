"""Gate 3: Graded Same-Formula Isomer Scoring + Strict Official SwapGuard Check for Atom-pLDDT.

Evaluates trained `AtomPLDDTHead` molecule scores (`mol_score`, `mol_mean_logp`, `mol_softmin_logp`,
`mol_min_logp`, `mol_mean_p`) on:
  1. Official `SwapGuard` (`data/tmp/verifier_20261122/np500/{table,table_perm}` kin2 top-64):
     STRICT PASS requires `perm <= 0.100` AND `med_rho <= 0.250`!
  2. `H1-k128` (154 primary Orbitrap bags)
  3. `NP500-k128` (500 primary NP bags)
  4. `W1 EnvNP` (`w1_pool_np`, 250 real timsTOF NP bags from `w1-input` / `w1-packed`)

Tests BOTH:
  - Standalone `Atom-pLDDT` molecule scores vs frozen `SpecUni v29` Head-1 `ll_fwd`,
  - Top-8 and full-slate blends with `SpecUni v29` (`ll_fwd`, and cached `v29` full `specuni_score` / `specuni_rag`
    from `data/tmp/specuni_v29_clean_scratch_20261203/eval_full/` when present), with 5,000-draw paired
    family-cluster bootstrap 95% CIs!

Strict compliance: ZERO NIST, ZERO `pc_sids`, NEVER touches sealed `H2`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi import usage
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.plddt.model import AtomPLDDTHead, extract_frozen_specuni_features
from casmi.plddt.search import load_plddt_head
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, load_frozen_specuni
from casmi.specuni.data import ROOT, FastBagPacker
from casmi.specuni.eval import (
    build_panel_bags_meta,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
)
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _move_to_dev
from casmi.specworld.data import check_unsealed


@torch.no_grad()
def score_panel_plddt(
    specuni: SpecUni,
    head: AtomPLDDTHead,
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "qid",
    batch_queries: int = 4,
    chunk_k: int = 32,
    s_max: int = 12,
) -> pl.DataFrame:
    """Score a panel with frozen `SpecUni v29` Head-1 + trained `AtomPLDDTHead`."""
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spectra_dir)
    adduct_map = _build_adduct_map(spectra, specuni.cfg.adducts)
    packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=specuni.cfg.p_max)

    bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col=id_col, s_max=s_max)
    chunks: list[dict] = []
    for b in bags_meta:
        n_c = len(b["rows"])
        for c0 in range(0, n_c, chunk_k):
            c1 = min(c0 + chunk_k, n_c)
            chunks.append(
                {
                    "id": b["id"],
                    "qid": b["qid"],
                    "rows": b["rows"][c0:c1],
                    "formula_ids": b["formula_ids"][c0:c1],
                    "ik14": b["ik14"][c0:c1],
                    "is_true": b["is_true"][c0:c1],
                    "spectra": b["spectra"],
                }
            )

    out_cols: dict[str, list] = {
        id_col: [],
        "ik14": [],
        "row": [],
        "is_true": [],
        "ll_fwd": [],
        "plddt_score": [],
        "plddt_mean_logp": [],
        "plddt_softmin_logp": [],
        "plddt_min_logp": [],
        "plddt_mean_p": [],
    }
    if id_col != "qid":
        out_cols["qid"] = []

    use_bf16 = device.type == "cuda"
    specuni.eval()
    head.eval()
    for i0 in range(0, len(chunks), batch_queries):
        ch = chunks[i0 : i0 + batch_queries]
        c_max = max(len(x["rows"]) for x in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, hits=4, perm_b=0, pin=False)
        raw = _move_to_dev(raw_cpu, device)
        meta = _move_to_dev(meta_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            feats = extract_frozen_specuni_features(specuni, raw, shape, meta, hits=4, s_max=s_max)
            out = head(
                feats["atom_states"],
                feats["atom_valid"],
                feats["atom_ev"],
                feats["qp"],
                feats["peak_valid"],
                feats["peak_cand_feat"],
                feats["atom_peak_bias"],
                feats["bond_adj"],
            )
        ll_np = feats["ll_fwd"].float().cpu().numpy()
        ms_np = out["mol_score"].float().cpu().numpy()
        ml_np = out["mol_mean_logp"].float().cpu().numpy()
        sm_np = out["mol_softmin_logp"].float().cpu().numpy()
        mn_np = out["mol_min_logp"].float().cpu().numpy()
        mp_np = out["mol_mean_p"].float().cpu().numpy()

        for b_i, b in enumerate(ch):
            n_c = len(b["rows"])
            out_cols[id_col].extend([b["id"]] * n_c)
            if id_col != "qid":
                out_cols["qid"].extend([b["qid"]] * n_c)
            out_cols["ik14"].extend(b["ik14"])
            out_cols["row"].extend(b["rows"])
            out_cols["is_true"].extend(b["is_true"])
            out_cols["ll_fwd"].extend(ll_np[b_i, :n_c].tolist())
            out_cols["plddt_score"].extend(ms_np[b_i, :n_c].tolist())
            out_cols["plddt_mean_logp"].extend(ml_np[b_i, :n_c].tolist())
            out_cols["plddt_softmin_logp"].extend(sm_np[b_i, :n_c].tolist())
            out_cols["plddt_min_logp"].extend(mn_np[b_i, :n_c].tolist())
            out_cols["plddt_mean_p"].extend(mp_np[b_i, :n_c].tolist())

    return pl.DataFrame(out_cols)


def _swapguard_metrics(rt: pl.DataFrame, pm: pl.DataFrame, col: str, denom: int = 500) -> dict[str, Any]:
    rp = rt.select("qid", "ik14", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos: list[float] = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-10 and np.std(b) > 1e-10:
                val = spearmanr(a, b).statistic
                if np.isfinite(val):
                    rhos.append(float(val))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = float(mrr25_denom(rt, "qid", "is_true", col, denom))
    mrr_p = float(mrr25_denom(pm, "qid", "is_true", col, denom))
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "med_rho": round(med_rho, 5),
        "pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _eval_blends(
    df: pl.DataFrame,
    id_col: str,
    base_col: str,
    plddt_col: str,
    fams_df: pl.DataFrame,
    denom: int,
    *,
    top8_only: bool = False,
) -> dict[str, Any]:
    """Evaluate z-blends `base + alpha * plddt` (either full-slate or strictly Top-8 reranking)."""
    # Deduplicate by (id_col, ik14) taking max of each score
    agg = df.group_by([id_col, "ik14"]).agg(
        pl.col("is_true").any().alias("is_true"),
        pl.col(base_col).max().alias("_base"),
        pl.col(plddt_col).max().alias("_plddt"),
    )
    z_base = (
        pl.when(pl.col("_base").std().over(id_col) > 1e-12)
        .then((pl.col("_base") - pl.col("_base").mean().over(id_col)) / pl.col("_base").std().over(id_col))
        .otherwise(0.0)
        .clip(-5.0, 5.0)
    )
    z_pl = (
        pl.when(pl.col("_plddt").std().over(id_col) > 1e-12)
        .then((pl.col("_plddt") - pl.col("_plddt").mean().over(id_col)) / pl.col("_plddt").std().over(id_col))
        .otherwise(0.0)
        .clip(-5.0, 5.0)
    )
    agg = agg.with_columns(
        z_base.alias("_zb"),
        z_pl.alias("_zp"),
        pl.col("_base").rank(method="ordinal", descending=True).over(id_col).alias("_brk"),
    )
    ids_ordered = fams_df[id_col].to_list()
    fams = fams_df["family"].to_numpy()
    base_q = pl.DataFrame({id_col: ids_ordered})

    mrr_base_arr = base_q.join(mrr25_per_query(agg, id_col, "is_true", "_base"), on=id_col, how="left").fill_null(0.0)["mrr25"].to_numpy()
    out: dict[str, Any] = {"base_mrr25": round(float(mrr_base_arr.sum()) / float(denom), 5), "alphas": {}}

    for alpha in (0.05, 0.10, 0.20, 0.35, 0.50):
        if top8_only:
            # Rerank ONLY Top-8 candidates of `base_col`; keep ranks >8 strictly below Top-8
            score_expr = (
                pl.when(pl.col("_brk") <= 8)
                .then(100.0 + pl.col("_zb") + float(alpha) * pl.col("_zp"))
                .otherwise(pl.col("_zb"))
            )
        else:
            score_expr = pl.col("_zb") + float(alpha) * pl.col("_zp")
        tmp = agg.with_columns(score_expr.alias("_sc"))
        mrr_new_arr = base_q.join(mrr25_per_query(tmp, id_col, "is_true", "_sc"), on=id_col, how="left").fill_null(0.0)["mrr25"].to_numpy()
        boot = paired_family_bootstrap(mrr_new_arr, mrr_base_arr, fams)
        out["alphas"][str(alpha)] = {
            "mrr25": round(float(mrr_new_arr.sum()) / float(denom), 5),
            "delta": boot["delta"],
            "ci95": boot["ci95"],
            "sig": boot["sig"],
        }
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Gate 3: Graded Isomer Scoring & SwapGuard for Atom-pLDDT")
    p.add_argument("--plddt-ckpt", type=Path, required=True)
    p.add_argument("--specuni-ckpt", type=Path, default=DEFAULT_SPECUNI_CKPT)
    p.add_argument("--out-dir", type=Path, default=Path("data/tmp/atom_plddt_20261203/gate3_scoring"))
    p.add_argument("--batch-queries", type=int, default=4)
    args = p.parse_args(argv)

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    specuni_p = args.specuni_ckpt if args.specuni_ckpt.is_absolute() else (ROOT / args.specuni_ckpt)
    plddt_p = args.plddt_ckpt if args.plddt_ckpt.is_absolute() else (ROOT / args.plddt_ckpt)
    specuni = load_frozen_specuni(specuni_p, device)
    head, _ = load_plddt_head(plddt_p, device)

    v29_eval_dir = ROOT / "data/tmp/specuni_v29_clean_scratch_20261203/eval_full"
    report: dict[str, Any] = {"plddt_ckpt": str(args.plddt_ckpt), "specuni_ckpt": str(args.specuni_ckpt)}

    with usage.Scope(whole=True) as scope:
        # 1. Official SwapGuard (NP500-k64 right vs perm)
        arch = check_unsealed(ROOT / "data/tmp/verifier_20261122/np500")
        sg_dfs: dict[str, pl.DataFrame] = {}
        for name in ("table", "table_perm"):
            tdir = arch / name
            qdf = pl.read_parquet(tdir / "queries.parquet")
            tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
            prop = pl.read_parquet(tdir / "scores/kin2.parquet")
            sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
            jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
            sub = (
                tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
            )
            sc = score_panel_plddt(
                specuni, head, qdf, sub, tdir / "spectra", tdir / "packed", device,
                id_col="qid", batch_queries=args.batch_queries,
            )
            sc.write_parquet(args.out_dir / f"sg_{name}.parquet")
            sg_dfs[name] = sc

        sg_res = {
            col: _swapguard_metrics(sg_dfs["table"], sg_dfs["table_perm"], col, 500)
            for col in ("plddt_score", "plddt_mean_logp", "plddt_softmin_logp", "plddt_min_logp", "plddt_mean_p", "ll_fwd")
        }
        # Also check SwapGuard on ll_fwd + 0.20 * plddt_score blend!
        for name in ("table", "table_perm"):
            d = sg_dfs[name]
            zb = (d["ll_fwd"] - d["ll_fwd"].mean()) / max(1e-8, float(d["ll_fwd"].std() or 1.0))
            zp = (d["plddt_score"] - d["plddt_score"].mean()) / max(1e-8, float(d["plddt_score"].std() or 1.0))
            sg_dfs[name] = d.with_columns((zb + 0.20 * zp).alias("blend_fwd_plddt20"))
        sg_res["blend_fwd_plddt20"] = _swapguard_metrics(sg_dfs["table"], sg_dfs["table_perm"], "blend_fwd_plddt20", 500)
        report["swapguard_k64"] = sg_res
        print("[Gate 3 SwapGuard]", json.dumps(sg_res, indent=2), flush=True)

        # 2. H1-k128 (154 primary bags)
        h1_in = check_unsealed(ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input")
        h1_ev = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128")
        h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        h1_ids = h1_lbl_b["bag_id"].implode()
        h1_b = pl.read_parquet(h1_in / "bags.parquet").filter(pl.col("bag_id").is_in(h1_ids))
        h1_c = (
            pl.read_parquet(h1_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(h1_ids))
            .join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        h1_sc = score_panel_plddt(
            specuni, head, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed", device,
            id_col="bag_id", batch_queries=1,
        )
        h1_sc.write_parquet(args.out_dir / "h1_k128.parquet")
        h1_fams = h1_lbl_b.select("bag_id", "family")
        h1_res: dict[str, Any] = {
            "n_bags": int(h1_lbl_b.height),
            "standalone": {
                col: round(float(mrr25_denom(h1_sc, "bag_id", "is_true", col, h1_lbl_b.height)), 5)
                for col in ("ll_fwd", "plddt_score", "plddt_mean_logp", "plddt_softmin_logp", "plddt_min_logp", "plddt_mean_p")
            },
            "blend_vs_ll_fwd_full": _eval_blends(h1_sc, "bag_id", "ll_fwd", "plddt_score", h1_fams, h1_lbl_b.height, top8_only=False),
            "blend_vs_ll_fwd_top8": _eval_blends(h1_sc, "bag_id", "ll_fwd", "plddt_score", h1_fams, h1_lbl_b.height, top8_only=True),
        }
        if (v29_eval_dir / "h1_k128.parquet").is_file():
            v29_h1 = pl.read_parquet(v29_eval_dir / "h1_k128.parquet").select("bag_id", "ik14", "specuni_score", "specuni_rag")
            j_h1 = h1_sc.join(v29_h1.group_by(["bag_id", "ik14"]).agg(pl.all().max()), on=["bag_id", "ik14"], how="inner")
            h1_res["blend_vs_v29_norag_top8"] = _eval_blends(j_h1, "bag_id", "specuni_score", "plddt_score", h1_fams, h1_lbl_b.height, top8_only=True)
            h1_res["blend_vs_v29_rag_top8"] = _eval_blends(j_h1, "bag_id", "specuni_rag", "plddt_score", h1_fams, h1_lbl_b.height, top8_only=True)
        report["h1_k128"] = h1_res
        print("[Gate 3 H1]", json.dumps(h1_res["standalone"]), flush=True)

        # 3. NP500-k128 (500 primary bags)
        np_in = check_unsealed(ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input")
        np_ev = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128")
        np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
        np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
        np_ids = np_lbl_b["bag_id"].implode()
        np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(np_ids))
        np_c = (
            pl.read_parquet(np_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(np_ids))
            .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        np_sc = score_panel_plddt(
            specuni, head, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed", device,
            id_col="bag_id", batch_queries=args.batch_queries,
        )
        np_sc.write_parquet(args.out_dir / "np500_k128.parquet")
        np_fams = np_lbl_b.select("bag_id", "family")
        np_res: dict[str, Any] = {
            "n_bags": int(np_lbl_b.height),
            "standalone": {
                col: round(float(mrr25_denom(np_sc, "bag_id", "is_true", col, np_lbl_b.height)), 5)
                for col in ("ll_fwd", "plddt_score", "plddt_mean_logp", "plddt_softmin_logp", "plddt_min_logp", "plddt_mean_p")
            },
            "blend_vs_ll_fwd_full": _eval_blends(np_sc, "bag_id", "ll_fwd", "plddt_score", np_fams, np_lbl_b.height, top8_only=False),
            "blend_vs_ll_fwd_top8": _eval_blends(np_sc, "bag_id", "ll_fwd", "plddt_score", np_fams, np_lbl_b.height, top8_only=True),
        }
        if (v29_eval_dir / "np500_k128.parquet").is_file():
            v29_np = pl.read_parquet(v29_eval_dir / "np500_k128.parquet").select("bag_id", "ik14", "specuni_score", "specuni_rag")
            j_np = np_sc.join(v29_np.group_by(["bag_id", "ik14"]).agg(pl.all().max()), on=["bag_id", "ik14"], how="inner")
            np_res["blend_vs_v29_norag_top8"] = _eval_blends(j_np, "bag_id", "specuni_score", "plddt_score", np_fams, np_lbl_b.height, top8_only=True)
            np_res["blend_vs_v29_rag_top8"] = _eval_blends(j_np, "bag_id", "specuni_rag", "plddt_score", np_fams, np_lbl_b.height, top8_only=True)
        report["np500_k128"] = np_res
        print("[Gate 3 NP500]", json.dumps(np_res["standalone"]), flush=True)

        # 4. W1 EnvNP (`pool == "np"`, 250 real timsTOF NP bags)
        w1_in = check_unsealed(ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input")
        w1_ev = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/eval/w1")
        w1_pk = check_unsealed(ROOT / "data/tmp/iso_unified_20261124/w1-packed")
        w1_lbl_b = pl.read_parquet(w1_ev / "bags.parquet").filter(pl.col("pool") == "np")
        w1_lbl_c = pl.read_parquet(w1_ev / "lists_s3.parquet", columns=["bag_id", "ik14", "is_true"])
        w1_ids = w1_lbl_b["bag_id"].implode()
        w1_b = pl.read_parquet(w1_in / "bags.parquet").filter(pl.col("bag_id").is_in(w1_ids))
        w1_c = (
            pl.read_parquet(w1_in / "lists_s3.parquet")
            .filter(pl.col("bag_id").is_in(w1_ids))
            .join(w1_lbl_c, on=["bag_id", "ik14"], how="left")
            .with_columns(pl.col("is_true").fill_null(False))
        )
        w1_sc = score_panel_plddt(
            specuni, head, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed", device,
            id_col="bag_id", batch_queries=args.batch_queries,
        )
        w1_sc.write_parquet(args.out_dir / "w1_envnp.parquet")
        w1_fams = w1_lbl_b.select("bag_id", "family")
        w1_res: dict[str, Any] = {
            "n_bags": int(w1_lbl_b.height),
            "standalone": {
                col: round(float(mrr25_denom(w1_sc, "bag_id", "is_true", col, w1_lbl_b.height)), 5)
                for col in ("ll_fwd", "plddt_score", "plddt_mean_logp", "plddt_softmin_logp", "plddt_min_logp", "plddt_mean_p")
            },
            "blend_vs_ll_fwd_full": _eval_blends(w1_sc, "bag_id", "ll_fwd", "plddt_score", w1_fams, w1_lbl_b.height, top8_only=False),
            "blend_vs_ll_fwd_top8": _eval_blends(w1_sc, "bag_id", "ll_fwd", "plddt_score", w1_fams, w1_lbl_b.height, top8_only=True),
        }
        if (v29_eval_dir / "w1.parquet").is_file():
            v29_w1 = (
                pl.read_parquet(v29_eval_dir / "w1.parquet")
                .filter(pl.col("bag_id").is_in(w1_ids))
                .select("bag_id", "ik14", "specuni_score", "specuni_rag")
            )
            j_w1 = w1_sc.join(v29_w1.group_by(["bag_id", "ik14"]).agg(pl.all().max()), on=["bag_id", "ik14"], how="inner")
            w1_res["blend_vs_v29_norag_top8"] = _eval_blends(j_w1, "bag_id", "specuni_score", "plddt_score", w1_fams, w1_lbl_b.height, top8_only=True)
            w1_res["blend_vs_v29_rag_top8"] = _eval_blends(j_w1, "bag_id", "specuni_rag", "plddt_score", w1_fams, w1_lbl_b.height, top8_only=True)
        report["w1_envnp"] = w1_res
        print("[Gate 3 W1 EnvNP]", json.dumps(w1_res["standalone"]), flush=True)

    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    )
    report["peak_vram_gib"] = peak_vram_gib
    report["total_wall_s"] = round(time.monotonic() - t0, 2)
    report["scope"] = scope.report()
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("[gate3_scoring] DONE", flush=True)


if __name__ == "__main__":
    main()
