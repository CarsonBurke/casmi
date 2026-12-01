"""GPU job for Zero-LGBM v10 consolidation:
1. Export Stage1-Unified v5 (runs/stage1_unified/v5/ema_final.pt, agg='colbert') across ALL 5 v8_unify panels:
   - sg_right.parquet, sg_perm.parquet (NP500 SwapGuard top-64)
   - np500.parquet (100% of NP500 listed slot_fill rows)
   - h1.parquet (100% of H1 listed slot_fill rows)
   - w1.parquet (100% of W1 listed slot_fill rows)
2. Quantify End-to-End Stage-1 Shortlist Rescue (NP500 & H1) with SpecUni:
   - NP500 Full (500q, 815k DB rows): kin2 top-128 vs (kin2 + 0.5*s1u_v5) top-128, scoring all rescued/dropped
     queries + 50-query control sample with SpecUni v3+v4+v6+v7_arch and +v15_clean_ce+v17_warm_phys.
   - H1 Wide Pool (154q, 2.69M DB rows): legacy vs (logrk_leg + 0.30*s1u_v5) at K128 & K500, packing and
     scoring all rescued/dropped queries with the same 6 SpecUni checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CASMI_CACHE_ROOT", "/home/marvin/Documents/repositories/casmi/data/cache")

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi.inverse.data import FingerprintStore, fp_cache  # noqa: E402
from casmi.molgraph import GraphStore, graph_cache  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.specuni.eval import score_specuni_panel  # noqa: E402
from casmi.stage1_unified.eval import (  # noqa: E402
    H1_WIDE,
    W1_PACKED,
    _score_df_per_scan,
    encode_molecules_cached,
    encode_molecules_packed_eval,
    encode_scans_packed,
    encode_scans_spectrum_store,
    eval_single_query,
    load_stage1_unified,
    zscore,
)
from casmi.stage1_unified.model import score_scans_against_mols  # noqa: E402
from casmi.treecross.bienc import _madvise_random  # noqa: E402
from casmi.v8_unify.replay import load_h1_panel, load_np500_panel, load_w1_held_panel  # noqa: E402
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint  # noqa: E402
from casmi.writer.specuni_score import pack_cands_and_spectra  # noqa: E402

MAIN_ROOT = Path("/home/marvin/Documents/repositories/casmi")
MAIN_DATA = MAIN_ROOT / "data"

S1U_V5_CKPT = MAIN_ROOT / "runs/stage1_unified/v5/ema_final.pt"
SPECUNI_CKPTS = {
    "v3": MAIN_ROOT / "runs/specuni/v3_rag6ep/ema_stage2b.pt",
    "v4": MAIN_ROOT / "runs/specuni/v4_rag6ep/ema_stage2b.pt",
    "v6": MAIN_ROOT / "runs/specuni/v6_rag6ep/ema_stage2b.pt",
    "v7": MAIN_ROOT / "runs/specuni/v7_arch_rag6ep/ema_stage2b.pt",
    "v15": MAIN_ROOT / "runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt",
    "v17": MAIN_ROOT / "runs/specuni/v17_warm_phys_rag6ep/ema_stage2b.pt",
}


def _score_listed_panel_s1u(
    model,
    graph_fn,
    fps: FingerprintStore,
    graphs: GraphStore,
    fpc,
    gcc,
    listed_df: pl.DataFrame,
    z_q_map: dict,
    tau: float,
    alpha_f: float,
    device: torch.device,
    tag: str,
) -> pl.DataFrame:
    """Score `(qid, ik14, smiles)` rows with Stage1-Unified v5 via cached fps/graphs."""
    t0 = time.monotonic()
    uniq_s = listed_df["smiles"].unique()
    smi_map = (
        fpc.found(uniq_s)
        .rename({"row": "fp_row"})
        .join(gcc.found(uniq_s).rename({"row": "g_row"}), on="smiles", how="inner")
    )
    df = listed_df.select("qid", "ik14", "smiles").join(smi_map, on="smiles", how="inner").sort("qid")
    cov = df.height / max(1, listed_df.height)
    print(f"[s1u {tag}] matched {df.height:,}/{listed_df.height:,} rows ({100*cov:.2f}%)", flush=True)

    pair_key = df["fp_row"].to_numpy().astype(np.int64) * 1_000_000_000 + df["g_row"].to_numpy().astype(np.int64)
    _, first_idx, inv_g = np.unique(pair_key, return_index=True, return_inverse=True)
    uniq_fp = df["fp_row"].to_numpy().astype(np.int64)[first_idx]
    uniq_gr = df["g_row"].to_numpy().astype(np.int64)[first_idx]
    z_m, z_mf, gpu_s = encode_molecules_cached(model, graph_fn, fps, graphs, uniq_fp, uniq_gr, device)
    print(
        f"[s1u {tag}] encoded {len(uniq_fp):,} unique mols in {gpu_s:.2f}s "
        f"({len(uniq_fp)/max(gpu_s, 1e-6):,.0f} mols/s)",
        flush=True,
    )

    q_arr = df["qid"].to_numpy()
    beg = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    end = np.r_[beg[1:], len(q_arr)]
    scores = np.empty(len(q_arr), dtype=np.float32)
    with torch.no_grad():
        for b, e in zip(beg, end, strict=True):
            qid = int(q_arr[b])
            zq, zqf = z_q_map[qid]
            m_idx = torch.from_numpy(inv_g[b:e]).to(device, dtype=torch.long)
            sc = score_scans_against_mols(
                zq,
                z_m[m_idx],
                tau,
                agg="colbert",
                z_scans_form=zqf,
                z_mols_form=(z_mf[m_idx] if z_mf is not None else None),
                alpha_form=alpha_f,
            )
            scores[b:e] = sc.float().cpu().numpy()

    out = (
        df.select("qid", "ik14")
        .with_columns(pl.Series("s1u_v5", scores).cast(pl.Float64))
        .group_by(["qid", "ik14"])
        .agg(pl.col("s1u_v5").max())
        .sort("qid", "ik14")
    )
    del z_m, z_mf
    torch.cuda.empty_cache()
    print(f"[s1u {tag}] exported {out.height:,} unique (qid,ik14) in {time.monotonic()-t0:.1f}s", flush=True)
    return out


def _z_per_qid(df: pl.DataFrame, col: str) -> np.ndarray:
    x = pl.when(pl.col(col).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
    mu = x.mean().over("qid")
    sd = x.std(ddof=0).over("qid").fill_null(1.0).replace(0.0, 1.0)
    return df.select(((x - mu) / sd).fill_null(0.0)).to_series().to_numpy()


def _eval_specuni_shortlist_dict(
    qdf: pl.DataFrame,
    cdf_base: pl.DataFrame,
    cdf_resc: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    tag: str,
) -> dict:
    """Score both base and rescued shortlists with all 6 SpecUni checkpoints and compute per-query MRR@25."""
    per_model_base: dict[str, pl.DataFrame] = {}
    per_model_resc: dict[str, pl.DataFrame] = {}
    for mk, ckpt_p in SPECUNI_CKPTS.items():
        model, _ = load_specuni_checkpoint(ckpt_p, device)
        try:
            sb = score_specuni_panel(model, qdf, cdf_base, spectra_dir, packed_dir, device, batch_queries=4, chunk_k=32)
            sr = score_specuni_panel(model, qdf, cdf_resc, spectra_dir, packed_dir, device, batch_queries=4, chunk_k=32)
            per_model_base[mk] = sb.select("qid", "ik14", "is_true", pl.col("specuni_score").alias(f"sc_{mk}"))
            per_model_resc[mk] = sr.select("qid", "ik14", "is_true", pl.col("specuni_score").alias(f"sc_{mk}"))
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    def _merge(dmap: dict[str, pl.DataFrame]) -> pl.DataFrame:
        keys = list(dmap.keys())
        df = dmap[keys[0]]
        for k in keys[1:]:
            df = df.join(dmap[k].select("qid", "ik14", f"sc_{k}"), on=["qid", "ik14"], how="left")
        # Add per-qid z-averaged ensembles
        z_cols = {k: _z_per_qid(df, f"sc_{k}") for k in keys}
        su3467 = np.mean([z_cols[k] for k in ("v3", "v4", "v6", "v7")], axis=0)
        su6 = np.mean([z_cols[k] for k in ("v3", "v4", "v6", "v7", "v15", "v17")], axis=0)
        return df.with_columns(
            pl.Series("sc_su3467", su3467),
            pl.Series("sc_su6", su6),
        )

    mb = _merge(per_model_base)
    mr = _merge(per_model_resc)

    out: dict = {"tag": tag, "n_scored_queries": int(mr["qid"].n_unique()), "ensembles": {}}
    for ename, col in (("su3467", "sc_su3467"), ("su3467_15_17", "sc_su6"), ("v7_arch", "sc_v7"), ("v15_clean_ce", "sc_v15")):
        per_q = []
        for qid in sorted(mr["qid"].unique().to_list()):
            gb = mb.filter(pl.col("qid") == qid)
            gr = mr.filter(pl.col("qid") == qid)
            b_has = bool(gb["is_true"].any()) if gb.height else False
            r_has = bool(gr["is_true"].any()) if gr.height else False
            mb_q = (
                eval_single_query(gb[col].to_numpy(), gb["is_true"].to_numpy(), gb["ik14"].to_numpy())
                if b_has
                else {"rk": 999999.0, "rr25": 0.0}
            )
            mr_q = (
                eval_single_query(gr[col].to_numpy(), gr["is_true"].to_numpy(), gr["ik14"].to_numpy())
                if r_has
                else {"rk": 999999.0, "rr25": 0.0}
            )
            per_q.append(
                {
                    "qid": int(qid),
                    "base_in": b_has,
                    "resc_in": r_has,
                    "base_rk": float(mb_q["rk"]),
                    "resc_rk": float(mr_q["rk"]),
                    "base_rr25": float(mb_q["rr25"]),
                    "resc_rr25": float(mr_q["rr25"]),
                    "delta_rr25": float(mr_q["rr25"] - mb_q["rr25"]),
                }
            )
        rescued_only = [x for x in per_q if (not x["base_in"]) and x["resc_in"]]
        dropped_only = [x for x in per_q if x["base_in"] and (not x["resc_in"])]
        both_in = [x for x in per_q if x["base_in"] and x["resc_in"]]
        out["ensembles"][ename] = {
            "n_rescued": len(rescued_only),
            "rescued_top1": sum(1 for x in rescued_only if x["resc_rk"] <= 1.5),
            "rescued_top5": sum(1 for x in rescued_only if x["resc_rk"] <= 5.5),
            "rescued_top25": sum(1 for x in rescued_only if x["resc_rk"] <= 25.5),
            "rescued_sum_rr25": round(sum(x["resc_rr25"] for x in rescued_only), 5),
            "n_dropped": len(dropped_only),
            "dropped_sum_rr25": round(sum(x["base_rr25"] for x in dropped_only), 5),
            "n_both_control": len(both_in),
            "both_control_delta_sum_rr25": round(sum(x["delta_rr25"] for x in both_in), 5),
            "net_sum_delta_rr25_changed_only": round(
                sum(x["delta_rr25"] for x in rescued_only) + sum(x["delta_rr25"] for x in dropped_only), 5
            ),
            "per_query": per_q,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=MAIN_DATA / "tmp/zero_lgbm_v10_20261201")
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_s1u = args.out_root / "s1u_v5_v8_export"
    out_s1u.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage1-Unified v5
    model = load_stage1_unified(S1U_V5_CKPT, device)
    tau = float(model.tau().item())
    alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
    graph_fn = model.encode_mol_graph

    # 2. Score NP500 SwapGuard (table + table_perm) & Full NP500 815k DB (for rescue!)
    arch = MAIN_DATA / "tmp/verifier_20261122/np500"
    fp_sidecar = MAIN_DATA / "tmp/gemini_20261125/fp_sidecars/np500"
    np500_full_df = None
    np500_qdf = None
    for name, out_fn in (("table", "sg_right.parquet"), ("table_perm", "sg_perm.parquet")):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db").with_columns(pl.col("qid").cast(pl.Int64))
        prop = pl.read_parquet(tdir / "scores/kin2.parquet").with_columns(pl.col("qid").cast(pl.Int64))
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        jcols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]

        qids = qdf["qid"].to_list()
        q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in qdf.select("qid", "spectra").iter_rows()}
        z_q_map = encode_scans_packed(model, qids, q_to_sids, tdir / "spectra", device)

        if name == "table_perm":
            sub = tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            eval_df = sub.with_columns(
                pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk")
            ).filter(pl.col("_prk") <= 64)
        else:
            eval_df = tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="left")

        uniq_rows = eval_df["row"].unique().sort().to_numpy().astype(np.int64)
        r2m = {int(r): i for i, r in enumerate(uniq_rows.tolist())}
        z_m, z_mf = encode_molecules_packed_eval(model, tdir / "packed", fp_sidecar, uniq_rows, device)
        sc = _score_df_per_scan(eval_df, "qid", "row", z_q_map, z_m, z_mf, r2m, tau, agg="colbert", alpha_form=alpha_f)
        eval_df = eval_df.with_columns(pl.Series("s1u_v5", sc).cast(pl.Float64))

        if name == "table":
            np500_full_df = eval_df
            np500_qdf = qdf
            sg_df = (
                eval_df.filter(pl.col("_prop").is_not_null())
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
            )
            sg_out = sg_df.group_by(["qid", "ik14"]).agg(pl.col("s1u_v5").max()).sort("qid", "ik14")
        else:
            sg_out = eval_df.group_by(["qid", "ik14"]).agg(pl.col("s1u_v5").max()).sort("qid", "ik14")
        sg_out.write_parquet(out_s1u / out_fn)
        print(f"[s1u {out_fn}] saved {sg_out.height:,} rows", flush=True)
        del z_m, z_mf
        torch.cuda.empty_cache()

    # 3. Open shared fp_cache + graph_cache for NP500 slots, H1 slots, W1 slots, and H1 wide pool
    fpc, gcc = fp_cache(), graph_cache()
    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gcc)
    _madvise_random(fps.idx)
    _madvise_random(fps.val)
    _madvise_random(graphs.data)

    # 3a. NP500 v8_unify slots
    np5_panel = load_np500_panel(MAIN_DATA, include_archived_plugins=False)
    np5_q = pl.read_parquet(arch / "table/queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    np5_q2s = {int(r[0]): [int(s) for s in r[1]] for r in np5_q.select("qid", "spectra").iter_rows()}
    z_q_np5 = encode_scans_packed(model, np5_q["qid"].to_list(), np5_q2s, arch / "table/spectra", device)
    np5_out = _score_listed_panel_s1u(
        model, graph_fn, fps, graphs, fpc, gcc,
        np5_panel.slots.filter(~pl.col("written")),
        z_q_np5, tau, alpha_f, device, "np500_slots",
    )
    np5_out.write_parquet(out_s1u / "np500.parquet")
    del np5_panel, z_q_np5

    # 3b. H1 v8_unify slots + H1 wide pool (for rescue!)
    h1_panel = load_h1_panel(MAIN_DATA, include_archived_plugins=False)
    h1_q = pl.read_parquet(H1_WIDE / "queries.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    h1_q2s = {int(r[0]): [int(s) for s in r[1]] for r in h1_q.select("qid", "spectra").iter_rows()}
    z_q_h1 = encode_scans_spectrum_store(model, h1_q["qid"].to_list(), h1_q2s, H1_WIDE / "frozen/data/test/spectra_store", device)
    h1_out = _score_listed_panel_s1u(
        model, graph_fn, fps, graphs, fpc, gcc,
        h1_panel.slots.filter(~pl.col("written")),
        z_q_h1, tau, alpha_f, device, "h1_slots",
    )
    h1_out.write_parquet(out_s1u / "h1.parquet")
    del h1_panel

    # H1 wide pool (2.69M rows) for rescue identification
    h1_paired = pl.read_parquet(H1_WIDE / "paired/paired-rr.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    h1_ans = pl.read_parquet(H1_WIDE / "scores/base-answers.parquet").with_columns(pl.col("qid").cast(pl.Int64))
    uniq_s = h1_ans["smiles"].unique()
    smi_map = fpc.found(uniq_s).rename({"row": "fp_row"}).join(gcc.found(uniq_s).rename({"row": "g_row"}), on="smiles", how="inner")
    p_ik = h1_paired.with_columns(pl.col("truth_key").str.slice(0, 14).alias("t_ik14")).select("qid", "t_ik14")
    h1_wide = (
        h1_ans.join(smi_map, on="smiles", how="inner")
        .join(p_ik, on="qid", how="inner")
        .with_columns((pl.col("ik14") == pl.col("t_ik14")).alias("is_true"))
        .sort("qid")
    )
    pk_h1 = h1_wide["fp_row"].to_numpy().astype(np.int64) * 1_000_000_000 + h1_wide["g_row"].to_numpy().astype(np.int64)
    _, first_h1, inv_h1 = np.unique(pk_h1, return_index=True, return_inverse=True)
    z_mh, z_mfh, h1_gpu_s = encode_molecules_cached(
        model, graph_fn, fps, graphs,
        h1_wide["fp_row"].to_numpy().astype(np.int64)[first_h1],
        h1_wide["g_row"].to_numpy().astype(np.int64)[first_h1],
        device,
    )
    print(f"[H1 wide] encoded {len(first_h1):,} unique mols in {h1_gpu_s:.1f}s", flush=True)
    q_arr = h1_wide["qid"].to_numpy()
    beg = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    end = np.r_[beg[1:], len(q_arr)]
    h1_s1_sc = np.empty(len(q_arr), dtype=np.float32)
    with torch.no_grad():
        for b, e in zip(beg, end, strict=True):
            qid = int(q_arr[b])
            zqh, zqfh = z_q_h1[qid]
            m_idx = torch.from_numpy(inv_h1[b:e]).to(device, dtype=torch.long)
            sc = score_scans_against_mols(
                zqh, z_mh[m_idx], tau, agg="colbert",
                z_scans_form=zqfh, z_mols_form=(z_mfh[m_idx] if z_mfh is not None else None), alpha_form=alpha_f,
            )
            h1_s1_sc[b:e] = sc.float().cpu().numpy()
    h1_wide = h1_wide.with_columns(pl.Series("s1u_v5", h1_s1_sc).cast(pl.Float64))
    del z_mh, z_mfh, z_q_h1
    torch.cuda.empty_cache()

    # 3c. W1 v8_unify slots (1.31M rows, 2,736 queries)
    w1_panel = load_w1_held_panel(MAIN_DATA, include_archived_plugins=False)
    w1_q = pl.read_parquet(W1_PACKED / "queries.parquet", columns=["qid", "spectra"]).with_columns(pl.col("qid").cast(pl.Int64))
    w1_q2s = {int(r[0]): [int(s) for s in r[1]] for r in w1_q.select("qid", "spectra").iter_rows()}
    w1_qids = sorted(w1_panel.owners["qid"].to_list())
    z_q_w1 = encode_scans_packed(model, w1_qids, w1_q2s, W1_PACKED / "spectra", device)
    w1_out = _score_listed_panel_s1u(
        model, graph_fn, fps, graphs, fpc, gcc,
        w1_panel.slots.filter(~pl.col("written")),
        z_q_w1, tau, alpha_f, device, "w1_slots",
    )
    w1_out.write_parquet(out_s1u / "w1.parquet")
    del w1_panel, z_q_w1

    # Free Stage1-Unified v5 before loading SpecUni models
    del model, graph_fn
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # Part B: End-to-End Stage-1 Shortlist Rescue (NP500 & H1) with SpecUni
    # =========================================================================
    rescue_report: dict = {"np500": {}, "h1": {}}

    # B1. NP500 Full (500q, 815k DB rows): kin2 top-128 vs (kin2 + 0.5*s1u_v5) top-128
    assert np500_full_df is not None and np500_qdf is not None
    base_top128_parts, resc_top128_parts = [], []
    np_rescued_qids, np_dropped_qids, np_both_qids = [], [], []
    for (qid,), grp in np500_full_df.group_by("qid", maintain_order=True):
        kn = grp["_prop"].fill_null(-1e9).to_numpy()
        s1 = grp["s1u_v5"].to_numpy()
        b50 = zscore(kn) + 0.5 * zscore(s1)
        g2 = grp.with_columns(pl.Series("_b50", b50))
        top_b = g2.sort("_prop", descending=True, nulls_last=True).head(128)
        top_r = g2.sort("_b50", descending=True, nulls_last=True).head(128)
        in_b = bool(top_b["is_true"].any())
        in_r = bool(top_r["is_true"].any())
        if (not in_b) and in_r:
            np_rescued_qids.append(int(qid))
        elif in_b and (not in_r):
            np_dropped_qids.append(int(qid))
        elif in_b and in_r:
            np_both_qids.append(int(qid))
        base_top128_parts.append(top_b.select("qid", "ik14", "row", "is_true"))
        resc_top128_parts.append(top_r.select("qid", "ik14", "row", "is_true"))

    print(
        f"[NP500 rescue] rescued_R128={len(np_rescued_qids)}, dropped_R128={len(np_dropped_qids)}, "
        f"both_in={len(np_both_qids)}",
        flush=True,
    )
    ctrl_qids = sorted(np_both_qids)[:: max(1, len(np_both_qids) // 50)][:50]
    sel_np_qids = sorted(set(np_rescued_qids) | set(np_dropped_qids) | set(ctrl_qids))
    cdf_np_b = pl.concat(base_top128_parts).filter(pl.col("qid").is_in(sel_np_qids))
    cdf_np_r = pl.concat(resc_top128_parts).filter(pl.col("qid").is_in(sel_np_qids))
    qdf_np_sel = np500_qdf.filter(pl.col("qid").is_in(sel_np_qids))

    np_spec_res = _eval_specuni_shortlist_dict(
        qdf_np_sel, cdf_np_b, cdf_np_r, arch / "table/spectra", arch / "table/packed", device, tag="np500_r128"
    )
    for _ename, ed in np_spec_res["ensembles"].items():
        ed["exact_panel_delta_mrr25_500q"] = round(ed["net_sum_delta_rr25_changed_only"] / 500.0, 5)
    rescue_report["np500"] = {
        "n_total_queries": 500,
        "rescued_qids": sorted(np_rescued_qids),
        "dropped_qids": sorted(np_dropped_qids),
        "n_both_in_r128": len(np_both_qids),
        "specuni_eval": np_spec_res,
    }

    # B2. H1 Wide Pool (154q, 2.69M rows, 145 matched truths): legacy vs logrk_leg + 0.30*s1u_v5 at K128 & K500
    for K, ktag in ((128, "h1_k128"), (500, "h1_k500")):
        h1_b_parts, h1_r_parts = [], []
        h1_resc_q, h1_drop_q = [], []
        for (qid,), grp in h1_wide.group_by("qid", maintain_order=True):
            if not grp["is_true"].any():
                continue
            leg = grp["score"].to_numpy()
            s1 = grp["s1u_v5"].to_numpy()
            rk_leg = np.argsort(np.argsort(-np.where(np.isfinite(leg), leg, -1e9))) + 1.0
            rk_s1 = np.argsort(np.argsort(-np.where(np.isfinite(s1), s1, -1e9))) + 1.0
            blend = -np.log(rk_leg + 5.0) - 0.30 * np.log(rk_s1 + 5.0)
            g2 = grp.with_columns(pl.Series("_blend", blend))
            top_b = g2.sort("score", descending=True, nulls_last=True).head(K)
            top_r = g2.sort("_blend", descending=True, nulls_last=True).head(K)
            in_b = bool(top_b["is_true"].any())
            in_r = bool(top_r["is_true"].any())
            if (not in_b) and in_r:
                h1_resc_q.append(int(qid))
                h1_b_parts.append(top_b.select("qid", "ik14", "smiles", "is_true"))
                h1_r_parts.append(top_r.select("qid", "ik14", "smiles", "is_true"))
            elif in_b and (not in_r):
                h1_drop_q.append(int(qid))
                h1_b_parts.append(top_b.select("qid", "ik14", "smiles", "is_true"))
                h1_r_parts.append(top_r.select("qid", "ik14", "smiles", "is_true"))

        print(f"[H1 rescue {ktag}] rescued={len(h1_resc_q)} ({h1_resc_q}), dropped={len(h1_drop_q)} ({h1_drop_q})", flush=True)
        h1_entry: dict = {
            "K": K,
            "n_total_queries": 154,
            "rescued_qids": sorted(h1_resc_q),
            "dropped_qids": sorted(h1_drop_q),
        }
        if h1_b_parts:
            all_b = pl.concat(h1_b_parts)
            all_r = pl.concat(h1_r_parts)
            union_cands = pl.concat([all_b, all_r]).unique(["qid", "ik14"])
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"h1_rescue_{ktag}_"))
            try:
                sp_store = SpectrumStore(H1_WIDE / "frozen/data/test/spectra_store")
                packed_dir, spectra_dir, mat_cands, pack_q = pack_cands_and_spectra(
                    union_cands, h1_q2s, sp_store, tmp_dir, workers=4
                )
                row_map = mat_cands.select("qid", "ik14", "row")
                cdf_hb = all_b.join(row_map, on=["qid", "ik14"], how="inner")
                cdf_hr = all_r.join(row_map, on=["qid", "ik14"], how="inner")
                h1_spec_res = _eval_specuni_shortlist_dict(
                    pack_q, cdf_hb, cdf_hr, spectra_dir, packed_dir, device, tag=ktag
                )
                for _ename, ed in h1_spec_res["ensembles"].items():
                    ed["exact_panel_delta_mrr25_154q"] = round(ed["net_sum_delta_rr25_changed_only"] / 154.0, 5)
                h1_entry["specuni_eval"] = h1_spec_res
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        rescue_report["h1"][ktag] = h1_entry

    rescue_report["total_wall_seconds"] = round(time.monotonic() - t_all, 2)
    rep_path = args.out_root / "rescue_report.json"
    rep_path.write_text(json.dumps(rescue_report, indent=2) + "\n")
    print(f"[DONE] wrote {rep_path} in {rescue_report['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
