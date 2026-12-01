"""Phase 0 zero-retraining GPU evaluation of pure-physics SpecDenoise v1.

Evaluates Raw vs Filter A vs Filter A+B vs Filter A+B+C on frozen:
  - SpecUni v7-arch      (`runs/specuni/v7_arch_rag6ep/ema_stage2b.pt`)
  - SpecUni v15-clean-ce (`runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt`)

Across ALL 4 panels in ONE single GPU job:
  1. SwapGuard NP500-k64 (`table` + `table_perm`, gate: `perm <= 0.100, median_rho <= 0.250`)
  2. NP500-k128 (NoRAG, RAG, Head-1 `ll_fwd`, 5000-draw paired family-bootstrap CIs vs Raw)
  3. H1-k128 (NoRAG, RAG, Head-1 `ll_fwd`, 5000-draw paired family-bootstrap CIs vs Raw,
     PLUS adduct-stratified breakdown: `[M+Na]+`, `[M+Cl]-`, `[M+H]+`, `[M-H]-`, `[M+NH4]+`)
  4. W1 (`strict_2736`, `disjoint_1713`, `w1_pool_np`, 5000-draw paired family-bootstrap CIs vs Raw)

100% exact speedups (zero approximation):
  - Shared CPU packing + H2D transfer across both frozen models per batch.
  - Exact changed-bag caching across modes: if a bag's denoised scans have identical kept peak
    indices to an already-scored mode, its exact scores are reused without re-running GPU inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.isoformer.library_data import LibrarySidecar, move_library
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker, ROOT, run_unified_step_from_raw
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
from casmi.specuni.eval import mrr25_denom, mrr25_per_query, paired_family_bootstrap
from casmi.specuni.model import SpecUni
from casmi.specuni.train import _build_adduct_map, _move_to_dev
from casmi.treecross.rag import assemble_sidecar_for_treecross

MODES: tuple[str, ...] = ("raw", "A", "AB", "ABC")

MODELS: dict[str, Path] = {
    "v7_arch": ROOT / "runs/specuni/v7_arch_rag6ep/ema_stage2b.pt",
    "v15_clean_ce": ROOT / "runs/specuni/v15_clean_ce_rag6ep/ema_stage2b.pt",
}


def _load_models(device: torch.device) -> dict[str, SpecUni]:
    loaded: dict[str, SpecUni] = {}
    for name, ckpt_path in MODELS.items():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = SpecUniConfig(**ck["config"])
        model = SpecUni(cfg).to(device)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        loaded[name] = model
    # Verify shared packing assumptions
    cfgs = [m.cfg for m in loaded.values()]
    assert all(c.adducts == cfgs[0].adducts for c in cfgs), "Models must share adduct vocabulary"
    assert all(c.p_max == cfgs[0].p_max for c in cfgs), "Models must share p_max"
    return loaded


def _build_bags_meta(
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra: PackedSpectra,
    *,
    id_col: str,
    s_max: int = 12,
) -> list[dict]:
    if "formula" in cdf.columns:
        f_vocab = cdf.select("formula").unique(maintain_order=True).with_row_index("_fid")
        c_work = cdf.join(f_vocab, on="formula", how="left")
    else:
        c_work = cdf.with_columns(pl.lit(0, dtype=pl.Int64).alias("_fid"))

    agg_exprs = [
        pl.col("row").alias("_rows"),
        pl.col("_fid").alias("_fids"),
        pl.col("ik14").alias("_ik14"),
    ]
    if "is_true" in c_work.columns:
        agg_exprs.append(pl.col("is_true").alias("_is_true"))
    if "qid" in c_work.columns and id_col != "qid":
        agg_exprs.append(pl.col("qid").first().alias("_qid"))

    cg = c_work.group_by(id_col, maintain_order=True).agg(agg_exprs)
    spec_col = "spectra" if "spectra" in qdf.columns else "scans"
    q_sub = qdf.select(id_col, pl.col(spec_col).alias("_spectra"))
    joined = cg.join(q_sub, on=id_col, how="inner")

    bags_meta = []
    for r in joined.iter_rows(named=True):
        scans = [int(s) for s in r["_spectra"] if 0 <= int(s) < len(spectra.kept) and spectra.kept[int(s)]][:s_max]
        if not scans:
            continue
        bags_meta.append(
            {
                "id": int(r[id_col]),
                "qid": int(r["_qid"]) if "_qid" in r else int(r[id_col]),
                "rows": [int(x) for x in r["_rows"]],
                "formula_ids": [int(x) for x in r["_fids"]],
                "ik14": list(r["_ik14"]),
                "is_true": list(r["_is_true"]) if "_is_true" in r else [False] * len(r["_rows"]),
                "spectra": scans,
            }
        )
    return bags_meta


def _bag_signature(
    scans: list[int],
    spectra: PackedSpectra,
    orig_local_idx: np.ndarray | None,
) -> bytes:
    """Exact signature of a bag's denoised scans (bit-for-bit identical iff kept peak indices match)."""
    h = hashlib.blake2b(digest_size=16)
    off = spectra.off
    for s in scans:
        p0, p1 = int(off[s]), int(off[s + 1])
        h.update(s.to_bytes(4, "little", signed=True))
        h.update((p1 - p0).to_bytes(4, "little", signed=False))
        if orig_local_idx is None:
            h.update(b"RAW")
        else:
            # Check if identical to arange(p1-p0) -> same as RAW when unchanged
            sub = orig_local_idx[p0:p1]
            if len(sub) > 0 and sub[0] == 0 and sub[-1] == len(sub) - 1 and (len(sub) == 1 or np.all(np.diff(sub) == 1)):
                h.update(b"RAW")
            else:
                h.update(sub.tobytes())
    return h.digest()


def _score_panel_all_modes(
    models: dict[str, SpecUni],
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    batch_queries: int = 4,
    chunk_k: int = 32,
    s_max: int = 12,
    library_sidecar: LibrarySidecar | None = None,
) -> tuple[dict[str, dict[str, pl.DataFrame]], dict[str, dict]]:
    """Score a panel across all `MODES` and all `models`, sharing packing and caching unchanged bags."""
    store = PackedStore(packed_dir)
    spectra_raw = PackedSpectra.load(spectra_dir)
    first_model = next(iter(models.values()))
    adduct_map = _build_adduct_map(spectra_raw, first_model.cfg.adducts)
    bags_meta = _build_bags_meta(qdf, cdf, spectra_raw, id_col=id_col, s_max=s_max)
    use_fp16 = device.type == "cuda"

    # Cache: (bag_id, signature) -> {model_name: {"score": np.ndarray, "ll_fwd": np.ndarray, "rag": np.ndarray | None}}
    bag_cache: dict[tuple[int, bytes], dict[str, dict[str, np.ndarray]]] = {}
    results_dfs: dict[str, dict[str, pl.DataFrame]] = {m: {} for m in MODES}
    mode_stats: dict[str, dict] = {}

    for mode in MODES:
        t0 = time.monotonic()
        cfg = DenoiseConfig.from_mode(mode)
        spectra_dn, orig_local_idx, dn_stats = denoise_packed_spectra(spectra_raw, cfg)

        # Partition bags into cached (exact bit-for-bit match) vs dirty (needs GPU scoring)
        bag_sigs: list[bytes] = []
        dirty_indices: list[int] = []
        for idx, b in enumerate(bags_meta):
            sig = _bag_signature(b["spectra"], spectra_dn, orig_local_idx)
            bag_sigs.append(sig)
            if (b["id"], sig) not in bag_cache:
                dirty_indices.append(idx)

        if dirty_indices:
            packer = FastBagPacker(
                store,
                spectra_dn,
                adduct_map=adduct_map,
                p_max=first_model.cfg.p_max,
                orig_local_idx=orig_local_idx,
            )
            dirty_bags = [bags_meta[i] for i in dirty_indices]
            dirty_sigs = [bag_sigs[i] for i in dirty_indices]
            # Dynamic candidate-capped batching: never pack >256 candidates into one GPU batch (prevents W1 OOM!)
            max_batch_cands = max(128, batch_queries * 64)
            chunks: list[list[dict]] = []
            chunk_sigs: list[list[bytes]] = []
            cur_ch: list[dict] = []
            cur_sg: list[bytes] = []
            cur_c = 0
            for b, sg in zip(dirty_bags, dirty_sigs, strict=True):
                nc = len(b["rows"])
                if cur_ch and (len(cur_ch) >= batch_queries or cur_c + nc > max_batch_cands):
                    chunks.append(cur_ch)
                    chunk_sigs.append(cur_sg)
                    cur_ch, cur_sg, cur_c = [], [], 0
                cur_ch.append(b)
                cur_sg.append(sg)
                cur_c += nc
            if cur_ch:
                chunks.append(cur_ch)
                chunk_sigs.append(cur_sg)

            def _pack_chunk(ch: list[dict]):
                c_max = max(len(b["rows"]) for b in ch)
                return packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_fp16)

            with torch.no_grad(), ThreadPoolExecutor(max_workers=1) as pack_pool:
                next_fut = pack_pool.submit(_pack_chunk, chunks[0])
                for step_idx, chunk in enumerate(chunks):
                    if use_fp16 and step_idx > 0 and step_idx % 20 == 0:
                        torch.cuda.empty_cache()
                    raw_cpu, shape, meta_cpu = next_fut.result()
                    if step_idx + 1 < len(chunks):
                        next_fut = pack_pool.submit(_pack_chunk, chunks[step_idx + 1])
                    raw = _move_to_dev(raw_cpu, device)
                    meta = _move_to_dev(meta_cpu, device)

                    lib_ev = None
                    if library_sidecar is not None:
                        b_ids = np.asarray([b["id"] for b in chunk], dtype=np.int64)
                        lib_ev = assemble_sidecar_for_treecross(
                            library_sidecar,
                            b_ids,
                            meta_cpu["cand_row_global"],
                            meta_cpu["peak_sid"],
                            meta_cpu["peak_orig_local"],
                            meta_cpu["sb_peak_valid"].numpy(),
                        )
                        lib_ev = move_library(lib_ev, device)

                    # Run BOTH frozen models on the exact same GPU batch!
                    batch_preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
                    for m_name, model in models.items():
                        with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                            out_nr, _ = run_unified_step_from_raw(
                                model, raw, shape, meta, chunk_k=chunk_k, library=None, compute_perm=False
                            )
                        sc_np = out_nr.score.float().cpu().numpy()
                        ll_np = out_nr.ll_fwd.float().cpu().numpy()
                        rg_np = None
                        if lib_ev is not None and model.lib_readout is not None:
                            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                                out_rg = model.forward_rag_from_base(
                                    h_base=out_nr.h_base,
                                    qp=out_nr.qp,
                                    w=meta["sb_w"],
                                    peak_valid=meta["sb_peak_valid"],
                                    cand_valid=meta["cand_valid"],
                                    cand_formula_id=meta["cand_formula_id"],
                                    ll_fwd=out_nr.ll_fwd,
                                    ll_ion=out_nr.ll_ion,
                                    s_duel=out_nr.s_duel,
                                    explained_bag=out_nr.explained_bag,
                                    unmatched_bag=out_nr.unmatched_bag,
                                    bag_spec_gate=out_nr.bag_spec_gate,
                                    library=lib_ev,
                                    r_rec=out_nr.r_rec,
                                    r_gf=out_nr.r_gf,
                                )
                            rg_np = out_rg.score.float().cpu().numpy()
                            del out_rg
                        del out_nr
                        batch_preds[m_name] = (sc_np, ll_np, rg_np)

                    del raw, meta, lib_ev
                    for b_i, b in enumerate(chunk):
                        n_c = len(b["rows"])
                        sig = chunk_sigs[step_idx][b_i]
                        entry: dict[str, dict[str, np.ndarray]] = {}
                        for m_name, (sc_np, ll_np, rg_np) in batch_preds.items():
                            entry[m_name] = {
                                "score": sc_np[b_i, :n_c].copy(),
                                "ll_fwd": ll_np[b_i, :n_c].copy(),
                                "rag": rg_np[b_i, :n_c].copy() if rg_np is not None else None,
                            }
                        bag_cache[(b["id"], sig)] = entry

        # Assemble per-model DataFrames for this mode
        for m_name in models:
            out_rows: dict[str, list] = {
                id_col: [],
                "qid": [],
                "ik14": [],
                "row": [],
                "is_true": [],
                "specuni_score": [],
                "specuni_ll_fwd": [],
            }
            if library_sidecar is not None:
                out_rows["specuni_rag"] = []
            for idx, b in enumerate(bags_meta):
                n_c = len(b["rows"])
                preds = bag_cache[(b["id"], bag_sigs[idx])][m_name]
                out_rows[id_col].extend([b["id"]] * n_c)
                if id_col != "qid":
                    out_rows["qid"].extend([b["qid"]] * n_c)
                out_rows["ik14"].extend(b["ik14"])
                out_rows["row"].extend(b["rows"])
                out_rows["is_true"].extend(b["is_true"])
                out_rows["specuni_score"].extend(preds["score"].tolist())
                out_rows["specuni_ll_fwd"].extend(preds["ll_fwd"].tolist())
                if library_sidecar is not None and preds["rag"] is not None:
                    out_rows["specuni_rag"].extend(preds["rag"].tolist())
            results_dfs[mode][m_name] = pl.DataFrame(out_rows)

        mode_stats[mode] = {
            **dn_stats,
            "total_bags": len(bags_meta),
            "scored_bags": len(dirty_indices),
            "cached_bags": len(bags_meta) - len(dirty_indices),
            "wall_s": round(time.monotonic() - t0, 2),
        }
        print(
            f"  mode={mode:3s} scored={len(dirty_indices):4d}/{len(bags_meta):4d} "
            f"peak_drop={dn_stats['peak_drop_frac']*100:5.2f}% w_drop={dn_stats['weight_drop_frac']*100:5.2f}% "
            f"wall={mode_stats[mode]['wall_s']:5.1f}s",
            flush=True,
        )

    return results_dfs, mode_stats


def _sg_metrics(rt: pl.DataFrame, pm: pl.DataFrame, col: str) -> dict:
    rp = rt.select("qid", "ik14", "is_true", pl.col(col).alias("sc_r")).join(
        pm.select("qid", "ik14", pl.col(col).alias("sc_p")), on=["qid", "ik14"], how="inner"
    )
    rhos = []
    for _q, g in rp.group_by("qid"):
        if g.height >= 10:
            a, b = g["sc_r"].to_numpy(), g["sc_p"].to_numpy()
            if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                rhos.append(float(spearmanr(a, b).statistic))
    med_rho = float(np.median(rhos)) if rhos else 0.0
    mrr_r = mrr25_denom(rt, "qid", "is_true", col, 500)
    mrr_p = mrr25_denom(pm, "qid", "is_true", col, 500)
    return {
        "right": round(mrr_r, 5),
        "perm": round(mrr_p, 5),
        "median_rho": round(med_rho, 5),
        "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
    }


def _bootstrap_panel(
    df_new: pl.DataFrame,
    df_ref: pl.DataFrame,
    lbl_b: pl.DataFrame,
    col: str,
) -> dict:
    pq_new = mrr25_per_query(df_new, "bag_id", "is_true", col).rename({"mrr25": "new"})
    pq_ref = mrr25_per_query(df_ref, "bag_id", "is_true", col).rename({"mrr25": "ref"})
    j = (
        lbl_b.select("bag_id", "family")
        .join(pq_new, on="bag_id", how="left")
        .join(pq_ref, on="bag_id", how="left")
        .with_columns(pl.col("new").fill_null(0.0), pl.col("ref").fill_null(0.0))
    )
    return paired_family_bootstrap(
        j["new"].to_numpy(), j["ref"].to_numpy(), j["family"].to_numpy(), draws=5000, seed=20261201
    )


def _adduct_breakdown(
    df_new: pl.DataFrame,
    df_ref: pl.DataFrame,
    lbl_b: pl.DataFrame,
    col: str,
) -> dict:
    pq_new = mrr25_per_query(df_new, "bag_id", "is_true", col).rename({"mrr25": "new"})
    pq_ref = mrr25_per_query(df_ref, "bag_id", "is_true", col).rename({"mrr25": "ref"})
    j = (
        lbl_b.select("bag_id", "family", pl.col("adducts").list.first().alias("adduct"))
        .join(pq_new, on="bag_id", how="left")
        .join(pq_ref, on="bag_id", how="left")
        .with_columns(pl.col("new").fill_null(0.0), pl.col("ref").fill_null(0.0))
    )
    out = {}
    for ad in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+Cl]-", "[M+NH4]+"):
        sub = j.filter(pl.col("adduct") == ad)
        if sub.height == 0:
            continue
        out[ad] = {
            "n": int(sub.height),
            "new": round(float(sub["new"].mean()), 5),
            "ref": round(float(sub["ref"].mean()), 5),
            "delta": round(float((sub["new"] - sub["ref"]).mean()), 5),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/tmp/spec_denoise_v1_20261201")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(f"Loading frozen models on {device}...", flush=True)
    models = _load_models(device)
    flash_root = ROOT / "data/tmp/iso_rag_20261125/v4-flash-sidecars"

    report: dict = {"models": {k: str(v) for k, v in MODELS.items()}, "modes": list(MODES), "panels": {}}

    # 1. SwapGuard NP500-k64
    print("\n=== Panel 1: SwapGuard NP500-k64 ===", flush=True)
    arch = ROOT / "data/tmp/verifier_20261122/np500"
    sg_dfs: dict[str, dict[str, dict[str, pl.DataFrame]]] = {}
    sg_stats: dict[str, dict] = {}
    for split in ("table", "table_perm"):
        tdir = arch / split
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
        print(f"  [{split}]", flush=True)
        sg_dfs[split], sg_stats[split] = _score_panel_all_modes(
            models, qdf, sub, tdir / "spectra", tdir / "packed", device, id_col="qid", batch_queries=4
        )
    sg_rep: dict = {"stats": sg_stats, "metrics": {}}
    for m_name in models:
        sg_rep["metrics"][m_name] = {}
        for mode in MODES:
            rt = sg_dfs["table"][mode][m_name]
            pm = sg_dfs["table_perm"][mode][m_name]
            sg_rep["metrics"][m_name][mode] = {
                **_sg_metrics(rt, pm, "specuni_score"),
                "head1_fwd_right": round(mrr25_denom(rt, "qid", "is_true", "specuni_ll_fwd", 500), 5),
                "head1_fwd_perm": round(mrr25_denom(pm, "qid", "is_true", "specuni_ll_fwd", 500), 5),
            }
    report["panels"]["swapguard_k64"] = sg_rep
    (args.out_dir / "phase0_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print("  SG SUMMARY:", json.dumps(sg_rep["metrics"]), flush=True)
    del sg_dfs

    # 2. NP500-k128
    print("\n=== Panel 2: NP500-k128 ===", flush=True)
    np_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    np_b = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
    np_c = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    np_lib = LibrarySidecar.open(
        flash_root / "np500-k128-r25", np_in, np_in / "read-table/spectra", np_in / "read-table/packed",
        donor_readout=True, flash_analog=True,
    )
    np_dfs, np_stats = _score_panel_all_modes(
        models, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=4, library_sidecar=np_lib,
    )
    np_rep: dict = {"stats": np_stats, "metrics": {}, "bootstrap_vs_raw": {}, "by_adduct": {}}
    for m_name in models:
        np_rep["metrics"][m_name] = {}
        np_rep["bootstrap_vs_raw"][m_name] = {}
        np_rep["by_adduct"][m_name] = {}
        raw_df = np_dfs["raw"][m_name]
        for mode in MODES:
            df = np_dfs[mode][m_name]
            np_rep["metrics"][m_name][mode] = {
                "norag": round(mrr25_denom(df, "bag_id", "is_true", "specuni_score", np_lbl_b.height), 5),
                "rag": round(mrr25_denom(df, "bag_id", "is_true", "specuni_rag", np_lbl_b.height), 5),
                "head1_fwd": round(mrr25_denom(df, "bag_id", "is_true", "specuni_ll_fwd", np_lbl_b.height), 5),
            }
            if mode != "raw":
                np_rep["bootstrap_vs_raw"][m_name][mode] = {
                    "norag": _bootstrap_panel(df, raw_df, np_lbl_b, "specuni_score"),
                    "rag": _bootstrap_panel(df, raw_df, np_lbl_b, "specuni_rag"),
                    "head1_fwd": _bootstrap_panel(df, raw_df, np_lbl_b, "specuni_ll_fwd"),
                }
                np_rep["by_adduct"][m_name][mode] = {
                    "norag": _adduct_breakdown(df, raw_df, np_lbl_b, "specuni_score"),
                    "rag": _adduct_breakdown(df, raw_df, np_lbl_b, "specuni_rag"),
                    "head1_fwd": _adduct_breakdown(df, raw_df, np_lbl_b, "specuni_ll_fwd"),
                }
    report["panels"]["np500_k128"] = np_rep
    (args.out_dir / "phase0_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print("  NP500 SUMMARY:", json.dumps(np_rep["metrics"]), flush=True)
    del np_dfs, np_lib

    # 3. H1-k128
    print("\n=== Panel 3: H1-k128 ===", flush=True)
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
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
    h1_lib = LibrarySidecar.open(
        flash_root / "h1-k128-r25", h1_in, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        donor_readout=True, flash_analog=True,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    h1_dfs, h1_stats = _score_panel_all_modes(
        models, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=1, library_sidecar=h1_lib,
    )
    h1_rep: dict = {"stats": h1_stats, "metrics": {}, "bootstrap_vs_raw": {}, "by_adduct": {}}
    for m_name in models:
        h1_rep["metrics"][m_name] = {}
        h1_rep["bootstrap_vs_raw"][m_name] = {}
        h1_rep["by_adduct"][m_name] = {}
        raw_df = h1_dfs["raw"][m_name]
        for mode in MODES:
            df = h1_dfs[mode][m_name]
            h1_rep["metrics"][m_name][mode] = {
                "norag": round(mrr25_denom(df, "bag_id", "is_true", "specuni_score", h1_lbl_b.height), 5),
                "rag": round(mrr25_denom(df, "bag_id", "is_true", "specuni_rag", h1_lbl_b.height), 5),
                "head1_fwd": round(mrr25_denom(df, "bag_id", "is_true", "specuni_ll_fwd", h1_lbl_b.height), 5),
            }
            if mode != "raw":
                h1_rep["bootstrap_vs_raw"][m_name][mode] = {
                    "norag": _bootstrap_panel(df, raw_df, h1_lbl_b, "specuni_score"),
                    "rag": _bootstrap_panel(df, raw_df, h1_lbl_b, "specuni_rag"),
                    "head1_fwd": _bootstrap_panel(df, raw_df, h1_lbl_b, "specuni_ll_fwd"),
                }
                h1_rep["by_adduct"][m_name][mode] = {
                    "norag": _adduct_breakdown(df, raw_df, h1_lbl_b, "specuni_score"),
                    "rag": _adduct_breakdown(df, raw_df, h1_lbl_b, "specuni_rag"),
                    "head1_fwd": _adduct_breakdown(df, raw_df, h1_lbl_b, "specuni_ll_fwd"),
                }
    report["panels"]["h1_k128"] = h1_rep
    (args.out_dir / "phase0_eval.json").write_text(json.dumps(report, indent=2) + "\n")
    print("  H1 SUMMARY:", json.dumps(h1_rep["metrics"]), flush=True)
    del h1_dfs, h1_lib

    # 4. W1 strict_2736 / disjoint_1713 / w1_pool_np
    print("\n=== Panel 4: W1 (2736 strict / 1713 disjoint) ===", flush=True)
    w1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_lib = LibrarySidecar.open(
        flash_root / "w1-r25", w1_in, w1_pk / "spectra", w1_pk / "packed",
        donor_readout=True, flash_analog=True,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    w1_dfs, w1_stats = _score_panel_all_modes(
        models, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
        device, id_col="bag_id", batch_queries=2, library_sidecar=w1_lib,
    )
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as w1_load
    from scripts.w1_autopsy.report import rank as w1_rank

    pack = w1_load(ROOT / "data", include_v3=True)
    w1_rep: dict = {"stats": w1_stats, "metrics": {}, "bootstrap_vs_raw": {}}

    def _w1_per_query(w1_sc: pl.DataFrame, col: str) -> pl.DataFrame:
        agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        return w1_rank(pack.queries, df, ("_sc",))

    for m_name in models:
        w1_rep["metrics"][m_name] = {}
        w1_rep["bootstrap_vs_raw"][m_name] = {}
        raw_per: dict[str, pl.DataFrame] = {}
        for mode in MODES:
            w1_rep["metrics"][m_name][mode] = {}
            if mode != "raw":
                w1_rep["bootstrap_vs_raw"][m_name][mode] = {}
            for col_key, col in (("norag", "specuni_score"), ("rag", "specuni_rag"), ("head1_fwd", "specuni_ll_fwd")):
                per = _w1_per_query(w1_dfs[mode][m_name], col)
                strict = per.filter("guarded")
                disj = strict.filter(~pl.col("any_candidate_identity_donor"))
                np_sub = strict.filter(pl.col("pool") == "np")
                w1_rep["metrics"][m_name][mode][col_key] = {
                    "strict_2736": round(float(strict["_sc"].mean()), 5),
                    "disjoint_1713": round(float(disj["_sc"].mean()), 5),
                    "w1_pool_np": round(float(np_sub["_sc"].mean()), 5) if np_sub.height else None,
                }
                if mode == "raw":
                    raw_per[col_key] = per
                else:
                    r_strict = raw_per[col_key].filter("guarded")
                    r_disj = r_strict.filter(~pl.col("any_candidate_identity_donor"))
                    w1_rep["bootstrap_vs_raw"][m_name][mode][col_key] = {
                        "strict_2736": paired_family_bootstrap(
                            strict["_sc"].to_numpy(), r_strict["_sc"].to_numpy(), strict["family"].to_numpy(), draws=5000, seed=20261201
                        ),
                        "disjoint_1713": paired_family_bootstrap(
                            disj["_sc"].to_numpy(), r_disj["_sc"].to_numpy(), disj["family"].to_numpy(), draws=5000, seed=20261201
                        ),
                    }
    report["panels"]["w1"] = w1_rep
    del w1_dfs, w1_lib

    report["elapsed_s"] = round(time.monotonic() - t_all, 1)
    if device.type == "cuda":
        report["peak_vram_gib"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)

    out_path = args.out_dir / "phase0_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full report to {out_path} in {report['elapsed_s']}s (peak VRAM {report.get('peak_vram_gib')} GiB)", flush=True)

    # Concise headline summary
    for m_name in models:
        print(f"\n==================== {m_name} ====================", flush=True)
        print("Mode | SG_R    SG_P   SG_rho | NP_NR   NP_RAG  NP_F1  | H1_NR   H1_RAG  H1_F1  | W1_Str  W1_Disj (RAG)", flush=True)
        for mode in MODES:
            sg = report["panels"]["swapguard_k64"]["metrics"][m_name][mode]
            np_m = report["panels"]["np500_k128"]["metrics"][m_name][mode]
            h1_m = report["panels"]["h1_k128"]["metrics"][m_name][mode]
            w1_m = report["panels"]["w1"]["metrics"][m_name][mode]["rag"]
            print(
                f"{mode:4s} | {sg['right']:.5f} {sg['perm']:.5f} {sg['median_rho']:.4f} | "
                f"{np_m['norag']:.5f} {np_m['rag']:.5f} {np_m['head1_fwd']:.5f} | "
                f"{h1_m['norag']:.5f} {h1_m['rag']:.5f} {h1_m['head1_fwd']:.5f} | "
                f"{w1_m['strict_2736']:.5f} {w1_m['disjoint_1713']:.5f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
