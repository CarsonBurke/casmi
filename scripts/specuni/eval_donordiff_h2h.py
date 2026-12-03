"""Shared-trunk head-to-head offline evaluation for SpecUni Stage-2b FormulaDonorDiffRefiner vs standard Stage-2b.

Runs the frozen Stage-2a trunk ONCE per panel (`W1`, `H1-k128`, `NP500-k128`, `NP500-k128 ZeroCE`,
`NP500-k128 leak-free RAG-SwapGuard`, and `NP500-k64 NoRAG SwapGuard`) and evaluates both `new`
(`FormulaDonorDiffRefiner`) and `ref` (standard `LibraryDonorReadout`) Stage-2b heads over the EXACT
same `h_base` tensors (`0.0` NoRAG diff, zero extra trunk compute, ~3.8 GiB host RSS).

Strictly ZERO sealed H2 access (`check_unsealed`), ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi.e2s.kpack import PackedSpectra, PackedStore  # noqa: E402
from casmi.isoformer.c1_sidecar import C1CandidateStore, attach_c1_features  # noqa: E402
from casmi.isoformer.library import LibraryEvidence  # noqa: E402
from casmi.isoformer.library_data import LibrarySidecar, move_library  # noqa: E402
from casmi.specuni.config import SpecUniConfig  # noqa: E402
from casmi.specuni.data import ROOT, FastBagPacker, run_unified_step_from_raw  # noqa: E402
from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra  # noqa: E402
from casmi.specuni.eval import (  # noqa: E402
    _eval_swapguard,
    _resolve_panel_sidecar,
    build_panel_bags_meta,
    mrr25_denom,
    mrr25_per_query,
    paired_family_bootstrap,
)
from casmi.specuni.model import SpecUni  # noqa: E402
from casmi.specuni.train import _build_adduct_map, _enable_cuda_fast_math, _move_to_dev  # noqa: E402
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.treecross.rag import assemble_sidecar_for_treecross  # noqa: E402
from casmi.v8_unify.serve_specuni import _merge_heavy_chunk_scores, _split_heavy_bags_by_frags  # noqa: E402

DATA = check_unsealed(ROOT / "data")


def _load_specuni(ckpt_path: Path, device: torch.device) -> SpecUni:
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def _load_stage2b_heads_only(ckpt_path: Path, device: torch.device) -> tuple[dict, int]:
    """Load ONLY Stage-2b head submodules (`lib_readout`, `regio_refiner`, `absent_*`) onto GPU (~0.8 MB VRAM)."""
    ck = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    cpu_m = SpecUni(cfg)
    cpu_m.load_state_dict(ck["model"], strict=True)
    cpu_m.eval()
    n_params = int(sum(p.numel() for p in cpu_m.parameters()))
    heads = {
        "lib_readout": cpu_m.lib_readout.to(device).eval() if cpu_m.lib_readout is not None else None,
        "regio_refiner": cpu_m.regio_refiner.to(device).eval() if cpu_m.regio_refiner is not None else None,
        "absent_q_att": cpu_m.absent_q_att.to(device).eval() if cpu_m.absent_q_att is not None else None,
        "absent_q_proj": cpu_m.absent_q_proj.to(device).eval() if cpu_m.absent_q_proj is not None else None,
        "absent_mlp": cpu_m.absent_mlp.to(device).eval() if cpu_m.absent_mlp is not None else None,
    }
    del cpu_m, ck
    gc.collect()
    return heads, n_params


def _run_forward_rag_with_heads(base_model: SpecUni, heads: dict, **kwargs):
    """Temporarily bind `heads` onto `base_model` and execute `forward_rag_from_base` with zero extra trunk VRAM."""
    saved = {k: getattr(base_model, k) for k in heads}
    try:
        for k, v in heads.items():
            setattr(base_model, k, v)
        return base_model.forward_rag_from_base(**kwargs)
    finally:
        for k, v in saved.items():
            setattr(base_model, k, v)


def _rag_shift_diagnostics(df: pl.DataFrame, rag_col: str, norag_col: str = "norag", id_col: str = "bag_id") -> dict:
    """Measure query-constant DC drift (`q_mean_sd`), within-query delta spread (`q_d_sd`), and `std_ratio`."""
    d_df = (
        df.with_columns((pl.col(rag_col) - pl.col(norag_col)).alias("_d"))
        .group_by(id_col)
        .agg(
            pl.col("_d").mean().alias("q_mean"),
            pl.col("_d").std(ddof=0).fill_null(0.0).alias("q_d_sd"),
            pl.col(rag_col).std(ddof=0).fill_null(0.0).alias("sd_rag"),
            pl.col(norag_col).std(ddof=0).fill_null(0.0).alias("sd_nr"),
            (pl.col("_d") - pl.col("_d").mean()).abs().max().alias("q_max_c"),
        )
    )
    qm = d_df["q_mean"].to_numpy()
    qd = d_df["q_d_sd"].to_numpy()
    sr = d_df["sd_rag"].to_numpy()
    sn = np.maximum(d_df["sd_nr"].to_numpy(), 1e-6)
    ratio = sr / sn
    qmc = d_df["q_max_c"].to_numpy()
    return {
        "mean_delta": round(float(np.mean(qm)), 4),
        "q_mean_sd": round(float(np.std(qm)), 4),
        "q_d_sd_p50": round(float(np.median(qd)), 4),
        "q_d_sd_p90": round(float(np.quantile(qd, 0.90)), 4),
        "std_ratio_p50": round(float(np.median(ratio)), 4),
        "std_ratio_p90": round(float(np.quantile(ratio, 0.90)), 4),
        "n_centered_gt5": int((qmc > 5.0).sum()),
        "n_centered_gt10": int((qmc > 10.0).sum()),
    }


def _score_panel_shared_trunk_unit(
    trunk_model: SpecUni,
    arm_heads: dict[str, dict],
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    batch_queries: int = 1,
    chunk_k: int = 32,
    s_max: int = 12,
    library_sidecar: LibrarySidecar | None = None,
    c1_store: C1CandidateStore | None = None,
    denoise_mode: str = "raw",
    mask_zero_ce: bool = False,
) -> tuple[pl.DataFrame, dict]:
    """Run frozen trunk ONCE per chunk and score all Stage-2b head dicts via `forward_rag_from_base`."""
    store = PackedStore(check_unsealed(packed_dir))
    spectra_raw = PackedSpectra.load(check_unsealed(spectra_dir))
    denoise_cfg = DenoiseConfig.from_mode(denoise_mode)
    spectra, orig_local_idx, _ = denoise_packed_spectra(spectra_raw, denoise_cfg)
    adduct_map = _build_adduct_map(spectra, trunk_model.cfg.adducts)
    bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col=id_col, s_max=s_max)
    if batch_queries > 1 and len(bags_meta) > batch_queries:
        ordered_bags = sorted(bags_meta, key=lambda b: len(b["rows"]))
    else:
        ordered_bags = bags_meta
    packer = FastBagPacker(
        store, spectra, adduct_map=adduct_map, p_max=trunk_model.cfg.p_max, orig_local_idx=orig_local_idx
    )
    chunks = [ordered_bags[i0 : i0 + batch_queries] for i0 in range(0, len(ordered_bags), batch_queries)]
    use_fp16 = device.type == "cuda"

    arm_names = list(arm_heads.keys())
    out_rows: dict[str, list] = {
        id_col: [],
        "qid": [],
        "ik14": [],
        "row": [],
        "is_true": [],
        "norag": [],
        "ll_fwd": [],
    }
    for name in arm_names:
        out_rows[f"rag_{name}"] = []
        out_rows[f"pabs_{name}"] = []

    def _pack_chunk(ch: list[dict]):
        c_max = max(len(b["rows"]) for b in ch)
        raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, perm_b=0, pin=use_fp16)
        lib_cpu = None
        if library_sidecar is not None:
            b_ids = np.asarray([b["id"] for b in ch], dtype=np.int64)
            lib_cpu = assemble_sidecar_for_treecross(
                library_sidecar,
                b_ids,
                meta_cpu["cand_row_global"],
                meta_cpu["peak_sid"],
                meta_cpu["peak_orig_local"],
                meta_cpu["sb_peak_valid"].numpy(),
            )
            if c1_store is not None:
                lib_cpu = attach_c1_features(lib_cpu, c1_store.assemble(b_ids, meta_cpu["cand_row_global"]))
        return ch, raw_cpu, shape, meta_cpu, lib_cpu

    regio_stats: dict[str, dict[str, float]] = {
        name: {"sum_abs": 0.0, "sum_sq": 0.0, "n_active": 0.0, "n_valid": 0.0}
        for name in arm_names
        if arm_heads[name].get("regio_refiner") is not None
    }
    rag_time_s: dict[str, float] = {name: 0.0 for name in arm_names}
    t0 = time.monotonic()

    if use_fp16:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool:
        if chunks:
            next_fut = pool.submit(_pack_chunk, chunks[0])
            for step_idx in range(len(chunks)):
                ch, raw_cpu, shape, meta_cpu, lib_cpu = next_fut.result()
                if step_idx + 1 < len(chunks):
                    next_fut = pool.submit(_pack_chunk, chunks[step_idx + 1])

                raw = _move_to_dev(raw_cpu, device)
                meta = _move_to_dev(meta_cpu, device)
                if mask_zero_ce:
                    raw = dict(raw)
                    if "s_ce" in raw:
                        raw["s_ce"] = torch.full_like(raw["s_ce"], float("nan"))
                    meta = dict(meta)
                    for _k in ("sb_s_ce", "sb_ce"):
                        if _k in meta:
                            meta[_k] = torch.full_like(meta[_k], float("nan"))
                lib_ev = move_library(lib_cpu, device) if lib_cpu is not None else None

                with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                    out_nr, _ = run_unified_step_from_raw(
                        trunk_model, raw, shape, meta, chunk_k=chunk_k, library=None, rag_library=None, compute_perm=False
                    )
                if not torch.isfinite(out_nr.score).all():
                    # Rare FP16 fallback to FP32 matching score_specuni_panel
                    with torch.autocast(device.type, enabled=False):
                        out_nr, _ = run_unified_step_from_raw(
                            trunk_model, raw, shape, meta, chunk_k=chunk_k, library=None, rag_library=None, compute_perm=False
                        )

                nr_np = out_nr.score.float().cpu().numpy()
                fw_np = out_nr.ll_fwd.float().cpu().numpy()
                arm_sc: dict[str, np.ndarray] = {}
                arm_pa: dict[str, np.ndarray] = {}

                for name in arm_names:
                    hd = arm_heads[name]
                    t_r0 = time.perf_counter()
                    with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                        out_rg = _run_forward_rag_with_heads(
                            trunk_model,
                            hd,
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
                            s_bilat=out_nr.s_bilat,
                            score_0=out_nr.score,
                        )
                    rag_time_s[name] += time.perf_counter() - t_r0
                    reg_mod = hd.get("regio_refiner")
                    if name in regio_stats and lib_ev is not None and out_rg.lib_out is not None and reg_mod is not None:
                        r_reg = reg_mod(
                            out_nr.h_base.float(),
                            out_nr.score,
                            out_rg.lib_out,
                            lib_ev,
                            meta["sb_peak_valid"],
                            meta["cand_valid"],
                            meta["cand_formula_id"],
                        )
                        cv_b = meta["cand_valid"]
                        rv = r_reg[cv_b]
                        regio_stats[name]["sum_abs"] += float(rv.abs().sum().item())
                        regio_stats[name]["sum_sq"] += float(rv.square().sum().item())
                        regio_stats[name]["n_active"] += float((rv.abs() > 1e-6).sum().item())
                        regio_stats[name]["n_valid"] += float(rv.numel())
                    arm_sc[name] = out_rg.score.float().cpu().numpy()
                    arm_pa[name] = (
                        out_rg.p_absent.float().cpu().numpy()
                        if out_rg.p_absent is not None
                        else np.zeros(len(ch), dtype=np.float32)
                    )
                    del out_rg

                del out_nr, raw, meta, lib_ev
                for b_i, b in enumerate(ch):
                    n_c = len(b["rows"])
                    out_rows[id_col].extend([b["id"]] * n_c)
                    if id_col != "qid":
                        out_rows["qid"].extend([b["qid"]] * n_c)
                    out_rows["ik14"].extend(b["ik14"])
                    out_rows["row"].extend(b["rows"])
                    out_rows["is_true"].extend(b["is_true"])
                    out_rows["norag"].extend(nr_np[b_i, :n_c].tolist())
                    out_rows["ll_fwd"].extend(fw_np[b_i, :n_c].tolist())
                    for name in arm_names:
                        out_rows[f"rag_{name}"].extend(arm_sc[name][b_i, :n_c].tolist())
                        out_rows[f"pabs_{name}"].extend([float(arm_pa[name][b_i])] * n_c)

    wall_s = time.monotonic() - t0
    peak_vram_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if use_fp16 else 0.0
    peak_res_gib = (torch.cuda.max_memory_reserved(device) / (1024**3)) if use_fp16 else 0.0
    df = pl.DataFrame(out_rows)

    for col in ("norag", *[f"rag_{n}" for n in arm_names]):
        arr = df[col].to_numpy()
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values detected in column {col}!")

    regio_summary = {}
    for name, st in regio_stats.items():
        nv = max(1.0, st["n_valid"])
        na = max(1.0, st["n_active"])
        regio_summary[name] = {
            "active_frac": round(st["n_active"] / nv, 4),
            "abs_mean_all": round(st["sum_abs"] / nv, 4),
            "abs_mean_active": round(st["sum_abs"] / na, 4),
            "rms_active": round(float(np.sqrt(st["sum_sq"] / na)), 4),
        }

    tel = {
        "wall_s": round(wall_s, 2),
        "rag_head_s": {k: round(v, 3) for k, v in rag_time_s.items()},
        "peak_alloc_vram_gib": round(peak_vram_gib, 3),
        "peak_reserved_vram_gib": round(peak_res_gib, 3),
        "n_bags": len(ordered_bags),
        "n_rows": df.height,
        "regio_stats": regio_summary,
    }
    return df, tel


def _score_panel_shared_trunk(
    trunk_model: SpecUni,
    arm_heads: dict[str, dict],
    qdf: pl.DataFrame,
    cdf: pl.DataFrame,
    spectra_dir: Path,
    packed_dir: Path,
    device: torch.device,
    *,
    id_col: str = "bag_id",
    batch_queries: int = 1,
    chunk_k: int = 32,
    s_max: int = 12,
    library_sidecar: LibrarySidecar | None = None,
    c1_store: C1CandidateStore | None = None,
    denoise_mode: str = "raw",
    mask_zero_ce: bool = False,
    max_frags_per_unit: int = 150_000,
) -> tuple[pl.DataFrame, dict]:
    """T4-safe shared-trunk scorer splitting only >max_frags_per_unit bags (0.0 diff on normal bags)."""
    normal_df, heavy_chunks = _split_heavy_bags_by_frags(
        cdf, packed_dir, id_col, max_frags_per_unit=max_frags_per_unit, anchor_k=8
    )
    if not heavy_chunks:
        return _score_panel_shared_trunk_unit(
            trunk_model, arm_heads, qdf, cdf, spectra_dir, packed_dir, device,
            id_col=id_col, batch_queries=batch_queries, chunk_k=chunk_k, s_max=s_max,
            library_sidecar=library_sidecar, c1_store=c1_store, denoise_mode=denoise_mode,
            mask_zero_ce=mask_zero_ce,
        )
    parts: list[pl.DataFrame] = []
    t_wall = 0.0
    peak_alloc = 0.0
    peak_res = 0.0
    rag_time: dict[str, float] = {n: 0.0 for n in arm_heads}
    last_regio: dict = {}
    if not normal_df.is_empty():
        df_n, tel_n = _score_panel_shared_trunk_unit(
            trunk_model, arm_heads, qdf, normal_df, spectra_dir, packed_dir, device,
            id_col=id_col, batch_queries=batch_queries, chunk_k=chunk_k, s_max=s_max,
            library_sidecar=library_sidecar, c1_store=c1_store, denoise_mode=denoise_mode,
            mask_zero_ce=mask_zero_ce,
        )
        parts.append(df_n)
        t_wall += tel_n["wall_s"]
        peak_alloc = max(peak_alloc, tel_n["peak_alloc_vram_gib"])
        peak_res = max(peak_res, tel_n["peak_reserved_vram_gib"])
        for k, v in tel_n["rag_head_s"].items():
            rag_time[k] += v
        last_regio = tel_n.get("regio_stats", {})
    hc_dfs: list[pl.DataFrame] = []
    for h_cdf in heavy_chunks:
        df_h, tel_h = _score_panel_shared_trunk_unit(
            trunk_model, arm_heads, qdf, h_cdf, spectra_dir, packed_dir, device,
            id_col=id_col, batch_queries=1, chunk_k=chunk_k, s_max=s_max,
            library_sidecar=library_sidecar, c1_store=c1_store, denoise_mode=denoise_mode,
            mask_zero_ce=mask_zero_ce,
        )
        hc_dfs.append(df_h)
        t_wall += tel_h["wall_s"]
        peak_alloc = max(peak_alloc, tel_h["peak_alloc_vram_gib"])
        peak_res = max(peak_res, tel_h["peak_reserved_vram_gib"])
        for k, v in tel_h["rag_head_s"].items():
            rag_time[k] += v
        if device.type == "cuda":
            torch.cuda.empty_cache()
    key_cols = [id_col, "row"]
    score_cols = tuple(["norag", "ll_fwd", *[f"rag_{n}" for n in arm_heads]])
    merged_h = _merge_heavy_chunk_scores(hc_dfs, key_cols, id_col, score_cols)
    parts.append(merged_h)
    df_all = pl.concat(parts, how="vertical_relaxed") if len(parts) > 1 else parts[0]
    tel = {
        "wall_s": round(t_wall, 2),
        "rag_head_s": {k: round(v, 3) for k, v in rag_time.items()},
        "peak_alloc_vram_gib": round(peak_alloc, 3),
        "peak_reserved_vram_gib": round(peak_res, 3),
        "n_bags": int(df_all[id_col].n_unique()),
        "n_rows": df_all.height,
        "heavy_chunks": len(heavy_chunks),
        "regio_stats": last_regio,
    }
    return df_all, tel


def _eval_leakfree_rag_swapguard_shared(
    trunk_model: SpecUni,
    arm_heads: dict[str, dict],
    np_right_df: pl.DataFrame,
    sidecar_root: Path,
    device: torch.device,
    *,
    batch_queries: int = 1,
    denoise_mode: str = "raw",
    seed: int = 20261203,
) -> dict:
    """True leak-free cross-bag RAG-SwapGuard on NP500-k128 (shifted spectrum + shifted donors + sampled shifted pairs)."""
    np_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
    np_lbl_b = pl.read_parquet(np_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    np_lbl_c = pl.read_parquet(np_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    p_ids = np_lbl_b["bag_id"].implode()
    qdf = pl.read_parquet(np_in / "bags.parquet").filter(pl.col("bag_id").is_in(p_ids))
    cdf = (
        pl.read_parquet(np_in / "lists_s3.parquet")
        .filter(pl.col("bag_id").is_in(p_ids))
        .join(np_lbl_c, on=["bag_id", "qid", "ik14"], how="left")
        .with_columns(pl.col("is_true").fill_null(False))
    )
    lib_sc = LibrarySidecar.open(
        _resolve_panel_sidecar(sidecar_root, "np500", "r25"),
        np_in,
        np_in / "read-table/spectra",
        np_in / "read-table/packed",
        donor_readout=True,
        flash_analog=True,
    )
    store = PackedStore(np_in / "read-table/packed")
    spectra_raw = PackedSpectra.load(np_in / "read-table/spectra")
    spectra, orig_local_idx, _ = denoise_packed_spectra(spectra_raw, DenoiseConfig.from_mode(denoise_mode))
    adduct_map = _build_adduct_map(spectra, trunk_model.cfg.adducts)
    bags_meta = build_panel_bags_meta(qdf, cdf, spectra, id_col="bag_id", s_max=12)
    packer = FastBagPacker(
        store, spectra, adduct_map=adduct_map, p_max=trunk_model.cfg.p_max, orig_local_idx=orig_local_idx
    )

    N = len(bags_meta)
    use_fp16 = device.type == "cuda"
    rng = np.random.default_rng(seed)
    arm_names = list(arm_heads.keys())
    perm_rows: dict[str, list] = {"bag_id": [], "ik14": [], "is_true": [], "norag": []}
    for name in arm_names:
        perm_rows[f"rag_{name}"] = []

    def _split_bag_for_sg(bag: dict, max_frags: int = 120_000) -> list[dict]:
        rows_arr = np.asarray(bag["rows"], dtype=np.int64)
        frags = (store.frag_off[rows_arr + 1] - store.frag_off[rows_arr]).astype(np.int64)
        if int(frags.sum()) <= max_frags or len(rows_arr) <= 1:
            return [bag]
        out_parts: list[dict] = []
        i = 0
        while i < len(rows_arr):
            j = i
            cur_f = 0
            while j < len(rows_arr) and (j == i or cur_f + int(frags[j]) <= max_frags):
                cur_f += int(frags[j])
                j += 1
            out_parts.append(
                {
                    **bag,
                    "rows": bag["rows"][i:j],
                    "formula_ids": bag["formula_ids"][i:j],
                    "ik14": bag["ik14"][i:j],
                    "is_true": bag["is_true"][i:j],
                }
            )
            i = j
        return out_parts

    with torch.inference_mode():
        for i0 in range(0, N):
            b_r = bags_meta[i0]
            b_src = bags_meta[(i0 + 1) % N]
            for b_part in _split_bag_for_sg(b_r):
                ch_p = [{**b_part, "spectra": b_src["spectra"]}]
                b_len = 1

                c_max = len(b_part["rows"])
                raw_p_cpu, shape_p, meta_p_cpu = packer.pack(ch_p, c_max=c_max, s_max=12, perm_b=0, pin=use_fp16)

                # Assemble shifted bag's real donors & pairs, then sample valid shifted candidate pairs (zero bag-i pair leak!)
                c_src_max = len(b_src["rows"])
                src_bids = np.asarray([b_src["id"]], dtype=np.int64)
                src_rows = np.asarray([b_src["rows"]], dtype=np.int64)
                ev_src = assemble_sidecar_for_treecross(
                    lib_sc,
                    src_bids,
                    src_rows,
                    meta_p_cpu["peak_sid"],
                    meta_p_cpu["peak_orig_local"],
                    meta_p_cpu["sb_peak_valid"].numpy(),
                )
                pair_perm = torch.zeros((b_len, c_max, ev_src.pair.shape[2], ev_src.pair.shape[3]), dtype=ev_src.pair.dtype)
                pick = rng.integers(0, max(1, c_src_max), size=c_max)
                pair_perm[0, :c_max] = ev_src.pair[0, pick]

                lib_p_cpu = LibraryEvidence(
                    peak=ev_src.peak,
                    peak_valid=ev_src.peak_valid,
                    direct=ev_src.direct,
                    donor=ev_src.donor,
                    pair=pair_perm,
                    same_key=torch.zeros((b_len, c_max, ev_src.same_key.shape[2]), dtype=torch.bool),
                    donor_valid=ev_src.donor_valid,
                    flash_entropy=ev_src.flash_entropy,
                    same_metric_key=torch.zeros((b_len, c_max, ev_src.same_key.shape[2]), dtype=torch.bool)
                    if ev_src.same_metric_key is not None
                    else None,
                    c1_feat=torch.zeros((b_len, c_max, 5), dtype=torch.float32),
                )
                raw_p = _move_to_dev(raw_p_cpu, device)
                meta_p = _move_to_dev(meta_p_cpu, device)
                lib_p = move_library(lib_p_cpu, device)

                with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                    out_nr, _ = run_unified_step_from_raw(
                        trunk_model, raw_p, shape_p, meta_p, chunk_k=32, library=None, rag_library=None, compute_perm=False
                    )
                nr_np = out_nr.score.float().cpu().numpy()
                arm_p_sc: dict[str, np.ndarray] = {}
                for name in arm_names:
                    hd = arm_heads[name]
                    with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                        out_rg = _run_forward_rag_with_heads(
                            trunk_model,
                            hd,
                            h_base=out_nr.h_base,
                            qp=out_nr.qp,
                            w=meta_p["sb_w"],
                            peak_valid=meta_p["sb_peak_valid"],
                            cand_valid=meta_p["cand_valid"],
                            cand_formula_id=meta_p["cand_formula_id"],
                            ll_fwd=out_nr.ll_fwd,
                            ll_ion=out_nr.ll_ion,
                            s_duel=out_nr.s_duel,
                            explained_bag=out_nr.explained_bag,
                            unmatched_bag=out_nr.unmatched_bag,
                            bag_spec_gate=out_nr.bag_spec_gate,
                            library=lib_p,
                            r_rec=out_nr.r_rec,
                            r_gf=out_nr.r_gf,
                            s_bilat=out_nr.s_bilat,
                            score_0=out_nr.score,
                        )
                    arm_p_sc[name] = out_rg.score.float().cpu().numpy()
                    del out_rg
                del out_nr, raw_p, meta_p, lib_p

                n_c = len(b_part["rows"])
                perm_rows["bag_id"].extend([b_part["id"]] * n_c)
                perm_rows["ik14"].extend(b_part["ik14"])
                perm_rows["is_true"].extend(b_part["is_true"])
                perm_rows["norag"].extend(nr_np[0, :n_c].tolist())
                for name in arm_names:
                    perm_rows[f"rag_{name}"].extend(arm_p_sc[name][0, :n_c].tolist())

    pm_df = pl.DataFrame(perm_rows)
    out: dict = {}
    for col in ("norag", *[f"rag_{n}" for n in arm_names]):
        mrr_r = mrr25_denom(np_right_df, "bag_id", "is_true", col, np_lbl_b.height)
        mrr_p = mrr25_denom(pm_df, "bag_id", "is_true", col, np_lbl_b.height)
        rp = np_right_df.select("bag_id", "ik14", pl.col(col).alias("rt")).join(
            pm_df.select("bag_id", "ik14", pl.col(col).alias("pm")), on=["bag_id", "ik14"], how="inner"
        )
        rhos = []
        for _q, g in rp.group_by("bag_id"):
            if g.height >= 10:
                a, b = g["rt"].to_numpy(), g["pm"].to_numpy()
                if np.std(a) > 1e-8 and np.std(b) > 1e-8:
                    rhos.append(float(spearmanr(a, b).statistic))
        med_rho = float(np.median(rhos)) if rhos else 0.0
        out[col] = {
            "right": round(mrr_r, 5),
            "perm": round(mrr_p, 5),
            "median_rho": round(med_rho, 5),
            "gate_pass": bool(mrr_p <= 0.100 and med_rho <= 0.250),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk-ckpt", type=Path, required=True)
    ap.add_argument("--new-ckpt", type=Path, required=True)
    ap.add_argument("--ref-ckpt", type=Path, required=True)
    ap.add_argument("--extra-ckpt", action="append", default=[], help="Optional extra Stage-2b checkpoints as label=path")
    ap.add_argument("--sidecar-root", type=Path, default=DATA / "tmp/specuni_stage2b_sev2_406k_20261202/sidecars")
    ap.add_argument("--c1-cache-dir", type=Path, default=DATA / "tmp/specuni_stage2b_pf3_cache")
    ap.add_argument("--c1-min-prob", type=float, default=0.70)
    ap.add_argument("--batch-queries", type=int, default=1)
    ap.add_argument("--max-frags-per-unit", type=int, default=150_000)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-k64-sg", action="store_true")
    ap.add_argument("--save-parquets", action="store_true")
    args = ap.parse_args()

    t_all = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _enable_cuda_fast_math(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Single GPU trunk (`new_model`) + tiny ~0.8 MB GPU head dict for `ref` -> zero redundant trunk VRAM!
    trunk_model = _load_specuni(args.new_ckpt, device)
    new_heads = {
        "lib_readout": trunk_model.lib_readout,
        "regio_refiner": trunk_model.regio_refiner,
        "absent_q_att": trunk_model.absent_q_att,
        "absent_q_proj": trunk_model.absent_q_proj,
        "absent_mlp": trunk_model.absent_mlp,
    }
    ref_heads, ref_params = _load_stage2b_heads_only(args.ref_ckpt, device)
    denoise_mode = str(getattr(trunk_model.cfg, "denoise_mode", "raw"))
    arm_heads: dict[str, dict] = {"new": new_heads, "ref": ref_heads}
    extra_ckpts: dict[str, str] = {}
    for spec in args.extra_ckpt:
        lbl, p_str = spec.split("=", 1)
        arm_heads[lbl], _ = _load_stage2b_heads_only(Path(p_str), device)
        extra_ckpts[lbl] = p_str
    eval_arms = [k for k in arm_heads if k != "ref"]

    print(
        f"[eval_donordiff_h2h] denoise={denoise_mode} | bq={args.batch_queries} | max_frags={args.max_frags_per_unit} | "
        f"arms={list(arm_heads.keys())}",
        flush=True,
    )

    def _load_c1(name: str) -> C1CandidateStore | None:
        fp = args.c1_cache_dir / name
        return C1CandidateStore.load(fp, min_prob=args.c1_min_prob) if fp.is_file() else None

    report: dict = {
        "trunk_ckpt": str(args.trunk_ckpt),
        "new_ckpt": str(args.new_ckpt),
        "ref_ckpt": str(args.ref_ckpt),
        "denoise_mode": denoise_mode,
        "c1_min_prob": float(args.c1_min_prob),
        "new_params": int(sum(p.numel() for p in trunk_model.parameters())),
        "ref_params": int(ref_params),
        "regio_params": int(sum(p.numel() for p in trunk_model.regio_refiner.parameters())) if trunk_model.regio_refiner else 0,
    }

    # 1. Official SwapGuard NP500-k64 (verifies NoRAG SwapGuard PASS on new_model)
    if not args.skip_k64_sg:
        sg_k64 = _eval_swapguard(
            trunk_model, args.out_dir, device, batch_queries=args.batch_queries, use_tta=False, denoise_mode=denoise_mode
        )
        report["swapguard_k64"] = {k: v for k, v in sg_k64.items() if not k.endswith("_df")}
        print("SWAPGUARD_K64:", json.dumps(report["swapguard_k64"]), flush=True)
        for p_rm in (args.out_dir / "np500_table_k64.parquet", args.out_dir / "np500_table_perm_k64.parquet"):
            if p_rm.is_file() and not args.save_parquets:
                p_rm.unlink()

    def _align_mrr(df: pl.DataFrame, col: str, q_order: pl.DataFrame) -> np.ndarray:
        pq = mrr25_per_query(df, "bag_id", "is_true", col)
        return q_order.join(pq, on="bag_id", how="left")["mrr25"].fill_null(0.0).to_numpy()

    # 2. NP500-k128 + ZeroCE + Leak-Free RAG-SwapGuard
    np_in = DATA / "tmp/iso_rag_20261125/wide-donors/np500-k128-input"
    np_ev = DATA / "tmp/iso_unified_20261124/eval/np500-k128"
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
        _resolve_panel_sidecar(args.sidecar_root, "np500", "r25"),
        np_in,
        np_in / "read-table/spectra",
        np_in / "read-table/packed",
        donor_readout=True,
        flash_analog=True,
    )
    np_c1 = _load_c1("np500_c1_scores.parquet")
    np_df, np_tel = _score_panel_shared_trunk(
        trunk_model, arm_heads, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=args.batch_queries, library_sidecar=np_lib, c1_store=np_c1,
        denoise_mode=denoise_mode, max_frags_per_unit=args.max_frags_per_unit,
    )
    if args.save_parquets:
        np_df.write_parquet(args.out_dir / "np500_k128.parquet")
    np_fam_col = "truth_key" if "truth_key" in np_lbl_b.columns else "bag_id"
    np_q_ord = np_lbl_b.select("bag_id", pl.col(np_fam_col).alias("_fam"))
    np_fams = np_q_ord["_fam"].to_numpy()
    report["np500_k128"] = {
        "norag": round(mrr25_denom(np_df, "bag_id", "is_true", "norag", np_lbl_b.height), 5),
        "ref": round(mrr25_denom(np_df, "bag_id", "is_true", "rag_ref", np_lbl_b.height), 5),
        "diag_ref": _rag_shift_diagnostics(np_df, "rag_ref"),
        "telemetry": np_tel,
    }
    np_ref_mrr = _align_mrr(np_df, "rag_ref", np_q_ord)
    np_nr_mrr = _align_mrr(np_df, "norag", np_q_ord)
    for arm in eval_arms:
        a_mrr = _align_mrr(np_df, f"rag_{arm}", np_q_ord)
        report["np500_k128"][arm] = round(mrr25_denom(np_df, "bag_id", "is_true", f"rag_{arm}", np_lbl_b.height), 5)
        report["np500_k128"][f"{arm}_vs_ref"] = paired_family_bootstrap(a_mrr, np_ref_mrr, np_fams)
        report["np500_k128"][f"{arm}_vs_norag"] = paired_family_bootstrap(a_mrr, np_nr_mrr, np_fams)
        report["np500_k128"][f"diag_{arm}"] = _rag_shift_diagnostics(np_df, f"rag_{arm}")
        print(f"NP500_K128[{arm}]:", json.dumps(report["np500_k128"][f"{arm}_vs_ref"]), flush=True)

    # 2b. NP500-k128 Zero-CE stress (mask_zero_ce=True)
    np_zce_df, np_zce_tel = _score_panel_shared_trunk(
        trunk_model, arm_heads, np_b, np_c, np_in / "read-table/spectra", np_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=args.batch_queries, library_sidecar=np_lib, c1_store=np_c1,
        denoise_mode=denoise_mode, mask_zero_ce=True, max_frags_per_unit=args.max_frags_per_unit,
    )
    report["np500_k128_zeroce"] = {
        "norag": round(mrr25_denom(np_zce_df, "bag_id", "is_true", "norag", np_lbl_b.height), 5),
        "ref": round(mrr25_denom(np_zce_df, "bag_id", "is_true", "rag_ref", np_lbl_b.height), 5),
        "wall_s": np_zce_tel["wall_s"],
    }
    zce_ref_mrr = _align_mrr(np_zce_df, "rag_ref", np_q_ord)
    for arm in eval_arms:
        report["np500_k128_zeroce"][arm] = round(mrr25_denom(np_zce_df, "bag_id", "is_true", f"rag_{arm}", np_lbl_b.height), 5)
        report["np500_k128_zeroce"][f"{arm}_vs_ref"] = paired_family_bootstrap(
            _align_mrr(np_zce_df, f"rag_{arm}", np_q_ord), zce_ref_mrr, np_fams
        )
    del np_zce_df
    print("NP500_ZEROCE:", json.dumps(report["np500_k128_zeroce"]["new_vs_ref"]), flush=True)

    # 2c. Leak-free cross-bag RAG-SwapGuard on NP500-k128
    report["rag_swapguard_np500_k128"] = _eval_leakfree_rag_swapguard_shared(
        trunk_model, arm_heads, np_df, args.sidecar_root, device,
        batch_queries=1, denoise_mode=denoise_mode,
    )
    del np_df
    print("RAG_SWAPGUARD:", json.dumps(report["rag_swapguard_np500_k128"]), flush=True)

    # 3. H1-k128 (154q, 100% Zero-CE)
    h1_in = DATA / "tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = DATA / "tmp/iso_unified_20261124/eval/h1-k128"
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
        _resolve_panel_sidecar(args.sidecar_root, "h1", "r25"),
        h1_in,
        h1_in / "read-table/spectra",
        h1_in / "read-table/packed",
        donor_readout=True,
        flash_analog=True,
    )
    h1_c1 = _load_c1("h1_c1_scores.parquet")
    h1_df, h1_tel = _score_panel_shared_trunk(
        trunk_model, arm_heads, h1_b, h1_c, h1_in / "read-table/spectra", h1_in / "read-table/packed",
        device, id_col="bag_id", batch_queries=1, library_sidecar=h1_lib, c1_store=h1_c1,
        denoise_mode=denoise_mode, max_frags_per_unit=args.max_frags_per_unit,
    )
    if args.save_parquets:
        h1_df.write_parquet(args.out_dir / "h1_k128.parquet")
    h1_fam_col = "truth_key" if "truth_key" in h1_lbl_b.columns else "bag_id"
    h1_q_ord = h1_lbl_b.select("bag_id", pl.col(h1_fam_col).alias("_fam"))
    h1_fams = h1_q_ord["_fam"].to_numpy()
    report["h1_k128"] = {
        "norag": round(mrr25_denom(h1_df, "bag_id", "is_true", "norag", h1_lbl_b.height), 5),
        "ref": round(mrr25_denom(h1_df, "bag_id", "is_true", "rag_ref", h1_lbl_b.height), 5),
        "diag_ref": _rag_shift_diagnostics(h1_df, "rag_ref"),
        "telemetry": h1_tel,
    }
    h1_ref_mrr = _align_mrr(h1_df, "rag_ref", h1_q_ord)
    h1_nr_mrr = _align_mrr(h1_df, "norag", h1_q_ord)
    for arm in eval_arms:
        a_mrr = _align_mrr(h1_df, f"rag_{arm}", h1_q_ord)
        report["h1_k128"][arm] = round(mrr25_denom(h1_df, "bag_id", "is_true", f"rag_{arm}", h1_lbl_b.height), 5)
        report["h1_k128"][f"{arm}_vs_ref"] = paired_family_bootstrap(a_mrr, h1_ref_mrr, h1_fams)
        report["h1_k128"][f"{arm}_vs_norag"] = paired_family_bootstrap(a_mrr, h1_nr_mrr, h1_fams)
        report["h1_k128"][f"diag_{arm}"] = _rag_shift_diagnostics(h1_df, f"rag_{arm}")
        print(f"H1_K128[{arm}]:", json.dumps(report["h1_k128"][f"{arm}_vs_ref"]), flush=True)
    del h1_df

    # 4. W1 (all 8 slices + 5,000-draw paired family bootstraps)
    w1_in = DATA / "tmp/iso_rag_20261125/wide-donors/w1-input"
    w1_pk = DATA / "tmp/iso_unified_20261124/w1-packed"
    w1_b = pl.read_parquet(w1_in / "bags.parquet")
    w1_c = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_lib = LibrarySidecar.open(
        _resolve_panel_sidecar(args.sidecar_root, "w1", "r25"),
        w1_in,
        w1_pk / "spectra",
        w1_pk / "packed",
        donor_readout=True,
        flash_analog=True,
    )
    w1_c1 = _load_c1("w1_c1_scores.parquet")
    w1_df, w1_tel = _score_panel_shared_trunk(
        trunk_model, arm_heads, w1_b, w1_c, w1_pk / "spectra", w1_pk / "packed",
        device, id_col="bag_id", batch_queries=args.batch_queries, library_sidecar=w1_lib, c1_store=w1_c1,
        denoise_mode=denoise_mode, max_frags_per_unit=args.max_frags_per_unit,
    )
    if args.save_parquets:
        w1_df.write_parquet(args.out_dir / "w1.parquet")

    from scripts.w1_autopsy.inputs import load as load_w1
    from scripts.w1_autopsy.report import rank as rank_w1

    pack = load_w1(DATA, include_v3=True)
    w1_c1_df = pl.read_parquet(args.c1_cache_dir / "w1_c1_scores.parquet")
    strict_q = pack.queries.filter("guarded")
    truth_in_ca_bags = set(
        w1_c1_df.join(strict_q.select("bag_id", key=pl.col("truth_key")), on=["bag_id", "key"], how="inner")
        .select("bag_id")
        .unique()["bag_id"]
        .to_list()
    )

    def _w1_per_q(df_in: pl.DataFrame, col: str) -> pl.DataFrame:
        agg = df_in.group_by(["bag_id", "ik14"]).agg(pl.col(col).max().alias("_sc"))
        df_j = pack.rows.join(agg, on=["bag_id", "ik14"], how="left").with_columns(pl.col("_sc").fill_null(-10.0))
        return rank_w1(pack.queries, df_j, ("_sc",)).filter("guarded").sort("bag_id")

    per_nr = _w1_per_q(w1_df, "norag")
    per_ref = _w1_per_q(w1_df, "rag_ref")
    fams = per_ref["truth_key"].to_numpy()
    masks = {
        "strict_2736": np.ones(per_ref.height, dtype=bool),
        "disj_1713": (~per_ref["any_candidate_identity_donor"]).to_numpy(),
        "EnvNP_250": (per_ref["pool"] == "np").to_numpy(),
        "C1_175": (per_ref["cls"] == "C1").to_numpy(),
        "C2_1420": (per_ref["cls"] == "C2").to_numpy(),
        "C3_1141": (per_ref["cls"] == "C3").to_numpy(),
        "truth_IN_ca": per_ref["bag_id"].is_in(list(truth_in_ca_bags)).to_numpy(),
        "e180": (per_ref["pool"] == "e180").to_numpy(),
    }
    a_nr = per_nr["_sc"].to_numpy()
    a_ref = per_ref["_sc"].to_numpy()
    w1_by_arm: dict[str, dict] = {}
    for arm in eval_arms:
        per_a = _w1_per_q(w1_df, f"rag_{arm}")
        a_arm = per_a["_sc"].to_numpy()
        sl_d = {}
        for k, m in masks.items():
            if m.sum() > 0:
                bs = paired_family_bootstrap(a_arm[m], a_ref[m], fams[m])
                bs["norag_mrr25"] = round(float(a_nr[m].mean()), 5)
                bs["t1_new"] = round(float((a_arm[m] >= 0.999999).mean()), 5)
                bs["t1_ref"] = round(float((a_ref[m] >= 0.999999).mean()), 5)
                sl_d[k] = bs
        w1_by_arm[arm] = sl_d
        print(f"W1_STRICT[{arm}]:", json.dumps(sl_d["strict_2736"]), flush=True)
        print(f"W1_ENVNP[{arm}]:", json.dumps(sl_d["EnvNP_250"]), flush=True)
        print(f"W1_DISJ[{arm}]:", json.dumps(sl_d["disj_1713"]), flush=True)

    report["w1"] = {
        "slices": w1_by_arm["new"],
        "slices_by_arm": w1_by_arm,
        "diag_ref": _rag_shift_diagnostics(w1_df, "rag_ref"),
        **{f"diag_{arm}": _rag_shift_diagnostics(w1_df, f"rag_{arm}") for arm in eval_arms},
        "telemetry": w1_tel,
    }
    report["extra_ckpts"] = extra_ckpts
    del w1_df
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    report["total_elapsed_s"] = round(time.monotonic() - t_all, 1)
    out_json = args.out_dir / "h2h_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[eval_donordiff_h2h] wrote {out_json} in {report['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
