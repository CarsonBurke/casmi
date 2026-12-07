"""Comprehensive single-run GPU evaluator for Stage1-Unified v1.

NEVER touches sealed H2 (`data/splits/h2_frozen_20261127/`).

Evaluates:
  1. NP500 SwapGuard (`table` vs `table_perm`, kin2 top-64): `table MRR@25`, `table_perm <= 0.100`, `med_rho <= 0.25`
     + Full NP500 (`500q`, `815k` DB rows): `R@128`, `R@500`, `MRR@25` standalone & blended with `kin2`
  2. H1 Orbitrap (`154q`, `0%-CE`):
     - `H1-K128`: `ALL / heavy` MRR@25
     - `H1 Full Wide Pool` (`2.69M` candidates): `R@128`, `R@500`, `MRR@25` standalone & blended, miss rescues
  3. W1 `disjoint_1713` Full 10-ppm DB (`953` truth-in-DB queries, `ZEXP n=886`, `7.86M` cands) + `pool/np` (EnvNP):
     - Standalone & blended with `inv_max`, `joint_max`, `s1_non_np`
     - Slice breakdowns (`PUB_LP`, `NP`, `>=550`, `[M+Na]+`, `1-scan`, `2-4 scans`, `5+ scans`)
     - Exact RTX 5090 throughput (`mols/s`, gate `>= 100k mols/s`)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr

from casmi.cache import release_random
from casmi.inverse.data import FingerprintStore, InverseShape, empty_batch, fp_cache
from casmi.inverse.score import MoleculeTable, chunk_plan, collate_chunk
from casmi.metric import grouped_rr
from casmi.molgraph import GraphStore, graph_cache
from casmi.queries import read_queries
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.stage1_unified.model import Stage1UnifiedConfig, Stage1UnifiedModel, score_scans_against_mols
from casmi.treecross.bienc import _madvise_random
from casmi.treecross.data import _scan_energy_features
from casmi.treecross.eval import PackedEvalMols, _mrr25_denom

_R0 = Path(__file__).resolve().parents[3]
ROOT = _R0 if (_R0 / "data/corpus").is_dir() else (_R0.parents[1] if len(_R0.parents) >= 2 and (_R0.parents[1] / "data/corpus").is_dir() else _R0)
W1_PACKED = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
H1_WIDE = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1"
STAGE1_REF = ROOT / "data/tmp/stage1_ret_20261127"


def _amp_dtype(device: torch.device, amp_dtype: torch.dtype | None = None) -> torch.dtype:
    """Select T4-safe autocast dtype: BF16 when CUDA supports it natively, else FP16."""
    if amp_dtype is not None:
        return amp_dtype
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _load_adducts_vocab(
    adducts_path: Path | None = None,
    *,
    store_dir: Path | None = None,
    extra_search_paths: tuple[Path, ...] = (),
) -> list[str]:
    """Load corpus adduct vocabulary without assuming `ROOT / data/corpus/spectra_store/adducts.txt` exists."""
    candidates: list[Path] = []
    if adducts_path is not None:
        candidates.append(Path(adducts_path))
    candidates.extend(Path(p) for p in extra_search_paths)
    candidates.append(ROOT / "data/corpus/spectra_store/adducts.txt")
    candidates.append(ROOT / "data/library_open_v2/spectra_store/adducts.txt")
    if store_dir is not None:
        candidates.append(Path(store_dir) / "adducts.txt")
    for cand in candidates:
        if cand.is_file():
            lines = [ln.strip() for ln in cand.read_text().splitlines() if ln.strip()]
            if lines:
                return lines
    raise FileNotFoundError(
        f"Stage1-Unified adduct vocabulary not found; checked {[str(c) for c in candidates]}"
    )


def load_stage1_unified(ckpt_path: Path, device: torch.device) -> Stage1UnifiedModel:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Stage1UnifiedConfig(**st["model_config"])
    model = Stage1UnifiedModel(cfg)
    model.load_state_dict(st["model"], strict=True)
    return model.to(device).eval()


def zscore(x: np.ndarray) -> np.ndarray:
    xf = np.where(np.isfinite(x), x, np.nan)
    m = np.nanmean(xf)
    s = np.nanstd(xf)
    if not np.isfinite(m):
        return np.zeros_like(x, dtype=np.float64)
    if not np.isfinite(s) or s < 1e-8:
        s = 1.0
    return np.where(np.isfinite(xf), (xf - m) / s, -10.0)


def eval_single_query(scores: np.ndarray, is_true: np.ndarray, ik14: np.ndarray, formula: np.ndarray | None = None) -> dict:
    s = np.where(np.isfinite(scores), scores.astype(np.float64), -1e9)
    rr25 = float(np.nan_to_num(grouped_rr(np.array([0], dtype=np.int64), is_true, s, ik14))[0])
    t_idx = np.flatnonzero(is_true)
    t_best = float(s[t_idx].max())
    gt = s > t_best
    eq = (s == t_best) & (~is_true)
    rk = 1.0 + float(gt.sum()) + 0.5 * float(eq.sum())
    out: dict[str, float | int] = {"rk": rk, "rr25": rr25}
    if formula is not None:
        t_forms = set(formula[t_idx].tolist())
        same_f = np.isin(formula, list(t_forms))
        out["n_above_same"] = int((gt & same_f & (~is_true)).sum())
        out["n_above_diff"] = int((gt & (~same_f)).sum())
        out["sf_rk"] = 1 + int(out["n_above_same"])
    return out


@torch.no_grad()
def encode_scans_packed(
    model: Stage1UnifiedModel,
    qids: list[int],
    q_to_sids: dict[int, list[int]],
    spectra_dir: Path,
    device: torch.device,
    *,
    max_scans_per_query: int = 32,
    batch_size: int = 256,
    amp_dtype: torch.dtype | None = None,
) -> dict[int, torch.Tensor]:
    """Encode every individual scan for each query from a packed `spectra/` dir -> `{qid: (S_q, D) float32}`."""
    sp_off = np.load(spectra_dir / "off.npy", mmap_mode="r")
    sp_mz = np.load(spectra_dir / "mz.npy", mmap_mode="r")
    sp_w = np.load(spectra_dir / "w.npy", mmap_mode="r")
    sp_pmz = np.load(spectra_dir / "precursor_mz.npy", mmap_mode="r")
    sp_add = np.load(spectra_dir / "adduct_id.npy", mmap_mode="r")
    sp_ce = np.load(spectra_dir / "ce.npy", mmap_mode="r")
    sp_chg = np.load(spectra_dir / "charge.npy", mmap_mode="r")

    P = model.cfg.p_max
    flat_sids: list[int] = []
    q_ranges: dict[int, tuple[int, int]] = {}
    for qid in qids:
        sids = list(q_to_sids.get(int(qid), ()))
        if len(sids) > max_scans_per_query:
            pick = np.linspace(0, len(sids) - 1, max_scans_per_query).round().astype(np.int64)
            sids = [sids[int(k)] for k in pick]
        a = len(flat_sids)
        for sid in sids:
            lo, hi = int(sp_off[sid]), int(sp_off[sid + 1])
            if hi > lo:
                flat_sids.append(sid)
        q_ranges[int(qid)] = (a, len(flat_sids))

    if not flat_sids:
        return {
            int(q): (
                torch.zeros((0, model.cfg.n_spec_slots, model.cfg.d_sub), device=device),
                torch.zeros((0, model.cfg.d_form), device=device) if model.cfg.d_form > 0 else None,
            )
            for q in qids
        }

    outs = []
    f_outs = []
    for a0 in range(0, len(flat_sids), batch_size):
        chunk = flat_sids[a0 : a0 + batch_size]
        B = len(chunk)
        mz = np.zeros((B, P), dtype=np.float64)
        w = np.zeros((B, P), dtype=np.float32)
        valid = np.zeros((B, P), dtype=np.bool_)
        pmz = np.zeros(B, dtype=np.float64)
        adduct = np.zeros(B, dtype=np.int64)
        polarity = np.zeros(B, dtype=np.int64)
        ce = np.full((B, MAX_CE_VALUES), np.nan, dtype=np.float32)
        energy = np.zeros((B, 4), dtype=np.float32)

        for bi, sid in enumerate(chunk):
            lo, hi = int(sp_off[sid]), int(sp_off[sid + 1])
            p_mz = np.asarray(sp_mz[lo:hi], dtype=np.float64)
            # Packed spectra w.npy is linear I / sum(I); take sqrt to match SpectrumPart.inten (sqrt(I)) bit-for-bit!
            p_w = np.sqrt(np.maximum(np.asarray(sp_w[lo:hi], dtype=np.float32), 0.0))
            if len(p_w) > P:
                sel = np.argpartition(p_w, -P)[-P:]
                sel.sort()
                p_mz, p_w = p_mz[sel], p_w[sel]
            sw = float(p_w.sum())
            pmz_s = float(sp_pmz[sid])
            if sw > 0.0:
                p_w = p_w / sw
                n_pk = len(p_w)
                mz[bi, :n_pk] = p_mz
                w[bi, :n_pk] = p_w
                valid[bi, :n_pk] = True
                energy[bi] = _scan_energy_features(p_mz, p_w, pmz_s)
            pmz[bi] = pmz_s
            adduct[bi] = max(int(sp_add[sid]), 0)
            chg_s = int(sp_chg[sid])
            polarity[bi] = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
            ce_raw = sp_ce[sid]
            if np.ndim(ce_raw) == 0:
                ce[bi, 0] = float(ce_raw)
            else:
                lc = min(len(ce_raw), MAX_CE_VALUES)
                ce[bi, :lc] = ce_raw[:lc]

        with torch.autocast(device.type, dtype=_amp_dtype(device, amp_dtype), enabled=device.type == "cuda"):
            z_s, z_sf, _ = model.encode_spec_full(
                torch.from_numpy(mz).to(device),
                torch.from_numpy(w).to(device),
                torch.from_numpy(valid).to(device),
                torch.from_numpy(pmz).to(device),
                torch.from_numpy(adduct).to(device),
                torch.from_numpy(polarity).to(device),
                torch.from_numpy(ce).to(device),
                torch.from_numpy(energy).to(device),
            )
        outs.append(z_s.float())
        if z_sf is not None:
            f_outs.append(z_sf.float())

    z_all = torch.cat(outs, dim=0)
    zf_all = torch.cat(f_outs, dim=0) if f_outs else None
    return {qid: (z_all[a:b], zf_all[a:b] if zf_all is not None else None) for qid, (a, b) in q_ranges.items()}


@torch.no_grad()
def encode_scans_spectrum_store(
    model: Stage1UnifiedModel,
    qids: list[int],
    q_to_sids: dict[int, list[int]],
    store_dir: Path,
    device: torch.device,
    *,
    max_scans_per_query: int = 32,
    batch_size: int = 256,
    adducts_path: Path | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[int, torch.Tensor]:
    """Encode every individual scan for each query from a `SpectrumStore` dir (e.g. H1 wide)."""
    st = SpectrumStore(store_dir)
    meta = pl.read_parquet(store_dir / "meta.parquet")
    sp_pmz = meta["precursor_mz"].to_numpy().astype(np.float64)
    corpus_adds = _load_adducts_vocab(adducts_path, store_dir=store_dir)
    corpus_add_map = {nm: i for i, nm in enumerate(corpus_adds)}
    local_adds = list(st.adducts.names)
    add_remap = np.array([corpus_add_map.get(nm, -1) for nm in local_adds], dtype=np.int64)
    local_add_id = meta["adduct_id"].to_numpy().astype(np.int64)
    sp_add = np.where((local_add_id >= 0) & (local_add_id < len(add_remap)), add_remap[np.clip(local_add_id, 0, len(add_remap) - 1)], -1)
    add_chg = np.asarray(st.adducts.charge, dtype=np.int8)
    sp_chg = np.where((local_add_id >= 0) & (local_add_id < len(add_chg)), add_chg[np.clip(local_add_id, 0, len(add_chg) - 1)], 0)
    sp_ce = np.asarray(st.ce, dtype=np.float32)

    P = model.cfg.p_max
    flat_sids: list[int] = []
    q_ranges: dict[int, tuple[int, int]] = {}
    for qid in qids:
        sids = list(q_to_sids.get(int(qid), ()))
        if len(sids) > max_scans_per_query:
            pick = np.linspace(0, len(sids) - 1, max_scans_per_query).round().astype(np.int64)
            sids = [sids[int(k)] for k in pick]
        a = len(flat_sids)
        for sid in sids:
            lo, hi = int(st.peak_off[sid]), int(st.peak_off[sid + 1])
            if hi > lo:
                flat_sids.append(sid)
        q_ranges[int(qid)] = (a, len(flat_sids))

    if not flat_sids:
        return {
            int(q): (
                torch.zeros((0, model.cfg.n_spec_slots, model.cfg.d_sub), device=device),
                torch.zeros((0, model.cfg.d_form), device=device) if model.cfg.d_form > 0 else None,
            )
            for q in qids
        }

    outs = []
    f_outs = []
    for a0 in range(0, len(flat_sids), batch_size):
        chunk = flat_sids[a0 : a0 + batch_size]
        B = len(chunk)
        mz = np.zeros((B, P), dtype=np.float64)
        w = np.zeros((B, P), dtype=np.float32)
        valid = np.zeros((B, P), dtype=np.bool_)
        pmz = np.zeros(B, dtype=np.float64)
        adduct = np.zeros(B, dtype=np.int64)
        polarity = np.zeros(B, dtype=np.int64)
        ce = np.full((B, MAX_CE_VALUES), np.nan, dtype=np.float32)
        energy = np.zeros((B, 4), dtype=np.float32)

        for bi, sid in enumerate(chunk):
            lo, hi = int(st.peak_off[sid]), int(st.peak_off[sid + 1])
            p_mz = np.asarray(st.mz[lo:hi], dtype=np.float64)
            p_w = np.sqrt(np.maximum(np.asarray(st.intensity[lo:hi], dtype=np.float32), 0.0))
            if len(p_w) > P:
                sel = np.argpartition(p_w, -P)[-P:]
                sel.sort()
                p_mz, p_w = p_mz[sel], p_w[sel]
            sw = float(p_w.sum())
            pmz_s = float(sp_pmz[sid])
            if sw > 0.0:
                p_w = p_w / sw
                n_pk = len(p_w)
                mz[bi, :n_pk] = p_mz
                w[bi, :n_pk] = p_w
                valid[bi, :n_pk] = True
                energy[bi] = _scan_energy_features(p_mz, p_w, pmz_s)
            pmz[bi] = pmz_s
            adduct[bi] = int(sp_add[sid])
            chg_s = int(sp_chg[sid])
            polarity[bi] = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
            ce_raw = sp_ce[sid]
            if np.ndim(ce_raw) == 0:
                ce[bi, 0] = float(ce_raw)
            else:
                lc = min(len(ce_raw), MAX_CE_VALUES)
                ce[bi, :lc] = ce_raw[:lc]

        with torch.autocast(device.type, dtype=_amp_dtype(device, amp_dtype), enabled=device.type == "cuda"):
            z_s, z_sf, _ = model.encode_spec_full(
                torch.from_numpy(mz).to(device),
                torch.from_numpy(w).to(device),
                torch.from_numpy(valid).to(device),
                torch.from_numpy(pmz).to(device),
                torch.from_numpy(adduct).to(device),
                torch.from_numpy(polarity).to(device),
                torch.from_numpy(ce).to(device),
                torch.from_numpy(energy).to(device),
            )
        outs.append(z_s.float())
        if z_sf is not None:
            f_outs.append(z_sf.float())

    z_all = torch.cat(outs, dim=0)
    zf_all = torch.cat(f_outs, dim=0) if f_outs else None
    return {qid: (z_all[a:b], zf_all[a:b] if zf_all is not None else None) for qid, (a, b) in q_ranges.items()}


@torch.no_grad()
def encode_molecules_cached(
    model: Stage1UnifiedModel,
    graph_fn,
    fps: FingerprintStore,
    graphs: GraphStore,
    fp_rows: np.ndarray,
    g_rows: np.ndarray,
    device: torch.device,
    *,
    chunk_mols: int = 3072,
    graph_rows: int = 1024,
    graph_row_len: int = 136,
    amp_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, float]:
    """Encode arbitrary `(fp_rows, g_rows)` using `MoleculeTable` + `chunk_plan` -> `(N, D)` fp16 + gpu_s."""
    N = len(fp_rows)
    fp_r = fp_rows.astype(np.int64, copy=False)
    g_r = g_rows.astype(np.int64, copy=False)
    shape = InverseShape(
        spectra=1,
        rows=1,
        row_len=136,
        peaks=128,
        mols=chunk_mols + 1,
        entries=chunk_mols * 512,
        ce_values=MAX_CE_VALUES,
        graph_rows=graph_rows,
        graph_row_len=graph_row_len,
    )
    bounds = chunk_plan(shape, graphs.atoms(g_r) + 1, fps.lengths(fp_r))
    buf_host = empty_batch(shape).copy()
    z_out = torch.empty((N, model.cfg.n_mol_slots, model.cfg.d_sub), dtype=torch.float16, device=device)
    zf_out = torch.empty((N, model.cfg.d_form), dtype=torch.float16, device=device) if model.cfg.d_form > 0 else None
    gpu_s = 0.0

    for ci, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        m = int(b - a)
        t_buf = collate_chunk(shape, fps, graphs, fp_r[a:b], g_r[a:b], out=buf_host)
        v = shape.views(t_buf)
        nnz = int(fps.lengths(fp_r[a:b]).sum())
        g_feat = v["g_feat"].to(device, non_blocking=True)
        g_kind = v["g_kind"].to(device, non_blocking=True)
        g_mol = v["g_mol"].to(device, non_blocking=True)
        g_bond_pos = v["g_bond_pos"].to(device, non_blocking=True)
        g_bond = v["g_bond"].to(device, non_blocking=True)
        g_mol_tok = v["g_mol_tok"].to(device, non_blocking=True)
        fp_idx = v["fp_idx"][:nnz].to(device, non_blocking=True)
        fp_val = v["fp_val"][:nnz].to(device, non_blocking=True)
        fp_row = v["fp_row"][:nnz].to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.autocast(device.type, dtype=_amp_dtype(device, amp_dtype), enabled=device.type == "cuda"):
            z_m, z_mf, _, _, _ = model.encode_mol(
                g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok, fp_idx, fp_val, fp_row, m,
                graph_fn=graph_fn, return_formula=True,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_s += time.monotonic() - t0
        z_out[a:b] = z_m.to(torch.float16)
        if zf_out is not None and z_mf is not None:
            zf_out[a:b] = z_mf.to(torch.float16)
        if (ci + 1) % 32 == 0:
            release_random()
    return z_out, zf_out, gpu_s


@torch.no_grad()
def encode_molecules_packed_eval(
    model: Stage1UnifiedModel,
    packed_dir: Path,
    fp_sidecar_dir: Path,
    uniq_rows: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 1024,
    amp_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    pm = PackedEvalMols(packed_dir, fp_sidecar_dir)
    z_m_list = []
    zf_m_list = []
    for a in range(0, len(uniq_rows), chunk):
        sub_r = uniq_rows[a : a + chunk]
        g = pm.gather_molecules(sub_r, a_max=80, max_cuts=0, row_len=136)
        n_m = len(sub_r)
        with torch.autocast(device.type, dtype=_amp_dtype(device, amp_dtype), enabled=device.type == "cuda"):
            zm, zmf, _, _, _ = model.encode_mol(
                torch.from_numpy(g["g_feat"]).to(device),
                torch.from_numpy(g["g_kind"]).to(device),
                torch.from_numpy(g["g_mol"]).to(device),
                torch.from_numpy(g["g_bond_pos"]).to(device),
                torch.from_numpy(g["g_bond"]).to(device),
                torch.from_numpy(g["g_mol_tok"]).to(device),
                torch.from_numpy(g["fp_idx"]).to(device),
                torch.from_numpy(g["fp_val"]).to(device),
                torch.from_numpy(g["fp_row"]).to(device),
                n_m,
                return_formula=True,
            )
        z_m_list.append(zm.float())
        if zmf is not None:
            zf_m_list.append(zmf.float())
    return torch.cat(z_m_list, dim=0), (torch.cat(zf_m_list, dim=0) if zf_m_list else None)


def _score_df_per_scan(
    df: pl.DataFrame,
    id_col: str,
    row_col: str,
    z_q_map: dict[int, tuple[torch.Tensor, torch.Tensor | None]],
    z_m: torch.Tensor,
    z_mf: torch.Tensor | None,
    r2m: dict[int, int],
    tau: float,
    agg: str = "max",
    alpha_form: float = 0.0,
) -> np.ndarray:
    """Compute per-scan `max`/`mean`/`lse`/`colbert` (+ formula) scores for every row in `df`."""
    q_arr = df[id_col].to_numpy()
    if len(q_arr) == 0:
        return np.empty(0, dtype=np.float32)
    r_arr = df[row_col].to_numpy()
    scores = np.empty(len(q_arr), dtype=np.float32)
    ord_q = np.argsort(q_arr, kind="mergesort")
    q_s = q_arr[ord_q]
    r_s = r_arr[ord_q]
    beg = np.flatnonzero(np.r_[True, np.diff(q_s) != 0])
    end = np.r_[beg[1:], len(q_s)]
    device = z_m.device
    for b, e in zip(beg, end, strict=True):
        qid = int(q_s[b])
        m_idx = torch.tensor([r2m[int(r)] for r in r_s[b:e].tolist()], device=device, dtype=torch.long)
        zq, zqf = z_q_map[qid]
        sc = score_scans_against_mols(
            zq, z_m[m_idx], tau, agg=agg,
            z_scans_form=zqf,
            z_mols_form=(z_mf[m_idx] if z_mf is not None else None),
            alpha_form=alpha_form,
        )
        scores[ord_q[b:e]] = sc.cpu().numpy()
    return scores


def eval_np500_swapguard_and_full(model: Stage1UnifiedModel, device: torch.device, agg: str = "max") -> dict:
    """NP500 SwapGuard (`table` vs `table_perm`, kin2 top-64) + Full NP500 (`815k` DB rows R@128/R@500)."""
    res: dict = {"agg": agg}
    arch = ROOT / "data/tmp/verifier_20261122/np500"
    fp_sidecar = ROOT / "data/tmp/gemini_20261125/fp_sidecars/np500"
    tau = float(model.tau().item())
    scored_sg = {}

    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet").filter(pl.col("pool") == "db")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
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
        alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
        sc = _score_df_per_scan(eval_df, "qid", "row", z_q_map, z_m, z_mf, r2m, tau, agg=agg, alpha_form=alpha_f)
        eval_df = eval_df.with_columns(pl.Series("s1_score", sc))

        if name == "table":
            t_qids = eval_df.filter("is_true")["qid"].unique().sort().to_list()
            rks_s1, rks_kin, rks_b50 = [], [], []
            rrs_s1, rrs_kin, rrs_b50 = [], [], []
            for _qid, grp in eval_df.filter(pl.col("qid").is_in(t_qids)).group_by("qid"):
                it = grp["is_true"].to_numpy()
                ik = grp["ik14"].to_numpy()
                s1 = grp["s1_score"].to_numpy()
                kn = grp["_prop"].fill_null(-1e9).to_numpy()
                b50 = zscore(kn) + 0.5 * zscore(s1)
                m1 = eval_single_query(s1, it, ik)
                mk = eval_single_query(kn, it, ik)
                mb = eval_single_query(b50, it, ik)
                rks_s1.append(m1["rk"]); rrs_s1.append(m1["rr25"])
                rks_kin.append(mk["rk"]); rrs_kin.append(mk["rr25"])
                rks_b50.append(mb["rk"]); rrs_b50.append(mb["rr25"])
            for nm, rks, rrs in (("s1_standalone", rks_s1, rrs_s1), ("kin2", rks_kin, rrs_kin), ("kin2_plus_s1_50", rks_b50, rrs_b50)):
                ra = np.asarray(rks)
                res[f"np500_full_{nm}"] = {
                    "n_in_db": len(rks),
                    "r128": round(float((ra <= 128).mean()), 5),
                    "r500": round(float((ra <= 500).mean()), 5),
                    "miss128": int((ra > 128).sum()),
                    "miss500": int((ra > 500).sum()),
                    "mrr25": round(float(np.mean(rrs)), 5),
                }
            sg_df = (
                eval_df.filter(pl.col("_prop").is_not_null())
                .with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk"))
                .filter(pl.col("_prk") <= 64)
            )
            scored_sg["table"] = sg_df
            res["np500_table_mrr25"] = round(_mrr25_denom(sg_df, "qid", "is_true", "s1_score", qdf.height), 5)
        else:
            scored_sg["table_perm"] = eval_df
            res["np500_table_perm_mrr25"] = round(_mrr25_denom(eval_df, "qid", "is_true", "s1_score", qdf.height), 5)

    j_rp = (
        scored_sg["table"]
        .select("qid", "ik14", pl.col("s1_score").alias("s_r"))
        .join(scored_sg["table_perm"].select("qid", "ik14", pl.col("s1_score").alias("s_p")), on=["qid", "ik14"], how="inner")
    )
    rhos = []
    for _, grp in j_rp.group_by("qid"):
        if grp.height >= 5:
            r = spearmanr(grp["s_r"].to_numpy(), grp["s_p"].to_numpy()).statistic
            if np.isfinite(r):
                rhos.append(float(r))
    res["np500_median_rho"] = round(float(np.median(rhos)), 5) if rhos else float("nan")
    res["swapguard_pass"] = bool(res["np500_table_perm_mrr25"] <= 0.100 and res["np500_median_rho"] <= 0.25)
    return res


def eval_h1_k128_and_wide(model: Stage1UnifiedModel, graph_fn, device: torch.device, agg: str = "max") -> dict:
    """Evaluate H1 Orbitrap (0%-CE): H1-K128 MRR@25 + H1 Full Wide Pool (2.69M rows)."""
    res: dict = {"agg": agg}
    tau = float(model.tau().item())

    # 1. H1-K128 (0%-CE, 154 primary bags)
    h1_in = ROOT / "data/tmp/iso_rag_20261125/wide-donors/h1-k128-input"
    h1_ev = ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128"
    h1_b = pl.read_parquet(h1_in / "bags.parquet")
    h1_c = pl.read_parquet(h1_in / "lists_s3.parquet")
    h1_lbl_b = pl.read_parquet(h1_ev / "bags.parquet").filter(pl.col("variant") == "primary")
    h1_lbl_c = pl.read_parquet(h1_ev / "lists_s3.parquet", columns=["bag_id", "qid", "ik14", "is_true"])
    prim_ids = h1_lbl_b["bag_id"].implode()
    h1_b = h1_b.filter(pl.col("bag_id").is_in(prim_ids))
    h1_c = h1_c.filter(pl.col("bag_id").is_in(prim_ids)).join(h1_lbl_c, on=["bag_id", "qid", "ik14"], how="left").with_columns(pl.col("is_true").fill_null(False))

    b_ids = h1_b["bag_id"].to_list()
    b_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in h1_b.select("bag_id", "spectra").iter_rows()}
    z_q_map = encode_scans_packed(model, b_ids, b_to_sids, h1_in / "read-table/spectra", device)
    uniq_r = h1_c["row"].unique().sort().to_numpy().astype(np.int64)
    r2m = {int(r): i for i, r in enumerate(uniq_r.tolist())}
    z_m, z_mf = encode_molecules_packed_eval(model, h1_in / "read-table/packed", ROOT / "data/tmp/gemini_20261125/fp_sidecars/h1-k128", uniq_r, device)
    alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
    sc = _score_df_per_scan(h1_c, "bag_id", "row", z_q_map, z_m, z_mf, r2m, tau, agg=agg, alpha_form=alpha_f)
    h1_sc = h1_c.with_columns(pl.Series("s1_score", sc))
    res["h1_k128_all"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "s1_score", h1_lbl_b.height), 5)
    heavy_b = h1_lbl_b.filter(pl.col("mass") >= 550)
    res["h1_k128_heavy"] = round(
        _mrr25_denom(h1_sc.filter(pl.col("bag_id").is_in(heavy_b["bag_id"].implode())), "bag_id", "is_true", "s1_score", heavy_b.height),
        5,
    )

    # 2. H1 Full Wide Pool (2.69M rows, 0%-CE Orbitrap)
    h1_q = pl.read_parquet(H1_WIDE / "queries.parquet")
    h1_paired = pl.read_parquet(H1_WIDE / "paired/paired-rr.parquet")
    h1_ans = pl.read_parquet(H1_WIDE / "scores/base-answers.parquet")
    fpc = fp_cache()
    gc_c = graph_cache()
    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gc_c)
    _madvise_random(fps.idx); _madvise_random(fps.val); _madvise_random(graphs.data)

    qids = h1_q["qid"].to_list()
    q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in h1_q.select("qid", "spectra").iter_rows()}
    z_qh_map = encode_scans_spectrum_store(model, qids, q_to_sids, H1_WIDE / "frozen/data/test/spectra_store", device)

    uniq_s = h1_ans["smiles"].unique()
    smi_map = fpc.found(uniq_s).rename({"row": "fp_row"}).join(gc_c.found(uniq_s).rename({"row": "g_row"}), on="smiles", how="inner")
    p_ik = h1_paired.with_columns(pl.col("truth_key").str.slice(0, 14).alias("t_ik14")).select("qid", "t_ik14")
    h1_df = (
        h1_ans.join(smi_map, on="smiles", how="inner")
        .join(p_ik, on="qid", how="inner")
        .with_columns((pl.col("ik14") == pl.col("t_ik14")).alias("is_true"))
        .drop("smiles", "t_ik14")
        .sort("qid")
    )

    # Deduplicate (fp_row, g_row) pairs
    pair_key = h1_df["fp_row"].to_numpy().astype(np.int64) * 1_000_000_000 + h1_df["g_row"].to_numpy().astype(np.int64)
    _, first_idx, inv_g = np.unique(pair_key, return_index=True, return_inverse=True)
    uniq_fp = h1_df["fp_row"].to_numpy().astype(np.int64)[first_idx]
    uniq_gr = h1_df["g_row"].to_numpy().astype(np.int64)[first_idx]
    z_mh, z_mfh, h1_gpu_s = encode_molecules_cached(model, graph_fn, fps, graphs, uniq_fp, uniq_gr, device)
    print(f"[H1 wide] Encoded {len(uniq_fp):,} unique mols in {h1_gpu_s:.1f}s ({len(uniq_fp)/max(h1_gpu_s,1e-6):,.0f} mols/s)", flush=True)

    q_arr = h1_df["qid"].to_numpy()
    q_beg = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    q_end = np.r_[q_beg[1:], len(q_arr)]
    it_arr = h1_df["is_true"].to_numpy()
    ik_arr = h1_df["ik14"].to_numpy()
    leg_arr = h1_df["score"].to_numpy()

    per_q = []
    for b, e in zip(q_beg, q_end, strict=True):
        qid = int(q_arr[b])
        it = it_arr[b:e]
        if not it.any():
            continue
        ik = ik_arr[b:e]
        leg = leg_arr[b:e]
        m_idx = torch.from_numpy(inv_g[b:e]).to(device, dtype=torch.long)
        zqh, zqfh = z_qh_map[qid]
        s1_sc = score_scans_against_mols(
            zqh, z_mh[m_idx], tau, agg=agg,
            z_scans_form=zqfh,
            z_mols_form=(z_mfh[m_idx] if z_mfh is not None else None),
            alpha_form=alpha_f,
        ).cpu().numpy()
        leg_rk = np.maximum(-leg.astype(np.float64), 1.0)
        s1_ord = np.argsort(-s1_sc, kind="stable")
        s1_rk = np.empty_like(leg_rk)
        s1_rk[s1_ord] = np.arange(1, len(s1_sc) + 1, dtype=np.float64)
        log_leg = -np.log1p(leg_rk)
        log_s1 = -np.log1p(s1_rk)
        scorers = {
            "legacy": leg,
            "s1_standalone": s1_sc,
            "rrf_leg_plus_s1_25": 1.0 / (60.0 + leg_rk) + 0.25 / (60.0 + s1_rk),
            "rrf_leg_plus_s1_50": 1.0 / (60.0 + leg_rk) + 0.50 / (60.0 + s1_rk),
            "logrk_leg_plus_s1_30": log_leg + 0.30 * log_s1,
        }
        row_d: dict[str, float | int] = {"qid": qid, "n_cands": int(e - b)}
        for sn, sv in scorers.items():
            m = eval_single_query(sv, it, ik)
            row_d[f"{sn}_rk"] = m["rk"]
            row_d[f"{sn}_rr25"] = m["rr25"]
        per_q.append(row_d)

    pq_h1 = pl.DataFrame(per_q)
    leg_miss500 = pq_h1["legacy_rk"].to_numpy() > 500
    leg_miss128 = pq_h1["legacy_rk"].to_numpy() > 128
    wide_res: dict = {
        "n_matched_truths": pq_h1.height,
        "legacy_miss128": int(leg_miss128.sum()),
        "legacy_miss500": int(leg_miss500.sum()),
        "scorers": {},
    }
    for sn in ("legacy", "s1_standalone", "rrf_leg_plus_s1_25", "rrf_leg_plus_s1_50", "logrk_leg_plus_s1_30"):
        rks = pq_h1[f"{sn}_rk"].to_numpy()
        rrs = pq_h1[f"{sn}_rr25"].to_numpy()
        wide_res["scorers"][sn] = {
            "r128": round(float((rks <= 128).mean()), 5),
            "r500": round(float((rks <= 500).mean()), 5),
            "miss128": int((rks > 128).sum()),
            "miss500": int((rks > 500).sum()),
            "mrr25": round(float(rrs.mean()), 5),
            "rescued_leg_miss128": int((leg_miss128 & (rks <= 128)).sum()),
            "rescued_leg_miss500": int((leg_miss500 & (rks <= 500)).sum()),
        }
    res["h1_wide_pool"] = wide_res
    return res


def eval_w1_full_db(
    model: Stage1UnifiedModel, graph_fn, device: torch.device, out_dir: Path, *, agg: str = "colbert", block_queries: int = 128
) -> dict:
    """Evaluate W1 disjoint_1713 full 10-ppm DB (953 truth-in-DB queries, ZEXP n=886, 7.86M cands)."""
    t0 = time.monotonic()
    tau = float(model.tau().item())
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load as load_w1

    w1_in = load_w1(ROOT / "data")
    q_disj = w1_in.queries.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
    rq = read_queries(ROOT / "data/splits/queries.parquet")
    store = SpectrumStore(ROOT / "data/corpus/spectra_store")
    add_vocab = _load_adducts_vocab(store_dir=ROOT / "data/corpus/spectra_store")
    q_sp = rq.filter(pl.col("qid").is_in(q_disj["qid"].implode())).select("qid", "spectra", "mass")
    add_rows = []
    for qid, specs, mass in q_sp.iter_rows():
        adds = [add_vocab[int(store.adduct_id[int(s)])] if 0 <= int(store.adduct_id[int(s)]) < len(add_vocab) else "" for s in specs]
        prim = max(dict.fromkeys(adds), key=adds.count) if adds else ""
        add_rows.append((int(qid), prim, len(specs), float(mass)))
    q_add = pl.DataFrame(add_rows, schema={"qid": pl.UInt32, "adduct": pl.String, "n_specs": pl.Int32, "mass": pl.Float64}, orient="row")
    q_meta = q_disj.select("qid", "pool", "cls", "truth_key").join(q_add, on="qid", how="left")

    ondisk_pq = pl.read_parquet(STAGE1_REF / "ondisk_per_query.parquet", columns=["qid", "exp_oct1", "exp_s1p"])
    q_meta = q_meta.join(ondisk_pq, on="qid", how="left").with_columns(
        (~pl.col("exp_oct1").fill_null(False) & ~pl.col("exp_s1p").fill_null(False)).alias("is_zexp")
    )

    cands_all = (
        pl.scan_parquet(ROOT / "data/eval_v2/candidates.parquet")
        .filter(pl.col("qid").is_in(q_disj["qid"].implode()))
        .select("qid", "ik14", "smiles", "formula", "pc_literature", "in_coconut", "in_lotus", "is_true")
        .collect()
    )
    t_agg = (
        cands_all.filter("is_true")
        .group_by("qid")
        .agg(
            truth_lit=pl.col("pc_literature").fill_null(0).max(),
            truth_np=(pl.col("in_coconut") | pl.col("in_lotus")).any(),
        )
        .sort("qid")
    )
    qids = t_agg["qid"].to_list()
    q_meta = q_meta.join(t_agg, on="qid", how="inner").sort("qid")
    cands = cands_all.filter(pl.col("qid").is_in(t_agg["qid"].implode())).select("qid", "ik14", "smiles", "formula", "is_true")
    del cands_all

    inv_df = (
        pl.scan_parquet(ROOT / "data/eval_v2/scores/inv_v3_frag.parquet")
        .filter(pl.col("qid").is_in(t_agg["qid"].implode()))
        .select("qid", "ik14", "inv_max", "joint_max")
        .collect()
    )
    rk_df = (
        pl.scan_parquet(ROOT / "data/eval_v2/ranked_v3_frag_hn_nosid.parquet")
        .filter(pl.col("qid").is_in(t_agg["qid"].implode()))
        .select("qid", "ik14", "rank_score_non_np")
        .collect()
    )
    cands = cands.join(inv_df, on=["qid", "ik14"], how="left").join(rk_df, on=["qid", "ik14"], how="left")

    # Map SMILES to fp_cache + graph_cache
    uniq_s = cands["smiles"].unique()
    fpc = fp_cache()
    gc_c = graph_cache()
    smi_map = fpc.found(uniq_s).rename({"row": "fp_row"}).join(gc_c.found(uniq_s).rename({"row": "g_row"}), on="smiles", how="inner")
    cands = cands.join(smi_map, on="smiles", how="inner").drop("smiles").sort("qid")
    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gc_c)
    _madvise_random(fps.idx); _madvise_random(fps.val); _madvise_random(graphs.data)

    # Encode all W1 query scans from W1_PACKED/spectra
    w1_qdf = pl.read_parquet(W1_PACKED / "queries.parquet")
    q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in w1_qdf.select("qid", "spectra").iter_rows()}
    z_q_map = encode_scans_packed(model, qids, q_to_sids, W1_PACKED / "spectra", device)

    q_arr = cands["qid"].to_numpy()
    q_beg = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    q_end = np.r_[q_beg[1:], len(q_arr)]
    q_slices = {int(q_arr[b]): (int(b), int(e)) for b, e in zip(q_beg, q_end, strict=True)}

    fp_arr = cands["fp_row"].to_numpy().astype(np.int64)
    gr_arr = cands["g_row"].to_numpy().astype(np.int64)
    it_arr = cands["is_true"].to_numpy()
    ik_arr = cands["ik14"].to_numpy()
    fm_arr = cands["formula"].to_numpy()
    inv_arr = cands["inv_max"].fill_null(-1e9).to_numpy()
    jnt_arr = cands["joint_max"].fill_null(-1e9).to_numpy()
    s1n_arr = cands["rank_score_non_np"].fill_null(-1e9).to_numpy()

    total_mols_scored = 0
    total_gpu_s = 0.0
    per_q = []

    for bi in range(0, len(qids), block_queries):
        blk_q = [int(q) for q in qids[bi : bi + block_queries] if int(q) in q_slices]
        if not blk_q:
            continue
        idx_list = [np.arange(q_slices[q][0], q_slices[q][1], dtype=np.int64) for q in blk_q]
        blk_idx = np.concatenate(idx_list)
        b_fp = fp_arr[blk_idx]
        b_gr = gr_arr[blk_idx]
        pkey = b_fp * 1_000_000_000 + b_gr
        _, first_i, inv_i = np.unique(pkey, return_index=True, return_inverse=True)
        z_m, z_mf, gpu_s = encode_molecules_cached(model, graph_fn, fps, graphs, b_fp[first_i], b_gr[first_i], device)
        alpha_f = float(model.cfg.alpha_form) if model.cfg.d_form > 0 else 0.0
        total_mols_scored += len(first_i)
        total_gpu_s += gpu_s

        off = 0
        for q in blk_q:
            b, e = q_slices[q]
            n_c = e - b
            m_idx = torch.from_numpy(inv_i[off : off + n_c]).to(device, dtype=torch.long)
            off += n_c
            it = it_arr[b:e]
            ik = ik_arr[b:e]
            fm = fm_arr[b:e]
            inv_s = inv_arr[b:e]
            jnt_s = jnt_arr[b:e]
            s1n_s = s1n_arr[b:e]

            # Compute (N_c, M, S, Q) similarity ONCE per query for all 4 aggregations (+ formula consistency term)
            z_sc, z_scf = z_q_map[q]
            S_q, Q_s, D_s = z_sc.shape
            z_mc = z_m[m_idx]
            N_c, M_s, _ = z_mc.shape
            if S_q == 0:
                sc_colbert = sc_max = sc_mean = sc_lse = np.zeros(N_c, dtype=np.float32)
            else:
                form_add = 0.0
                if z_scf is not None and z_mf is not None and alpha_f > 0.0:
                    zf_q = torch.nn.functional.normalize(z_scf.float().mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
                    form_add = ((z_mf[m_idx].float() @ zf_q.T).squeeze(-1) * (alpha_f * tau)).cpu().numpy()
                sim_q = (z_mc.float().reshape(N_c * M_s, D_s) @ z_sc.float().reshape(S_q * Q_s, D_s).T).view(N_c, M_s, S_q, Q_s)
                per_sc = 0.5 * (sim_q.amax(dim=1).mean(dim=-1) + sim_q.amax(dim=-1).mean(dim=1)) * tau
                sc_max = per_sc.amax(dim=-1).cpu().numpy() + form_add
                sc_mean = per_sc.mean(dim=-1).cpu().numpy() + form_add
                if S_q == 1:
                    sc_colbert = sc_max
                    sc_lse = sc_max
                else:
                    sim_f = sim_q.reshape(N_c, M_s, S_q * Q_s)
                    sc_colbert = (0.5 * (sim_f.amax(dim=-1).mean(dim=-1) + sim_f.amax(dim=1).mean(dim=-1)) * tau).cpu().numpy() + form_add
                    sc_lse = ((torch.logsumexp(per_sc * 4.0, dim=-1) - np.log(S_q)) / 4.0).cpu().numpy() + form_add
            sc_main = sc_colbert if agg == "colbert" else (sc_max if agg == "max" else (sc_mean if agg == "mean" else sc_lse))

            scorers = {
                "inv_max": inv_s,
                "joint_max": jnt_s,
                "s1_non_np": s1n_s,
                "s1u_colbert": sc_colbert,
                "s1u_max": sc_max,
                "s1u_mean": sc_mean,
                "s1u_lse": sc_lse,
                "inv_plus_s1u_50": zscore(inv_s) + 0.5 * zscore(sc_main),
                "joint_plus_s1u_50": zscore(jnt_s) + 0.5 * zscore(sc_main),
                "s1nonnp_plus_s1u_50": zscore(s1n_s) + 0.5 * zscore(sc_main),
            }
            row_d: dict[str, float | int] = {"qid": q, "n_cands": n_c}
            for sn, sv in scorers.items():
                m = eval_single_query(sv, it, ik, fm)
                row_d[f"{sn}_rk"] = m["rk"]
                row_d[f"{sn}_rr25"] = m["rr25"]
                if sn == "s1u_colbert":
                    row_d["s1u_colbert_sf_rk"] = m["sf_rk"]
                    row_d["s1u_colbert_n_above_diff"] = m["n_above_diff"]
            per_q.append(row_d)

        del z_m, z_mf
        release_random()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if (bi // block_queries + 1) % 2 == 0 or bi + block_queries >= len(qids):
            print(f"[W1] block {bi // block_queries + 1}/{(len(qids) + block_queries - 1) // block_queries}: {total_mols_scored:,} mols, {total_gpu_s:.1f}s GPU ({total_mols_scored/max(total_gpu_s,1e-6):,.0f} mols/s), {time.monotonic()-t0:.1f}s wall", flush=True)

    pq = q_meta.join(pl.DataFrame(per_q), on="qid", how="inner")
    pq.write_parquet(out_dir / "w1_per_query.parquet")

    mols_per_s = total_mols_scored / max(total_gpu_s, 1e-6)
    print(f"[W1 full-DB] Scored {total_mols_scored:,} block-unique mols in {total_gpu_s:.1f}s ({mols_per_s:,.0f} mols/s)", flush=True)

    slices = {
        "ALL": np.ones(pq.height, dtype=bool),
        "ZEXP": pq["is_zexp"].to_numpy(),
        "PUB_LP": (pq["pool"] == "pub").to_numpy() & (pq["truth_lit"].to_numpy() <= 1),
        "NP": (pq["pool"] == "np").to_numpy(),
        ">=550": pq["mass"].to_numpy() >= 550.0,
        "[M+Na]+": (pq["adduct"] == "[M+Na]+").to_numpy(),
        "1-scan": pq["n_specs"].to_numpy() == 1,
        "2-4-scan": (pq["n_specs"].to_numpy() >= 2) & (pq["n_specs"].to_numpy() <= 4),
        "5+-scan": pq["n_specs"].to_numpy() >= 5,
    }
    inv_miss = pq["inv_max_rk"].to_numpy() > 128
    summary: dict = {
        "n_queries": pq.height,
        "total_block_unique_mols": total_mols_scored,
        "gpu_seconds": round(total_gpu_s, 2),
        "mols_per_s_5090": round(mols_per_s, 1),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "scorers": {},
    }
    for sn in ("inv_max", "joint_max", "s1_non_np", "s1u_colbert", "s1u_max", "s1u_mean", "s1u_lse", "inv_plus_s1u_50", "joint_plus_s1u_50", "s1nonnp_plus_s1u_50"):
        rks = pq[f"{sn}_rk"].to_numpy()
        rrs = pq[f"{sn}_rr25"].to_numpy()
        sc_d: dict = {"rescue_inv52": int((inv_miss & (rks <= 128)).sum())}
        for sl_nm, mask in slices.items():
            n_m = int(mask.sum())
            if n_m == 0:
                continue
            sc_d[sl_nm] = {
                "n": n_m,
                "r128": round(float((rks[mask] <= 128).mean()), 5),
                "r500": round(float((rks[mask] <= 500).mean()), 5),
                "miss128": int((rks[mask] > 128).sum()),
                "mrr25": round(float(rrs[mask].mean()), 5),
            }
        summary["scorers"][sn] = sc_d
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--agg", type=str, default="colbert", choices=("colbert", "max", "mean", "lse"))
    ap.add_argument("--panels", type=str, default="np500,h1,w1")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    panels = {p.strip() for p in args.panels.split(",") if p.strip()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    model = load_stage1_unified(args.ckpt, device)
    graph_fn = torch.compile(model.encode_mol_graph, fullgraph=True) if (args.compile and device.type == "cuda") else model.encode_mol_graph

    np500_res = {}
    if "np500" in panels:
        print("=== 1. NP500 SwapGuard + Full NP500 ===", flush=True)
        np500_res = eval_np500_swapguard_and_full(model, device, agg=args.agg)
        print(json.dumps(np500_res, indent=2), flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    h1_res = {}
    if "h1" in panels:
        print("=== 2. H1 Orbitrap (0%-CE) K128 + Full Wide Pool ===", flush=True)
        h1_res = eval_h1_k128_and_wide(model, graph_fn, device, agg=args.agg)
        print(json.dumps(h1_res, indent=2), flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    w1_res = {}
    if "w1" in panels:
        print("=== 3. W1 disjoint_1713 Full 10-ppm DB + EnvNP (pool/np) ===", flush=True)
        w1_res = eval_w1_full_db(model, graph_fn, device, args.out, agg=args.agg)

    report = {
        "ckpt": str(args.ckpt),
        "tau": round(float(model.tau().item()), 4),
        "agg": args.agg,
        "total_eval_seconds": round(time.monotonic() - t0, 2),
        "np500": np500_res,
        "h1": h1_res,
        "w1": w1_res,
    }
    out_name = "eval_report.json" if panels == {"np500", "h1", "w1"} else f"eval_{'_'.join(sorted(panels))}.json"
    (args.out / out_name).write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== DONE in {report['total_eval_seconds']:.1f}s ===", flush=True)
    summary = {}
    if np500_res:
        summary.update({
            "swapguard_pass": np500_res["swapguard_pass"],
            "np500_table_perm": np500_res["np500_table_perm_mrr25"],
            "np500_med_rho": np500_res["np500_median_rho"],
        })
    if h1_res:
        summary.update({
            "h1_k128": h1_res["h1_k128_all"],
            "h1_wide_s1_r128": h1_res["h1_wide_pool"]["scorers"]["s1_standalone"]["r128"],
        })
    if w1_res:
        summary.update({
            "w1_s1u_colbert_all": w1_res["scorers"]["s1u_colbert"]["ALL"],
            "w1_s1u_max_all": w1_res["scorers"]["s1u_max"]["ALL"],
            "w1_s1u_colbert_np": w1_res["scorers"]["s1u_colbert"]["NP"],
            "w1_s1u_colbert_na": w1_res["scorers"]["s1u_colbert"]["[M+Na]+"],
            "w1_inv_plus_s1u": w1_res["scorers"]["inv_plus_s1u_50"]["ALL"],
            "w1_joint_plus_s1u": w1_res["scorers"]["joint_plus_s1u_50"]["ALL"],
            "mols_per_s_5090": w1_res["mols_per_s_5090"],
        })
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
