"""Comprehensive Stage-1 evaluator for SpecUni-Stage1 (H1 full wide pool + NP500 full & SwapGuard + W1 full-DB).

NEVER touches sealed H2 (`data/splits/h2_frozen_20261127/`).

Measures in ONE single GPU run:
  1. SwapGuard (`NP500 table` & `table_perm`, kin2 top-64): `table MRR@25`, `table_perm <= 0.100`, `median_rho <= 0.25`
  2. Full NP500 (`500q`, `815k` DB candidates): `R@128`, `R@500`, `MRR@25` standalone & blended with `kin2`
  3. H1 Orbitrap (`154q`, `0%-CE`):
     - `H1-K128`: `ALL / heavy / minor` MRR@25 (direct comparison vs `Stage1-BiEnc-v1`)
     - `H1 Full Wide Pool` (`2.69M` candidates in `base-answers.parquet`): `R@128`, `R@500`, `MRR@25` standalone &
       blended with legacy Stage-1, plus exact rescue count of legacy K500 & K128 off-shelf misses!
  4. Full-DB W1 `disjoint_1713` (`953` truth-in-DB queries, `ZEXP n=886`, `7.86M` 10-ppm DB candidates):
     - `R@128`, `R@500`, `MRR@25` standalone & blended with `inv_max`, `joint_max`, `s1_non_np`, plus slice breakdowns
       and RTX 5090 throughput.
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

from casmi.inverse.data import pack_first_fit
from casmi.metric import grouped_rr
from casmi.molgraph import GraphStore, graph_cache, graph_fields, pack_graphs, reset_graphs
from casmi.queries import read_queries
from casmi.spectra import MAX_CE_VALUES, SpectrumStore
from casmi.specuni.stage1 import SpecUniStage1BiEncoder, SpecUniStage1Config
from casmi.treecross.data import _scan_energy_features
from casmi.treecross.eval import _mrr25_denom

ROOT = Path(__file__).resolve().parents[3]
W1_PACKED = ROOT / "data/tmp/iso_unified_20261124/w1-packed"
H1_WIDE = ROOT / "data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1"
STAGE1_REF = ROOT / "data/tmp/stage1_ret_20261127"


def load_stage1(ckpt_path: Path, device: torch.device) -> SpecUniStage1BiEncoder:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SpecUniStage1Config(**st["model_config"])
    model = SpecUniStage1BiEncoder(cfg)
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
    out = {"rk": rk, "rr25": rr25}
    if formula is not None:
        t_forms = set(formula[t_idx].tolist())
        same_f = np.isin(formula, list(t_forms))
        out["n_above_same"] = int((gt & same_f & (~is_true)).sum())
        out["n_above_diff"] = int((gt & (~same_f)).sum())
        out["sf_rk"] = 1 + out["n_above_same"]
    return out


@torch.no_grad()
def encode_queries_from_packed_spectra(
    model: SpecUniStage1BiEncoder,
    qids: list[int],
    q_to_sids: dict[int, list[int]],
    spectra_dir: Path,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> torch.Tensor:
    """Encode multi-scan query bags from a packed `spectra/` dir (`off, mz, w, precursor_mz, adduct_id, ce, charge`)."""
    sp_off = np.load(spectra_dir / "off.npy", mmap_mode="r")
    sp_mz = np.load(spectra_dir / "mz.npy", mmap_mode="r")
    sp_w = np.load(spectra_dir / "w.npy", mmap_mode="r")
    sp_pmz = np.load(spectra_dir / "precursor_mz.npy", mmap_mode="r")
    sp_add = np.load(spectra_dir / "adduct_id.npy", mmap_mode="r")
    sp_ce = np.load(spectra_dir / "ce.npy", mmap_mode="r")
    sp_chg = np.load(spectra_dir / "charge.npy", mmap_mode="r")

    P, S = model.cfg.p_max, model.cfg.s_max
    outs = []
    for a0 in range(0, len(qids), batch_size):
        chunk = qids[a0 : a0 + batch_size]
        B = len(chunk)
        mz = np.zeros((B, P), dtype=np.float64)
        pmz = np.zeros((B, P), dtype=np.float32)
        w = np.zeros((B, P), dtype=np.float32)
        valid = np.zeros((B, P), dtype=np.bool_)
        scan_idx = np.zeros((B, P), dtype=np.int64)
        adduct = np.zeros((B, P), dtype=np.int64)
        polarity = np.zeros((B, P), dtype=np.int64)
        ce = np.full((B, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_valid = np.zeros((B, S), dtype=np.bool_)
        s_add = np.zeros((B, S), dtype=np.int64)
        s_pol = np.zeros((B, S), dtype=np.int64)
        s_ce = np.full((B, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_energy = np.zeros((B, S, 4), dtype=np.float32)

        for bi, qid in enumerate(chunk):
            sids = list(q_to_sids.get(int(qid), ()))
            if len(sids) > 1:
                def _sk(s_id: int) -> tuple[int, int, float, int, int]:
                    chg_x = int(sp_chg[s_id])
                    pol_x = 1 if chg_x > 0 else (0 if chg_x < 0 else 2)
                    ce_arr = np.atleast_1d(np.asarray(sp_ce[s_id], dtype=np.float64))
                    fin = ce_arr[np.isfinite(ce_arr)]
                    n_pk = int(sp_off[s_id + 1] - sp_off[s_id])
                    return (pol_x, int(sp_add[s_id]), float(fin.mean()) if len(fin) else -1.0, -n_pk, int(s_id))

                sids = sorted(sids, key=_sk)
            if len(sids) > S:
                pick = np.linspace(0, len(sids) - 1, S).round().astype(np.int64)
                sids = [sids[int(k)] for k in pick]
            n_sc = len(sids)
            p_cur = 0
            for s_i, sid in enumerate(sids):
                lo, hi = int(sp_off[sid]), int(sp_off[sid + 1])
                if hi <= lo:
                    continue
                p_mz = np.asarray(sp_mz[lo:hi], dtype=np.float64)
                p_w = np.maximum(np.asarray(sp_w[lo:hi], dtype=np.float32), 0.0)
                if float(p_w.sum()) <= 0:
                    continue
                rem_scans = max(1, n_sc - s_i)
                quota_i = (P - p_cur) // rem_scans if s_i < n_sc - 1 else (P - p_cur)
                take = min(len(p_w), quota_i)
                if len(p_w) > take:
                    sel = np.argpartition(p_w, -take)[-take:]
                    sel.sort()
                    p_mz, p_w = p_mz[sel], p_w[sel]
                n_take = len(p_w)
                if n_take == 0 or p_cur + n_take > P:
                    continue
                p_w = p_w / max(float(p_w.sum()), 1e-8)
                pmz_s = float(sp_pmz[sid])
                add_s = max(int(sp_add[sid]), 0)
                chg_s = int(sp_chg[sid])
                pol_s = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
                ce_raw = sp_ce[sid]
                ce_s = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
                if np.ndim(ce_raw) == 0:
                    ce_s[0] = float(ce_raw)
                else:
                    lc = min(len(ce_raw), MAX_CE_VALUES)
                    ce_s[:lc] = ce_raw[:lc]

                s_valid[bi, s_i] = True
                s_add[bi, s_i] = add_s
                s_pol[bi, s_i] = pol_s
                s_ce[bi, s_i] = ce_s
                s_energy[bi, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)

                sl = slice(p_cur, p_cur + n_take)
                mz[bi, sl] = p_mz
                pmz[bi, sl] = pmz_s
                w[bi, sl] = p_w
                valid[bi, sl] = True
                scan_idx[bi, sl] = s_i
                adduct[bi, sl] = add_s
                polarity[bi, sl] = pol_s
                ce[bi, sl] = ce_s
                p_cur += n_take

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_q = model.encode_spec(
                torch.from_numpy(mz).to(device),
                torch.from_numpy(pmz).to(device),
                torch.from_numpy(w).to(device),
                torch.from_numpy(valid).to(device),
                torch.from_numpy(scan_idx).to(device),
                torch.from_numpy(adduct).to(device),
                torch.from_numpy(polarity).to(device),
                torch.from_numpy(ce).to(device),
                torch.from_numpy(s_valid).to(device),
                torch.from_numpy(s_add).to(device),
                torch.from_numpy(s_pol).to(device),
                torch.from_numpy(s_ce).to(device),
                torch.from_numpy(s_energy).to(device),
            )
        outs.append(z_q.float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_queries_from_spectrum_store(
    model: SpecUniStage1BiEncoder,
    qids: list[int],
    q_to_sids: dict[int, list[int]],
    store_dir: Path,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> torch.Tensor:
    """Encode multi-scan query bags from a `SpectrumStore` dir (e.g. H1 `frozen/data/test/spectra_store`)."""
    st = SpectrumStore(store_dir)
    meta = pl.read_parquet(store_dir / "meta.parquet")
    sp_pmz = meta["precursor_mz"].to_numpy().astype(np.float64)
    # Map store adducts -> corpus adduct vocabulary!
    corpus_adds = (ROOT / "data/corpus/spectra_store/adducts.txt").read_text().splitlines()
    corpus_add_map = {nm: i for i, nm in enumerate(corpus_adds)}
    local_adds = list(st.adducts.names)
    add_remap = np.array([corpus_add_map.get(nm, 0) for nm in local_adds], dtype=np.int64)
    local_add_id = meta["adduct_id"].to_numpy().astype(np.int64)
    sp_add = np.where((local_add_id >= 0) & (local_add_id < len(add_remap)), add_remap[np.clip(local_add_id, 0, len(add_remap) - 1)], 0)
    add_chg = np.asarray(st.adducts.charge, dtype=np.int8)
    sp_chg = np.where((local_add_id >= 0) & (local_add_id < len(add_chg)), add_chg[np.clip(local_add_id, 0, len(add_chg) - 1)], 0)
    sp_ce = np.asarray(st.ce, dtype=np.float32)

    P, S = model.cfg.p_max, model.cfg.s_max
    outs = []
    for a0 in range(0, len(qids), batch_size):
        chunk = qids[a0 : a0 + batch_size]
        B = len(chunk)
        mz = np.zeros((B, P), dtype=np.float64)
        pmz = np.zeros((B, P), dtype=np.float32)
        w = np.zeros((B, P), dtype=np.float32)
        valid = np.zeros((B, P), dtype=np.bool_)
        scan_idx = np.zeros((B, P), dtype=np.int64)
        adduct = np.zeros((B, P), dtype=np.int64)
        polarity = np.zeros((B, P), dtype=np.int64)
        ce = np.full((B, P, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_valid = np.zeros((B, S), dtype=np.bool_)
        s_add = np.zeros((B, S), dtype=np.int64)
        s_pol = np.zeros((B, S), dtype=np.int64)
        s_ce = np.full((B, S, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_energy = np.zeros((B, S, 4), dtype=np.float32)

        for bi, qid in enumerate(chunk):
            sids = list(q_to_sids.get(int(qid), ()))
            if len(sids) > S:
                pick = np.linspace(0, len(sids) - 1, S).round().astype(np.int64)
                sids = [sids[int(k)] for k in pick]
            n_sc = len(sids)
            p_cur = 0
            for s_i, sid in enumerate(sids):
                lo, hi = int(st.peak_off[sid]), int(st.peak_off[sid + 1])
                if hi <= lo:
                    continue
                p_mz = np.asarray(st.mz[lo:hi], dtype=np.float64)
                p_int = np.maximum(np.asarray(st.intensity[lo:hi], dtype=np.float32), 0.0)
                p_w = np.sqrt(p_int)
                if float(p_w.sum()) <= 0:
                    continue
                rem_scans = max(1, n_sc - s_i)
                quota_i = (P - p_cur) // rem_scans if s_i < n_sc - 1 else (P - p_cur)
                take = min(len(p_w), quota_i)
                if len(p_w) > take:
                    sel = np.argpartition(p_w, -take)[-take:]
                    sel.sort()
                    p_mz, p_w = p_mz[sel], p_w[sel]
                n_take = len(p_w)
                if n_take == 0 or p_cur + n_take > P:
                    continue
                p_w = p_w / max(float(p_w.sum()), 1e-8)
                pmz_s = float(sp_pmz[sid])
                add_s = int(sp_add[sid])
                chg_s = int(sp_chg[sid])
                pol_s = 1 if chg_s > 0 else (0 if chg_s < 0 else 2)
                ce_s = np.full(MAX_CE_VALUES, np.nan, dtype=np.float32)
                ce_raw = sp_ce[sid]
                if np.ndim(ce_raw) == 0:
                    ce_s[0] = float(ce_raw)
                else:
                    lc = min(len(ce_raw), MAX_CE_VALUES)
                    ce_s[:lc] = ce_raw[:lc]

                s_valid[bi, s_i] = True
                s_add[bi, s_i] = add_s
                s_pol[bi, s_i] = pol_s
                s_ce[bi, s_i] = ce_s
                s_energy[bi, s_i] = _scan_energy_features(p_mz, p_w, pmz_s)

                sl = slice(p_cur, p_cur + n_take)
                mz[bi, sl] = p_mz
                pmz[bi, sl] = pmz_s
                w[bi, sl] = p_w
                valid[bi, sl] = True
                scan_idx[bi, sl] = s_i
                adduct[bi, sl] = add_s
                polarity[bi, sl] = pol_s
                ce[bi, sl] = ce_s
                p_cur += n_take

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_q = model.encode_spec(
                torch.from_numpy(mz).to(device),
                torch.from_numpy(pmz).to(device),
                torch.from_numpy(w).to(device),
                torch.from_numpy(valid).to(device),
                torch.from_numpy(scan_idx).to(device),
                torch.from_numpy(adduct).to(device),
                torch.from_numpy(polarity).to(device),
                torch.from_numpy(ce).to(device),
                torch.from_numpy(s_valid).to(device),
                torch.from_numpy(s_add).to(device),
                torch.from_numpy(s_pol).to(device),
                torch.from_numpy(s_ce).to(device),
                torch.from_numpy(s_energy).to(device),
            )
        outs.append(z_q.float())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_molecules_graph_store(
    model: SpecUniStage1BiEncoder,
    graph_fn,
    graphs: GraphStore,
    graph_rows: np.ndarray,
    device: torch.device,
    *,
    chunk_mols: int = 3072,
    graph_rows_cap: int = 1024,
    graph_row_len: int = 136,
) -> tuple[torch.Tensor, float]:
    """Encode arbitrary `graph_rows` from a `GraphStore` -> `(N, d_embed)` float16 on device."""
    N = len(graph_rows)
    z_out = torch.empty((N, model.cfg.d_embed), dtype=torch.float16, device=device)
    mols_cap = chunk_mols + 1
    fields = graph_fields(graph_rows_cap, graph_row_len, mols_cap, tower_tokens=2)
    buf = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in fields.items()}
    gpu_s = 0.0

    # Sort indices for sequential GraphStore reads, then scatter back
    i = 0
    while i < N:
        take = min(chunk_mols, N - i)
        sub = graph_rows[i : i + take].astype(np.int64, copy=False)
        reset_graphs(buf, dummy=mols_cap - 1)
        slots = np.arange(take, dtype=np.int64)
        fitted = pack_graphs(graphs, sub, slots, buf, pack_first_fit)
        # If any molecule overflowed graph_rows_cap (very large molecules), shrink chunk and retry
        if not fitted.all() and take > 256:
            take = max(256, int(fitted.sum()))
            sub = graph_rows[i : i + take].astype(np.int64, copy=False)
            reset_graphs(buf, dummy=mols_cap - 1)
            slots = np.arange(take, dtype=np.int64)
            pack_graphs(graphs, sub, slots, buf, pack_first_fit)

        g_feat = torch.from_numpy(buf["g_feat"]).to(device, non_blocking=True)
        g_kind = torch.from_numpy(buf["g_kind"]).to(device, non_blocking=True)
        g_mol = torch.from_numpy(buf["g_mol"]).to(device, non_blocking=True)
        g_bond_pos = torch.from_numpy(buf["g_bond_pos"]).to(device, non_blocking=True)
        g_bond = torch.from_numpy(buf["g_bond"]).to(device, non_blocking=True)
        g_mol_tok = torch.from_numpy(buf["g_mol_tok"]).to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.monotonic()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_m = model.encode_mol(g_feat, g_kind, g_mol, g_bond_pos, g_bond, g_mol_tok, take, graph_fn=graph_fn)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_s += time.monotonic() - t0
        z_out[i : i + take] = z_m.to(torch.float16)
        i += take
    return z_out, gpu_s


@torch.no_grad()
def encode_molecules_from_packed_molstore(
    model: SpecUniStage1BiEncoder,
    graph_fn,
    packed_dir: Path,
    uniq_rows: np.ndarray,
    device: torch.device,
    *,
    chunk_mols: int = 2048,
    graph_rows_cap: int = 768,
    graph_row_len: int = 136,
) -> torch.Tensor:
    """Encode molecules from a `PackedStore` (NP500 / H1-K128 `packed/` dir) with ZERO RDKit and ZERO CountFP."""
    atom_off = np.load(packed_dir / "atom_off.npy", mmap_mode="r")
    atom_feat = np.load(packed_dir / "atom_feat.npy", mmap_mode="r")
    bond_off = np.load(packed_dir / "bond_off.npy", mmap_mode="r")
    bonds = np.load(packed_dir / "bonds.npy", mmap_mode="r")
    bond_feat = np.load(packed_dir / "bond_feat.npy", mmap_mode="r")

    N = len(uniq_rows)
    z_out = torch.empty((N, model.cfg.d_embed), dtype=torch.float32, device=device)
    mols_cap = chunk_mols + 1
    fields = graph_fields(graph_rows_cap, graph_row_len, mols_cap, tower_tokens=2)
    buf = {k: np.zeros(shape, dtype=dtype) for k, (dtype, shape) in fields.items()}

    i = 0
    while i < N:
        take = min(chunk_mols, N - i)
        sub = uniq_rows[i : i + take]
        atoms = (atom_off[sub + 1] - atom_off[sub]).astype(np.int64)
        sizes = 1 + np.minimum(atoms, graph_row_len - 1)
        row_p, start_p = pack_first_fit(sizes, graph_row_len, graph_rows_cap)
        if (row_p < 0).any() and take > 128:
            take = max(128, int((row_p >= 0).sum()))
            sub = uniq_rows[i : i + take]
            atoms = (atom_off[sub + 1] - atom_off[sub]).astype(np.int64)
            sizes = 1 + np.minimum(atoms, graph_row_len - 1)
            row_p, start_p = pack_first_fit(sizes, graph_row_len, graph_rows_cap)

        reset_graphs(buf, dummy=mols_cap - 1)
        max_b_row = buf["g_bond"].shape[1]
        row_b_cur = np.zeros(graph_rows_cap, dtype=np.int64)
        for m_i, r_id in enumerate(sub.tolist()):
            rp = int(row_p[m_i])
            if rp < 0:
                continue
            off = int(start_p[m_i])
            a0, a1 = int(atom_off[r_id]), int(atom_off[r_id + 1])
            na = min(a1 - a0, graph_row_len - 1)
            base = rp * graph_row_len + off
            buf["g_kind"][base] = 1
            buf["g_mol"][base] = m_i
            buf["g_mol_tok"][m_i] = base
            if na > 0:
                buf["g_feat"][base + 1 : base + 1 + na] = atom_feat[a0 : a0 + na]
                buf["g_kind"][base + 1 : base + 1 + na] = 2
                buf["g_mol"][base + 1 : base + 1 + na] = m_i
                b0, b1 = int(bond_off[r_id]), int(bond_off[r_id + 1])
                if b1 > b0:
                    uv = np.asarray(bonds[b0:b1], dtype=np.int64)
                    bt = np.clip(np.asarray(bond_feat[b0:b1, 0], dtype=np.uint8), 1, 4)
                    ok = (uv[:, 0] < na) & (uv[:, 1] < na)
                    uv_ok = uv[ok]
                    bt_ok = bt[ok]
                    nb = min(len(bt_ok), max_b_row - int(row_b_cur[rp]))
                    if nb > 0:
                        bc = int(row_b_cur[rp])
                        buf["g_bond_pos"][rp, bc : bc + nb, 0] = off + 1 + uv_ok[:nb, 0]
                        buf["g_bond_pos"][rp, bc : bc + nb, 1] = off + 1 + uv_ok[:nb, 1]
                        buf["g_bond"][rp, bc : bc + nb] = bt_ok[:nb]
                        row_b_cur[rp] += nb

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_m = model.encode_mol(
                torch.from_numpy(buf["g_feat"]).to(device, non_blocking=True),
                torch.from_numpy(buf["g_kind"]).to(device, non_blocking=True),
                torch.from_numpy(buf["g_mol"]).to(device, non_blocking=True),
                torch.from_numpy(buf["g_bond_pos"]).to(device, non_blocking=True),
                torch.from_numpy(buf["g_bond"]).to(device, non_blocking=True),
                torch.from_numpy(buf["g_mol_tok"]).to(device, non_blocking=True),
                take,
                graph_fn=graph_fn,
            )
        z_out[i : i + take] = z_m.float()
        i += take
    return z_out


def eval_np500_swapguard_and_full(model: SpecUniStage1BiEncoder, graph_fn, device: torch.device) -> dict:
    """Evaluate NP500 SwapGuard (`table` vs `table_perm` kin2 top-64) AND Full NP500 (`815k` DB rows R@128/R@500)."""
    res: dict = {}
    arch = ROOT / "data/tmp/verifier_20261122/np500"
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
        z_q = encode_queries_from_packed_spectra(model, qids, q_to_sids, tdir / "spectra", device)
        q2i = {int(q): i for i, q in enumerate(qids)}

        # For table_perm we only need kin2 top-64; for table we score FULL 815k DB table!
        if name == "table_perm":
            sub = tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="inner")
            sub = sub.with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk")).filter(pl.col("_prk") <= 64)
            eval_df = sub
        else:
            eval_df = tdf.join(prop.select(*jcols, pl.col(sc_col).alias("_prop")), on=jcols, how="left")

        uniq_rows = eval_df["row"].unique().sort().to_numpy().astype(np.int64)
        r2m = {int(r): i for i, r in enumerate(uniq_rows.tolist())}
        z_m = encode_molecules_from_packed_molstore(model, graph_fn, tdir / "packed", uniq_rows, device)

        qi = torch.tensor([q2i[int(q)] for q in eval_df["qid"].to_list()], device=device, dtype=torch.long)
        mi = torch.tensor([r2m[int(r)] for r in eval_df["row"].to_list()], device=device, dtype=torch.long)
        scores = (z_q[qi] * z_m[mi]).sum(dim=-1).cpu().numpy() * tau
        eval_df = eval_df.with_columns(pl.Series("s1_score", scores))

        if name == "table":
            # Full NP500 R@128, R@500, MRR@25 (standalone + blended with kin2)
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
                rks_s1.append(m1["rk"])
                rrs_s1.append(m1["rr25"])
                rks_kin.append(mk["rk"])
                rrs_kin.append(mk["rr25"])
                rks_b50.append(mb["rk"])
                rrs_b50.append(mb["rr25"])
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
            # Slice kin2 top-64 for SwapGuard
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


def eval_h1_k128_and_wide(model: SpecUniStage1BiEncoder, graph_fn, device: torch.device) -> dict:
    """Evaluate H1 Orbitrap (0%-CE): both H1-K128 MRR@25 AND H1 Full Wide Pool (2.69M rows, R@128/R@500 + miss rescues)."""
    res: dict = {}
    tau = float(model.tau().item())

    # 1. H1-K128 (0%-CE, 154 primary bags — direct comparison vs Stage1-BiEnc-v1)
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
    z_q = encode_queries_from_packed_spectra(model, b_ids, b_to_sids, h1_in / "read-table/spectra", device)
    b2i = {int(b): i for i, b in enumerate(b_ids)}
    uniq_r = h1_c["row"].unique().sort().to_numpy().astype(np.int64)
    r2m = {int(r): i for i, r in enumerate(uniq_r.tolist())}
    z_m = encode_molecules_from_packed_molstore(model, graph_fn, h1_in / "read-table/packed", uniq_r, device)
    bi = torch.tensor([b2i[int(b)] for b in h1_c["bag_id"].to_list()], device=device, dtype=torch.long)
    mi = torch.tensor([r2m[int(r)] for r in h1_c["row"].to_list()], device=device, dtype=torch.long)
    h1_sc = h1_c.with_columns(pl.Series("s1_score", (z_q[bi] * z_m[mi]).sum(dim=-1).cpu().numpy() * tau))
    res["h1_k128_all"] = round(_mrr25_denom(h1_sc, "bag_id", "is_true", "s1_score", h1_lbl_b.height), 5)
    heavy_b = h1_lbl_b.filter(pl.col("mass") >= 550)
    res["h1_k128_heavy"] = round(
        _mrr25_denom(h1_sc.filter(pl.col("bag_id").is_in(heavy_b["bag_id"].implode())), "bag_id", "is_true", "s1_score", heavy_b.height),
        5,
    )

    # 2. H1 Full Wide Pool (2.69M rows in base-answers.parquet, 0%-CE Orbitrap, checking 8/9 K500 & 13/15 K128 misses!)
    h1_q = pl.read_parquet(H1_WIDE / "queries.parquet")
    h1_paired = pl.read_parquet(H1_WIDE / "paired/paired-rr.parquet")
    h1_ans = pl.read_parquet(H1_WIDE / "scores/base-answers.parquet")
    h1_gc = graph_cache(H1_WIDE / "frozen/data/cache")
    h1_graphs = GraphStore.cached(h1_gc)

    qids = h1_q["qid"].to_list()
    q_to_sids = {int(r[0]): [int(s) for s in r[1]] for r in h1_q.select("qid", "spectra").iter_rows()}
    z_qh = encode_queries_from_spectrum_store(model, qids, q_to_sids, H1_WIDE / "frozen/data/test/spectra_store", device)
    q2i_h = {int(q): i for i, q in enumerate(qids)}

    uniq_s = h1_ans["smiles"].unique()
    smi_map = h1_gc.found(uniq_s).rename({"row": "g_row"})
    p_ik = h1_paired.with_columns(pl.col("truth_key").str.slice(0, 14).alias("t_ik14")).select("qid", "t_ik14")
    h1_df = (
        h1_ans.join(smi_map, on="smiles", how="inner")
        .join(p_ik, on="qid", how="inner")
        .with_columns((pl.col("ik14") == pl.col("t_ik14")).alias("is_true"))
        .drop("smiles", "t_ik14")
        .sort("qid")
    )

    # Encode all unique H1 wide-pool molecules in blocks
    uniq_g, inv_g = np.unique(h1_df["g_row"].to_numpy().astype(np.int64), return_inverse=True)
    z_mh, h1_gpu_s = encode_molecules_graph_store(model, graph_fn, h1_graphs, uniq_g, device)
    print(f"[H1 wide] Encoded {len(uniq_g):,} unique mols in {h1_gpu_s:.1f}s ({len(uniq_g)/max(h1_gpu_s,1e-6):,.0f} mols/s)", flush=True)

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
        s1_sc = (z_mh[m_idx].float() @ z_qh[q2i_h[qid]]).cpu().numpy() * tau
        # base-answers.parquet stores negative rank (-1, -2, ...); convert to smooth log-rank & RRF!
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
    model: SpecUniStage1BiEncoder, graph_fn, device: torch.device, out_dir: Path, *, block_queries: int = 32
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
    add_vocab = (ROOT / "data/corpus/spectra_store/adducts.txt").read_text().splitlines()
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
    del inv_df, rk_df

    gc = graph_cache()
    uniq_s = cands["smiles"].unique()
    smi_map = gc.found(uniq_s).rename({"row": "g_row"})
    cands = cands.join(smi_map, on="smiles", how="left").drop("smiles").sort("qid")
    del uniq_s, smi_map
    assert cands["g_row"].null_count() == 0

    q_pack = pl.read_parquet(W1_PACKED / "queries.parquet")
    q_to_sids = {int(q): [int(s) for s in sp] for q, sp in q_pack.iter_rows()}
    z_spec = encode_queries_from_packed_spectra(model, qids, q_to_sids, W1_PACKED / "spectra", device)
    graphs_store = GraphStore.cached(gc)

    q_arr = cands["qid"].to_numpy()
    q_begins = np.flatnonzero(np.r_[True, np.diff(q_arr) != 0])
    q_ends = np.r_[q_begins[1:], len(q_arr)]
    qid_to_span = {int(q_arr[b]): (int(b), int(e)) for b, e in zip(q_begins, q_ends, strict=True)}

    g_col = cands["g_row"].to_numpy().astype(np.int64)
    is_true_col = cands["is_true"].to_numpy()
    ik14_col = cands["ik14"].to_numpy()
    form_col = cands["formula"].to_numpy()
    inv_max_col = cands["inv_max"].to_numpy()
    joint_max_col = cands["joint_max"].to_numpy()
    s1_nn_col = cands["rank_score_non_np"].to_numpy()

    per_q_records = []
    tot_uniq_mols = 0
    tot_gpu_s = 0.0

    for b0 in range(0, len(qids), block_queries):
        blk_qids = qids[b0 : b0 + block_queries]
        spans = [qid_to_span[int(q)] for q in blk_qids]
        blk_g = np.concatenate([g_col[lo:hi] for lo, hi in spans])
        uniq_g, inv_idx = np.unique(blk_g, return_inverse=True)
        tot_uniq_mols += len(uniq_g)

        z_m, gpu_s = encode_molecules_graph_store(model, graph_fn, graphs_store, uniq_g, device)
        tot_gpu_s += gpu_s

        off = 0
        for local_qi, qid in enumerate(blk_qids):
            lo, hi = spans[local_qi]
            nq = hi - lo
            m_idx = torch.from_numpy(inv_idx[off : off + nq]).to(device, dtype=torch.long)
            off += nq

            s1_sc = (z_m[m_idx].float() @ z_spec[b0 + local_qi]).cpu().numpy() * tau
            it = is_true_col[lo:hi]
            ik = ik14_col[lo:hi]
            fm = form_col[lo:hi]
            im = inv_max_col[lo:hi]
            jm = joint_max_col[lo:hi]
            snn = s1_nn_col[lo:hi]

            z_s1, z_im, z_jm, z_snn = zscore(s1_sc), zscore(im), zscore(jm), zscore(snn)
            scorers = {
                "inv_max": im,
                "joint_max": jm,
                "s1_non_np": snn,
                "specuni_s1": s1_sc,
                "inv_plus_s1_50": z_im + 0.5 * z_s1,
                "joint_plus_s1_50": z_jm + 0.5 * z_s1,
                "s1nn_plus_s1_50": z_snn + 0.5 * z_s1,
            }
            rec: dict[str, float | int] = {"qid": int(qid), "n_cands": int(nq)}
            for sname, svals in scorers.items():
                m = eval_single_query(svals, it, ik, fm)
                rec[f"{sname}_rk"] = m["rk"]
                rec[f"{sname}_rr25"] = m["rr25"]
                if sname == "specuni_s1":
                    rec["specuni_s1_sf_rk"] = m["sf_rk"]
                    rec["specuni_s1_above_diff"] = m["n_above_diff"]
            per_q_records.append(rec)

        del z_m
        if (b0 // block_queries) % 8 == 0 or (b0 + block_queries) >= len(qids):
            done_q = min(b0 + block_queries, len(qids))
            print(
                f"[W1 {time.monotonic()-t0:5.1f}s] {done_q:3d}/{len(qids)}q | "
                f"uniq={tot_uniq_mols:,} | gpu={tot_gpu_s:.1f}s ({tot_uniq_mols/max(tot_gpu_s,1e-6):,.0f} mols/s)",
                flush=True,
            )

    pq_df = pl.DataFrame(per_q_records).join(q_meta, on="qid", how="left")
    pq_df.write_parquet(out_dir / "w1_per_query.parquet")

    slices = {
        "all_in_db": pl.lit(True),
        "zexp": pl.col("is_zexp"),
        "pub_low_pop_le5": (pl.col("pool") == "pub") & (pl.col("truth_lit") <= 5),
        "pool_np": pl.col("pool") == "np",
        "mass_ge550": pl.col("mass") >= 550.0,
        "add_M+Na": pl.col("adduct") == "[M+Na]+",
        "inv_max_miss52": pl.col("inv_max_rk") > 128,
    }
    scorer_names = ["inv_max", "joint_max", "s1_non_np", "specuni_s1", "inv_plus_s1_50", "joint_plus_s1_50", "s1nn_plus_s1_50"]
    out: dict = {
        "timing": {
            "wall_s": round(time.monotonic() - t0, 2),
            "gpu_s": round(tot_gpu_s, 2),
            "uniq_mols": int(tot_uniq_mols),
            "mols_per_s_5090": round(tot_uniq_mols / max(tot_gpu_s, 1e-6), 1),
        },
        "slices": {},
    }
    for sname, cond in slices.items():
        sub = pq_df.filter(cond)
        if sub.height == 0:
            continue
        sd: dict = {"n": int(sub.height), "scorers": {}}
        for sc in scorer_names:
            rks = sub[f"{sc}_rk"].to_numpy()
            rrs = sub[f"{sc}_rr25"].to_numpy()
            sd["scorers"][sc] = {
                "r128": round(float((rks <= 128).mean()), 5),
                "r500": round(float((rks <= 500).mean()), 5),
                "miss128": int((rks > 128).sum()),
                "miss500": int((rks > 500).sum()),
                "mrr25": round(float(rrs.mean()), 5),
            }
        out["slices"][sname] = sd
    return out


def run_eval(ckpt_path: Path, out_dir: Path, device: torch.device) -> dict:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_stage1(ckpt_path, device)
    graph_fn = torch.compile(model.encode_mol_graph, mode="default", fullgraph=True) if device.type == "cuda" else model.encode_mol_graph
    tau = float(model.tau().item())
    print(f"[eval] Loaded {ckpt_path} (tau={tau:.2f}) on {device}", flush=True)

    np500_res = eval_np500_swapguard_and_full(model, graph_fn, device)
    print(f"[{time.monotonic()-t0:5.1f}s] NP500 + SwapGuard: {json.dumps(np500_res, indent=2)}", flush=True)

    h1_res = eval_h1_k128_and_wide(model, graph_fn, device)
    print(f"[{time.monotonic()-t0:5.1f}s] H1 (0%-CE): {json.dumps(h1_res, indent=2)}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    w1_res = eval_w1_full_db(model, graph_fn, device, out_dir)
    report = {
        "ckpt": str(ckpt_path),
        "tau": round(tau, 3),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "np500": np500_res,
        "h1": h1_res,
        "w1": w1_res,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[eval] COMPLETE in {report['total_wall_s']}s -> {out_dir / 'eval_report.json'}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate SpecUni-Stage1 on H1, NP500 (+SwapGuard), and W1")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/tmp/specuni_stage1_20261130/eval")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_eval(args.ckpt, args.out_dir, dev)


if __name__ == "__main__":
    main()
