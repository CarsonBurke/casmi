from __future__ import annotations

import contextlib
import json
import math
import mmap
import multiprocessing as mp
import os
import queue
import traceback
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit, prange
from torch import nn

from casmi.core.cache import locked, random_access, release_random
from casmi.core.chem import PROTON
from casmi.nn import batchbuf
from casmi.pipeline.crossfit import ROOT, folds

from .model import NOMINAL, PEAK_OUT, BagConfig, BagEncoder
from .spectra import (
    CROSS_PEAKS,
    KIND_BAG,
    KIND_PEAK,
    KIND_SCAN,
    MAX_SCANS,
    MIN_SCAN_PEAKS,
    PEAKS,
    UnitShape,
    _iso_raw,
)

LSH_BAGS_SCHEMA = "gems_lsh_bags_v1"
FOLD_EXCLUDE_SCHEMA = "gems_fold_exclude_v2"
CHECKPOINT_SCHEMA = "gems_bag_pretrain_v1"
LSH_PMZ_TOL = 0.02
EXCLUDE_PMZ_TOL = 0.02
EXCLUDE_PEAK_TOL = 0.015
PREC_EXCLUSION_TOL = 0.5
N_EXCL_PEAKS = 3
ISO_ABOVE_PREC = 2.5
PEAK_ABOVE_PREC = 2.0
MH_ADDUCT_IDX = 6
N_ADDUCTS = 22
ADDUCT_DROPOUT = 0.25
DEFAULT_MASK_RATE = 0.30
F16_LUT = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)


def default_gems_pack_dir() -> Path:
    env = os.environ.get("CASMI_GEMS_PACK")
    if env:
        return Path(env)
    local = ROOT / "data/cache/gems_ssl_pack_v1"
    if local.is_dir():
        return local
    git_marker = ROOT / ".git"
    if git_marker.is_file():
        line = git_marker.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gd = Path(line.split(":", 1)[1].strip())
            gd = (ROOT / gd).resolve() if not gd.is_absolute() else gd.resolve()
            if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                main_pack = gd.parent.parent.parent / "data/cache/gems_ssl_pack_v1"
                if main_pack.is_dir():
                    return main_pack
    return local


def gems_bag_config(dropout: float = 0.1) -> BagConfig:
    return BagConfig(
        d_model=512,
        n_layers=10,
        n_heads=8,
        ffn_mult=4,
        dropout=dropout,
        attn_dropout=0.0,
        use_ret=False,
        bits=False,
        formula=False,
        cross_layers=0,
        graph_d=16,
        graph_layers=1,
        graph_heads=2,
        mol_hidden=8,
        mz_rope=True,
        attn_gate=True,
        v0_res=True,
        raw_iso=True,
        pretrain=True,
    )


@dataclass
class GemsBatchShape:
    units: UnitShape

    def fields(self) -> dict:
        return self.units.fields()

    def layout(self):
        return batchbuf.layout(self.fields())

    def views(self, buf):
        return batchbuf.views(buf, self.layout()[0])

    def empty(self) -> np.ndarray:
        return np.zeros(self.layout()[1], np.uint8)


@dataclass
class GemsPretrainConfig:
    held: int = 0
    rows: int = 64
    row_len: int = 1024
    units: int = 1536
    cross_peaks: int = CROSS_PEAKS
    steps: int = 6000
    lr: float = 6e-4
    muon_lr: float = 6e-3
    weight_decay: float = 0.05
    muon_wd: float = 0.05
    optimizer: str = "normuon"
    warmup_steps: int = 300
    min_lr_frac: float = 0.05
    ema_steps: int = 300
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    mask_rate: float = DEFAULT_MASK_RATE
    bag_loss_weight: float = 0.25
    multi_frac: float = 0.50
    total_peaks: int = 384
    adduct_drop: float = ADDUCT_DROPOUT
    workers: int = 4
    release_every: int = 64
    seed: int = 0
    minutes: float = 0.0
    save_every: int = 1000
    log_every: int = 50
    schedule: str = "cosine"

    def shape(self) -> GemsBatchShape:
        return GemsBatchShape(UnitShape(self.units, self.rows, self.row_len, cross_peaks=self.cross_peaks))

    def bag_config(self) -> BagConfig:
        return gems_bag_config(dropout=self.dropout)

    def record(self) -> dict:
        return asdict(self)


class GemsPretrainModel(nn.Module):
    def __init__(self, cfg: BagConfig, bag_loss: bool = True):
        super().__init__()
        self.cfg = cfg
        self.spec = BagEncoder(cfg)
        self.peak_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, PEAK_OUT),
        )
        self.bag_mz_head = nn.Linear(cfg.d_model, NOMINAL) if bag_loss else None
        self.bag_nl_head = nn.Linear(cfg.d_model, NOMINAL) if bag_loss else None


def gems_hidden_matrices(model: GemsPretrainModel) -> list[torch.nn.Parameter]:
    exclude: set[int] = {
        id(model.spec.peak_in[0].weight),
        id(model.spec.scan_in[0].weight),
        id(model.spec.bag_in[0].weight),
        id(model.peak_head[-1].weight),
    }
    if model.bag_mz_head is not None:
        exclude.add(id(model.bag_mz_head.weight))
    if model.bag_nl_head is not None:
        exclude.add(id(model.bag_nl_head.weight))
    for layer in model.spec.layers:
        if getattr(layer, "attn_gate", None) is not None:
            exclude.add(id(layer.attn_gate.weight))
    return [
        p
        for m in model.modules()
        if isinstance(m, nn.Linear)
        for p in (m.weight,)
        if p.ndim == 2 and min(p.shape) >= 16 and p.requires_grad and id(p) not in exclude
    ]


def gems_pretrain_objective(
    model: GemsPretrainModel,
    v: dict[str, torch.Tensor],
    mask_rate: float = DEFAULT_MASK_RATE,
    bag_loss_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    kind = v["tok_kind"]
    salt = torch.randint(1, 1 << 30, (1,), device=kind.device, dtype=torch.int64)
    phase = torch.rand((1,), device=kind.device, dtype=torch.float32)
    key = (v["tok_unit"].long() * 1_000_003 + (v["tok_mz"] * 10.0 + phase).floor().long()) * 2 + 1
    draw = ((key * (salt * 2 + 1) * -7046029254386353131) >> 40) & ((1 << 20) - 1)
    masked = (draw < int(mask_rate * (1 << 20))) & (kind == KIND_PEAK)
    x = model.spec(v, masked)
    out = model.peak_head(x).float()
    mz = v["tok_mz"]
    inten = v["tok_int"]
    nominal = mz.round()
    nom_idx = nominal.long().clamp(0, NOMINAL - 1)
    l_nom_tok = F.cross_entropy(out[:, :NOMINAL], nom_idx, reduction="none")
    l_def_tok = (out[:, NOMINAL] - 10.0 * (mz - nominal)).square()
    l_int_tok = (out[:, NOMINAL + 1] - torch.log(inten.clamp(min=1e-4)) / 4.0).square()
    w = masked.float()
    n = w.sum().clamp(min=1.0)
    l_nom = (l_nom_tok * w).sum() / n
    l_def = (l_def_tok * w).sum() / n
    l_int = (l_int_tok * w).sum() / n
    acc = ((out[:, :NOMINAL].argmax(-1) == nom_idx).float() * w).sum() / n
    loss = l_nom + l_def + l_int
    l_bag = torch.zeros_like(l_nom)
    if bag_loss_weight > 0.0 and model.bag_mz_head is not None and model.bag_nl_head is not None:
        u_tok = v["u_tok"].long()
        U = u_tok.shape[0]
        h_bag = x[u_tok]
        u_idx = v["tok_unit"].long().clamp(0, U - 1)
        mz_logp = F.log_softmax(model.bag_mz_head(h_bag).float(), dim=-1)
        l_bag_mz = (-mz_logp[u_idx, nom_idx] * w).sum() / n
        own = v["tok_scan"].long().clamp(min=0)
        nl = v["sc_prec"][own] - mz
        nl_idx = nl.round().long().clamp(0, NOMINAL - 1)
        w_nl = (masked & (nl >= 0.5)).float()
        n_nl = w_nl.sum().clamp(min=1.0)
        nl_logp = F.log_softmax(model.bag_nl_head(h_bag).float(), dim=-1)
        l_bag_nl = (-nl_logp[u_idx, nl_idx] * w_nl).sum() / n_nl
        l_bag = 0.5 * (l_bag_mz + l_bag_nl)
        loss = loss + bag_loss_weight * l_bag
    return loss, torch.stack([l_nom, l_def, l_int, l_bag, acc, n]).detach()


@njit(cache=True, nogil=True)
def _rng_next(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    return x, x * np.uint64(2685821657736338717)


@njit(cache=True, nogil=True)
def _rng_int(state: np.uint64, bound: np.int64) -> tuple[np.uint64, np.int64]:
    state, r = _rng_next(state)
    return state, np.int64(((r >> np.uint64(32)) * np.uint64(bound)) >> np.uint64(32))


@njit(cache=True, nogil=True)
def _rng_f64(state: np.uint64) -> tuple[np.uint64, float]:
    state, r = _rng_next(state)
    return state, float(r >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True)
def _cluster_lsh_pmz(
    lsh: np.ndarray, pmz: np.ndarray, order: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.int64]:
    n = len(order)
    m_off = np.empty(n + 1, np.int32)
    m_rows = np.empty(n, np.int32)
    s_rows = np.empty(n, np.int32)
    nm = 0
    m_pos = 0
    ns = 0
    i = 0
    while i < n:
        h = lsh[order[i]]
        j = i + 1
        while j < n and lsh[order[j]] == h:
            j += 1
        c = j - i
        if c == 1:
            s_rows[ns] = order[i]
            ns += 1
        else:
            p = np.empty(c, np.float32)
            for k in range(c):
                p[k] = pmz[order[i + k]]
            sub = np.argsort(p, kind="mergesort")
            a = 0
            while a < c:
                p0 = p[sub[a]]
                b = a + 1
                while b < c and (p[sub[b]] - p0) <= tol:
                    b += 1
                sz = b - a
                if sz == 1:
                    s_rows[ns] = order[i + sub[a]]
                    ns += 1
                else:
                    m_off[nm] = m_pos
                    for k in range(a, b):
                        m_rows[m_pos] = order[i + sub[k]]
                        m_pos += 1
                    nm += 1
                a = b
        i = j
    total_c = nm + ns
    off = np.empty(total_c + 1, np.int32)
    rows = np.empty(n, np.int32)
    for k in range(nm):
        off[k] = m_off[k]
    for k in range(m_pos):
        rows[k] = m_rows[k]
    for k in range(ns):
        off[nm + k] = m_pos + k
        rows[m_pos + k] = s_rows[k]
    off[total_c] = n
    return off, rows, np.int64(nm)


@njit(cache=True, parallel=True)
def _extract_held_keys(
    mz: np.ndarray, inten: np.ndarray, off: np.ndarray, idx: np.ndarray, pmz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(idx)
    out_p = np.empty(n, np.float32)
    out_k = np.full((n, N_EXCL_PEAKS), -1.0, np.float32)
    for k in prange(n):
        r = idx[k]
        p = float(pmz[r])
        out_p[k] = p
        a = off[r]
        b = off[r + 1]
        best_any_i = -1.0
        best_any_m = -1.0
        w0 = w1 = w2 = -1.0
        m0 = m1 = m2 = -1.0
        lim = p + PEAK_ABOVE_PREC
        for j in range(a, b):
            wj = float(inten[j])
            mj = float(mz[j])
            if mj <= 0.0 or mj > lim or not (wj > 0.0):
                continue
            if wj > best_any_i:
                best_any_i = wj
                best_any_m = mj
            if abs(mj - p) > PREC_EXCLUSION_TOL:
                if wj > w0:
                    w2, m2 = w1, m1
                    w1, m1 = w0, m0
                    w0, m0 = wj, mj
                elif wj > w1:
                    w2, m2 = w1, m1
                    w1, m1 = wj, mj
                elif wj > w2:
                    w2, m2 = wj, mj
        if m0 > 0.0:
            out_k[k, 0] = m0
            out_k[k, 1] = m1
            out_k[k, 2] = m2
        elif best_any_m > 0.0:
            out_k[k, 0] = best_any_m
    return out_p, out_k


@njit(cache=True, parallel=True)
def _match_excluded_rows(
    g_mz: np.ndarray,
    g_inten_u16: np.ndarray,
    g_off: np.ndarray,
    g_pmz: np.ndarray,
    h_pmz: np.ndarray,
    h_top: np.ndarray,
    lut: np.ndarray,
    pmz_tol: float,
    peak_tol: float,
) -> np.ndarray:
    n = len(g_pmz)
    m = len(h_pmz)
    out = np.zeros(n, np.bool_)
    if m == 0:
        return out
    for i in prange(n):
        p = float(g_pmz[i])
        lo_v = p - pmz_tol
        hi_v = p + pmz_tol
        lo = 0
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if h_pmz[mid] < lo_v:
                lo = mid + 1
            else:
                hi = mid
        if lo >= m or h_pmz[lo] > hi_v:
            continue
        a = g_off[i]
        b = g_off[i + 1]
        best_any_i = -1.0
        best_any_m = -1.0
        w0 = w1 = w2 = -1.0
        m0 = m1 = m2 = -1.0
        lim = p + PEAK_ABOVE_PREC
        for j in range(a, b):
            wj = float(lut[g_inten_u16[j]])
            mj = float(g_mz[j])
            if mj <= 0.0 or mj > lim or not (wj > 0.0):
                continue
            if wj > best_any_i:
                best_any_i = wj
                best_any_m = mj
            if abs(mj - p) > PREC_EXCLUSION_TOL:
                if wj > w0:
                    w2, m2 = w1, m1
                    w1, m1 = w0, m0
                    w0, m0 = wj, mj
                elif wj > w1:
                    w2, m2 = w1, m1
                    w1, m1 = wj, mj
                elif wj > w2:
                    w2, m2 = wj, mj
        if m0 <= 0.0:
            m0 = best_any_m
            m1 = -1.0
            m2 = -1.0
        if m0 <= 0.0:
            continue
        k = lo
        hit = False
        while k < m and h_pmz[k] <= hi_v:
            for q in range(N_EXCL_PEAKS):
                hq = float(h_top[k, q])
                if hq <= 0.0:
                    break
                if abs(hq - m0) <= peak_tol:
                    hit = True
                    break
                if m1 > 0.0 and abs(hq - m1) <= peak_tol:
                    hit = True
                    break
                if m2 > 0.0 and abs(hq - m2) <= peak_tol:
                    hit = True
                    break
            if hit:
                out[i] = True
                break
            k += 1
    return out


@njit(cache=True, nogil=True)
def _filter_clusters(
    cluster_off: np.ndarray,
    cluster_rows: np.ndarray,
    n_multi: np.int64,
    excluded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.int64]:
    nc = len(cluster_off) - 1
    out_off = np.empty(nc + 1, np.int32)
    out_rows = np.empty(len(cluster_rows), np.int32)
    kept_c = 0
    kept_multi = 0
    pos = 0
    for c in range(nc):
        a = cluster_off[c]
        b = cluster_off[c + 1]
        drop = False
        for k in range(a, b):
            if excluded[cluster_rows[k]]:
                drop = True
                break
        if drop:
            continue
        out_off[kept_c] = pos
        for k in range(a, b):
            out_rows[pos] = cluster_rows[k]
            pos += 1
        kept_c += 1
        if c < n_multi:
            kept_multi += 1
    out_off[kept_c] = pos
    return out_off[: kept_c + 1], out_rows[:pos], np.int64(kept_multi)


@njit(cache=True, nogil=True)
def _pack_gems_batch(
    mz: np.ndarray,
    inten_u16: np.ndarray,
    offsets: np.ndarray,
    pmz: np.ndarray,
    charge: np.ndarray,
    lut: np.ndarray,
    cluster_off: np.ndarray,
    cluster_rows: np.ndarray,
    n_multi: np.int64,
    n_clusters: np.int64,
    rows: np.int64,
    row_len: np.int64,
    max_units: np.int64,
    multi_frac: float,
    total_peaks: np.int64,
    adduct_drop: float,
    mh_adduct: np.int64,
    unk_adduct: np.int64,
    seed: np.uint64,
    tok_mz: np.ndarray,
    tok_int: np.ndarray,
    tok_kind: np.ndarray,
    tok_unit: np.ndarray,
    tok_scan: np.ndarray,
    sc_prec: np.ndarray,
    sc_adduct: np.ndarray,
    sc_ce: np.ndarray,
    sc_iso: np.ndarray,
    sc_index: np.ndarray,
    sc_tok: np.ndarray,
    sc_valid: np.ndarray,
    u_mass: np.ndarray,
    u_scans: np.ndarray,
    u_tok: np.ndarray,
    u_valid: np.ndarray,
    x_tok: np.ndarray,
    x_len: np.ndarray,
) -> tuple[np.int64, np.int64, np.int64, np.int64]:
    T = rows * row_len
    for i in range(T):
        tok_unit[i] = max_units
        tok_scan[i] = -1 - i - max_units
    n_single = n_clusters - n_multi
    if n_clusters <= 0:
        return np.int64(0), np.int64(0), np.int64(0), np.int64(0)
    state = seed if seed != np.uint64(0) else np.uint64(0x9E3779B97F4A7C15)
    row_fill = np.zeros(rows, np.int64)
    pick_idx = np.empty(MAX_SCANS, np.int64)
    scan_rows = np.empty(MAX_SCANS, np.int64)
    iso_buf_mz = np.empty((MAX_SCANS, 256), np.float32)
    iso_buf_w = np.empty((MAX_SCANS, 256), np.float32)
    iso_cnt = np.empty(MAX_SCANS, np.int64)
    pk_buf_mz = np.empty((MAX_SCANS, PEAKS), np.float32)
    pk_buf_w = np.empty((MAX_SCANS, PEAKS), np.float32)
    pk_cnt = np.empty(MAX_SCANS, np.int64)
    scan_pmz = np.empty(MAX_SCANS, np.float32)
    scan_chg = np.empty(MAX_SCANS, np.int8)
    scan_add = np.empty(MAX_SCANS, np.int16)
    raw_pk_mz = np.empty(256, np.float32)
    raw_pk_w = np.empty(256, np.float32)
    q_cols = x_tok.shape[1]
    u = np.int64(0)
    total_scans = np.int64(0)
    total_pk = np.int64(0)
    tok_used = np.int64(0)
    fails = np.int64(0)
    attempts = np.int64(0)
    max_attempts = max_units * 8 + 64
    while u < max_units and fails < 12 and attempts < max_attempts:
        attempts += 1
        state, draw = _rng_f64(state)
        use_multi = (n_multi > 0) and (n_single <= 0 or draw < multi_frac)
        if use_multi:
            state, cid = _rng_int(state, n_multi)
            ca = np.int64(cluster_off[cid])
            cb = np.int64(cluster_off[cid + 1])
            csz = cb - ca
            k_max = MAX_SCANS if csz >= MAX_SCANS else csz
            if k_max <= 2:
                k = k_max
            else:
                state, dk = _rng_int(state, k_max - 1)
                k = 2 + dk
            if k == csz:
                for s in range(k):
                    scan_rows[s] = np.int64(cluster_rows[ca + s])
            else:
                for s in range(k):
                    bound = csz - k + s + 1
                    state, pick = _rng_int(state, bound)
                    dup = False
                    for prev in range(s):
                        if pick_idx[prev] == pick:
                            dup = True
                            break
                    chosen = bound - 1 if dup else pick
                    pick_idx[s] = chosen
                    scan_rows[s] = np.int64(cluster_rows[ca + chosen])
        else:
            state, sid = _rng_int(state, n_single)
            cid = n_multi + sid
            k = np.int64(1)
            scan_rows[0] = np.int64(cluster_rows[cluster_off[cid]])
        cap = total_peaks // max(k, np.int64(1))
        if cap < MIN_SCAN_PEAKS:
            cap = np.int64(MIN_SCAN_PEAKS)
        if cap > PEAKS:
            cap = np.int64(PEAKS)
        ns = np.int64(0)
        unit_pk = np.int64(0)
        for s in range(k):
            r = scan_rows[s]
            p = float(pmz[r])
            if not (p > 0.0 and math.isfinite(p)):
                continue
            a = offsets[r]
            b = offsets[r + 1]
            iso_lim = p + ISO_ABOVE_PREC
            pk_lim = p + PEAK_ABOVE_PREC
            n_iso = np.int64(0)
            n_pk = np.int64(0)
            max_iso_w = 0.0
            max_pk_w = 0.0
            for idx in range(a, b):
                mj = float(mz[idx])
                wj = float(lut[inten_u16[idx]])
                if not (mj > 0.0 and wj > 0.0 and math.isfinite(mj) and math.isfinite(wj)):
                    continue
                if mj <= iso_lim and n_iso < 256:
                    iso_buf_mz[ns, n_iso] = mj
                    iso_buf_w[ns, n_iso] = wj
                    if wj > max_iso_w:
                        max_iso_w = wj
                    n_iso += 1
                if mj <= pk_lim and n_pk < 256:
                    raw_pk_mz[n_pk] = mj
                    raw_pk_w[n_pk] = wj
                    if wj > max_pk_w:
                        max_pk_w = wj
                    n_pk += 1
            if n_pk == 0 or max_pk_w <= 0.0:
                continue
            inv_iso = 1.0 / max_iso_w if max_iso_w > 0.0 else 1.0
            for j in range(n_iso):
                iso_buf_w[ns, j] *= inv_iso
            inv_pk = 1.0 / max_pk_w
            for j in range(n_pk):
                raw_pk_w[j] *= inv_pk
            if n_pk > cap:
                ord_w = np.argsort(-raw_pk_w[:n_pk], kind="mergesort")
                sel_mz = np.empty(cap, np.float32)
                sel_w = np.empty(cap, np.float32)
                for j in range(cap):
                    q = ord_w[j]
                    sel_mz[j] = raw_pk_mz[q]
                    sel_w[j] = raw_pk_w[q]
                ord_m = np.argsort(sel_mz, kind="mergesort")
                for j in range(cap):
                    q = ord_m[j]
                    pk_buf_mz[ns, j] = sel_mz[q]
                    pk_buf_w[ns, j] = sel_w[q]
                kept = cap
            else:
                sorted_ok = True
                for j in range(1, n_pk):
                    if raw_pk_mz[j] < raw_pk_mz[j - 1]:
                        sorted_ok = False
                        break
                if sorted_ok:
                    for j in range(n_pk):
                        pk_buf_mz[ns, j] = raw_pk_mz[j]
                        pk_buf_w[ns, j] = raw_pk_w[j]
                else:
                    ord_m = np.argsort(raw_pk_mz[:n_pk], kind="mergesort")
                    for j in range(n_pk):
                        q = ord_m[j]
                        pk_buf_mz[ns, j] = raw_pk_mz[q]
                        pk_buf_w[ns, j] = raw_pk_w[q]
                kept = n_pk
            iso_cnt[ns] = n_iso
            pk_cnt[ns] = kept
            scan_pmz[ns] = p
            scan_chg[ns] = charge[r]
            unit_pk += kept
            ns += 1
        if ns == 0:
            continue
        need = 1 + ns + unit_pk
        if need > row_len:
            continue
        best_r = np.int64(-1)
        best_rem = row_len + 1
        for r_idx in range(rows):
            rem = row_len - (row_fill[r_idx] + need)
            if rem >= 0 and rem < best_rem:
                best_rem = rem
                best_r = r_idx
                if rem == 0:
                    break
        if best_r < 0:
            fails += 1
            continue
        state, ad_bag = _rng_f64(state)
        drop_bag = ad_bag < adduct_drop
        mass_sum = 0.0
        for s in range(ns):
            p = float(scan_pmz[s])
            if scan_chg[s] == 1 and not drop_bag:
                scan_add[s] = mh_adduct
                mass_sum += p - PROTON
            else:
                scan_add[s] = unk_adduct
                mass_sum += p
        t = best_r * row_len + row_fill[best_r]
        bag_t = t
        u_tok[u] = bag_t
        u_valid[u] = True
        um = mass_sum / float(ns)
        u_mass[u] = um if um > 0.0 else 0.0
        u_scans[u] = float(ns)
        tok_kind[t] = KIND_BAG
        tok_unit[t] = u
        tok_scan[t] = -1 - u
        tok_mz[t] = 0.0
        tok_int[t] = 0.0
        t += 1
        scans_feat = float(min(ns, np.int64(8))) / 8.0
        for s in range(ns):
            g = u * MAX_SCANS + s
            p = float(scan_pmz[s])
            sc_tok[g] = t
            sc_valid[g] = True
            sc_prec[g] = p
            sc_index[g] = s
            sc_adduct[g] = scan_add[s]
            sc_ce[g, 0] = 0.0
            sc_ce[g, 1] = 0.0
            sc_ce[g, 2] = 0.0
            sc_ce[g, 3] = 0.0
            tok_kind[t] = KIND_SCAN
            tok_unit[t] = u
            tok_scan[t] = g
            tok_mz[t] = p
            tok_int[t] = 0.0
            t += 1
            kept = pk_cnt[s]
            for j in range(kept):
                tok_kind[t] = KIND_PEAK
                tok_unit[t] = u
                tok_scan[t] = g
                tok_mz[t] = pk_buf_mz[s, j]
                tok_int[t] = pk_buf_w[s, j]
                t += 1
            _iso_raw(iso_buf_mz[s], iso_buf_w[s], iso_cnt[s], kept, p, 1, sc_iso[g])
            sc_iso[g, 6] = scans_feat
        for q in range(q_cols):
            x_tok[u, q] = bag_t
        x_len[u] = 1
        row_fill[best_r] += need
        tok_used += need
        total_scans += ns
        total_pk += unit_pk
        u += 1
        fails = 0
    return u, total_scans, total_pk, tok_used


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_or_build_lsh_bags(
    pack_dir: Path,
    lsh: np.ndarray,
    pmz: np.ndarray,
    tol: float = LSH_PMZ_TOL,
    save_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    n = len(pmz)
    assert n < (1 << 31) - 1
    cache_path = pack_dir / "lsh_bags_v1.npz"
    if save_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if (
                "schema" in z.files
                and str(z["schema"]) == LSH_BAGS_SCHEMA
                and int(z["n_rows"]) == n
                and abs(float(z["tol"]) - tol) < 1e-6
            ):
                return z["cluster_off"], z["cluster_rows"], int(z["n_multi"])
    if not save_cache:
        order = np.argsort(lsh, kind="mergesort").astype(np.int32)
        off, rows, n_multi = _cluster_lsh_pmz(lsh, pmz, order, float(tol))
        return off, rows, int(n_multi)
    with locked(pack_dir / ".lsh_bags_v1.lock"):
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as z:
                if (
                    "schema" in z.files
                    and str(z["schema"]) == LSH_BAGS_SCHEMA
                    and int(z["n_rows"]) == n
                    and abs(float(z["tol"]) - tol) < 1e-6
                ):
                    return z["cluster_off"], z["cluster_rows"], int(z["n_multi"])
        order = np.argsort(lsh, kind="mergesort").astype(np.int32)
        off, rows, n_multi = _cluster_lsh_pmz(lsh, pmz, order, float(tol))
        _atomic_savez(
            cache_path,
            schema=np.array(LSH_BAGS_SCHEMA),
            n_rows=np.int64(n),
            tol=np.float32(tol),
            n_multi=np.int64(n_multi),
            cluster_off=off,
            cluster_rows=rows,
        )
        return off, rows, int(n_multi)


def compute_exclusion_mask(
    g_mz: np.ndarray,
    g_inten: np.ndarray,
    g_off: np.ndarray,
    g_pmz: np.ndarray,
    h_pmz: np.ndarray,
    h_top: np.ndarray,
    pmz_tol: float = EXCLUDE_PMZ_TOL,
    peak_tol: float = EXCLUDE_PEAK_TOL,
) -> np.ndarray:
    if len(h_pmz) == 0 or len(g_pmz) == 0:
        return np.zeros(len(g_pmz), np.bool_)
    hp = np.asarray(h_pmz, np.float32)
    ht = np.asarray(h_top, np.float32)
    if ht.ndim == 1:
        padded = np.full((len(ht), N_EXCL_PEAKS), -1.0, np.float32)
        padded[:, 0] = ht
        ht = padded
    assert ht.ndim == 2 and ht.shape == (len(hp), N_EXCL_PEAKS)
    ok = np.isfinite(hp) & (ht[:, 0] > 0.0)
    hp, ht = hp[ok], ht[ok]
    if len(hp) == 0:
        return np.zeros(len(g_pmz), np.bool_)
    o = np.argsort(hp, kind="mergesort")
    hp = np.ascontiguousarray(hp[o])
    ht = np.ascontiguousarray(ht[o])
    if g_inten.dtype == np.float16:
        inten_u16 = g_inten.view(np.uint16)
    else:
        inten_u16 = np.asarray(g_inten, np.float16).view(np.uint16)
    return _match_excluded_rows(g_mz, inten_u16, g_off, g_pmz, hp, ht, F16_LUT, float(pmz_tol), float(peak_tol))


def load_or_build_fold_exclude(
    pack_dir: Path,
    held: int,
    g_mz: np.ndarray,
    g_inten: np.ndarray,
    g_off: np.ndarray,
    g_pmz: np.ndarray,
    pmz_tol: float = EXCLUDE_PMZ_TOL,
    peak_tol: float = EXCLUDE_PEAK_TOL,
    save_cache: bool = True,
) -> tuple[np.ndarray, str]:
    assert held >= 0 or held == -2
    gen = folds.generation()
    n = len(g_pmz)
    htag = "all" if held == -2 else f"f{held}"
    npy_path = pack_dir / f"fold_exclude_v2_{gen}_{htag}.npy"
    meta_path = pack_dir / f"fold_exclude_v2_{gen}_{htag}.json"

    def _valid_meta() -> bool:
        if not (npy_path.exists() and meta_path.exists()):
            return False
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            m.get("schema") == FOLD_EXCLUDE_SCHEMA
            and m.get("fold_generation") == gen
            and m.get("held") == held
            and m.get("n_rows") == n
            and abs(float(m.get("pmz_tol", -1.0)) - pmz_tol) < 1e-9
            and abs(float(m.get("peak_tol", -1.0)) - peak_tol) < 1e-9
            and abs(float(m.get("prec_band", -1.0)) - PREC_EXCLUSION_TOL) < 1e-9
            and int(m.get("top_k", -1)) == N_EXCL_PEAKS
        )

    if save_cache and _valid_meta():
        return np.load(npy_path), gen

    def _compute() -> np.ndarray:
        from casmi.core.spectra import SpectrumStore

        ft = folds.load().sort("mol_id")
        store = SpectrumStore()
        mol_id = store.mol_id
        if held == -2:
            excl_idx = np.flatnonzero(mol_id >= 0).astype(np.int64)
        else:
            fit_mol = folds.fit_mask(ft["fold"].to_numpy(), ft["buffer"].to_numpy(), (held,))
            in_range = (mol_id >= 0) & (mol_id < len(fit_mol))
            excl_idx = np.flatnonzero(in_range & (~fit_mol[np.clip(mol_id, 0, len(fit_mol) - 1)])).astype(np.int64)
        hp, ht = _extract_held_keys(store.mz, store.intensity, store.peak_off, excl_idx, store.precursor_mz)
        return compute_exclusion_mask(g_mz, g_inten, g_off, g_pmz, hp, ht, pmz_tol=pmz_tol, peak_tol=peak_tol)

    if not save_cache:
        return _compute(), gen
    with locked(pack_dir / f".fold_exclude_v2_{gen}_{htag}.lock"):
        if _valid_meta():
            return np.load(npy_path), gen
        mask = _compute()
        _atomic_save_npy(npy_path, mask)
        _atomic_write_json(
            meta_path,
            {
                "schema": FOLD_EXCLUDE_SCHEMA,
                "fold_generation": gen,
                "held": int(held),
                "n_rows": int(n),
                "n_excluded": int(mask.sum()),
                "pmz_tol": float(pmz_tol),
                "peak_tol": float(peak_tol),
                "prec_band": float(PREC_EXCLUSION_TOL),
                "top_k": int(N_EXCL_PEAKS),
            },
        )
        return mask, gen


class GemsPack:
    def __init__(
        self,
        pack_dir: Path | str | None = None,
        held: int = -1,
        max_rows: int | None = None,
        save_cache: bool = True,
        exclude_mask: np.ndarray | None = None,
        tol: float = LSH_PMZ_TOL,
    ):
        self.pack_dir = default_gems_pack_dir() if pack_dir is None else Path(pack_dir)
        self.held = int(held)
        self._fds: list[int] = []
        mz_raw = np.load(self.pack_dir / "mz.npy", mmap_mode="r")
        inten_raw = np.load(self.pack_dir / "inten.npy", mmap_mode="r")
        off_raw = np.load(self.pack_dir / "offsets.npy", mmap_mode="r")
        pmz_raw = np.load(self.pack_dir / "pmz.npy", mmap_mode="r")
        chg_raw = np.load(self.pack_dir / "charge.npy", mmap_mode="r")
        lsh_raw = np.load(self.pack_dir / "lsh.npy", mmap_mode="r")
        for arr in (mz_raw, inten_raw, off_raw, pmz_raw, chg_raw, lsh_raw):
            random_access(arr)
        for name in ("mz.npy", "inten.npy"):
            self._fds.append(os.open(self.pack_dir / name, os.O_RDONLY))
        if max_rows is not None and max_rows < len(pmz_raw):
            n = int(max_rows)
            end_pk = int(off_raw[n])
            self.mz = mz_raw[:end_pk]
            self.inten = inten_raw[:end_pk]
            self.offsets = off_raw[: n + 1]
            self.pmz = pmz_raw[:n]
            self.charge = chg_raw[:n]
            self.lsh = lsh_raw[:n]
            use_cache = False
        else:
            self.mz = mz_raw
            self.inten = inten_raw
            self.offsets = off_raw
            self.pmz = pmz_raw
            self.charge = chg_raw
            self.lsh = lsh_raw
            use_cache = save_cache
        self.inten_u16 = (
            self.inten.view(np.uint16)
            if self.inten.dtype == np.float16
            else np.asarray(self.inten, np.float16).view(np.uint16)
        )
        self.n_rows = len(self.pmz)
        self.cluster_off, self.cluster_rows, self.n_multi = load_or_build_lsh_bags(
            self.pack_dir, self.lsh, self.pmz, tol=tol, save_cache=use_cache
        )
        self.fold_generation: str | None = None
        self.n_excluded = 0
        if exclude_mask is not None:
            mask = np.asarray(exclude_mask, np.bool_)
            assert len(mask) == self.n_rows
            self.n_excluded = int(mask.sum())
            self.cluster_off, self.cluster_rows, nm = _filter_clusters(
                self.cluster_off, self.cluster_rows, np.int64(self.n_multi), mask
            )
            self.n_multi = int(nm)
        elif self.held >= 0 or self.held == -2:
            mask, gen = load_or_build_fold_exclude(
                self.pack_dir,
                self.held,
                self.mz,
                self.inten,
                self.offsets,
                self.pmz,
                save_cache=use_cache,
            )
            self.fold_generation = gen
            self.n_excluded = int(mask.sum())
            self.cluster_off, self.cluster_rows, nm = _filter_clusters(
                self.cluster_off, self.cluster_rows, np.int64(self.n_multi), mask
            )
            self.n_multi = int(nm)
        self.n_clusters = len(self.cluster_off) - 1
        self.n_active_rows = len(self.cluster_rows)

    def release_pages(self) -> None:
        release_random()
        for fd in self._fds:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    def close(self) -> None:
        fds, self._fds = self._fds, []
        for fd in fds:
            os.close(fd)

    def __enter__(self) -> GemsPack:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def pack_batch(
        self,
        shape: GemsBatchShape,
        out: np.ndarray,
        seed: int,
        multi_frac: float = 0.50,
        total_peaks: int = 384,
        adduct_drop: float = ADDUCT_DROPOUT,
        zero: bool = True,
    ) -> dict[str, int]:
        if zero:
            out[:] = 0
        v = shape.views(out)
        us = shape.units
        u, ns, npk, tok = _pack_gems_batch(
            self.mz,
            self.inten_u16,
            self.offsets,
            self.pmz,
            self.charge,
            F16_LUT,
            self.cluster_off,
            self.cluster_rows,
            np.int64(self.n_multi),
            np.int64(self.n_clusters),
            np.int64(us.rows),
            np.int64(us.row_len),
            np.int64(us.units),
            float(multi_frac),
            np.int64(total_peaks),
            float(adduct_drop),
            np.int64(MH_ADDUCT_IDX),
            np.int64(N_ADDUCTS),
            np.uint64(seed & ((1 << 64) - 1)),
            v["tok_mz"],
            v["tok_int"],
            v["tok_kind"],
            v["tok_unit"],
            v["tok_scan"],
            v["sc_prec"],
            v["sc_adduct"],
            v["sc_ce"],
            v["sc_iso"],
            v["sc_index"],
            v["sc_tok"],
            v["sc_valid"],
            v["u_mass"],
            v["u_scans"],
            v["u_tok"],
            v["u_valid"],
            v["x_tok"],
            v["x_len"],
        )
        return {"units": int(u), "scans": int(ns), "peaks": int(npk), "tokens": int(tok)}


def step_seed(base_seed: int, step: int) -> int:
    x = ((base_seed + 1) * 0x9E3779B97F4A7C15 + (step + 1) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    x = ((x ^ (x >> 30)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return int(x ^ (x >> 31))


def _gems_worker(
    pack_dir: str,
    held: int,
    max_rows: int | None,
    save_cache: bool,
    shape: GemsBatchShape,
    shm_name: str,
    shm_size: int,
    stride: int,
    nbytes: int,
    base_seed: int,
    multi_frac: float,
    total_peaks: int,
    adduct_drop: float,
    release_every: int,
    task_q,
    done_q,
    err_q,
) -> None:
    mm = None
    shm = None
    pack = None
    try:
        shm_path = Path("/dev/shm") / shm_name
        if shm_path.exists():
            fd = os.open(shm_path, os.O_RDWR)
            try:
                mm = mmap.mmap(fd, shm_size)
            finally:
                os.close(fd)
            pool = np.ndarray((shm_size // stride, stride), dtype=np.uint8, buffer=mm)
        else:
            shm = SharedMemory(name=shm_name, create=False)
            pool = np.ndarray((shm.size // stride, stride), dtype=np.uint8, buffer=shm.buf)
        pack = GemsPack(pack_dir=pack_dir, held=held, max_rows=max_rows, save_cache=save_cache)
        n_done = 0
        while True:
            item = task_q.get()
            if item is None:
                break
            step, slot = item
            buf = pool[slot, :nbytes]
            stats = pack.pack_batch(
                shape,
                buf,
                seed=step_seed(base_seed, step),
                multi_frac=multi_frac,
                total_peaks=total_peaks,
                adduct_drop=adduct_drop,
                zero=True,
            )
            n_done += 1
            if release_every > 0 and n_done % release_every == 0:
                pack.release_pages()
            done_q.put((step, slot, stats))
    except BaseException:
        with contextlib.suppress(Exception):
            err_q.put(traceback.format_exc()[-8192:])
        raise SystemExit(1) from None
    finally:
        if pack is not None:
            pack.close()
        if mm is not None:
            mm.close()
        if shm is not None:
            shm.close()


def _drain_queue(q) -> None:
    while True:
        try:
            q.get_nowait()
        except Exception:
            break


class GemsLoader:
    def __init__(
        self,
        pack_dir: Path | str | None,
        shape: GemsBatchShape,
        held: int = -1,
        workers: int = 4,
        seed: int = 0,
        multi_frac: float = 0.50,
        total_peaks: int = 384,
        adduct_drop: float = ADDUCT_DROPOUT,
        release_every: int = 64,
        max_rows: int | None = None,
        save_cache: bool = True,
    ):
        self.pack_dir = default_gems_pack_dir() if pack_dir is None else Path(pack_dir)
        self.shape = shape
        self.held = int(held)
        self.workers = int(workers)
        self.seed = int(seed)
        self.multi_frac = float(multi_frac)
        self.total_peaks = int(total_peaks)
        self.adduct_drop = float(adduct_drop)
        self.release_every = int(release_every)
        self.max_rows = max_rows
        self.save_cache = save_cache
        self.nbytes = shape.layout()[1]
        self.stride = -(-self.nbytes // 4096) * 4096
        self._pack: GemsPack | None = None
        self._shm: SharedMemory | None = None
        self._procs: list[mp.Process] = []
        self._task_q = None
        self._done_q = None
        self._err_q = None
        self.fold_generation: str | None = None
        self.n_clusters = 0
        self.n_multi = 0
        self.n_excluded = 0
        self.n_active_rows = 0
        with GemsPack(
            pack_dir=self.pack_dir, held=self.held, max_rows=self.max_rows, save_cache=self.save_cache
        ) as probe:
            self.fold_generation = probe.fold_generation
            self.n_clusters = probe.n_clusters
            self.n_multi = probe.n_multi
            self.n_excluded = probe.n_excluded
            self.n_active_rows = probe.n_active_rows

    def iter_batches(self, start_step: int, total_steps: int) -> Iterator[tuple[int, np.ndarray, dict[str, int]]]:
        if start_step >= total_steps:
            return
        if self.workers <= 0:
            self._pack = GemsPack(
                pack_dir=self.pack_dir, held=self.held, max_rows=self.max_rows, save_cache=self.save_cache
            )
            buf = np.zeros(self.nbytes, np.uint8)
            try:
                for step in range(start_step, total_steps):
                    stats = self._pack.pack_batch(
                        self.shape,
                        buf,
                        seed=step_seed(self.seed, step),
                        multi_frac=self.multi_frac,
                        total_peaks=self.total_peaks,
                        adduct_drop=self.adduct_drop,
                        zero=True,
                    )
                    if self.release_every > 0 and (step - start_step + 1) % self.release_every == 0:
                        self._pack.release_pages()
                    yield step, buf, stats
            finally:
                self._pack.close()
                self._pack = None
            return
        slots = max(2 * self.workers, 4)
        shm_size = slots * self.stride
        ctx = mp.get_context("forkserver")
        try:
            self._shm = SharedMemory(create=True, size=shm_size)
            pool = np.ndarray((slots, self.stride), dtype=np.uint8, buffer=self._shm.buf)
            self._task_q = ctx.Queue()
            self._done_q = ctx.Queue()
            self._err_q = ctx.Queue()
            n_workers = min(self.workers, total_steps - start_step)
            self._procs = [
                ctx.Process(
                    target=_gems_worker,
                    args=(
                        str(self.pack_dir),
                        self.held,
                        self.max_rows,
                        self.save_cache,
                        self.shape,
                        self._shm.name,
                        shm_size,
                        self.stride,
                        self.nbytes,
                        self.seed,
                        self.multi_frac,
                        self.total_peaks,
                        self.adduct_drop,
                        self.release_every,
                        self._task_q,
                        self._done_q,
                        self._err_q,
                    ),
                    daemon=True,
                )
                for _ in range(n_workers)
            ]
            for p in self._procs:
                p.start()
            free = list(range(slots))
            nxt_submit = start_step
            nxt_yield = start_step
            ready: dict[int, tuple[int, dict[str, int]]] = {}

            def _submit() -> None:
                nonlocal nxt_submit
                while free and nxt_submit < total_steps:
                    slot = free.pop()
                    self._task_q.put((nxt_submit, slot))
                    nxt_submit += 1

            def _check_err() -> None:
                if not self._err_q.empty():
                    raise RuntimeError(f"gems worker failed: {self._err_q.get()}")
                dead = [p for p in self._procs if p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(f"gems worker exited with code {dead[0].exitcode}")

            _submit()
            while nxt_yield < total_steps:
                while nxt_yield not in ready:
                    try:
                        step, slot, stats = self._done_q.get(timeout=1.0)
                    except queue.Empty:
                        _check_err()
                        continue
                    ready[step] = (slot, stats)
                slot, stats = ready.pop(nxt_yield)
                yield nxt_yield, pool[slot, : self.nbytes], stats
                free.append(slot)
                nxt_yield += 1
                _submit()
        finally:
            self.close()

    def close(self) -> None:
        if self._task_q is not None and self._procs:
            for _ in self._procs:
                with contextlib.suppress(Exception):
                    self._task_q.put_nowait(None)
        if self._done_q is not None:
            _drain_queue(self._done_q)
        for p in self._procs:
            p.join(timeout=2.0)
            if self._done_q is not None:
                _drain_queue(self._done_q)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
        self._procs = []
        for q in (self._done_q, self._err_q, self._task_q):
            if q is not None:
                _drain_queue(q)
                with contextlib.suppress(Exception):
                    q.cancel_join_thread()
                with contextlib.suppress(Exception):
                    q.close()
        self._task_q = self._done_q = self._err_q = None
        if self._shm is not None:
            shm, self._shm = self._shm, None
            try:
                shm.close()
            finally:
                with contextlib.suppress(FileNotFoundError):
                    shm.unlink()
        if self._pack is not None:
            self._pack.close()
            self._pack = None


def export_spec_state_dict(model: GemsPretrainModel, ema=None) -> dict[str, torch.Tensor]:
    if ema is not None:
        with ema.applied():
            src = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        src = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return {k: v for k, v in src.items() if k.startswith("spec.") and k != "spec.mask_token"}


def save_gems_checkpoint(
    path: Path,
    model: GemsPretrainModel,
    ema,
    cfg: GemsPretrainConfig,
    info: dict,
    opts: list[torch.optim.Optimizer] | None = None,
    step: int = 0,
    best_loss: float = math.inf,
    include_resume: bool = False,
) -> None:
    payload = {
        "model": export_spec_state_dict(model, ema=ema),
        "ema": None,
        "config": {
            "arm": "gems_pretrain",
            "held": int(cfg.held),
            "model": model.cfg.record(),
            "pretrain": cfg.record(),
        },
        "info": {"schema": CHECKPOINT_SCHEMA, **info},
    }
    if include_resume:
        payload["train_state"] = {
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema": (
                {"avg": [t.detach().cpu() for t in ema.avg], "n": ema.n.detach().cpu()}
                if ema is not None
                else None
            ),
            "opts": [o.state_dict() for o in opts] if opts is not None else None,
            "step": int(step),
            "best_loss": float(best_loss),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_resume_state(
    path: Path,
    model: GemsPretrainModel,
    ema,
    opts: list[torch.optim.Optimizer],
    device: torch.device,
) -> tuple[int, float]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ts = ckpt["train_state"]
    model.load_state_dict(ts["model"])
    if ts["ema"] is not None:
        ema.load_state_dict({"avg": [t.to(device) for t in ts["ema"]["avg"]], "n": ts["ema"]["n"].to(device)})
    if ts["opts"] is not None:
        for opt, st in zip(opts, ts["opts"], strict=True):
            base_lrs = [float(g.get("base_lr", g["lr"])) for g in opt.param_groups]
            opt.load_state_dict(st)
            for g, base_lr in zip(opt.param_groups, base_lrs, strict=True):
                g["base_lr"] = base_lr
                g["lr"] = torch.tensor(float(g["lr"]), device=device)
    return int(ts["step"]), float(ts["best_loss"])
