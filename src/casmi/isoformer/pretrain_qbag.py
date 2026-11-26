"""Stage A Full-Corpus Pretraining of native `IsoFormer` `Q_bag + MolContrastiveHead` (1.6M audited V4 spectra).

Pretrains `IsoFormer`'s own wide, density-stripped multi-scan peak transformer (`Q_bag`) and wide dense-GEMM
7,168-dim CountFP tower (`MolContrastiveHead`) directly on the series-guard-v2 audited V4 corpus
(`262,318` owners, `1,601,698` acquisitions, `934,845` audited same-formula rivals) with ZERO Omni/Graphormer
compute, ZERO RDKit calls, and ZERO domain/library tokens:

- **Density & acquisition invariance:** `q_strip_density=True` (no `raw_peaks`, `rank_frac`, `log_rank` in `Q_bag`),
  random intensity-floor + top-K truncation (`p=0.40`), `ce_dropout=0.50`, Gaussian CE jitter (`+-5 eV`),
  and `e180_share=0.30` (2.5x NP/public upweighting).
- **Isomer + popularity-neutral objectives:** formula-grouped batching (`2..4` owners/formula) + `K=8` audited
  same-formula rivals per owner, CSLS column-centered InfoNCE (`alpha=1.0`, algebraically cancels candidate bias
  `b(c)`), within-formula `iso_infonce`, same-formula donor-centered `offdiag_gauge`, and an auxiliary-only
  7,168-bit `BitHead` BCE (discarded at score time — zero `table_perm` leakage!).
- **Built-in standalone hard gate (`eval-gate`):** verifies `NP500-K128`, `np500/table_perm <= 0.10`, `H1-K128`,
  `W1` (`disjoint_1713` + `pub_c2_disj` + orthogonality vs `E2E v4`), and `top30` NP-rival truncation shift `< 0.10 SD`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from numba import njit
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.forward.train import hidden_matrices
from casmi.isoformer.fp_sidecar import FpSidecar
from casmi.isoformer.model import IsoFormer, IsoFormerConfig
from casmi.spectra import MAX_CE_VALUES
from casmi.training import EMA, device_lrs, lr_at, make_optimizers, set_lr_scale

ROOT = Path(__file__).resolve().parents[3]
FP_DIM = 7168


@dataclass
class PretrainQBagConfig:
    run_dir: str = "runs/isoformer/pretrain-qbag-v1"
    corpus_dir: str = "data/tmp/omni_np_v4_20261125/corpus"
    rivals_path: str = "data/tmp/omni_np_v4_20261125/rivals/lists.parquet"
    spectra_dir: str = "data/e2s/kgroups/spectra"
    fp_sidecar: str = "data/tmp/gemini_20261125/fp_sidecars/switch-pack"
    decoys_path: str = ""
    decoys_fp: str = ""
    k_decoys: int = 0
    # Native IsoFormer Q_bag + MolContrastiveHead architecture (transferred 1:1 into E2E)
    d_model: int = 256
    n_heads: int = 8
    d_q: int = 384
    q_heads: int = 8
    q_layers: int = 6
    q_ffn_mult: int = 4
    n_fourier: int = 64
    q_peak_mlp: bool = True
    q_strip_density: bool = True
    spec_energy_physics: bool = True
    n_adducts: int = 22
    d_con: int = 512
    fp_hidden: int = 1536
    fp_mlp_dropout: float = 0.0
    # Batching & augmentation
    batch_bags: int = 256
    p_max: int = 128
    s_max: int = 4
    k_rivals: int = 8
    e180_share: float = 0.30
    single_scan_prob: float = 0.35
    ce_dropout: float = 0.50
    ce_jitter_ev: float = 5.0
    trunc_prob: float = 0.40
    # Objectives
    csls_alpha: float = 1.0
    iso_weight: float = 0.50
    gauge_weight: float = 0.15
    sigreg_weight: float = 0.0
    max_log_tau: float = 4.0
    bit_weight: float = 0.50
    bit_hidden: int = 1024
    # Optimization
    steps: int = 20000
    lr: float = 5e-4
    muon_lr: float = 5e-3
    optimizer: str = "normuon"
    weight_decay: float = 0.03
    muon_wd: float = 0.03
    warmup_frac: float = 0.06
    min_lr_frac: float = 0.05
    schedule: str = "cosine"
    max_grad_norm: float = 1.0
    ema_decay: float = 0.998
    seed: int = 0
    workers: int = 2
    log_every: int = 200
    save_every: int = 2000
    stop_after_sec: float = 0.0
    resume: str = ""
    compile: bool = True


def build_pretrain_model_config(cfg: PretrainQBagConfig) -> IsoFormerConfig:
    """Build exact `IsoFormerConfig` whose `Q_bag` + `MolContrastiveHead` transfer bit-exact into `E2E v6`."""
    return IsoFormerConfig(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        q_layers=cfg.q_layers,
        ax_layers=0,
        ffn_mult=2,
        d_mol=256,
        d_row=128,
        n_adducts=cfg.n_adducts,
        graph_adapter_layers=0,
        cross_heads=cfg.n_heads,
        comparative=False,
        p_max=cfg.p_max,
        s_max=cfg.s_max,
        dropout=0.1,
        spec_energy_physics=cfg.spec_energy_physics,
        ce_dropout=0.0,  # applied in collator alongside CE jitter so Q_bag receives exact perturbed CE
        mol_contrastive=True,
        mol_contrastive_fp=True,
        d_q=cfg.d_q,
        q_heads=cfg.q_heads,
        q_ffn_mult=cfg.q_ffn_mult,
        n_fourier=cfg.n_fourier,
        q_peak_mlp=cfg.q_peak_mlp,
        q_strip_density=cfg.q_strip_density,
        d_con=cfg.d_con,
        fp_hidden=cfg.fp_hidden,
        fp_mlp_dropout=cfg.fp_mlp_dropout,
        con_zero_init_mol=True,
    )


class AuxBitHead(nn.Module):
    """Training-only 7,168-bit CountFP auxiliary supervision head on `Q_bag` (discarded at score time!)."""

    def __init__(self, d_con: int, hidden: int = 1024, fp_dim: int = FP_DIM, bit_probs: torch.Tensor | None = None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_con, hidden), nn.GELU(), nn.Linear(hidden, fp_dim))
        with torch.no_grad():
            nn.init.zeros_(self.net[-1].weight)
            if bit_probs is not None:
                p = bit_probs.float().clamp(1e-4, 1.0 - 1e-4)
                self.net[-1].bias.copy_(torch.log(p / (1.0 - p)))
            else:
                nn.init.constant_(self.net[-1].bias, -3.5)

    def forward(self, raw_spec: torch.Tensor, pos_fp_dense: torch.Tensor) -> torch.Tensor:
        with torch.autocast(raw_spec.device.type, enabled=False):
            logits = self.net(raw_spec.float())
            return F.binary_cross_entropy_with_logits(logits, (pos_fp_dense > 0).float())


@njit(cache=True, nogil=True)
def _pack_scan_bag_numba(
    scan_ids: np.ndarray,
    sp_off: np.ndarray,
    sp_mz: np.ndarray,
    sp_w: np.ndarray,
    sp_pmz: np.ndarray,
    sp_add: np.ndarray,
    sp_ce: np.ndarray,
    sp_charge: np.ndarray,
    p_max: int,
    s_max: int,
    trunc_flags: np.ndarray,
    trunc_floors: np.ndarray,
    trunc_ks: np.ndarray,
    out_mz: np.ndarray,
    out_pmz: np.ndarray,
    out_w: np.ndarray,
    out_valid: np.ndarray,
    out_scan_idx: np.ndarray,
    out_add: np.ndarray,
    out_pol: np.ndarray,
    out_ce: np.ndarray,
    out_s_valid: np.ndarray,
    out_s_add: np.ndarray,
    out_s_pol: np.ndarray,
    out_s_ce: np.ndarray,
    out_s_energy: np.ndarray,
    bag_i: int,
) -> None:
    """Pack `1..s_max` spectra into fixed `(p_max,)` stratified peak bag + exact `scan_energy` (zero Python loops)."""
    n_sc = min(len(scan_ids), s_max)
    if n_sc <= 0:
        return
    # Per-scan peak budget (stratified equal share, matching IsoFormer's `precompute_peak_bag_cpu`)
    base_cap = max(1, p_max // n_sc)
    rem = p_max - base_cap * n_sc
    cursor = 0
    for si in range(n_sc):
        sid = scan_ids[si]
        s0 = sp_off[sid]
        s1 = sp_off[sid + 1]
        n_raw = s1 - s0
        if n_raw <= 0:
            continue
        pmz = float(sp_pmz[sid])
        if pmz < 1.0:
            pmz = 1.0
        add = int(sp_add[sid])
        pol = 1 if int(sp_charge[sid]) > 0 else 0

        out_s_valid[bag_i, si] = True
        out_s_add[bag_i, si] = add
        out_s_pol[bag_i, si] = pol
        for c in range(MAX_CE_VALUES):
            out_s_ce[bag_i, si, c] = sp_ce[sid, c]

        # Copy scan weights & mz for optional density/floor augmentation
        mzs = sp_mz[s0:s1]
        ws = sp_w[s0:s1]
        # Order peaks by descending intensity weight `w`
        order = np.argsort(-ws)
        n_keep = n_raw
        if trunc_flags[si] and n_raw > 12:
            # Random intensity-floor + top-K cap (always keep top-5 peaks so signal survives)
            w_max = float(ws[order[0]])
            w_thr = w_max * math.sqrt(float(trunc_floors[si]))  # w is I^0.5!
            k_cap = int(trunc_ks[si])
            cnt = 0
            for j in range(n_raw):
                if j < 5 or (j < k_cap and float(ws[order[j]]) >= w_thr):
                    cnt += 1
                else:
                    break
            n_keep = max(5, min(cnt, n_raw))

        # Compute exact scan_energy [f_prec, mean_rel_mz, std_rel_mz, w_entropy] on the kept scan peaks
        w_sum = 0.0
        w_prec = 0.0
        w_rmz = 0.0
        w_rmz2 = 0.0
        neg_wlogw = 0.0
        for j in range(n_keep):
            idx = order[j]
            wj = float(ws[idx])
            if wj < 0.0:
                wj = 0.0
            mzj = float(mzs[idx])
            rmz = mzj / pmz
            if rmz < 0.0:
                rmz = 0.0
            elif rmz > 1.2:
                rmz = 1.2
            w_sum += wj
            if abs(mzj - pmz) <= 1.5:
                w_prec += wj
            w_rmz += wj * rmz
            w_rmz2 += wj * rmz * rmz
            if wj > 1e-8:
                neg_wlogw -= wj * math.log(wj)
        w_den = w_sum if w_sum > 1e-8 else 1e-8
        f_prec = w_prec / w_den
        if f_prec > 1.0:
            f_prec = 1.0
        mean_rmz = w_rmz / w_den
        var_rmz = w_rmz2 / w_den - mean_rmz * mean_rmz
        if var_rmz < 0.0:
            var_rmz = 0.0
        std_rmz = math.sqrt(var_rmz + 1e-6)
        h_raw = neg_wlogw / w_den + math.log(w_den)
        if h_raw < 0.0:
            h_raw = 0.0
        denom_h = math.log(float(n_keep if n_keep >= 2 else 2))
        w_ent = h_raw / denom_h
        if w_ent > 1.0:
            w_ent = 1.0
        out_s_energy[bag_i, si, 0] = f_prec
        out_s_energy[bag_i, si, 1] = mean_rmz
        out_s_energy[bag_i, si, 2] = std_rmz
        out_s_energy[bag_i, si, 3] = w_ent

        # Emit stratified top peaks into bag slots (re-normalized by w_den when truncated)
        cap = base_cap + (1 if si < rem else 0)
        n_emit = min(n_keep, cap, p_max - cursor)
        scale_w = (1.0 / w_den) if trunc_flags[si] else 1.0
        for j in range(n_emit):
            idx = order[j]
            out_mz[bag_i, cursor] = mzs[idx]
            out_pmz[bag_i, cursor] = pmz
            out_w[bag_i, cursor] = float(ws[idx]) * scale_w
            out_valid[bag_i, cursor] = True
            out_scan_idx[bag_i, cursor] = si
            out_add[bag_i, cursor] = add
            out_pol[bag_i, cursor] = pol
            for c in range(MAX_CE_VALUES):
                out_ce[bag_i, cursor, c] = sp_ce[sid, c]
            cursor += 1
        if cursor >= p_max:
            break


def compute_corpus_bit_frequencies(fp_sc: FpSidecar, owner_rows: np.ndarray, max_sample: int = 50000) -> torch.Tensor:
    """Compute empirical binary CountFP bit frequencies on audited corpus owners (for AuxBitHead bias init)."""
    rng = np.random.default_rng(0)
    rows = owner_rows if len(owner_rows) <= max_sample else rng.choice(owner_rows, size=max_sample, replace=False)
    idx, _val, _off = fp_sc.gather(rows)
    counts = np.bincount(idx.astype(np.int64), minlength=FP_DIM).astype(np.float64)
    return torch.from_numpy((counts / max(len(rows), 1)).astype(np.float32))


@njit(cache=True, nogil=True)
def _sample_unique_indices(n: int, k: int, rand_vals: np.ndarray) -> np.ndarray:
    """Fast Numba O(k) distinct indices in `[0, n)`."""
    out = np.empty(k, dtype=np.int64)
    seen = 0
    ri = 0
    rlen = len(rand_vals)
    while seen < k:
        idx = int(rand_vals[ri % rlen] % n)
        ri += 1
        dup = False
        for j in range(seen):
            if out[j] == idx:
                dup = True
                break
        if not dup:
            out[seen] = idx
            seen += 1
        elif ri > 8 * k:
            # Deterministic fallback sweep
            for cand in range(n):
                ok = True
                for j in range(seen):
                    if out[j] == cand:
                        ok = False
                        break
                if ok:
                    out[seen] = cand
                    seen += 1
                    break
    return out


@njit(cache=True, nogil=True)
def _gather_csr_numba(
    rows: np.ndarray, fp_off: np.ndarray, fp_idx: np.ndarray, fp_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast zero-copy CSR slice gather for arbitrary decoy row IDs from mmap CountFP arrays."""
    n = len(rows)
    out_off = np.zeros(n + 1, dtype=np.int64)
    tot = 0
    for i in range(n):
        r = int(rows[i])
        tot += int(fp_off[r + 1] - fp_off[r])
        out_off[i + 1] = tot
    out_idx = np.empty(tot, dtype=np.int32)
    out_val = np.empty(tot, dtype=np.uint8)
    cur = 0
    for i in range(n):
        r = int(rows[i])
        a = int(fp_off[r])
        b = int(fp_off[r + 1])
        ln = b - a
        for j in range(ln):
            out_idx[cur + j] = np.int32(fp_idx[a + j])
            out_val[cur + j] = fp_val[a + j]
        cur += ln
    return out_idx, out_val, out_off


class CorpusBagStream(IterableDataset):
    """Infinite formula-grouped, NP-upweighted multi-scan bag stream over audited V4 corpus + audited rivals + DB decoys."""

    def __init__(
        self,
        owner_row: np.ndarray,
        owner_group: np.ndarray,
        owner_e180: np.ndarray,
        owner_key_hash: np.ndarray,
        spec_off: np.ndarray,
        spec_ids: np.ndarray,
        grp_owner_off: np.ndarray,
        grp_owner_idx: np.ndarray,
        grp_e180_ids: np.ndarray,
        grp_non_e180_ids: np.ndarray,
        riv_grp_off: np.ndarray,
        riv_rows: np.ndarray,
        riv_hashes: np.ndarray,
        spectra_dir: Path,
        fp_sidecar_dir: Path,
        cfg: PretrainQBagConfig,
        dec_grp_off: np.ndarray | None = None,
        dec_rows: np.ndarray | None = None,
        dec_hashes: np.ndarray | None = None,
        decoys_fp_dir: Path | None = None,
    ):
        self.owner_row = owner_row
        self.owner_group = owner_group
        self.owner_e180 = owner_e180
        self.owner_key_hash = owner_key_hash
        self.spec_off = spec_off
        self.spec_ids = spec_ids
        self.grp_owner_off = grp_owner_off
        self.grp_owner_idx = grp_owner_idx
        self.grp_e180_ids = grp_e180_ids
        self.grp_non_e180_ids = grp_non_e180_ids
        self.riv_grp_off = riv_grp_off
        self.riv_rows = riv_rows
        self.riv_hashes = riv_hashes
        self.dec_grp_off = dec_grp_off
        self.dec_rows = dec_rows
        self.dec_hashes = dec_hashes
        self.decoys_fp_dir = Path(decoys_fp_dir) if decoys_fp_dir is not None else None
        self.spectra_dir = Path(spectra_dir)
        self.fp_sidecar_dir = Path(fp_sidecar_dir)
        self.cfg = cfg

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.cfg.seed * 1009 + wid * 97 + 17)
        sp_dir = self.spectra_dir
        sp_off = np.load(sp_dir / "off.npy", mmap_mode="r")
        sp_mz = np.load(sp_dir / "mz.npy", mmap_mode="r")
        sp_w = np.load(sp_dir / "w.npy", mmap_mode="r")
        sp_pmz = np.load(sp_dir / "precursor_mz.npy", mmap_mode="r")
        sp_add = np.load(sp_dir / "adduct_id.npy", mmap_mode="r")
        sp_ce = np.load(sp_dir / "ce.npy", mmap_mode="r")
        sp_charge = np.load(sp_dir / "charge.npy", mmap_mode="r")
        fp_sc = FpSidecar(self.fp_sidecar_dir)
        dec_fp_off = dec_fp_idx = dec_fp_val = None
        if self.decoys_fp_dir is not None and self.dec_grp_off is not None and self.cfg.k_decoys > 0:
            dec_fp_off = np.load(self.decoys_fp_dir / "off.npy", mmap_mode="r")
            dec_fp_idx = np.load(self.decoys_fp_dir / "idx.npy", mmap_mode="r")
            dec_fp_val = np.load(self.decoys_fp_dir / "val.npy", mmap_mode="r")

        B = self.cfg.batch_bags
        P = self.cfg.p_max
        S = self.cfg.s_max
        K_riv = self.cfg.k_rivals
        K_dec = self.cfg.k_decoys if dec_fp_off is not None else 0
        n_grp_e180 = len(self.grp_e180_ids)
        n_grp_non = len(self.grp_non_e180_ids)
        n_riv_grps = len(self.riv_grp_off) - 1
        n_dec_grps = (len(self.dec_grp_off) - 1) if self.dec_grp_off is not None else 0

        while True:
            # 1. Sample B owners packed in same-formula groups (2..4 owners/group where available) with e180_share!
            chosen_owners = np.empty(B, dtype=np.int64)
            pos = 0
            while pos < B:
                use_e180 = (rng.random() < self.cfg.e180_share) and n_grp_e180 > 0
                gid = int(self.grp_e180_ids[rng.integers(0, n_grp_e180)]) if use_e180 else int(
                    self.grp_non_e180_ids[rng.integers(0, n_grp_non)]
                )
                o0, o1 = int(self.grp_owner_off[gid]), int(self.grp_owner_off[gid + 1])
                n_av = o1 - o0
                if n_av <= 0:
                    continue
                take = min(B - pos, n_av, int(rng.integers(2, 5)) if n_av >= 2 else 1)
                if take == n_av:
                    sel = self.grp_owner_idx[o0:o1]
                elif take == 1:
                    r0 = o0 + int(rng.integers(0, n_av))
                    sel = self.grp_owner_idx[r0 : r0 + 1]
                else:
                    ridx = _sample_unique_indices(n_av, take, rng.integers(0, 1 << 30, size=take * 3, dtype=np.int64))
                    sel = self.grp_owner_idx[o0 + ridx]
                chosen_owners[pos : pos + take] = sel
                pos += take

            # 2. Pack multi-scan peak bags with density/floor truncation + CE dropout/jitter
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

            t_rand_all = rng.random((B, S))
            t_fl_all = np.exp(rng.uniform(math.log(1e-4), math.log(2e-2), size=(B, S))).astype(np.float32)
            t_k_all = rng.integers(12, 129, size=(B, S), dtype=np.int64)
            ss_rand = rng.random(B)
            r_pool = rng.integers(0, 1 << 30, size=(B, S * 4), dtype=np.int64)

            for bi in range(B):
                oi = int(chosen_owners[bi])
                a0, a1 = int(self.spec_off[oi]), int(self.spec_off[oi + 1])
                n_sp = a1 - a0
                if n_sp <= 0:
                    continue
                if n_sp == 1 or ss_rand[bi] < self.cfg.single_scan_prob:
                    sids = self.spec_ids[a0 + int(r_pool[bi, 0] % n_sp) : a0 + int(r_pool[bi, 0] % n_sp) + 1]
                else:
                    ns = min(n_sp, int(r_pool[bi, 0] % (S - 1)) + 2)
                    if ns == n_sp:
                        sids = self.spec_ids[a0:a1]
                    else:
                        sidx = _sample_unique_indices(n_sp, ns, r_pool[bi, 1:])
                        sids = self.spec_ids[a0 + sidx]
                n_s = len(sids)
                _pack_scan_bag_numba(
                    sids, sp_off, sp_mz, sp_w, sp_pmz, sp_add, sp_ce, sp_charge,
                    P, S, t_rand_all[bi, :n_s] < self.cfg.trunc_prob, t_fl_all[bi, :n_s], t_k_all[bi, :n_s],
                    mz, pmz, w, valid, scan_idx, adduct, polarity, ce,
                    s_valid, s_add, s_pol, s_ce, s_energy, bi,
                )

            # Query-level CE dropout & Gaussian CE jitter (matching H1 0%-CE and NP500 36%-CE!)
            if self.cfg.ce_dropout > 0.0:
                drop = rng.random(B) < self.cfg.ce_dropout
                ce[drop] = np.nan
                s_ce[drop] = np.nan
            if self.cfg.ce_jitter_ev > 0.0:
                jit = rng.normal(0.0, self.cfg.ce_jitter_ev, size=(B, S, 1)).astype(np.float32)
                s_ce = np.where(np.isfinite(s_ce), np.clip(s_ce + jit, 1.0, 200.0), np.nan)
                ce = s_ce[np.arange(B)[:, None], scan_idx]

            # 3. Assemble unique molecule pool: [0..B-1] positives + up to K_riv audited same-formula rivals per bag
            pos_rows = self.owner_row[chosen_owners]
            pos_groups = self.owner_group[chosen_owners]
            pos_hashes = self.owner_key_hash[chosen_owners]

            riv_row_list: list[np.ndarray] = []
            riv_hash_list: list[np.ndarray] = []
            riv_grp_list: list[np.ndarray] = []
            riv_rpool = rng.integers(0, 1 << 30, size=(B, max(K_riv, 1) * 3), dtype=np.int64)
            for bi in range(B):
                g = int(pos_groups[bi])
                if 0 <= g < n_riv_grps:
                    r0, r1 = int(self.riv_grp_off[g]), int(self.riv_grp_off[g + 1])
                    nr = r1 - r0
                    if nr > 0:
                        tk = min(nr, K_riv)
                        if tk == nr:
                            r_sel = self.riv_rows[r0:r1]
                            h_sel = self.riv_hashes[r0:r1]
                        else:
                            ridx = _sample_unique_indices(nr, tk, riv_rpool[bi]) + r0
                            r_sel = self.riv_rows[ridx]
                            h_sel = self.riv_hashes[ridx]
                        riv_row_list.append(r_sel)
                        riv_hash_list.append(h_sel)
                        riv_grp_list.append(np.full(tk, g, dtype=np.int64))

            if riv_row_list:
                r_all = np.concatenate(riv_row_list)
                h_all = np.concatenate(riv_hash_list)
                g_all = np.concatenate(riv_grp_list)
                # Deduplicate extra rival rows while keeping positives at exact slots [0..B-1]
                _, uniq_idx = np.unique(r_all, return_index=True)
                uniq_idx.sort()
                mol_rows = np.concatenate([pos_rows, r_all[uniq_idx]])
                mol_hashes = np.concatenate([pos_hashes, h_all[uniq_idx]])
                mol_groups = np.concatenate([pos_groups, g_all[uniq_idx]])
            else:
                mol_rows = pos_rows
                mol_hashes = pos_hashes
                mol_groups = pos_groups

            fp_idx_u16, fp_val, fp_off = fp_sc.gather(mol_rows)
            fp_idx = fp_idx_u16.astype(np.int32)
            pos_nnz = int(fp_off[B])

            # 4. Append up to K_dec fresh random same-formula DB decoys per bag (from mmap data/decoys/fp!)
            if K_dec > 0 and dec_fp_off is not None and self.dec_grp_off is not None:
                dec_row_list: list[np.ndarray] = []
                dec_hash_list: list[np.ndarray] = []
                dec_grp_list: list[np.ndarray] = []
                dec_rpool = rng.integers(0, 1 << 30, size=(B, K_dec * 3), dtype=np.int64)
                for bi in range(B):
                    g = int(pos_groups[bi])
                    if 0 <= g < n_dec_grps:
                        d0, d1 = int(self.dec_grp_off[g]), int(self.dec_grp_off[g + 1])
                        nd = d1 - d0
                        if nd > 0:
                            tk = min(nd, K_dec)
                            if tk == nd:
                                d_sel = self.dec_rows[d0:d1]
                                dh_sel = self.dec_hashes[d0:d1]
                            else:
                                didx = _sample_unique_indices(nd, tk, dec_rpool[bi]) + d0
                                d_sel = self.dec_rows[didx]
                                dh_sel = self.dec_hashes[didx]
                            dec_row_list.append(d_sel)
                            dec_hash_list.append(dh_sel)
                            dec_grp_list.append(np.full(tk, g, dtype=np.int64))
                if dec_row_list:
                    d_all = np.concatenate(dec_row_list)
                    dh_all = np.concatenate(dec_hash_list)
                    dg_all = np.concatenate(dec_grp_list)
                    _, du_idx = np.unique(d_all, return_index=True)
                    du_idx.sort()
                    d_u = d_all[du_idx]
                    d_idx, d_val, d_off = _gather_csr_numba(d_u, dec_fp_off, dec_fp_idx, dec_fp_val)
                    mol_hashes = np.concatenate([mol_hashes, dh_all[du_idx]])
                    mol_groups = np.concatenate([mol_groups, dg_all[du_idx]])
                    fp_idx = np.concatenate([fp_idx, d_idx])
                    fp_val = np.concatenate([fp_val, d_val])
                    fp_off = np.concatenate([fp_off, d_off[1:] + fp_off[-1]])

            yield {
                "mz": torch.from_numpy(mz),
                "pmz": torch.from_numpy(pmz),
                "w": torch.from_numpy(w),
                "valid": torch.from_numpy(valid),
                "scan_idx": torch.from_numpy(scan_idx),
                "adduct": torch.from_numpy(adduct),
                "polarity": torch.from_numpy(polarity),
                "ce": torch.from_numpy(ce),
                "scan_valid": torch.from_numpy(s_valid),
                "scan_adduct": torch.from_numpy(s_add),
                "scan_polarity": torch.from_numpy(s_pol),
                "scan_ce": torch.from_numpy(s_ce),
                "scan_energy": torch.from_numpy(s_energy),
                "pos_groups": torch.from_numpy(pos_groups),
                "pos_hashes": torch.from_numpy(pos_hashes),
                "mol_groups": torch.from_numpy(mol_groups),
                "mol_hashes": torch.from_numpy(mol_hashes),
                "fp_idx": torch.from_numpy(fp_idx),
                "fp_val": torch.from_numpy(fp_val),
                "fp_off": torch.from_numpy(fp_off),
                "pos_nnz": pos_nnz,
            }


def _hash_strings_64(strings: list[str]) -> np.ndarray:
    """Deterministic 64-bit FNV-1a hash of metric_key strings (matches zero-collision identity masking)."""
    out = np.empty(len(strings), dtype=np.int64)
    for i, s in enumerate(strings):
        h = 1469598103934665603
        for b in s.encode("utf-8"):
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        out[i] = np.int64(h if h < (1 << 63) else h - (1 << 64))
    return out


def compute_pretrain_loss(
    z_spec: torch.Tensor,  # (B, d_con) unit
    raw_spec: torch.Tensor,  # (B, d_con)
    z_mol: torch.Tensor,  # (M, d_con) unit (positives at 0..B-1)
    log_tau: torch.Tensor,  # ()
    pos_groups: torch.Tensor,  # (B,) int64
    pos_hashes: torch.Tensor,  # (B,) int64
    mol_groups: torch.Tensor,  # (M,) int64
    mol_hashes: torch.Tensor,  # (M,) int64
    *,
    csls_alpha: float = 1.0,
    iso_weight: float = 0.50,
    gauge_weight: float = 0.15,
    max_log_tau: float = 4.0,
    raw_mol: torch.Tensor | None = None,
    sigreg: nn.Module | None = None,
    sigreg_weight: float = 0.0,
    bit_head: AuxBitHead | None = None,
    bit_weight: float = 0.50,
    fp_idx: torch.Tensor | None = None,
    fp_off: torch.Tensor | None = None,
    pos_nnz: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute InfoNCE + within-formula `iso_infonce` + donor-centered `offdiag_gauge` + optional `SIGReg` / `BitHead`."""
    dev = z_spec.device
    B, M = z_spec.shape[0], z_mol.shape[0]
    with torch.autocast(dev.type, enabled=False):
        zs = z_spec.float()
        zm = z_mol.float()
        tau = torch.exp(log_tau.float().clamp(0.0, float(max_log_tau)))
        raw_cos = zs @ zm.T  # (B, M)
        logits = tau * raw_cos

        row_idx = torch.arange(B, device=dev)
        col_idx = torch.arange(M, device=dev)
        pos_mask = row_idx[:, None] == col_idx[None, :]  # (B, M)
        same_key = pos_hashes[:, None] == mol_hashes[None, :]  # (B, M)
        eligible = (~same_key) | pos_mask

        # 1. CSLS column-centering (alpha=1.0 cancels arbitrary candidate bias b(c) in value & gradient!)
        if csls_alpha > 0.0:
            refs = ~same_key  # exclude own positive & any metric-key duplicates from column hub mean
            cnt = refs.sum(dim=0)  # (M,)
            hub = torch.where(refs, logits, 0.0).sum(dim=0) / cnt.clamp(min=1).float()
            adj = logits - csls_alpha * hub[None, :]
        else:
            adj = logits

        masked_bi = adj.masked_fill(~eligible, -1e9)
        l_bi = F.cross_entropy(masked_bi, row_idx)
        top1_bi = (masked_bi.argmax(dim=1) == row_idx).float().mean()

        # 2. Within-formula isomer InfoNCE (`iso_infonce`) over same-group batch owners + audited rivals
        same_grp = (pos_groups[:, None] == mol_groups[None, :]) & eligible
        n_iso = same_grp.sum(dim=1)
        has_iso = n_iso >= 2
        masked_iso = adj.masked_fill(~same_grp, -1e9)
        ce_iso_all = F.cross_entropy(masked_iso, row_idx, reduction="none")
        l_iso = (ce_iso_all * has_iso.float()).sum() / has_iso.float().sum().clamp(min=1.0)
        top1_iso = ((masked_iso.argmax(dim=1) == row_idx).float() * has_iso.float()).sum() / has_iso.float().sum().clamp(min=1.0)

        # 3. Same-formula donor-centered off-diagonal gauge penalty (kills residual structural prior on table_perm!)
        # For every pair of distinct same-formula queries (i, j) in the batch, penalize squared deviation of
        # s_con(q_i, m_j) from row-mean over same-formula non-self molecules (detached tau so gauge never crushes tau!)
        if gauge_weight > 0.0:
            off_sf = same_grp & (~pos_mask)
            n_off = off_sf.sum(dim=1, keepdim=True)
            has_off2 = n_off >= 2
            s_scaled = tau.detach() * raw_cos
            s_off = torch.where(off_sf, s_scaled, 0.0)
            row_mean = s_off.sum(dim=1, keepdim=True) / n_off.clamp(min=1).float()
            # Column mean across queries sharing the SAME formula group (donor-centred structural bias!)
            # Compute per-query centered residual, then average across queries of each group for each molecule column
            s_cent = torch.where(off_sf & has_off2, s_scaled - row_mean, 0.0)
            # Squared mean across same-formula non-matching queries per molecule column `c`
            q_cnt_c = (off_sf & has_off2).sum(dim=0)  # (M,)
            has_c = q_cnt_c >= 2
            col_bias = s_cent.sum(dim=0) / q_cnt_c.clamp(min=1).float()
            l_gauge = (col_bias.square() * has_c.float()).sum() / has_c.float().sum().clamp(min=1.0)
        else:
            l_gauge = logits.new_zeros(())

        # 4. Auxiliary-only 7,168-bit CountFP BCE on positive molecules (discarded at score time!)
        if bit_head is not None and bit_weight > 0.0 and fp_idx is not None and fp_off is not None:
            p_nnz = int(pos_nnz) if pos_nnz is not None else int(fp_off[B].item())
            pos_counts = (fp_off[1 : B + 1] - fp_off[:B]).clamp(min=0)
            pos_rows = torch.repeat_interleave(row_idx, pos_counts, output_size=p_nnz)
            pos_dense = torch.zeros((B, FP_DIM), device=dev, dtype=torch.float32)
            if p_nnz > 0:
                pos_dense[pos_rows, fp_idx[:p_nnz].long().clamp(0, FP_DIM - 1)] = 1.0
            l_bit = bit_head(raw_spec, pos_dense)
        else:
            l_bit = logits.new_zeros(())

        if sigreg is not None and sigreg_weight > 0.0:
            rm = raw_mol[:B].float() if raw_mol is not None else zm[:B]
            l_sig = 0.5 * (sigreg(raw_spec.float()) + sigreg(rm))
        else:
            l_sig = logits.new_zeros(())

        total = l_bi + iso_weight * l_iso + gauge_weight * l_gauge + bit_weight * l_bit + sigreg_weight * l_sig
        stats = {
            "total": total.detach(),
            "bi": l_bi.detach(),
            "iso": l_iso.detach(),
            "gauge": l_gauge.detach(),
            "sig": l_sig.detach(),
            "bit": l_bit.detach(),
            "top1_bi": top1_bi.detach(),
            "top1_iso": top1_iso.detach(),
            "tau": tau.detach(),
        }
        return total, stats


def _load_v4_corpus_arrays(cfg: PretrainQBagConfig):
    """Load audited V4 corpus owners + audited same-formula rivals (+ optional leak-safe DB decoys) into NumPy CSRs."""
    corpus_dir = Path(cfg.corpus_dir)
    man_path = corpus_dir / "manifest.json"
    man_sha = receipt.file_digest(man_path)["sha256"] if man_path.exists() else ""

    mem = pl.read_parquet(corpus_dir / "members.parquet", columns=["mol_id", "group", "formula", "e180", "row", "spectra"])
    riv = pl.read_parquet(cfg.rivals_path, columns=["group", "row", "key"])

    owner_row = mem["row"].to_numpy().astype(np.int64)
    owner_group = mem["group"].to_numpy().astype(np.int64)
    owner_e180 = mem["e180"].to_numpy().astype(np.bool_)
    owner_mol_id = mem["mol_id"].to_numpy().astype(np.int64)
    spec_lists = mem["spectra"].to_list()
    spec_lens = np.fromiter((len(x) for x in spec_lists), dtype=np.int64, count=len(spec_lists))
    spec_off = np.zeros(len(spec_lens) + 1, dtype=np.int64)
    np.cumsum(spec_lens, out=spec_off[1:])
    spec_ids = np.fromiter((s for sub in spec_lists for s in sub), dtype=np.int64, count=int(spec_off[-1]))

    riv_row = riv["row"].to_numpy().astype(np.int64)
    riv_group = riv["group"].to_numpy().astype(np.int64)
    riv_hash = riv.select(pl.col("key").hash(seed=0).reinterpret(signed=True)).to_series().to_numpy().astype(np.int64)

    # Exact metric_key hash for every owner via data/corpus/structures.parquet (matches rivals & decoys 100%!)
    struct_path = ROOT / "data/corpus/structures.parquet"
    if struct_path.is_file():
        s_keys = pl.read_parquet(struct_path, columns=["key"])["key"]
        owner_hash = (
            pl.DataFrame({"key": s_keys.gather(owner_mol_id)})
            .select(pl.col("key").hash(seed=0).reinterpret(signed=True))
            .to_series()
            .to_numpy()
            .astype(np.int64)
        )
    else:
        max_row = max(int(owner_row.max()), int(riv_row.max())) + 1
        row_to_hash = np.zeros(max_row, dtype=np.int64)
        row_to_hash[riv_row] = riv_hash
        owner_hash = row_to_hash[owner_row].copy()
        miss = owner_hash == 0
        owner_hash[miss] = (owner_mol_id[miss] * np.int64(6364136223846793005) + np.int64(1442695040888963407))

    n_groups = max(int(owner_group.max()), int(riv_group.max())) + 1
    o_order = np.argsort(owner_group, kind="mergesort")
    o_grp_sorted = owner_group[o_order]
    grp_owner_counts = np.bincount(o_grp_sorted, minlength=n_groups)
    grp_owner_off = np.zeros(n_groups + 1, dtype=np.int64)
    np.cumsum(grp_owner_counts, out=grp_owner_off[1:])
    grp_owner_idx = o_order.astype(np.int64)

    non_e180_cnt = np.bincount(owner_group[~owner_e180], minlength=n_groups)
    e180_cnt = np.bincount(owner_group[owner_e180], minlength=n_groups)
    grp_non_e180_ids = np.flatnonzero(non_e180_cnt > 0).astype(np.int64)
    grp_e180_ids = np.flatnonzero(e180_cnt > 0).astype(np.int64)

    r_order = np.argsort(riv_group, kind="mergesort")
    r_grp_sorted = riv_group[r_order]
    riv_grp_counts = np.bincount(r_grp_sorted, minlength=n_groups)
    riv_grp_off = np.zeros(n_groups + 1, dtype=np.int64)
    np.cumsum(riv_grp_counts, out=riv_grp_off[1:])
    riv_rows_s = riv_row[r_order]
    riv_hashes_s = riv_hash[r_order]

    dec_grp_off = dec_rows_s = dec_hashes_s = None
    n_decoys_kept = 0
    if cfg.decoys_path and cfg.decoys_fp and cfg.k_decoys > 0:
        from casmi.holdout import held_out_keys

        blocked: set[str] = set()
        splits_dir = ROOT / "data/splits"
        if (splits_dir / "queries.parquet").is_file():
            blocked.update(held_out_keys(splits_dir).tolist())
        sg_held = ROOT / "data/bench/series-guard/v2/held-corpus.parquet"
        if sg_held.is_file():
            blocked.update(pl.read_parquet(sg_held, columns=["key"])["key"].drop_nulls().to_list())
        # Also block every eval query truth key in metric_key space (NP500, H1, W1) for airtight leak safety
        for eval_bags in (
            ROOT / "data/tmp/iso_unified_20261124/eval/w1/bags.parquet",
            ROOT / "data/tmp/iso_unified_20261124/eval/np500-k128/bags.parquet",
            ROOT / "data/tmp/iso_unified_20261124/eval/h1-k128/bags.parquet",
        ):
            if eval_bags.is_file():
                blocked.update(pl.read_parquet(eval_bags, columns=["truth_key"])["truth_key"].drop_nulls().to_list())
        blocked_s = pl.Series("_blk", list(blocked), dtype=pl.String).implode()
        grp_f = mem.select("group", "formula").unique(subset=["group"])
        dec = (
            pl.read_parquet(cfg.decoys_path, columns=["formula", "key", "source"])
            .with_row_index("_dec_row")
            .filter((pl.col("source") == "db") & (~pl.col("key").is_in(blocked_s)))
            .join(grp_f, on="formula", how="inner")
        )
        d_grp = dec["group"].to_numpy().astype(np.int64)
        d_row = dec["_dec_row"].to_numpy().astype(np.int64)
        d_hash = dec.select(pl.col("key").hash(seed=0).reinterpret(signed=True)).to_series().to_numpy().astype(np.int64)
        d_ord = np.argsort(d_grp, kind="mergesort")
        d_grp_s = d_grp[d_ord]
        dec_grp_counts = np.bincount(d_grp_s, minlength=n_groups)
        dec_grp_off = np.zeros(n_groups + 1, dtype=np.int64)
        np.cumsum(dec_grp_counts, out=dec_grp_off[1:])
        dec_rows_s = d_row[d_ord]
        dec_hashes_s = d_hash[d_ord]
        n_decoys_kept = len(dec_rows_s)

    return (
        {
            "owner_row": owner_row,
            "owner_group": owner_group,
            "owner_e180": owner_e180,
            "owner_key_hash": owner_hash,
            "spec_off": spec_off,
            "spec_ids": spec_ids,
            "grp_owner_off": grp_owner_off,
            "grp_owner_idx": grp_owner_idx,
            "grp_e180_ids": grp_e180_ids,
            "grp_non_e180_ids": grp_non_e180_ids,
            "riv_grp_off": riv_grp_off,
            "riv_rows": riv_rows_s,
            "riv_hashes": riv_hashes_s,
            "dec_grp_off": dec_grp_off,
            "dec_rows": dec_rows_s,
            "dec_hashes": dec_hashes_s,
        },
        {
            "corpus_manifest_sha256": man_sha,
            "n_owners": len(owner_row),
            "n_spectra": int(spec_off[-1]),
            "n_rivals": len(riv_row),
            "n_db_decoys": n_decoys_kept,
        },
    )


def run_train(cfg: PretrainQBagConfig) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "result.json"
    if cfg.resume and (run_dir / "ema_fixed.pt").is_file() and res_path.is_file():
        prev = json.loads(res_path.read_text())
        if int(prev.get("step", 0)) >= cfg.steps:
            print(f"Stage A pretrain already complete at step {prev['step']}/{cfg.steps}; skipping resume.", flush=True)
            return

    with usage.Scope() as scope:
        arrays, info = _load_v4_corpus_arrays(cfg)
        print(f"Loaded V4 audited corpus: {json.dumps(info)}", flush=True)

        mcfg = build_pretrain_model_config(cfg)
        model = IsoFormer(mcfg).to(device)
        # Keep ONLY Q_bag + MolContrastiveHead (spec + fp + log_tau_con) trainable during Stage A
        qbag_train_prefixes = (
            "adduct_emb.",
            "pol_emb.",
            "ce_mlp.",
            "peak_in.",
            "scan_pair_mlp.",
            "peak_energy_proj.",
            "scan_pair_energy_mlp.",
            "q_blocks.",
            "q_ln.",
            "mol_contrastive.spec_pool_q.",
            "mol_contrastive.spec_pool_v.",
            "mol_contrastive.spec_proj.",
            "mol_contrastive.fp_mlp.",
            "mol_contrastive.fp_emb.",
            "mol_contrastive.fp_proj.",
            "mol_contrastive.log_tau_con",
        )
        trainable_qbag: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            ok = name.startswith(qbag_train_prefixes)
            p.requires_grad_(ok)
            if ok:
                trainable_qbag.append(p)
        # Initialize contrastive temperature log_tau_con = log(14.0) (S1-P range)
        with torch.no_grad():
            model.mol_contrastive.log_tau_con.fill_(math.log(14.0))

        bit_head = None
        if cfg.bit_weight > 0.0:
            fp_sc_tmp = FpSidecar(Path(cfg.fp_sidecar))
            bit_probs = compute_corpus_bit_frequencies(fp_sc_tmp, arrays["owner_row"])
            bit_head = AuxBitHead(cfg.d_con, hidden=cfg.bit_hidden, bit_probs=bit_probs).to(device)

        net_all = nn.ModuleDict({"iso": model, **({"bit": bit_head} if bit_head is not None else {})})
        params = trainable_qbag + (list(bit_head.parameters()) if bit_head is not None else [])
        hid_set = {id(p) for p in hidden_matrices(model)}
        if bit_head is not None:
            hid_set.add(id(bit_head.net[0].weight))
        hidden = [p for p in params if id(p) in hid_set]
        scales = {id(model.mol_contrastive.log_tau_con): 5.0}
        opts = make_optimizers(net_all, hidden, cfg, lr_scale=scales, params=params)
        device_lrs(opts)
        ema = EMA(trainable_qbag, decay=cfg.ema_decay)

        start_step = 0
        if cfg.resume:
            rck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
            model.load_state_dict(rck["model_full"], strict=False)
            if bit_head is not None and rck.get("bit_head") is not None:
                bit_head.load_state_dict(rck["bit_head"])
            for o, osd in zip(opts, rck["optimizers"], strict=True):
                o.load_state_dict(osd)
            device_lrs(opts)
            ema.load_state_dict(rck["ema"])
            start_step = int(rck["step"])
            print(f"Resumed Stage A pretrain from {cfg.resume} at step {start_step}/{cfg.steps}", flush=True)
            del rck

        def _export_ema_sd() -> dict[str, torch.Tensor]:
            out_sd: dict[str, torch.Tensor] = {}
            with ema.applied():
                full_sd = model.state_dict()
                for k, v in full_sd.items():
                    if k.startswith(qbag_train_prefixes):
                        out_sd[k] = v.detach().cpu().clone()
            return out_sd

        def _save_progress(cur_step: int, *, final: bool = False) -> int:
            qbag_sd = _export_ema_sd()
            payload = {
                "model": qbag_sd,
                "model_config": asdict(mcfg),
                "train_config": asdict(cfg),
                "corpus": info,
                "step": cur_step,
            }
            save_atomic(payload, run_dir / ("ema_fixed.pt" if final else "ema_last.pt"))
            if not final:
                save_atomic(
                    {
                        "step": cur_step,
                        "model_full": {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(qbag_train_prefixes)},
                        "bit_head": {k: v.detach().cpu() for k, v in bit_head.state_dict().items()} if bit_head is not None else None,
                        "optimizers": [o.state_dict() for o in opts],
                        "ema": ema.state_dict(),
                        "model_config": asdict(mcfg),
                        "train_config": asdict(cfg),
                    },
                    run_dir / "ckpt_last.pt",
                )
            return len(qbag_sd)

        if cfg.compile and device.type == "cuda":
            for blk in model.q_blocks:
                blk.compile(dynamic=True)
            if model.mol_contrastive.fp_mlp is not None:
                model.mol_contrastive.fp_mlp.compile(dynamic=True)

        sigreg = None
        if cfg.sigreg_weight > 0.0:
            from casmi.inverse.objectives import SIGReg

            sigreg = SIGReg(slices=64).to(device)

        ds = CorpusBagStream(
            **arrays,
            spectra_dir=Path(cfg.spectra_dir),
            fp_sidecar_dir=Path(cfg.fp_sidecar),
            decoys_fp_dir=Path(cfg.decoys_fp) if cfg.decoys_fp else None,
            cfg=PretrainQBagConfig(**{**asdict(cfg), "seed": cfg.seed + start_step}),
        )
        n_workers = min(cfg.workers, max(1, grant() - 1))
        loader = DataLoader(ds, batch_size=None, num_workers=n_workers, pin_memory=device.type == "cuda", prefetch_factor=4)

        warmup_steps = max(100, int(cfg.steps * cfg.warmup_frac))
        log_path = run_dir / "train.jsonl"
        (run_dir / "config.json").write_text(
            json.dumps({"train_config": asdict(cfg), "model_config": asdict(mcfg), "corpus": info}, indent=2) + "\n"
        )

        model.train()
        if bit_head is not None:
            bit_head.train()
        t0 = time.monotonic()
        stat_keys = ("total", "bi", "iso", "gauge", "sig", "bit", "top1_bi", "top1_iso", "tau")
        acc_t = torch.zeros(len(stat_keys), device=device, dtype=torch.float32)
        acc_n = 0

        it = iter(loader)
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

        def _to_dev(b: dict[str, torch.Tensor | int]) -> dict[str, torch.Tensor | int]:
            return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}

        if stream is not None:
            with torch.cuda.stream(stream):
                nxt = _to_dev(next(it))
        else:
            nxt = _to_dev(next(it))

        last_step = start_step
        for step in range(start_step + 1, cfg.steps + 1):
            if stream is not None:
                torch.cuda.current_stream(device).wait_stream(stream)
                batch = nxt
                for v in batch.values():
                    if isinstance(v, torch.Tensor):
                        v.record_stream(torch.cuda.current_stream(device))
                if step < cfg.steps:
                    with torch.cuda.stream(stream):
                        nxt = _to_dev(next(it))
            else:
                batch = nxt
                if step < cfg.steps:
                    nxt = _to_dev(next(it))

            for opt in opts:
                opt.zero_grad(set_to_none=True)

            M = batch["mol_hashes"].shape[0]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                qp, qs, _, _, _ = model.encode_qbag_peaks(
                    batch["mz"],
                    batch["pmz"],
                    batch["w"],
                    batch["valid"],
                    batch["scan_idx"],
                    batch["adduct"],
                    batch["polarity"],
                    batch["ce"],
                    batch["scan_valid"],
                    batch["scan_adduct"],
                    batch["scan_polarity"],
                    batch["scan_ce"],
                    scan_energy=batch["scan_energy"],
                )
                z_spec, raw_spec = model.mol_contrastive.encode_spec(qp, qs, batch["valid"])
                fp_d, _ = model.mol_contrastive.encode_fp(batch["fp_idx"], batch["fp_val"], batch["fp_off"], M)
                z_mol = F.normalize(fp_d, dim=-1, eps=1e-6)

            loss, stats = compute_pretrain_loss(
                z_spec,
                raw_spec,
                z_mol,
                model.mol_contrastive.log_tau_con,
                batch["pos_groups"],
                batch["pos_hashes"],
                batch["mol_groups"],
                batch["mol_hashes"],
                csls_alpha=cfg.csls_alpha,
                iso_weight=cfg.iso_weight,
                gauge_weight=cfg.gauge_weight,
                max_log_tau=cfg.max_log_tau,
                raw_mol=fp_d,
                sigreg=sigreg,
                sigreg_weight=cfg.sigreg_weight,
                bit_head=bit_head,
                bit_weight=cfg.bit_weight,
                fp_idx=batch["fp_idx"],
                fp_off=batch["fp_off"],
                pos_nnz=int(batch["pos_nnz"]),
            )
            loss.backward()
            lrs = lr_at(step - 1, cfg.steps, warmup_steps, cfg) / cfg.lr
            gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            set_lr_scale(opts, lrs)
            for opt in opts:
                opt.step()
            ema.update()
            last_step = step

            acc_t.add_(torch.stack([stats[k].float() for k in stat_keys]))
            acc_n += 1

            hit_stop = cfg.stop_after_sec > 0.0 and (time.monotonic() - t0) >= cfg.stop_after_sec
            if step % cfg.log_every == 0 or step == cfg.steps or hit_stop:
                vals = (acc_t / max(acc_n, 1)).tolist()
                rec = {
                    "step": step,
                    "lr_scale": round(lrs, 4),
                    "grad_norm": round(float(gnorm.item()), 3),
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    **{k: round(v, 4) for k, v in zip(stat_keys, vals, strict=True)},
                }
                print(f"step {step}/{cfg.steps}: {json.dumps(rec)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                acc_t.zero_()
                acc_n = 0

            if cfg.save_every > 0 and step < cfg.steps and step % cfg.save_every == 0:
                _save_progress(step, final=False)
            if hit_stop and step < cfg.steps:
                _save_progress(step, final=False)
                print(f"Stopped cleanly at step {step}/{cfg.steps} (stop_after_sec={cfg.stop_after_sec})", flush=True)
                return

        n_tensors = _save_progress(last_step, final=True)
        res = {
            "step": last_step,
            "checkpoint": "ema_fixed.pt",
            "elapsed_s": round(time.monotonic() - t0, 1),
            "n_tensors": n_tensors,
            "usage": scope.report(),
        }
        (run_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
        print("PRETRAIN DONE:", json.dumps(res), flush=True)


@torch.no_grad()
def _score_panel_standalone(
    model: IsoFormer,
    bags_df: pl.DataFrame,
    cands_df: pl.DataFrame,
    spectra_dir: Path,
    fp_sidecar_dir: Path,
    device: torch.device,
    *,
    p_max: int = 160,
    s_max: int = 12,
    trunc_top30: bool = False,
) -> pl.DataFrame:
    """Fast standalone `s_con = <z_spec, z_mol>` scoring on any bag panel (zero Omni/Graphormer, ~3s per panel!)."""
    sp_off = np.load(spectra_dir / "off.npy", mmap_mode="r")
    sp_mz = np.load(spectra_dir / "mz.npy", mmap_mode="r")
    sp_w = np.load(spectra_dir / "w.npy", mmap_mode="r")
    sp_pmz = np.load(spectra_dir / "precursor_mz.npy", mmap_mode="r")
    sp_add = np.load(spectra_dir / "adduct_id.npy", mmap_mode="r")
    sp_ce = np.load(spectra_dir / "ce.npy", mmap_mode="r")
    sp_charge = np.load(spectra_dir / "charge.npy", mmap_mode="r")
    fp_sc = FpSidecar(fp_sidecar_dir)

    # 1. Encode all unique candidate molecules once via dense bf16 GEMM fp_mlp!
    row_col = "row" if "row" in cands_df.columns else "mol_row"
    uniq_rows = cands_df[row_col].unique().sort().to_numpy().astype(np.int64)
    row_to_u = {int(r): i for i, r in enumerate(uniq_rows)}
    d_con = model.cfg.d_con
    z_mol_all = np.zeros((len(uniq_rows), d_con), dtype=np.float32)
    chunk_m = 4096
    for i0 in range(0, len(uniq_rows), chunk_m):
        sub_r = uniq_rows[i0 : i0 + chunk_m]
        fi, fv, fo = fp_sc.gather(sub_r)
        fp_d, _ = model.mol_contrastive.encode_fp(
            torch.from_numpy(fi.astype(np.int32)).to(device),
            torch.from_numpy(fv).to(device),
            torch.from_numpy(fo).to(device),
            len(sub_r),
        )
        z_mol_all[i0 : i0 + len(sub_r)] = F.normalize(fp_d, dim=-1, eps=1e-6).cpu().numpy()

    # 2. Encode all query bags via Q_bag + encode_spec
    bid_col = "bag_id" if "bag_id" in bags_df.columns else "qid"
    bids = bags_df[bid_col].to_numpy()
    spec_lists = bags_df["spectra"].to_list()
    B_tot = len(bids)
    z_spec_all = np.zeros((B_tot, d_con), dtype=np.float32)
    chunk_b = 128
    for b0 in range(0, B_tot, chunk_b):
        b1 = min(B_tot, b0 + chunk_b)
        B = b1 - b0
        mz = np.zeros((B, p_max), dtype=np.float64)
        pmz = np.zeros((B, p_max), dtype=np.float32)
        w = np.zeros((B, p_max), dtype=np.float32)
        valid = np.zeros((B, p_max), dtype=np.bool_)
        scan_idx = np.zeros((B, p_max), dtype=np.int64)
        adduct = np.zeros((B, p_max), dtype=np.int64)
        polarity = np.zeros((B, p_max), dtype=np.int64)
        ce = np.full((B, p_max, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_valid = np.zeros((B, s_max), dtype=np.bool_)
        s_add = np.zeros((B, s_max), dtype=np.int64)
        s_pol = np.zeros((B, s_max), dtype=np.int64)
        s_ce = np.full((B, s_max, MAX_CE_VALUES), np.nan, dtype=np.float32)
        s_energy = np.zeros((B, s_max, 4), dtype=np.float32)

        for loc_i, gi in enumerate(range(b0, b1)):
            sids = np.asarray(spec_lists[gi][:s_max], dtype=np.int64)
            if len(sids) == 0:
                continue
            t_flags = np.full(len(sids), trunc_top30, dtype=np.bool_)
            t_floors = np.full(len(sids), 0.01, dtype=np.float32)
            t_ks = np.full(len(sids), 30, dtype=np.int64)
            _pack_scan_bag_numba(
                sids, sp_off, sp_mz, sp_w, sp_pmz, sp_add, sp_ce, sp_charge,
                p_max, s_max, t_flags, t_floors, t_ks,
                mz, pmz, w, valid, scan_idx, adduct, polarity, ce,
                s_valid, s_add, s_pol, s_ce, s_energy, loc_i,
            )

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            qp, qs, _, _, _ = model.encode_qbag_peaks(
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
                scan_energy=torch.from_numpy(s_energy).to(device),
            )
            zs, _ = model.mol_contrastive.encode_spec(qp, qs, torch.from_numpy(valid).to(device))
        z_spec_all[b0:b1] = zs.cpu().numpy()

    # 3. Dot product for every candidate row
    bid_to_i = {int(b): i for i, b in enumerate(bids)} if np.issubdtype(bids.dtype, np.integer) else {str(b): i for i, b in enumerate(bids)}
    c_bids = cands_df[bid_col].to_numpy()
    c_rows = cands_df[row_col].to_numpy().astype(np.int64)
    bi_arr = np.array([bid_to_i[int(b) if np.issubdtype(bids.dtype, np.integer) else str(b)] for b in c_bids], dtype=np.int64)
    mi_arr = np.array([row_to_u[int(r)] for r in c_rows], dtype=np.int64)
    scores = (z_spec_all[bi_arr] * z_mol_all[mi_arr]).sum(axis=-1).astype(np.float32)
    return cands_df.with_columns(pl.Series("s_con", scores))


def _mrr25_from_df(df: pl.DataFrame, bid_col: str, truth_col: str, score_col: str = "s_con") -> float:
    r = df.with_columns(pl.col(score_col).rank(method="average", descending=True).over(bid_col).alias("_rk"))
    t = r.filter(pl.col(truth_col)).group_by(bid_col).agg(pl.col("_rk").min().alias("_rk"))
    mrr = t.select(pl.when(pl.col("_rk") <= 25).then(1.0 / pl.col("_rk")).otherwise(0.0).mean()).item()
    return float(mrr or 0.0)


def run_eval_gate(ckpt_path: Path, out_path: Path | None = None) -> dict:
    """Run the 30-second standalone hard gate (NP500, table_perm <= 0.10, H1, W1 + orthogonality, top30 shift < 0.10)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = IsoFormerConfig(**ck["model_config"])
    model = IsoFormer(mcfg).to(device)
    model.load_pretrained_qbag(ck["model"], anchor=False, zero_init_mol=True)
    model.eval()

    results: dict = {"ckpt": str(ckpt_path), "step": ck.get("step")}
    fp_root = ROOT / "data/tmp/gemini_20261125/fp_sidecars"
    wide = ROOT / "data/tmp/iso_rag_20261125/wide-donors"

    # 1. NP500-K128 & H1-K128 (join exact is_true from read-table/table.parquet!)
    for name, bdir, fp_name in [
        ("np500_k128", wide / "np500-k128-input", "np500"),
        ("h1_k128", wide / "h1-k128-input", "h1-k128"),
    ]:
        bags = pl.read_parquet(bdir / "bags.parquet")
        cands = pl.read_parquet(bdir / "lists_s3.parquet")
        rt = pl.read_parquet(bdir / "read-table/table.parquet", columns=["qid", "row", "is_true"]).group_by(
            ["qid", "row"]
        ).agg(pl.col("is_true").any())
        cands = cands.join(rt.cast({"qid": cands.schema["qid"], "row": cands.schema["row"]}), on=["qid", "row"], how="left").with_columns(
            pl.col("is_true").fill_null(False)
        )
        scored = _score_panel_standalone(model, bags, cands, bdir / "read-table/spectra", fp_root / fp_name, device)
        results[name] = {"mrr25": round(_mrr25_from_df(scored, "bag_id", "is_true"), 5), "bags": bags.height}

    # 2. True np500/table vs np500/table_perm (kin2 top-64 proposal — MUST pass <= 0.10!)
    arch = ROOT / "data/tmp/verifier_20261122/np500"
    for name in ("table", "table_perm"):
        tdir = arch / name
        qdf = pl.read_parquet(tdir / "queries.parquet")
        tdf = pl.read_parquet(tdir / "table.parquet")
        prop = pl.read_parquet(tdir / "scores/kin2.parquet")
        # Top-64 per qid by kin2 proposal (exact match with eval.py score-table --pool db --mode topk --topk 64)
        if "pool" in tdf.columns:
            tdf = tdf.filter(pl.col("pool") == "db")
        sc_col = "score" if "score" in prop.columns else [c for c in prop.columns if c not in ("qid", "ik14", "row", "key")][0]
        join_cols = [c for c in ("qid", "row", "ik14") if c in tdf.columns and c in prop.columns]
        sub = tdf.join(prop.select(*join_cols, pl.col(sc_col).alias("_prop")), on=join_cols, how="inner")
        sub = sub.with_columns(pl.col("_prop").rank(method="ordinal", descending=True).over("qid").alias("_prk")).filter(pl.col("_prk") <= 64)
        scored = _score_panel_standalone(model, qdf, sub, tdir / "spectra", fp_root / "np500", device)
        t_col = "is_true" if "is_true" in scored.columns else "is_truth"
        results[f"np500_{name}_k64"] = {"mrr25": round(_mrr25_from_df(scored, "qid", t_col), 5), "queries": qdf.height}

    # 3. W1 Copy-Qual + disjoint_1713 + pub_c2_disj + orthogonality vs E2E v4 + top30 density-shift intervention!
    w1_in = wide / "w1-input"
    w1_bags = pl.read_parquet(w1_in / "bags.parquet")
    w1_cands = pl.read_parquet(w1_in / "lists_s3.parquet")
    w1_sc = _score_panel_standalone(
        model, w1_bags, w1_cands, ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra", fp_root / "w1", device
    )
    w1_trunc = _score_panel_standalone(
        model, w1_bags, w1_cands, ROOT / "data/tmp/iso_unified_20261124/w1-packed/spectra", fp_root / "w1", device, trunc_top30=True
    )
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.w1_autopsy.inputs import load
    from scripts.w1_autopsy.report import rank

    pack = load(ROOT / "data", include_v3=True)
    e2e_path = ROOT / "data/tmp/gemini_20261125/e2e_v7/w1.parquet"
    if not e2e_path.is_file():
        e2e_path = ROOT / "data/tmp/gemini_20261125/e2e_v5/w1.parquet"
    e2e = pl.read_parquet(e2e_path, columns=["bag_id", "qid", "ik14", "score"]).rename({"score": "e2e_ref"})
    s_agg = w1_sc.group_by(["bag_id", "ik14"]).agg(pl.col("s_con").max().alias("pre_s_con"))
    t_agg = w1_trunc.group_by(["bag_id", "ik14"]).agg(pl.col("s_con").max().alias("pre_trunc"))
    df = pack.rows.join(e2e, on=["bag_id", "qid", "ik14"], how="inner").join(s_agg, on=["bag_id", "ik14"], how="left").join(
        t_agg, on=["bag_id", "ik14"], how="left"
    ).with_columns(pl.col("pre_s_con").fill_null(0.0), pl.col("pre_trunc").fill_null(0.0))

    # Measure top30 density-shift on dense e180 queries (in within-bag z units: target |shift| < 0.10!)
    z_full = (pl.col("pre_s_con") - pl.col("pre_s_con").mean().over("bag_id")) / pl.col("pre_s_con").std(ddof=0).over("bag_id").clip(lower_bound=1e-6)
    z_tr = (pl.col("pre_trunc") - pl.col("pre_trunc").mean().over("bag_id")) / pl.col("pre_trunc").std(ddof=0).over("bag_id").clip(lower_bound=1e-6)
    df = df.with_columns(z_full.alias("_zf"), z_tr.alias("_zt"))
    df = df.with_columns(
        (pl.col("e2e_ref") + 0.5 * pl.col("e2e_ref").std(ddof=0).over("bag_id") * pl.col("_zf")).alias("e2e_plus_pre50")
    )
    per = rank(pack.queries, df, ("e2e_ref", "pre_s_con", "pre_trunc", "e2e_plus_pre50"))
    strict = per.filter("guarded")
    disj = strict.filter(~pl.col("any_candidate_identity_donor"))
    pubc2 = disj.filter((pl.col("pool") == "pub") & (pl.col("cls") == "C2"))
    npc2 = disj.filter((pl.col("pool") == "np") & (pl.col("cls") == "C2"))

    # Compute top30 shift on e180 queries between member vs non-member candidates if available
    q_e180 = pack.queries.filter(pl.col("guarded") & (pl.col("pool") == "e180")).select("bag_id")
    e180_rows = df.join(q_e180, on="bag_id", how="inner")
    top30_mae = float((e180_rows["_zt"] - e180_rows["_zf"]).abs().mean()) if e180_rows.height else 0.0
    top30_corr = float(np.corrcoef(e180_rows["_zf"].to_numpy(), e180_rows["_zt"].to_numpy())[0, 1]) if e180_rows.height else 1.0

    results["w1"] = {
        "ref_ckpt": e2e_path.parent.name,
        "strict_2736": {k: round(float(strict[k].mean()), 5) for k in ("e2e_ref", "pre_s_con", "pre_trunc", "e2e_plus_pre50")},
        "disjoint_1713": {k: round(float(disj[k].mean()), 5) for k in ("e2e_ref", "pre_s_con", "pre_trunc", "e2e_plus_pre50")},
        "pub_c2_disj": {k: round(float(pubc2[k].mean()), 5) for k in ("e2e_ref", "pre_s_con", "e2e_plus_pre50")},
        "np_c2_disj": {k: round(float(npc2[k].mean()), 5) for k in ("e2e_ref", "pre_s_con", "e2e_plus_pre50")},
        "top30_e180_z_mae": round(top30_mae, 4),
        "top30_e180_z_corr": round(top30_corr, 4),
    }
    print("STANDALONE GATE RESULT:", json.dumps(results, indent=2), flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage A full-corpus pretraining of native IsoFormer Q_bag + MolContrastiveHead")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("train")
    sp.add_argument("--run-dir", default="runs/isoformer/pretrain-qbag-v1")
    sp.add_argument("--decoys-path", default="")
    sp.add_argument("--decoys-fp", default="")
    sp.add_argument("--k-decoys", type=int, default=0)
    sp.add_argument("--p-max", type=int, default=128)
    sp.add_argument("--s-max", type=int, default=4)
    sp.add_argument("--single-scan-prob", type=float, default=0.35)
    sp.add_argument("--fp-mlp-dropout", type=float, default=0.0)
    sp.add_argument("--steps", type=int, default=20000)
    sp.add_argument("--batch-bags", type=int, default=256)
    sp.add_argument("--k-rivals", type=int, default=8)
    sp.add_argument("--e180-share", type=float, default=0.30)
    sp.add_argument("--ce-dropout", type=float, default=0.50)
    sp.add_argument("--trunc-prob", type=float, default=0.40)
    sp.add_argument("--csls-alpha", type=float, default=1.0)
    sp.add_argument("--iso-weight", type=float, default=0.50)
    sp.add_argument("--gauge-weight", type=float, default=0.15)
    sp.add_argument("--sigreg-weight", type=float, default=0.0)
    sp.add_argument("--max-log-tau", type=float, default=4.0)
    sp.add_argument("--bit-weight", type=float, default=0.50)
    sp.add_argument("--lr", type=float, default=5e-4)
    sp.add_argument("--muon-lr", type=float, default=5e-3)
    sp.add_argument("--weight-decay", type=float, default=0.03)
    sp.add_argument("--muon-wd", type=float, default=0.03)
    sp.add_argument("--workers", type=int, default=2)
    sp.add_argument("--save-every", type=int, default=2000)
    sp.add_argument("--stop-after-sec", type=float, default=0.0)
    sp.add_argument("--resume", default="")
    sp.add_argument("--no-compile", action="store_true")
    sp.add_argument("--seed", type=int, default=0)

    eg = sub.add_parser("eval-gate")
    eg.add_argument("--ckpt", type=Path, required=True)
    eg.add_argument("--out", type=Path, default=None)

    args = p.parse_args(argv)
    if args.cmd == "train":
        cfg = PretrainQBagConfig(
            run_dir=args.run_dir,
            decoys_path=args.decoys_path,
            decoys_fp=args.decoys_fp,
            k_decoys=args.k_decoys,
            p_max=args.p_max,
            s_max=args.s_max,
            single_scan_prob=args.single_scan_prob,
            fp_mlp_dropout=args.fp_mlp_dropout,
            steps=args.steps,
            batch_bags=args.batch_bags,
            k_rivals=args.k_rivals,
            e180_share=args.e180_share,
            ce_dropout=args.ce_dropout,
            trunc_prob=args.trunc_prob,
            csls_alpha=args.csls_alpha,
            iso_weight=args.iso_weight,
            gauge_weight=args.gauge_weight,
            sigreg_weight=args.sigreg_weight,
            max_log_tau=args.max_log_tau,
            bit_weight=args.bit_weight,
            lr=args.lr,
            muon_lr=args.muon_lr,
            weight_decay=args.weight_decay,
            muon_wd=args.muon_wd,
            workers=args.workers,
            save_every=args.save_every,
            stop_after_sec=args.stop_after_sec,
            resume=args.resume,
            compile=not args.no_compile,
            seed=args.seed,
        )
        run_train(cfg)
    else:
        run_eval_gate(args.ckpt, args.out)


if __name__ == "__main__":
    main()
