"""SpecGen v3: Centered MaxRL + Frozen `SpecUni`-Verifier RIPO on Formula-Constrained Rollouts (Zero DPO).

Implements:
  1. Centered MaxRL advantage (`arXiv 2602.02710` Algorithm 1):
     exact zero-mean per-query `r / mean(r) - 1` on binary exact-match / high-Tanimoto discovery,
     dropping all-miss groups with no std normalization.
  2. Dense frozen `SpecUni` physics verifier advantage (`ll_fwd + r_cross` from
     `runs/specuni/data10x_v1_c1rag/ema_stage2b.pt`, `NoRAG`, `SpecDenoise ABC`), zero-disk
     in-memory `FastBagPacker` + `run_unified_step_from_raw`, with duplicate-wrong and invalid
     rollout penalties, strictly re-centered per query.
  3. RIPO Fisher-isometric probability-dependent clipping (`arXiv 2607.10169`) in Fisher-Rao
     geodesic coordinates `theta(p) = 2 * arcsin(sqrt(p))` + exact full-vocabulary categorical
     KL anchor to the frozen reference checkpoint (`beta_kl = 0.05`).
  4. Strictly V4-clean real MS/MS RL query pool (`50%` general `<450 Da` + `50%` heavy `>=450 Da`,
     `0` overlap across all 8 forbidden sets via `assert_zero_exposure`, NEVER touching sealed H2).

ZERO DPO, ZERO NIST, ZERO third-party weights, ZERO `pc_sids`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import inchi, rdFingerprintGenerator

from casmi import compile_cache
from casmi.aligned.pack import WriterPack
from casmi.chem import ELEMENT_MASSES
from casmi.e2s.kpack import (
    _FULL,
    CODE_GROUP,
    PackedSpectra,
    _copy_same,
    _pair_codes,
    _sort_formulas,
)
from casmi.molstore import MolRecord, process_smiles
from casmi.specuni.data import FastBagPacker, run_unified_step_from_raw
from casmi.specuni.denoise import DenoiseConfig
from casmi.specuni.train import _build_adduct_map, _move_to_dev
from casmi.v8_unify.serve_specuni import load_specuni_checkpoint
from casmi.writer.specgen import build_v4_clean_wpack_filter

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 1. Centered MaxRL (arXiv 2602.02710) + Dense SpecUni Physics Advantage
# ---------------------------------------------------------------------------


def centered_maxrl_advantage(hits: torch.Tensor) -> torch.Tensor:
    """Centered MaxRL Algorithm 1 advantage on binary discovery indicators `hits` of shape `(B, G)`.

    For each query `b` with `K = sum(hits[b])`:
      - If `0 < K < G`: `A[b, g] = hits[b, g] / (K / G) - 1.0`
        (gives `+G/K - 1` to hits, `-1` to misses; exact zero mean per query, no std division).
      - If `K == 0` (all-miss) or `K == G` (all-hit): `A[b, :] = 0.0`.
    """
    r = hits.float()
    if r.ndim != 2:
        raise ValueError(f"Expected 2D (B, G) hits tensor, got shape {tuple(r.shape)}")
    mean_r = r.mean(dim=-1, keepdim=True)
    active = (mean_r > 0.0) & (mean_r < 1.0)
    safe_mean = torch.where(active, mean_r, torch.ones_like(mean_r))
    adv = torch.where(active, (r / safe_mean) - 1.0, torch.zeros_like(r))
    return adv


def dense_physics_advantage(
    r_phys: torch.Tensor,
    valid_mask: torch.Tensor,
    duplicate_wrong_mask: torch.Tensor | None = None,
    *,
    invalid_penalty_z: float = 1.25,
    dup_wrong_penalty: float = 0.25,
    clip_z: float = 3.0,
) -> torch.Tensor:
    """Within-query z-normalized `SpecUni` (`ll_fwd + r_cross`) advantage, strictly zero-mean per query.

    Valid finite rollouts are z-normalized within each query and clipped to `[-clip_z, clip_z]`.
    Invalid / dead-end rollouts receive `-invalid_penalty_z` whenever at least one valid rollout
    exists in the group. Optional `duplicate_wrong_mask` subtracts `dup_wrong_penalty` from
    repeated wrong keys before final per-query re-centering.
    """
    if r_phys.ndim != 2 or valid_mask.shape != r_phys.shape:
        raise ValueError(f"Shape mismatch: r_phys={tuple(r_phys.shape)}, valid_mask={tuple(valid_mask.shape)}")
    B, G = r_phys.shape
    out = torch.zeros((B, G), dtype=torch.float32, device=r_phys.device)
    rp = r_phys.float()
    vm = valid_mask.bool() & torch.isfinite(rp)

    for b in range(B):
        v = vm[b]
        n_v = int(v.sum().item())
        if n_v == 0:
            continue
        vals = rp[b, v]
        if n_v >= 2:
            mu = vals.mean()
            sd = vals.std(unbiased=False)
            if float(sd.item()) > 1e-6:
                z_v = ((vals - mu) / sd).clamp(-clip_z, clip_z)
            else:
                z_v = torch.zeros_like(vals)
        else:
            z_v = torch.zeros_like(vals)

        row = torch.full((G,), -float(invalid_penalty_z), dtype=torch.float32, device=r_phys.device)
        row[v] = z_v
        if duplicate_wrong_mask is not None:
            dw = duplicate_wrong_mask[b].bool() & v
            if dw.any():
                row = row - float(dup_wrong_penalty) * dw.float()
        row = row - row.mean()
        out[b] = row
    return out


# ---------------------------------------------------------------------------
# 2. RIPO Fisher-Isometric Clipping (arXiv 2607.10169) + Exact Categorical KL
# ---------------------------------------------------------------------------


def ripo_ratio_bounds(p_old: torch.Tensor, delta: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Fisher-Rao geodesic probability-dependent ratio bounds `[r_lo, r_hi]` for RIPO.

    In Fisher-Rao coordinates `theta(p) = 2 * arcsin(sqrt(p))`, stepping by `+-delta` yields
    `p_lo = sin^2(clip(theta - delta, 0, pi) / 2)` and `p_hi = sin^2(clip(theta + delta, 0, pi) / 2)`.
    """
    if delta <= 0.0:
        ones = torch.ones_like(p_old, dtype=torch.float32)
        return ones, ones
    p_safe = p_old.float().clamp(1e-3, 1.0 - 1e-6)
    theta = 2.0 * torch.asin(torch.sqrt(p_safe))
    p_lo = torch.sin(0.5 * (theta - float(delta)).clamp(0.0, math.pi)).square()
    p_hi = torch.sin(0.5 * (theta + float(delta)).clamp(0.0, math.pi)).square()
    r_lo = (p_lo / p_safe).clamp(max=1.0)
    r_hi = (p_hi / p_safe).clamp(min=1.0)
    return r_lo, r_hi


def ripo_kl_loss(
    logits: torch.Tensor,
    log_p_old: torch.Tensor,
    ref_logits: torch.Tensor,
    targets: torch.Tensor,
    advantages: torch.Tensor,
    pad_id: int,
    *,
    delta: float = 0.05,
    beta_kl: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-token RIPO Fisher-isometric clipped surrogate + exact full-vocab categorical KL.

    Parameters
    ----------
    logits:
        Current policy logits `(N, L, V)` where `N = B * G`.
    log_p_old:
        Frozen behavior token log-probabilities `(N, L)` at `targets` (detached).
    ref_logits:
        Frozen reference checkpoint (`best.pt`) logits `(N, L, V)` (detached).
    targets:
        Rollout target token IDs `(N, L)`.
    advantages:
        Per-rollout scalar advantages `(N,)` (already zero-mean per query).
    pad_id:
        Padding token ID to mask out.
    delta:
        RIPO Fisher-Rao trust-region radius (default `0.05`).
    beta_kl:
        Exact KL anchor coefficient to frozen reference policy (default `0.05`).
    """
    log_p = F.log_softmax(logits.float(), dim=-1)
    ref_log_p = F.log_softmax(ref_logits.detach().float(), dim=-1)
    valid = targets != int(pad_id)
    valid_f = valid.float()
    tok_cnt = valid_f.sum(dim=1).clamp(min=1.0)

    safe_tgt = torch.where(valid, targets.long(), torch.zeros_like(targets, dtype=torch.long))
    log_p_cur = log_p.gather(-1, safe_tgt[..., None]).squeeze(-1)
    lp_old = log_p_old.detach().float()

    log_ratio = (log_p_cur - lp_old).clamp(-4.0, 4.0)
    ratio = torch.exp(log_ratio)
    p_old = torch.exp(lp_old.clamp(-20.0, 0.0))
    r_lo, r_hi = ripo_ratio_bounds(p_old, delta=delta)
    ratio_clip = torch.clamp(ratio, min=r_lo, max=r_hi)

    adv = advantages.detach().float()[:, None]
    surr1 = ratio * adv
    surr2 = ratio_clip * adv
    surr_min = torch.minimum(surr1, surr2)
    # Dual-clip safety for negative advantages: prevents rare grammar-forced tokens (ratio >> 1) from exploding pg_loss
    surr_tok = torch.where(adv < 0.0, torch.maximum(surr_min, 3.0 * adv), surr_min) * valid_f
    surr_seq = surr_tok.sum(dim=1) / tok_cnt
    pg_loss = -surr_seq.mean()

    # Exact full-vocabulary symmetric Jeffreys KL: 0.5 * (KL(pi || pi_ref) + KL(pi_ref || pi)) >= 0
    # Forward KL prevents hallucinating outside pi_ref; reverse KL prevents mode-collapse / Pass@K NLL drift.
    probs_cur = torch.exp(log_p)
    probs_ref = torch.exp(ref_log_p)
    kl_fwd = (probs_cur * (log_p - ref_log_p)).sum(dim=-1).clamp(min=0.0)
    kl_rev = (probs_ref * (ref_log_p - log_p)).sum(dim=-1).clamp(min=0.0)
    kl_tok = 0.5 * (kl_fwd + kl_rev) * valid_f
    kl_seq = kl_tok.sum(dim=1) / tok_cnt
    kl_loss = kl_seq.mean()

    total_loss = pg_loss + float(beta_kl) * kl_loss

    with torch.no_grad():
        n_tok = valid_f.sum().clamp(min=1.0)
        clipped = ((ratio < r_lo) | (ratio > r_hi)) & valid
        metrics = {
            "total_loss": float(total_loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "clip_frac": float(clipped.float().sum().item() / n_tok.item()),
            "mean_ratio": float((ratio * valid_f).sum().item() / n_tok.item()),
            "max_kl": float(kl_seq.max().item()) if kl_seq.numel() else 0.0,
        }
    return total_loss, metrics


def supervised_ce_replay_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """Pure hard teacher-forced CE replay loss on ground-truth V4-clean SMILES tokens.

    Anchors the policy's log-likelihood calibration during RL so logits do not sharpen and
    collapse multi-temperature Pass@K / union diversity.
    """
    return F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1).long(),
        ignore_index=int(pad_id),
    )


# ---------------------------------------------------------------------------
# 3. Zero-Disk In-Memory `PackedStore` + `PackedSpectra` + `SpecUni` Verifier
# ---------------------------------------------------------------------------


class InMemoryPackedStore:
    """Zero-disk in-memory `PackedStore`-compatible adapter over a list of `MolRecord`s.

    Exposes the exact array attributes and `column_copies` interface expected by `FastBagPacker`
    and `Costs.of`, with mass-sorted formulas and precomputed shortest-path pair codes.
    """

    def __init__(self, records: list[MolRecord]):
        n = len(records)
        self.part = None
        self._mapped: dict[str, np.ndarray] = {}
        self.status = np.array([r.status for r in records], dtype=np.int8)

        def _cat(attr: str, dtype, tail_shape: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
            lens = np.array([len(getattr(r, attr)) for r in records], dtype=np.int64)
            off = np.r_[0, np.cumsum(lens)].astype(np.int64)
            if int(off[-1]) == 0:
                arr = np.zeros((0, *tail_shape), dtype=dtype)
            else:
                arr = np.concatenate([np.asarray(getattr(r, attr), dtype=dtype) for r in records], axis=0)
            return arr, off

        self.atom_feat, self.atom_off = _cat("atom_feat", np.int8, (9,))
        self.bonds, self.bond_off = _cat("bonds", np.int16, (2,))
        self.bond_feat, _ = _cat("bond_feat", np.int8, (3,))
        self.frag_lo, self.frag_off = _cat("frag_lo", np.uint64)
        self.frag_hi, _ = _cat("frag_hi", np.uint64)
        self.frag_cuts, _ = _cat("frag_cuts", np.int8)
        self.frag_cut_bonds, _ = _cat("frag_cut_bonds", np.int16, (3,))
        frag_formula, _ = _cat("frag_formula", np.int32)
        formulas, self.formula_off = _cat("formulas", np.int16, (16,))
        formula_mass, _ = _cat("formula_mass", np.float64)

        # Sort formulas per molecule by ascending mass & remap frag_formula in place (exact kpack parity)
        if len(formula_mass) > 0:
            order = _sort_formulas(self.formula_off, self.frag_off, formula_mass, frag_formula)
            self.formulas = formulas[order]
            self.formula_mass = formula_mass[order]
        else:
            self.formulas = formulas
            self.formula_mass = formula_mass
        self.frag_formula = frag_formula

        # Precompute (n_atoms x n_atoms) pair codes for every molecule
        n_atoms = np.diff(self.atom_off).astype(np.int64)
        self.code_off = np.r_[0, np.cumsum(n_atoms * n_atoms)].astype(np.int64)
        self.code = np.empty(int(self.code_off[-1]), dtype=np.uint8)
        if n > 0 and len(self.code) > 0:
            bt = self.bond_feat[:, 0].astype(np.int64) if len(self.bond_feat) else np.zeros(0, dtype=np.int64)
            _pair_codes(n_atoms, self.bond_off, self.bonds, bt, self.code_off[:-1], self.code)
        setattr(self, CODE_GROUP, self.code_off)

    def __len__(self) -> int:
        return len(self.status)

    def column_copies(self, names) -> list:
        copies = []
        for name in names:
            group, _dtype, width = _FULL[name]
            src = np.asarray(getattr(self, name))
            copies.append((name, partial(_copy_same, src.reshape(-1), np.asarray(getattr(self, group)), width)))
        return copies


def in_memory_packed_spectra(
    spectra_store,
    spec_ids: np.ndarray,
    *,
    max_peaks: int = 160,
    power: float = 0.5,
) -> tuple[PackedSpectra, dict[int, int]]:
    """Build a tiny in-memory `PackedSpectra` for just the unique `spec_ids` in a batch (<1 ms)."""
    uniq = np.unique(np.asarray(spec_ids, dtype=np.int64))
    n = len(uniq)
    mz_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    lens = np.zeros(n, dtype=np.int64)
    kept = np.zeros(n, dtype=np.bool_)

    from casmi.e2s.kpack import MATCH_ABS, MATCH_PPM

    valid_add = spectra_store.adduct_id[uniq] >= 0
    for i, s in enumerate(uniq.tolist()):
        if not valid_add[i]:
            continue
        mz, w, _ = PackedSpectra._peaks(spectra_store, s, max_peaks, power, False, MATCH_PPM, MATCH_ABS)
        if len(mz) > 0:
            mz_parts.append(mz)
            w_parts.append(w)
            lens[i] = len(mz)
            kept[i] = True

    off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    mz_all = np.concatenate(mz_parts).astype(np.float64) if mz_parts else np.zeros(0, dtype=np.float64)
    w_all = np.concatenate(w_parts).astype(np.float32) if w_parts else np.zeros(0, dtype=np.float32)

    from casmi.chem import adduct_carrier

    ad = spectra_store.adducts
    carrier_h_tbl = np.zeros(len(ad.names), dtype=np.int64)
    for idx_a, name in enumerate(ad.names):
        _, carrier = adduct_carrier(name)
        carrier_h_tbl[idx_a] = carrier.get("H", 0) if carrier else 0

    adduct_id = np.asarray(spectra_store.adduct_id[uniq], dtype=np.int64)
    safe_add = np.where(kept, np.maximum(adduct_id, 0), 0)
    charge = np.asarray(ad.charge, dtype=np.int64)[safe_add]
    carrier_mass = np.asarray(ad.carrier_mass, dtype=np.float64)[safe_add]
    carrier_h = carrier_h_tbl[safe_add]

    mini = PackedSpectra(
        mz=mz_all,
        w=w_all,
        off=off,
        feat=None,
        adduct_id=safe_add,
        lib_id=np.asarray(spectra_store.lib_id[uniq], dtype=np.int64),
        domain_id=np.asarray(spectra_store.domain_id[uniq], dtype=np.int64),
        ce=np.asarray(spectra_store.ce[uniq], dtype=np.float32),
        precursor_mz=np.asarray(spectra_store.precursor_mz[uniq], dtype=np.float64),
        charge=charge,
        carrier_mass=carrier_mass,
        carrier_h=carrier_h,
        kept=kept,
    )
    sid_to_local = {int(s): i for i, s in enumerate(uniq.tolist())}
    return mini, sid_to_local


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _featurize_one_smiles(smi: str) -> tuple[str, MolRecord | None, str | None, object | None]:
    """Parse one SMILES -> `(smi, MolRecord, ik14, morgan_fp)` (runs on worker threads)."""
    if not smi:
        return smi, None, None, None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return smi, None, None, None
    try:
        ik = inchi.MolToInchiKey(mol)
        ik14 = ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        ik14 = None
    if ik14 is None:
        return smi, None, None, None
    fp = _MORGAN_GEN.GetFingerprint(mol)
    rec = process_smiles(smi)
    if rec.status == 2 or len(rec.atom_feat) == 0 or len(rec.frag_lo) == 0:
        return smi, None, ik14, fp
    return smi, rec, ik14, fp


class SpecUniRolloutVerifier:
    """Fast zero-disk in-memory frozen `SpecUni` (`ll_fwd + r_cross`) verifier for RL rollouts."""

    def __init__(
        self,
        specuni_ckpt: Path,
        spectra_store,
        device: torch.device,
        *,
        workers: int = 4,
        cache_max: int = 50_000,
        p_max: int = 160,
        s_max: int = 12,
    ):
        self.device = device
        self.spectra_store = spectra_store
        self.p_max = int(p_max)
        self.s_max = int(s_max)
        self.cache_max = int(cache_max)

        self.model, self.meta = load_specuni_checkpoint(specuni_ckpt, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.adduct_map = _build_adduct_map(spectra_store, list(self.model.cfg.adducts))
        self.denoise_cfg = DenoiseConfig.from_mode(str(getattr(self.model.cfg, "denoise_mode", "raw")))

        self._cache: OrderedDict[str, tuple[MolRecord | None, str | None, object | None]] = OrderedDict()
        self._truth_fp_cache: OrderedDict[str, object | None] = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=compile_cache.pool_size(max(1, int(workers))))

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    def _get_truth_fp(self, smi: str):
        if smi in self._truth_fp_cache:
            self._truth_fp_cache.move_to_end(smi)
            return self._truth_fp_cache[smi]
        mol = Chem.MolFromSmiles(smi) if smi else None
        fp = _MORGAN_GEN.GetFingerprint(mol) if mol is not None else None
        self._truth_fp_cache[smi] = fp
        if len(self._truth_fp_cache) > self.cache_max:
            self._truth_fp_cache.popitem(last=False)
        return fp

    def _featurize_unique(self, smiles_set: list[str]) -> None:
        missing = [s for s in smiles_set if s and s not in self._cache]
        if missing:
            for smi, rec, ik14, fp in self._pool.map(_featurize_one_smiles, missing):
                self._cache[smi] = (rec, ik14, fp)
                if len(self._cache) > self.cache_max:
                    self._cache.popitem(last=False)
        for s in smiles_set:
            if s in self._cache:
                self._cache.move_to_end(s)

    @torch.no_grad()
    def score_rollouts(
        self,
        rollout_smiles: list[list[str]],
        rollout_done: np.ndarray,
        query_spec_ids: list[list[int]],
        truth_keys: list[str],
        truth_smiles: list[str],
    ) -> dict[str, np.ndarray]:
        """Score `(B, G)` rollouts with frozen `SpecUni` (`ll_fwd + r_cross`) + exact-hit & Tanimoto.

        Returns numpy arrays of shape `(B, G)`:
          - `r_phys`: `ll_fwd + r_cross` (`NaN` on invalid/unscored rollouts)
          - `ll_fwd`, `r_cross`: individual components
          - `valid`: bool (complete + valid RDKit + valid `SpecUni` score)
          - `exact_hit`: bool (`ik14 == truth_key`)
          - `tanimoto`: float32 Morgan-2 Tanimoto to truth (`0.0` if invalid)
          - `dup_wrong`: bool (2nd+ occurrence of a non-truth `ik14` within the same query)
        """
        B = len(rollout_smiles)
        G = len(rollout_smiles[0]) if B > 0 else 0
        r_phys = np.full((B, G), np.nan, dtype=np.float32)
        ll_fwd = np.full((B, G), np.nan, dtype=np.float32)
        r_cross = np.full((B, G), np.nan, dtype=np.float32)
        valid = np.zeros((B, G), dtype=np.bool_)
        exact_hit = np.zeros((B, G), dtype=np.bool_)
        tanimoto = np.zeros((B, G), dtype=np.float32)
        dup_wrong = np.zeros((B, G), dtype=np.bool_)

        # 1. Featurize all unique completed SMILES in parallel
        uniq_smis: list[str] = []
        seen_s: set[str] = set()
        for b in range(B):
            for g in range(G):
                if rollout_done[b, g]:
                    s = rollout_smiles[b][g]
                    if s and s not in seen_s:
                        seen_s.add(s)
                        uniq_smis.append(s)
        self._featurize_unique(uniq_smis)

        # 2. Build local in-memory MolStore for valid records & compute exact_hit / Tanimoto / dup_wrong
        records: list[MolRecord] = []
        smi_to_row: dict[str, int] = {}
        bags: list[dict] = []
        bag_slot_map: list[tuple[int, list[tuple[int, int]]]] = []  # (bag_idx, [(g, cand_c), ...])
        all_sids: list[int] = []

        for b in range(B):
            t_key = truth_keys[b]
            t_fp = self._get_truth_fp(truth_smiles[b])
            seen_ik_in_q: set[str] = set()
            q_rows: list[int] = []
            q_row_to_c: dict[int, int] = {}
            g_to_c: list[tuple[int, int]] = []

            for g in range(G):
                if not rollout_done[b, g]:
                    continue
                s = rollout_smiles[b][g]
                entry = self._cache.get(s)
                if entry is None:
                    continue
                rec, ik14, fp = entry
                if ik14 is None:
                    continue
                is_exact = ik14 == t_key
                exact_hit[b, g] = is_exact
                if t_fp is not None and fp is not None:
                    tanimoto[b, g] = float(DataStructs.TanimotoSimilarity(t_fp, fp))
                if (not is_exact) and (ik14 in seen_ik_in_q):
                    dup_wrong[b, g] = True
                seen_ik_in_q.add(ik14)

                if rec is None:
                    continue
                row_id = smi_to_row.get(s)
                if row_id is None:
                    row_id = len(records)
                    smi_to_row[s] = row_id
                    records.append(rec)
                c_idx = q_row_to_c.get(row_id)
                if c_idx is None:
                    c_idx = len(q_rows)
                    q_row_to_c[row_id] = c_idx
                    q_rows.append(row_id)
                g_to_c.append((g, c_idx))

            sids = query_spec_ids[b][: self.s_max]
            if q_rows and sids:
                all_sids.extend(sids)
                bag_slot_map.append((b, g_to_c))
                bags.append(
                    {
                        "rows": q_rows,
                        "formula_ids": [0] * len(q_rows),
                        "spectra": sids,
                        "truth_idx": -1,
                        "bag_has_truth": False,
                    }
                )

        if not bags or not records:
            return {
                "r_phys": r_phys,
                "ll_fwd": ll_fwd,
                "r_cross": r_cross,
                "valid": valid,
                "exact_hit": exact_hit,
                "tanimoto": tanimoto,
                "dup_wrong": dup_wrong,
            }

        # 3. Pack in-memory store & mini-spectra and run frozen SpecUni in one GPU pass
        mem_store = InMemoryPackedStore(records)
        mini_sp, sid_to_local = in_memory_packed_spectra(
            self.spectra_store, np.asarray(all_sids, dtype=np.int64), max_peaks=self.p_max
        )
        valid_bags: list[dict] = []
        valid_maps: list[tuple[int, list[tuple[int, int]]]] = []
        for bag, smap in zip(bags, bag_slot_map, strict=True):
            local_s = [sid_to_local[s] for s in bag["spectra"] if s in sid_to_local and mini_sp.kept[sid_to_local[s]]]
            if local_s:
                b_copy = dict(bag)
                b_copy["spectra"] = local_s
                valid_bags.append(b_copy)
                valid_maps.append(smap)

        if not valid_bags:
            return {
                "r_phys": r_phys,
                "ll_fwd": ll_fwd,
                "r_cross": r_cross,
                "valid": valid,
                "exact_hit": exact_hit,
                "tanimoto": tanimoto,
                "dup_wrong": dup_wrong,
            }

        c_max = max(len(bg["rows"]) for bg in valid_bags)
        packer = FastBagPacker(
            mem_store,
            mini_sp,
            adduct_map=self.adduct_map,
            p_max=self.p_max,
            denoise_cfg=self.denoise_cfg,
        )
        raw_cpu, shape, meta_cpu = packer.pack(valid_bags, c_max=c_max, s_max=self.s_max, perm_b=0, pin=False)
        raw_gpu = _move_to_dev(raw_cpu, self.device)
        meta_gpu = _move_to_dev(meta_cpu, self.device)

        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            out, _ = run_unified_step_from_raw(
                self.model,
                raw_gpu,
                shape,
                meta_gpu,
                library=None,
                chunk_k=min(32, max(1, c_max)),
            )

        ll_np = out.ll_fwd.detach().float().cpu().numpy()
        rc_np = out.r_cross.detach().float().cpu().numpy()
        for bi, (orig_b, g_to_c) in enumerate(valid_maps):
            for g, c_idx in g_to_c:
                lf = float(ll_np[bi, c_idx])
                rc = float(rc_np[bi, c_idx])
                if math.isfinite(lf) and math.isfinite(rc):
                    ll_fwd[orig_b, g] = lf
                    r_cross[orig_b, g] = rc
                    r_phys[orig_b, g] = lf + rc
                    valid[orig_b, g] = True

        return {
            "r_phys": r_phys,
            "ll_fwd": ll_fwd,
            "r_cross": r_cross,
            "valid": valid,
            "exact_hit": exact_hit,
            "tanimoto": tanimoto,
            "dup_wrong": dup_wrong,
        }


# ---------------------------------------------------------------------------
# 4. Strictly V4-Clean Real MS/MS RL Query Pool (General + Heavy >= 450 Da)
# ---------------------------------------------------------------------------


class V4CleanRLQueryPool:
    """Strictly V4-clean real MS/MS query sampler (`50%` general `<450 Da` + `50%` heavy `>=450 Da`).

    Enforces `0` overlap across all 8 forbidden sets via `build_v4_clean_wpack_filter` and
    `assert_zero_exposure`, NEVER touching sealed H2. Samples without replacement per epoch
    so zero training owners repeat across a 500-step (`2,000`-query) RL run.
    """

    def __init__(
        self,
        data_root: Path,
        pack: WriterPack,
        an_store_dir: Path,
        *,
        heavy_mass_da: float = 450.0,
        heavy_share: float = 0.50,
        max_len: int = 162,
        seed: int = 20261202,
        save_filter_path: Path | None = None,
    ):
        self.pack = pack
        self.heavy_mass_da = float(heavy_mass_da)
        self.heavy_share = float(heavy_share)
        self.max_len = int(max_len)
        self.rng = np.random.default_rng(seed)

        mols, off, rows, audit = build_v4_clean_wpack_filter(
            data_root, pack, an_store_dir, save_path=save_filter_path
        )
        self.mols = mols
        self.off = off
        self.rows = rows
        self.audit = audit

        # Load exact molecule keys and wpack -> SpectrumStore spec_id mapping
        mols_pq = pq.read_table(pack.path / "molecules.parquet", columns=["key"])
        self.all_keys = mols_pq["key"].to_pylist()
        self.sp_spec_id = pq.read_table(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()

        masses = np.asarray(pack.m_formula[mols], dtype=np.float64) @ np.asarray(ELEMENT_MASSES, dtype=np.float64)
        sp_idx = np.asarray(pack.m_sp)[mols]
        lens = np.asarray(pack.sp_off)[sp_idx + 1] - np.asarray(pack.sp_off)[sp_idx]
        ok_len = lens <= int(max_len)

        self.heavy_idx = np.flatnonzero((masses >= self.heavy_mass_da) & ok_len).astype(np.int64)
        self.general_idx = np.flatnonzero((masses < self.heavy_mass_da) & ok_len).astype(np.int64)
        if len(self.heavy_idx) == 0 or len(self.general_idx) == 0:
            raise RuntimeError(
                f"Empty V4-clean RL pool partition: heavy={len(self.heavy_idx)}, general={len(self.general_idx)}"
            )

        self._h_perm = self.rng.permutation(self.heavy_idx)
        self._g_perm = self.rng.permutation(self.general_idx)
        self._h_pos = 0
        self._g_pos = 0

    def _next_heavy(self, k: int) -> np.ndarray:
        if self._h_pos + k > len(self._h_perm):
            self._h_perm = self.rng.permutation(self.heavy_idx)
            self._h_pos = 0
        out = self._h_perm[self._h_pos : self._h_pos + k]
        self._h_pos += k
        return out

    def _next_general(self, k: int) -> np.ndarray:
        if self._g_pos + k > len(self._g_perm):
            self._g_perm = self.rng.permutation(self.general_idx)
            self._g_pos = 0
        out = self._g_perm[self._g_pos : self._g_pos + k]
        self._g_pos += k
        return out

    def sample_batch(self, batch_size: int, max_scans: int = 8) -> dict:
        """Draw `batch_size` V4-clean real MS/MS queries (mixed general + heavy >=450 Da)."""
        n_heavy = int(round(batch_size * self.heavy_share))
        n_gen = batch_size - n_heavy
        chosen = np.concatenate([self._next_heavy(n_heavy), self._next_general(n_gen)])
        self.rng.shuffle(chosen)

        mol_ids: list[int] = []
        wpack_scans: list[np.ndarray] = []
        corpus_spec_ids: list[list[int]] = []
        formulas: list[np.ndarray] = []
        truth_keys: list[str] = []
        truth_smiles: list[str] = []
        is_heavy: list[bool] = []

        vocab = self.pack.vocab
        truth_tokens = np.full((batch_size, self.max_len), vocab.pad, dtype=np.uint8)
        for i, idx in enumerate(chosen.tolist()):
            m = int(self.mols[idx])
            a, b = int(self.off[idx]), int(self.off[idx + 1])
            sc_rows = self.rows[a:b]
            if len(sc_rows) > max_scans:
                pick = self.rng.choice(len(sc_rows), size=max_scans, replace=False)
                sc_rows = sc_rows[np.sort(pick)]
            mol_ids.append(m)
            wpack_scans.append(np.asarray(sc_rows, dtype=np.int64))
            corpus_spec_ids.append([int(self.sp_spec_id[r]) for r in sc_rows.tolist()])
            f = np.asarray(self.pack.m_formula[m], dtype=np.int16)
            formulas.append(f)
            truth_keys.append(str(self.all_keys[m]))

            sp_i = int(self.pack.m_sp[m])
            ta, tb = int(self.pack.sp_off[sp_i]), int(self.pack.sp_off[sp_i + 1])
            n_tok = min(tb - ta, self.max_len)
            truth_tokens[i, :n_tok] = self.pack.sp_tok[ta : ta + n_tok]
            truth_smiles.append(vocab.decode(self.pack.sp_tok[ta:tb].tolist()))
            mass = float(f.astype(np.float64) @ np.asarray(ELEMENT_MASSES, dtype=np.float64))
            is_heavy.append(mass >= self.heavy_mass_da)

        return {
            "mol_ids": np.asarray(mol_ids, dtype=np.int64),
            "wpack_scans": wpack_scans,
            "corpus_spec_ids": corpus_spec_ids,
            "formula": np.stack(formulas, axis=0),
            "truth_keys": truth_keys,
            "truth_smiles": truth_smiles,
            "truth_tokens": truth_tokens,
            "is_heavy": np.asarray(is_heavy, dtype=np.bool_),
        }
