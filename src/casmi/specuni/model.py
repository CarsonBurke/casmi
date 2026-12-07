"""SpecUni v1: Unified domain-free MS/MS molecular identification model.

Architecture (~27.8M parameters, 100% pure-graph chemistry, ZERO domain_id/lib_id/CountFP in chemistry):
  1. Shared Molecule & Fragment-Tree Trunk (O(N_mol), computed ONCE per unique candidate):
     - Pure-graph 6L Graphormer (`MoleculeEncoder`, d_mol=256, n_heads=8)
     - `FragmentEncoding` + 2L `FragmentCascadeBlock` (warm-started from Forward-v5-Physics-v3)
     - `IonizeSubHead` (`MultiSiteGraphPool` + 54 zero-RDKit `physchem` -> 33-float coupled-latent `theta_ion`)
     - Zero-RDKit WL-subtree uniqueness `u_k(a)` (r=0..3) projected onto fragments `(F, 16)` AND 4-dim on `A_states`
  2. Shared Multi-Scan Spectrum Trunk (O(B_q), computed ONCE per query bag):
     - Candidate-independent `dead_scan_veto` (`min_expl=0.10, good_thresh=0.25`)
     - Soft `<1%` grass (`tau=0.0005` in Head 1, `tau=0.01` in Head 2/3)
     - `MultiScanBagEncoder` (`s_max=12, p_max=160, d_spec=384, n_fourier=64`, Mass-RoPE, stepped flag)
     - Scale-invariant within-bag `BagObservation` (zero raw BPI) -> zero-init bag conditioning to `MultiScanBagEncoder`
  3. Four Jointly-Trained Heads with strict anti-interference detach firewalls:
     - Head 1: `ForwardPhysicsV5` bilateral `LL_fwd` + per-peak residuals + top-32 absent `U[g, j, k]` + `LL_ion`
     - Head 2: 3L `TreeCrossAxialLayer` + `PeakCompHead` + `FormulaCandComparativeBlock` + `CleavedBond`
               + `IntensityBudget` + Flash v3 `LibraryDonorReadout` -> `h_cand (B_q, C, 256)` & `r_cross`
     - Head 3: `SpecDuel` antisymmetric pairwise arbitrator over detached `O[p, k]` + `U[g, j, k]` + `h_cand` diffs
               -> bounded spectrum-gated `A_neural(i, j | S)` -> zero-sum `s_duel(i)`
     - Head 4: Calibrated `p_absent` null-candidate head over pooled `qp` + top-candidate fit summary
  4. Unified score: `beta_fwd * LL_fwd + beta_ion * LL_ion + r_cross + s_duel` (`beta_fwd >= 1.0`).
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from casmi.e2s.gpumatch import columns, item_mz
from casmi.forward.data import ITEMS, N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, multi_hot
from casmi.forward.physics_v5 import (
    ForwardPhysicsV5,
    grass_safe_weights,
    segment_lse_2d,
)
from casmi.inverse.annotate import A_MATCHED
from casmi.inverse.fragments import N_FRAGMENT_CODES, N_FRAGMENT_STATS
from casmi.inverse.model import N_ANN_FEATURES, Fourier, annotation_features
from casmi.isoformer.library import (
    LibraryAnalogFusion,
    LibraryDonorReadout,
    LibraryEvidence,
    LibraryReadoutOut,
)
from casmi.isoformer.model import MassRoPE, _neg_mask
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather
from casmi.kernels.match_lik import (
    compact_match,
    compact_match_exact,
    match_likelihood,
    precomputed_match_edges,
)
from casmi.specduel.model import (
    CandidateAxisBlock,
    _gather_nd,
    _masked_max_k,
    _masked_mean_k,
    _seg_max,
    _seg_softmax,
    _seg_sum,
    build_comparative_absent_tensor,
)
from casmi.specduel.wl import N_WL_FEATURES, WL_RADII
from casmi.spectra import MAX_CE_VALUES
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.ionize_head import N_BAG_ION_FEATURES, IonizeSubHead, score_ionize_bag_torch
from casmi.treecross.model import (
    _NEUTRAL_LOSS_MASSES,
    N_BUDGET_FEATURES,
    N_CLEAVED_FEATURES,
    N_PREC_ISO_FEATURES,
    CrossAttn,
    FormulaCandComparativeBlock,
    MISTPairBias,
    MultiScanBagEncoder,
    NeutralLossPairBias,
    PeakCompHead,
    TreeCrossAxialLayer,
    _allow_self,
    _apply_dead_scan_veto,
    _apply_soft_grass_and_energy,
    _formula_group_mask,
)
from casmi.treecross.rag import FormulaDonorDiffRefiner


class MolTrunkOut(NamedTuple):
    """Outputs of the shared molecule & fragment-tree trunk (computed ONCE per unique molecule)."""

    atom_states: torch.Tensor  # (N_mol, A_max, d_mol) heavy atoms only (glob strictly excluded!)
    atom_valid: torch.Tensor  # (N_mol, A_max) bool
    glob: torch.Tensor  # (N_mol, d_mol)
    projected: torch.Tensor  # (SL, d_pair) post-cascade fragment states
    theta_ion: torch.Tensor  # (N_mol, 33) float32 IonizeBayes coupled-latent parameters


class Head1Out(NamedTuple):
    """Outputs of Head 1 (Forward-v5-v3 Emission + IonizeBayes)."""

    ll_fwd: torch.Tensor  # (B_q, C) float32 bilateral forward LL aggregated per bag
    ll_ion: torch.Tensor  # (B_q, C) float32 IonizeBayes LL (0.0 on absent channels)
    spec_ll: torch.Tensor  # (S,) float32 per-(cand, scan) forward LL
    bilateral_ll: torch.Tensor  # (S,) float32 per-(cand, scan) bilateral LL
    explained: torch.Tensor  # (S,) float32 per-(cand, scan) explained intensity
    unmatched_mass: torch.Tensor  # (S,) float32 per-(cand, scan) unmatched predicted mass
    # Per-instance-peak physical residuals (all detached when passed to Head 2 / Head 3!)
    gain: torch.Tensor  # (Q,) float32
    resp: torch.Tensor  # (Q,) float32
    supported: torch.Tensor  # (Q,) float32
    dmz_ppm: torch.Tensor  # (Q,) float32
    log_p_det_peak: torch.Tensor  # (Q,) float32
    noise: torch.Tensor  # (Q,) float32
    u_obs: torch.Tensor  # (Q, 16) float32
    e_obs: torch.Tensor  # (Q, d_frag_emb) float32
    # Top-T predicted-but-ABSENT ions per instance (S, T)
    top_mz: torch.Tensor  # (S, T) float64
    top_p: torch.Tensor  # (S, T) float32
    top_valid: torch.Tensor  # (S, T) bool
    top_u: torch.Tensor  # (S, T, 16) float32
    top_e: torch.Tensor  # (S, T, d_frag_emb) float32
    # Scan features for Head 3
    scan_feat: torch.Tensor  # (S, 2*MAX_CE_VALUES + 8) float32
    ce_vals: torch.Tensor  # (S, MAX_CE_VALUES) float32
    ce_known: torch.Tensor  # (S, MAX_CE_VALUES) bool
    scan_min_w: torch.Tensor  # (S,) float32
    precursor_mz: torch.Tensor  # (S,) float32
    peak_w: torch.Tensor  # (Q,) float32
    peak_mz: torch.Tensor  # (Q,) float32
    peak_feat: torch.Tensor  # (Q, 14) float32
    peak_spec: torch.Tensor  # (Q,) int64


class SpecUniOut(NamedTuple):
    """Complete output of SpecUni v1."""

    score: torch.Tensor  # (B_q, C) float32 unified score
    ll_fwd: torch.Tensor  # (B_q, C) float32 Head 1 Forward-v5-v3 bilateral LL
    ll_ion: torch.Tensor  # (B_q, C) float32 Head 1 IonizeBayes LL
    r_cross: torch.Tensor  # (B_q, C) float32 Head 2 TreeCross residual
    s_duel: torch.Tensor  # (B_q, C) float32 Head 3 SpecDuel zero-sum antisymmetric residual
    A_neural: torch.Tensor  # (B_q, C, C) float32 Head 3 antisymmetric pairwise matrix
    bag_spec_gate: torch.Tensor  # (B_q,) float32 candidate-symmetric spectrum-support gate
    z_absent: torch.Tensor | None  # (B_q,) float32 Head 4 null-candidate logit
    p_absent: torch.Tensor | None  # (B_q,) float32 Head 4 calibrated P(truth absent | S)
    h_cand: torch.Tensor  # (B_q, C, d_cross) candidate representations from Head 2
    explained_bag: torch.Tensor  # (B_q, C) float32 mean explained intensity per candidate
    unmatched_bag: torch.Tensor  # (B_q, C) float32 mean unmatched predicted mass per candidate
    rel_logit: torch.Tensor | None = None  # (G,) scan-reliability logits for mild L2 reg
    lib_out: LibraryReadoutOut | None = None  # Flash v3 RAG readout
    bilateral_ll_inst: torch.Tensor | None = None  # (S,) per-instance bilateral LL for truth anchor
    theta_ion: torch.Tensor | None = None  # (N_mol, 33) molecular ionization parameters
    z_spec: torch.Tensor | None = None  # (B_q, d_embed) bag spectrum embedding
    h_base: torch.Tensor | None = None  # (B_q, C, d_cross) pre-RAG/pre-post_cand representation
    qp: torch.Tensor | None = None  # (B_q, P, d_spec) spectrum peak embeddings for Head 4
    r_cross_0: torch.Tensor | None = None  # (B_q, C) Pass-0 r_cross when use_recycle=True
    r_rec: torch.Tensor | None = None  # (B_q, C) Recycled delta (r_cross_1 - r_cross_0) when use_recycle=True
    r_gf: torch.Tensor | None = None  # (B_q, C) Grammar-Free NL residual when use_grammar_free_nl=True
    ce_hat: torch.Tensor | None = None  # (S,) float32 amortized latent CE_eff prediction
    ce_true_eff: torch.Tensor | None = None  # (S,) float32 target calibrated CE_eff for aux supervision
    ce_has_true: torch.Tensor | None = None  # (S,) float32 mask of valid known-CE scans for aux loss
    mass_cal_bag: torch.Tensor | None = None  # (B_q, C, 3) float32 (delta_s_hat/10, ppm_mad/10, cal_gain/10)
    s_bilat: torch.Tensor | None = None  # (B_q, C) float32 calibrated bilateral unexplained-peak penalty
    r_regio: torch.Tensor | None = None  # (B_q, C) float32 exact within-formula zero-mean FormulaDonorDiffRefiner residual
    score_fwd_detached: torch.Tensor | None = None  # (B_q, C) float32 unified score with ll_fwd detached BEFORE beta_fwd


N_BILAT_UNMATCHED_FEATURES = 4
_MULTICE_ZEROCE_GRID: tuple[float, ...] = (10.0, 20.0, 40.0, 60.0)
_MULTICE_ZEROCE_PRIOR: tuple[float, ...] = (0.40, 0.15, 0.15, 0.15, 0.15)


def compute_bilat_unmatched_features(
    peak_spec: torch.Tensor,  # (Q,) int64
    spec_valid: torch.Tensor,  # (S,) bool
    w_safe: torch.Tensor,  # (Q,) float32 grass-safe sqrt-intensity
    resp: torch.Tensor,  # (Q,) float32 per-peak explanation responsibility in [0, 1]
    supported: torch.Tensor,  # (Q,) bool/float32 hard 2-cut mass support
    *,
    eps: float = 0.02,
    presorted: bool = True,
) -> torch.Tensor:
    """Compute 4-dim smooth bilateral unexplained-peak log-penalties `(S, 4)` from Head-1 outputs.

    Channels (each in `[log(eps/(1+eps)), 0.0]`, exact `0.0` when all observed peaks are explained):
      0: `log(1 - unm_obs_lin + eps) - log(1 + eps)`   (linear-intensity soft unexplained fraction)
      1: `log(1 - unm_obs_sqrt + eps) - log(1 + eps)`  (sqrt-intensity soft unexplained fraction)
      2: `log(1 - unm_hard_lin + eps) - log(1 + eps)`  (linear-intensity zero-match hard unexplained fraction)
      3: `log(1 - max_unm_lin + eps) - log(1 + eps)`   (brightest unexplained observed peak veto)
    """
    S = int(spec_valid.shape[0])
    ps = peak_spec.long().clamp(0, max(0, S - 1))
    pv = spec_valid[ps] & (ps < S - 1) & (w_safe > 0.0)

    w_s = torch.where(pv, w_safe.float().clamp(min=0.0), torch.zeros_like(w_safe, dtype=torch.float32))
    w_s_tot = _seg_sum(w_s, ps, S, presorted=presorted).clamp(min=1e-8)
    w_sn = w_s / w_s_tot[ps]

    w_l = w_s * w_s
    w_l_tot = _seg_sum(w_l, ps, S, presorted=presorted).clamp(min=1e-12)
    w_ln = w_l / w_l_tot[ps]

    unm_r = (1.0 - resp.float().clamp(0.0, 1.0)) * pv.float()
    unm_h = (1.0 - supported.float().clamp(0.0, 1.0)) * pv.float()

    unm_obs_lin = _seg_sum(w_ln * unm_r, ps, S, presorted=presorted).clamp(0.0, 1.0)
    unm_obs_sqrt = _seg_sum(w_sn * unm_r, ps, S, presorted=presorted).clamp(0.0, 1.0)
    unm_hard_lin = _seg_sum(w_ln * unm_h, ps, S, presorted=presorted).clamp(0.0, 1.0)
    max_unm_raw = _seg_max(w_ln * unm_r, ps, S, pv)
    max_unm_lin = torch.where(max_unm_raw.isfinite(), max_unm_raw.clamp(0.0, 1.0), torch.zeros_like(max_unm_raw))

    log_norm = math.log(1.0 + float(eps))
    b_obs_lin = torch.log((1.0 - unm_obs_lin).clamp(min=0.0) + float(eps)) - log_norm
    b_obs_sqrt = torch.log((1.0 - unm_obs_sqrt).clamp(min=0.0) + float(eps)) - log_norm
    b_hard_lin = torch.log((1.0 - unm_hard_lin).clamp(min=0.0) + float(eps)) - log_norm
    b_bright = torch.log((1.0 - max_unm_lin).clamp(min=0.0) + float(eps)) - log_norm

    has_peaks = (w_s_tot > 1e-7) & spec_valid
    feat = torch.stack((b_obs_lin, b_obs_sqrt, b_hard_lin, b_bright), dim=-1)
    return torch.where(has_peaks[:, None], feat, torch.zeros_like(feat))


N_BREAKDOWN_FEATURES = 9


def compute_scan_obs_stats(
    peak_mz: torch.Tensor,  # (Q,) float64/float32
    peak_w: torch.Tensor,  # (Q,) float32
    peak_valid: torch.Tensor,  # (Q,) bool
    peak_spec: torch.Tensor,  # (Q,) int64 in [0, n_specs)
    precursor_mz: torch.Tensor,  # (S,) float32/float64
    spec_charge: torch.Tensor,  # (S,) int64/float32
    n_specs: int,
    rel_log_bpi: torch.Tensor | None = None,  # (S,) float32 or None
    *,
    presorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute candidate-independent, domain-free per-scan breakdown (9) & precursor/isotope (6) stats.

    Returns `(breakdown_feat (S, 9), prec_iso_feat (S, 6))` in float32, guaranteed finite on empty/pad scans.
    """
    dev = peak_mz.device
    ps = peak_spec.long().clamp(0, max(0, n_specs - 1))
    pv = peak_valid.bool()
    w = torch.where(pv, peak_w.float().clamp(min=0.0), torch.zeros_like(peak_w.float()))
    w_tot = _seg_sum(w, ps, n_specs, presorted=presorted).clamp(min=1e-8)

    mz_d = peak_mz.double()
    pmz_d = precursor_mz.double()
    pmz_p = pmz_d[ps]

    # Exact precursor (M+0) and M+1 / M+2 isotope windows (covers 13C, 15N, 34S, 37Cl, 81Br, 18O, 13C2)
    is_m0 = pv & ((mz_d - pmz_p).abs() <= 0.015)
    is_m1 = pv & ((mz_d - (pmz_p + 1.003355)).abs() <= 0.015)
    is_m2 = pv & ((mz_d - (pmz_p + 2.0025)).abs() <= 0.015)

    w_m0 = _seg_sum(torch.where(is_m0, w, torch.zeros_like(w)), ps, n_specs, presorted=presorted)
    w_m1 = _seg_sum(torch.where(is_m1, w, torch.zeros_like(w)), ps, n_specs, presorted=presorted)
    w_m2 = _seg_sum(torch.where(is_m2, w, torch.zeros_like(w)), ps, n_specs, presorted=presorted)

    prec_surv = (w_m0 / w_tot).clamp(0.0, 1.0)
    has_m1 = (w_m1 > 1e-6).float()
    m1_ratio = torch.where(
        (w_m0 > 1e-6) & (w_m1 > 1e-6),
        (w_m1 / w_m0.clamp(min=1e-6)).square().clamp(0.0, 2.0),
        torch.zeros_like(w_m0),
    )
    has_m2 = (w_m2 > 1e-6).float()
    m2_ratio = torch.where(
        (w_m0 > 1e-6) & (w_m2 > 1e-6),
        (w_m2 / w_m0.clamp(min=1e-6)).square().clamp(0.0, 2.0),
        torch.zeros_like(w_m0),
    )
    bpi_f = (
        rel_log_bpi.float().clamp(-1.0, 1.0)
        if rel_log_bpi is not None
        else torch.zeros(n_specs, dtype=torch.float32, device=dev)
    )
    prec_iso_feat = torch.stack((prec_surv, has_m1, m1_ratio, has_m2, m2_ratio, bpi_f), dim=-1)

    # Observable fragmentation breakdown statistics for amortized latent CE_eff estimation
    pmz_s = precursor_mz.float().clamp(min=50.0)
    mean_mz = _seg_sum(torch.where(pv, w * peak_mz.float(), torch.zeros_like(w)), ps, n_specs, presorted=presorted) / w_tot
    w_mean_ratio = (mean_mz / pmz_s).clamp(0.0, 1.2)

    is_frag = pv & (mz_d < (pmz_p - 0.5))
    max_frag_mz = _seg_max(
        torch.where(is_frag, peak_mz.float(), torch.zeros_like(w)), ps, n_specs, is_frag
    )
    max_frag_mz = torch.where(max_frag_mz > 0.0, max_frag_mz, torch.zeros_like(max_frag_mz))
    max_frag_ratio = (max_frag_mz / pmz_s).clamp(0.0, 1.0)

    n_pk = _seg_sum(pv.float(), ps, n_specs, presorted=presorted)
    log_npk = torch.log1p(n_pk) / 5.0

    p_norm = (w / w_tot[ps]).clamp(min=1e-8)
    spec_ent = (
        _seg_sum(torch.where(pv, -p_norm * torch.log(p_norm), torch.zeros_like(w)), ps, n_specs, presorted=presorted)
        .clamp(0.0, 10.0)
        / 5.0
    )

    is_lo = pv & (mz_d < (0.5 * pmz_p))
    frac_below_half = (_seg_sum(torch.where(is_lo, w, torch.zeros_like(w)), ps, n_specs, presorted=presorted) / w_tot).clamp(0.0, 1.0)

    breakdown_feat = torch.stack(
        (
            prec_surv,
            w_mean_ratio,
            max_frag_ratio,
            log_npk,
            spec_ent,
            frac_below_half,
            bpi_f,
            (pmz_s / 500.0).clamp(0.0, 4.0),
            spec_charge.float().clamp(-2.0, 2.0),
        ),
        dim=-1,
    )
    return breakdown_feat, prec_iso_feat


class LatentCEEstimator(nn.Module):
    """Amortized per-scan latent CE_eff quadrature estimator from observable breakdown statistics.

    Zero-initialized residual heads guarantee exact step-0 parity with fixed quadrature nodes/weights.
    """

    def __init__(self, n_energies: int = 3, in_dim: int = N_BREAKDOWN_FEATURES, hidden: int = 64):
        super().__init__()
        self.n_energies = int(n_energies)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.delta_ce_head = nn.Linear(hidden, self.n_energies)
        self.delta_pi_head = nn.Linear(hidden, self.n_energies)
        nn.init.zeros_(self.delta_ce_head.weight)
        nn.init.zeros_(self.delta_ce_head.bias)
        nn.init.zeros_(self.delta_pi_head.weight)
        nn.init.zeros_(self.delta_pi_head.bias)

    def forward(
        self,
        breakdown_feat: torch.Tensor,  # (S, 9) float32
        base_ce_quad: torch.Tensor,  # (S, K_E) float32
        base_log_pi: torch.Tensor,  # (S, K_E) float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(breakdown_feat.float())
        delta_ce = 45.0 * torch.tanh(self.delta_ce_head(h) / 45.0)
        delta_pi = 4.0 * torch.tanh(self.delta_pi_head(h) / 4.0)
        ce_latent = (base_ce_quad.detach() + delta_ce).clamp(min=2.0, max=180.0)
        log_pi_latent = F.log_softmax(base_log_pi.detach() + delta_pi, dim=-1)
        ce_hat = (torch.exp(log_pi_latent) * ce_latent).sum(dim=-1)
        return ce_latent, log_pi_latent, ce_hat


def compute_mass_self_cal(
    e_dmz: torch.Tensor,
    e_mz: torch.Tensor,
    e_peak: torch.Tensor,
    real_e: torch.Tensor,
    ew: torch.Tensor,
    peak_spec: torch.Tensor,
    w_safe: torch.Tensor,
    supported: torch.Tensor,
    spec_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-(candidate, scan) robust intensity-and-probability-weighted signed-PPM self-calibration.

    100% torch.compile-friendly (zero .item(), zero host-GPU syncs, strictly detached).
    Returns:
        dmz_ppm_cal:  (Q,) float32 calibrated |ppm| / 15.0 per peak (same scale as dmz_ppm)
        delta_s_hat:  (S,) float32 estimated signed ppm shift in [-15, +15] (0 when <2 supported peaks)
        ppm_mad:      (S,) float32 weighted MAD of calibrated residual in [0, 30] (0 when <2 supported peaks)
        ppm_cal_gain: (S,) float32 raw_ppm_inst - ppm_mad in [-15, +15] (0 when <2 supported peaks)
    """
    Q = peak_spec.shape[0]
    S = spec_valid.shape[0]
    e_peak_s = e_peak.clamp(0, max(0, Q - 1))
    e_ppm_signed = (e_dmz.float() / e_mz.float().clamp_min(1.0) * 1e6).clamp(-30.0, 30.0).detach()
    e_ppm_raw = e_ppm_signed.abs()
    ew_d = ew.detach().float()
    w_cal = torch.where(
        real_e,
        ew_d * w_safe[e_peak_s].detach().float() * supported[e_peak_s].float(),
        torch.zeros_like(ew_d),
    )
    e_spec = peak_spec[e_peak_s].clamp(0, max(0, S - 1))
    n_supp_inst = _seg_sum(supported.float(), peak_spec, S, presorted=True)
    w_sum_inst = _seg_sum(w_cal, e_spec, S, presorted=False)
    has_cal = (n_supp_inst >= 2.0) & (w_sum_inst > 1e-6) & spec_valid

    delta_raw = _seg_sum(w_cal * e_ppm_signed, e_spec, S, presorted=False) / w_sum_inst.clamp_min(1e-6)
    delta_s_hat = torch.where(has_cal, delta_raw.clamp(-15.0, 15.0), torch.zeros_like(delta_raw))

    e_ppm_cal = (e_ppm_signed - delta_s_hat[e_spec]).abs().clamp(max=30.0)
    raw_ppm_inst = _seg_sum(w_cal * e_ppm_raw, e_spec, S, presorted=False) / w_sum_inst.clamp_min(1e-6)
    ppm_mad = _seg_sum(w_cal * e_ppm_cal, e_spec, S, presorted=False) / w_sum_inst.clamp_min(1e-6)

    raw_ppm_inst = torch.where(has_cal, raw_ppm_inst, torch.zeros_like(raw_ppm_inst))
    ppm_mad = torch.where(has_cal, ppm_mad, torch.zeros_like(ppm_mad))
    ppm_cal_gain = (raw_ppm_inst - ppm_mad).clamp(-15.0, 15.0)

    dmz_ppm_cal = _seg_sum(ew_d * (e_ppm_cal / 15.0), e_peak_s, Q, presorted=True)
    dmz_ppm_cal = torch.where(supported, dmz_ppm_cal, torch.zeros_like(dmz_ppm_cal))
    return dmz_ppm_cal, delta_s_hat, ppm_mad, ppm_cal_gain


def _leave_one_out_max(x: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
    """Exact O(B * C * P) leave-one-out max across valid candidates along dim=1 (100% permutation-equivariant)."""
    B, C, P = x.shape
    if C <= 1:
        return torch.zeros_like(x)
    x_m = x.masked_fill(~cand_valid[:, :, None], -1e9)
    top2_v, top2_i = torch.topk(x_m, k=2, dim=1)
    c_idx = torch.arange(C, device=x.device)[None, :, None]
    is_top1 = c_idx == top2_i[:, 0:1, :]
    max_other = torch.where(is_top1, top2_v[:, 1:2, :], top2_v[:, 0:1, :])
    has_rival = (cand_valid.sum(dim=1, keepdim=True) > 1)[:, :, None] & cand_valid[:, :, None]
    return torch.where(has_rival, max_other, torch.zeros_like(x))


class PeakDuelBlock(nn.Module):
    """Per-peak competitive explanation differential block for SpecUniDuelHead (`use_peak_duel=True`).

    Computes leave-one-out competitive differentials on Head-1 per-peak explanation `resp` and `gain`:
      `delta_E_max = E_{c,p} - max_{c' != c} E_{c',p}`
      `delta_E_mean = E_{c,p} - mean_{c'} E_{c',p}`
    and pools them over `P` using intensity weights + contextualized spectrum peak tokens `qp` into a
    zero-initialized residual added to `Z (B, K, d_duel)` before antisymmetric pairwise arbitration.
    """

    def __init__(self, d_spec: int, d_duel: int, d_pd: int = 64):
        super().__init__()
        self.d_pd = int(d_pd)
        self.qp_ln = nn.LayerNorm(d_spec)
        self.qp_proj = nn.Linear(d_spec, self.d_pd, bias=False)
        self.peak_attn = nn.Linear(self.d_pd, 1)
        nn.init.zeros_(self.peak_attn.weight)
        nn.init.zeros_(self.peak_attn.bias)
        in_dim = 6 + 4 * self.d_pd
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_duel),
            nn.SiLU(),
            nn.Linear(d_duel, d_duel),
        )
        # Strictly zero-init per-channel residual gate -> exact step-0 identity (`delta_z == 0`)
        self.res_gate = nn.Parameter(torch.zeros(d_duel))

    def forward(
        self,
        *,
        resp_p: torch.Tensor,  # (B, K, P) detached Head-1 per-peak responsibility
        gain_p: torch.Tensor,  # (B, K, P) detached Head-1 per-peak LL gain
        qp: torch.Tensor,  # (B, P, d_spec)
        w_in: torch.Tensor,  # (B, P)
        pv_in: torch.Tensor,  # (B, P) bool
        cand_valid: torch.Tensor,  # (B, K) bool
    ) -> torch.Tensor:
        with torch.autocast(resp_p.device.type, enabled=False):
            B, K, P = resp_p.shape
            valid_cp = (cand_valid[:, :, None] & pv_in[:, None, :]).float()
            E = resp_p.detach().float() * valid_cp
            G = gain_p.detach().float().asinh() * valid_cp

            delta_E_max = (E - _leave_one_out_max(E, cand_valid)) * valid_cp
            delta_E_mean = (E - _masked_mean_k(E, cand_valid, dim=1)) * valid_cp
            delta_G_max = (G - _leave_one_out_max(G, cand_valid)) * valid_cp
            delta_G_mean = (G - _masked_mean_k(G, cand_valid, dim=1)) * valid_cp

            w_p = w_in.float() * pv_in.float()
            w_norm = w_p / w_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, P)
            w_b1p = w_norm[:, None, :]

            pos_u_e = (w_b1p * F.relu(delta_E_max)).sum(dim=-1)
            neg_m_e = (w_b1p * F.relu(-delta_E_max)).sum(dim=-1)
            mean_d_e = (w_b1p * delta_E_mean).sum(dim=-1)
            pos_u_g = (w_b1p * F.relu(delta_G_max)).sum(dim=-1)
            neg_m_g = (w_b1p * F.relu(-delta_G_max)).sum(dim=-1)
            mean_d_g = (w_b1p * delta_G_mean).sum(dim=-1)
            scalars = torch.stack((pos_u_e, neg_m_e, mean_d_e, pos_u_g, neg_m_g, mean_d_g), dim=-1)  # (B, K, 6)

            qp_p = self.qp_proj(self.qp_ln(qp.float()))  # (B, P, d_pd)
            p_logits = self.peak_attn(qp_p).squeeze(-1) + torch.log(w_in.float().clamp(min=1e-4))
            any_p = pv_in.any(dim=-1, keepdim=True)
            safe_p = pv_in | (~any_p & (torch.arange(P, device=qp.device)[None, :] == 0))
            p_logits = p_logits.masked_fill(~safe_p, -1e9)
            p_attn = torch.softmax(p_logits, dim=-1) * pv_in.float()  # (B, P)

            w_diff = torch.stack(
                (
                    F.relu(delta_E_max),
                    F.relu(-delta_E_max),
                    F.relu(delta_G_max),
                    F.relu(-delta_G_max),
                ),
                dim=2,
            ) * p_attn[:, None, None, :]  # (B, K, 4, P)
            diff_ctx = torch.einsum("bckp,bpd->bckd", w_diff, qp_p).reshape(B, K, 4 * self.d_pd)

            feat = torch.cat((scalars, diff_ctx), dim=-1)
            delta_z = self.out_mlp(feat) * self.res_gate[None, None, :]
            delta_z = (delta_z - _masked_mean_k(delta_z, cand_valid, dim=1)) * cand_valid[:, :, None].float()
            return delta_z


class FragTreeCascadePairBias(nn.Module):
    """Candidate-specific fragmentation-tree parent-child + neutral-loss cascade pairwise peak bias (`O(N_pair)`).

    Combines ONE BF16 GEMM (`overlap = M @ M.T`, ~0.08 ms) over candidate `c`'s real Head-1 fragment
    atom bitmasks with exact FP64 O(B_q) chemical neutral-loss bank matching (32 universal + NP losses):
      - Graph parent-child containment (`cont_ji`, `cont_ij`), Jaccard core overlap, complementary halves
      - Directed cleavage cascade (`mz_i > mz_j` & `M_j subset M_i`, and reverse)
      - Chemical-NL-verified graph cascade (`nl_hit(|mz_i - mz_j|) * cascade_ij / ji`)
      - Signed fragment atom-count drop `(sz_i - sz_j) / n_atoms`
    Strictly zero-init last layer -> exact step-0 identity, 100% candidate-permutation equivariant.
    """

    N_FEAT = 10

    def __init__(self, n_heads: int):
        super().__init__()
        self.n_heads = int(n_heads)
        self.register_buffer("nl_masses", torch.tensor(_NEUTRAL_LOSS_MASSES, dtype=torch.float64), persistent=False)
        self.in_proj = nn.Linear(self.N_FEAT, 24)
        self.out_proj = nn.Linear(24, self.n_heads)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        frag_mask: torch.Tensor,  # (N_pair, P, A)
        n_atoms: torch.Tensor,  # (N_pair,)
        mz: torch.Tensor,  # (B_q, P) float64/float32
        peak_valid: torch.Tensor,  # (B_q, P) bool
        B_q: int,
        C: int,
    ) -> torch.Tensor:
        N_pair, P = frag_mask.shape[:2]
        dev = frag_mask.device
        act_dtype = frag_mask.dtype

        # 1. O(B_q) exact FP64 directed mass-order & 32-NL hit indicator
        with torch.autocast(dev.type, enabled=False):
            mz64 = mz.double()
            both_q = peak_valid[:, :, None] & peak_valid[:, None, :]
            dmz = mz64[:, :, None] - mz64[:, None, :]  # (B_q, P, P)
            abs_dmz = dmz.abs()
            max_mz = torch.maximum(mz64[:, :, None], mz64[:, None, :]).clamp(min=1.0)
            sigma_nl = torch.clamp(15e-6 * max_mz, min=0.004)
            nl_diff = (abs_dmz[..., None] - self.nl_masses[None, None, None, :]) / sigma_nl[..., None]
            nl_hit = torch.exp(-0.5 * nl_diff.square()).amax(dim=-1).float() * both_q.float()
            dir_ij = torch.sigmoid((dmz - 0.5) / 0.25).float() * both_q.float()
            dir_ji = torch.sigmoid((-dmz - 0.5) / 0.25).float() * both_q.float()

        # 2. O(N_pair) candidate-specific graph fragment overlap via ONE BF16/FP16 GEMM
        overlap = torch.bmm(frag_mask, frag_mask.transpose(1, 2)).float()
        with torch.autocast(dev.type, enabled=False):
            sz = frag_mask.float().sum(dim=-1)  # (N_pair, P)
            sz_i = sz[:, :, None]
            sz_j = sz[:, None, :]
            both = ((sz_i > 0.5) & (sz_j > 0.5)).float()
            cont_ji = (overlap / sz_j.clamp(min=1.0)).clamp(0.0, 1.0) * both
            cont_ij = (overlap / sz_i.clamp(min=1.0)).clamp(0.0, 1.0) * both
            jacc = (overlap / (sz_i + sz_j - overlap).clamp(min=1.0)).clamp(0.0, 1.0) * both
            disjoint = (overlap < 0.5).float()
            na = n_atoms.float().clamp(min=1.0)[:, None, None]
            comp = disjoint * ((sz_i + sz_j) / na).clamp(max=1.5) * both
            delta_sz = ((sz_i - sz_j) / na).clamp(-1.0, 1.0) * both

            dir_ij_p = dir_ij[:, None].expand(B_q, C, P, P).reshape(N_pair, P, P)
            dir_ji_p = dir_ji[:, None].expand(B_q, C, P, P).reshape(N_pair, P, P)
            nl_hit_p = nl_hit[:, None].expand(B_q, C, P, P).reshape(N_pair, P, P)

            cascade_ij = cont_ji * dir_ij_p
            cascade_ji = cont_ij * dir_ji_p
            nl_cascade_ij = cascade_ij * nl_hit_p
            nl_cascade_ji = cascade_ji * nl_hit_p

            feat = torch.stack(
                (cont_ji, cont_ij, jacc, comp, both, cascade_ij, cascade_ji, nl_cascade_ij, nl_cascade_ji, delta_sz),
                dim=-1,
            )

        h = F.gelu(self.in_proj(feat.to(act_dtype)))  # (N_pair, P, P, 24)
        w2 = self.out_proj.weight.to(h.dtype).expand(N_pair, -1, -1)  # (N_pair, H, 24)
        b2 = self.out_proj.bias.to(h.dtype)[None, :, None]
        return (torch.bmm(w2, h.flatten(1, 2).transpose(1, 2)) + b2).view(N_pair, self.n_heads, P, P)


class PeakResidualDuelBlock(nn.Module):
    """PeakDuel v2 (`use_peak_residual_duel=True`): O(K x P) per-peak explanation-residual comparative attention.

    Directly compares per-peak explanation residuals across all `K` candidates in the same bag:
      - Linear-intensity unexplained residual `U_lin = w_lin * (1 - resp)` & leave-one-out best rival diff
      - Responsibility, gain, hard support, `log_p_det`, calibrated `dmz_ppm` & cross-candidate disagreement `std_k`
      - 1-layer `CandidateAxisBlock` along `K` independently at every peak `p` fused with spectrum peak context `qp`
      - 4-head diagnostic-peak attention pooling biased by linear intensity + cross-candidate disagreement
    Strictly candidate-permutation equivariant & mean-centered across `K`.
    """

    N_PK_FEAT = 18

    def __init__(self, d_spec: int, d_duel: int, d_pd: int = 64, n_heads: int = 4, gate_init: float = 0.05):
        super().__init__()
        self.d_pd = int(d_pd)
        self.qp_ln = nn.LayerNorm(d_spec)
        self.qp_proj = nn.Linear(d_spec, self.d_pd, bias=False)
        self.feat_in = nn.Sequential(nn.LayerNorm(self.N_PK_FEAT), nn.Linear(self.N_PK_FEAT, self.d_pd))
        self.cand_attn = CandidateAxisBlock(self.d_pd, n_heads, layerscale_init=0.28)
        self.pool_q = nn.Linear(self.d_pd, 4)
        self.pool_w_alpha = nn.Parameter(torch.tensor([1.0, 0.5, 0.25, 0.0]))
        self.pool_dis_alpha = nn.Parameter(torch.tensor([0.5, 1.0, 0.5, 0.0]))
        in_dim = 8 + 4 * self.d_pd
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_duel),
            nn.SiLU(),
            nn.Linear(d_duel, d_duel),
        )
        nn.init.normal_(self.out_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.out_mlp[-1].bias)
        self.res_gate = nn.Parameter(torch.full((d_duel,), float(gate_init)))

    def forward(
        self,
        *,
        resp_p: torch.Tensor,  # (B, K, P) detached Head-1 responsibility
        gain_p: torch.Tensor,  # (B, K, P) detached Head-1 LL gain
        supp_p: torch.Tensor,  # (B, K, P) detached Head-1 hard support
        lpd_p: torch.Tensor,  # (B, K, P) detached Head-1 log_p_det / 10
        dmz_p: torch.Tensor,  # (B, K, P) detached Head-1 calibrated/raw dmz_ppm
        qp: torch.Tensor,  # (B, P, d_spec)
        w_in: torch.Tensor,  # (B, P)
        pv_in: torch.Tensor,  # (B, P) bool
        cand_valid: torch.Tensor,  # (B, K) bool
    ) -> torch.Tensor:
        B, K, P = resp_p.shape
        dev = resp_p.device
        act_dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.qp_proj.weight.dtype

        with torch.autocast(dev.type, enabled=False):
            valid_cp = (cand_valid[:, :, None] & pv_in[:, None, :]).float()
            w_p = w_in.float().clamp(min=0.0) * pv_in.float()
            w_norm = w_p / w_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, P)
            w_sq = w_p * w_p
            w_lin = w_sq / w_sq.sum(dim=-1, keepdim=True).clamp(min=1e-12)  # (B, P)
            w_b1p = w_norm[:, None, :]
            wl_b1p = w_lin[:, None, :]

            E = resp_p.detach().float().clamp(0.0, 1.0) * valid_cp
            G = gain_p.detach().float().asinh() * valid_cp
            S = supp_p.detach().float().clamp(0.0, 1.0) * valid_cp
            L = lpd_p.detach().float().clamp(-3.0, 0.5) * valid_cp
            D = dmz_p.detach().float().clamp(0.0, 3.0) * valid_cp
            U_lin = wl_b1p * (1.0 - E) * valid_cp  # linear unexplained peak mass

            mean_E = _masked_mean_k(E, cand_valid, dim=1)
            mean_G = _masked_mean_k(G, cand_valid, dim=1)
            mean_S = _masked_mean_k(S, cand_valid, dim=1)
            mean_D = _masked_mean_k(D, cand_valid, dim=1)
            mean_U = _masked_mean_k(U_lin, cand_valid, dim=1)

            delta_E_max = (E - _leave_one_out_max(E, cand_valid)) * valid_cp
            delta_E_mean = (E - mean_E) * valid_cp
            delta_G_max = (G - _leave_one_out_max(G, cand_valid)) * valid_cp
            delta_G_mean = (G - mean_G) * valid_cp
            # Positive when candidate leaves MORE linear peak intensity unexplained than its best rival
            loo_min_U = -_leave_one_out_max(-U_lin, cand_valid)
            delta_U_min = (U_lin - loo_min_U) * valid_cp
            delta_U_mean = (U_lin - mean_U) * valid_cp
            delta_S_mean = (S - mean_S) * valid_cp
            delta_L_max = (L - _leave_one_out_max(L, cand_valid)).clamp(-2.0, 2.0) * valid_cp
            delta_D_mean = (D - mean_D).clamp(-2.0, 2.0) * valid_cp

            # Cross-candidate disagreement std at each peak (strictly candidate-symmetric)
            std_E = _masked_mean_k(delta_E_mean.square(), cand_valid, dim=1).clamp(min=1e-8).sqrt()  # (B, 1, P)
            std_G = _masked_mean_k(delta_G_mean.square(), cand_valid, dim=1).clamp(min=1e-8).sqrt()  # (B, 1, P)

            # 8 global residual summary scalars (B, K, 8)
            pos_u_e = (w_b1p * F.relu(delta_E_max)).sum(dim=-1)
            neg_m_e = (w_b1p * F.relu(-delta_E_max)).sum(dim=-1)
            mean_d_e = (w_b1p * delta_E_mean).sum(dim=-1)
            unexpl_lin_sum = U_lin.sum(dim=-1)
            unexpl_lin_diff = delta_U_mean.sum(dim=-1)
            pos_u_g = (w_b1p * F.relu(delta_G_max)).sum(dim=-1)
            neg_m_g = (w_b1p * F.relu(-delta_G_max)).sum(dim=-1)
            mean_d_g = (w_b1p * delta_G_mean).sum(dim=-1)
            scalars = torch.stack(
                (pos_u_e, neg_m_e, mean_d_e, unexpl_lin_sum, unexpl_lin_diff, pos_u_g, neg_m_g, mean_d_g), dim=-1
            )

            # 18 per-peak comparative features -> (B, P, K, 18)
            log_wl = (torch.log(w_lin.clamp(min=1e-5)) / 10.0)[:, None, :].expand(B, K, P) * valid_cp
            feat_bkp = torch.stack(
                (
                    E,
                    delta_E_max,
                    delta_E_mean,
                    G,
                    delta_G_max,
                    delta_G_mean,
                    U_lin * 5.0,
                    delta_U_min * 5.0,
                    delta_U_mean * 5.0,
                    S,
                    delta_S_mean,
                    L,
                    delta_L_max,
                    D,
                    delta_D_mean,
                    std_E.expand(B, K, P) * valid_cp,
                    std_G.expand(B, K, P) * valid_cp,
                    log_wl,
                ),
                dim=-1,
            )  # (B, K, P, 18)
            feat_bpk = feat_bkp.permute(0, 2, 1, 3).contiguous()  # (B, P, K, 18)

            log_wl_bpk = torch.log(w_lin.clamp(min=1e-5))[:, :, None, None]  # (B, P, 1, 1)
            dis_bpk = torch.log1p(std_E.squeeze(1) + std_G.squeeze(1))[:, :, None, None]  # (B, P, 1, 1)

        # Fuse spectrum peak context + per-peak comparative features & run O(K x P) CandidateAxisBlock
        qp_p = self.qp_proj(self.qp_ln(qp.to(act_dtype)))  # (B, P, d_pd)
        valid_pk = pv_in[:, :, None] & cand_valid[:, None, :]  # (B, P, K)
        h_pk = (self.feat_in(feat_bpk.to(act_dtype)) + qp_p[:, :, None, :]) * valid_pk[..., None].to(act_dtype)
        h_pk = self.cand_attn(h_pk.reshape(B * P, K, self.d_pd), valid_pk.reshape(B * P, K)).view(B, P, K, self.d_pd)

        # 4-head diagnostic-peak attention pooling over P
        with torch.autocast(dev.type, enabled=False):
            p_logits = (
                self.pool_q(h_pk.to(self.pool_q.weight.dtype)).float()
                + self.pool_w_alpha[None, None, None, :].float() * log_wl_bpk
                + self.pool_dis_alpha[None, None, None, :].float() * dis_bpk
            )  # (B, P, K, 4)
            any_p = pv_in.any(dim=-1, keepdim=True)  # (B, 1)
            safe_p = pv_in | (~any_p & (torch.arange(P, device=dev)[None, :] == 0))
            p_logits = p_logits.masked_fill(~safe_p[:, :, None, None], -1e9)
            p_attn = torch.softmax(p_logits, dim=1) * pv_in[:, :, None, None].float()  # (B, P, K, 4)
            pooled = torch.einsum("bpkh,bpkd->bkhd", p_attn, h_pk.float()).reshape(B, K, 4 * self.d_pd)

            feat = torch.cat((scalars, pooled), dim=-1)
            delta_z = self.out_mlp(feat.to(self.out_mlp[0].weight.dtype)).float() * self.res_gate.float()[None, None, :]
            delta_z = (delta_z - _masked_mean_k(delta_z, cand_valid, dim=1)) * cand_valid[:, :, None].float()
            return delta_z


class AtomPeakCrossAttn(nn.Module):
    """Fine-grained Atom-to-Peak Cross-Attention (`use_atom_peak=True`).

    Lets every molecule atom embedding `mol_atoms (N_mol, A, d_mol)` directly attend to all spectrum
    peak + neutral-loss tokens `qp (B_q, P, d_spec)` via one fused SDPA call (not restricted to
    2-bond MAGMa fragment masks!), pooling into a strictly zero-initialized residual added to `h_base`.
    """

    def __init__(
        self,
        d_mol: int,
        d_spec: int,
        d_cross: int,
        d_ap: int = 128,
        n_heads: int = 4,
        dropout: float = 0.10,
        gate_init: float = 0.0,
    ):
        super().__init__()
        assert d_ap % n_heads == 0, f"atom_peak_dim ({d_ap}) must be divisible by atom_peak_heads ({n_heads})"
        self.d_ap = int(d_ap)
        self.n_heads = int(n_heads)
        self.d_head = self.d_ap // self.n_heads
        self.dropout = float(dropout)

        self.atom_ln = nn.LayerNorm(d_mol)
        self.spec_ln = nn.LayerNorm(d_spec)
        self.q_proj = nn.Linear(d_mol, self.d_ap, bias=False)
        self.kv_proj = nn.Linear(d_spec, 2 * self.d_ap, bias=False)
        self.w_bias_scale = nn.Parameter(torch.full((self.n_heads,), 0.25))
        self.atom_pool_q = nn.Linear(self.d_ap, 2)
        self.out_proj = nn.Sequential(nn.LayerNorm(2 * self.d_ap), nn.Linear(2 * self.d_ap, d_cross))
        # Per-channel residual gate (default 0.0 -> exact step-0 identity; e.g. 0.05 for LayerScale init)
        self.res_gate = nn.Parameter(torch.full((d_cross,), float(gate_init)))

    def forward(
        self,
        *,
        mol_atoms: torch.Tensor,  # (N_mol, A, d_mol)
        mol_atom_valid: torch.Tensor,  # (N_mol, A) bool
        qp: torch.Tensor,  # (B_q, P, d_spec)
        w: torch.Tensor,  # (B_q, P)
        peak_valid: torch.Tensor,  # (B_q, P) bool
        cand_mol: torch.Tensor,  # (B_q, C) int64
        cand_valid: torch.Tensor,  # (B_q, C) bool
    ) -> torch.Tensor:
        B_q, C = cand_mol.shape
        N_mol, A, _ = mol_atoms.shape
        P = qp.shape[1]
        H, Dh = self.n_heads, self.d_head
        dev = qp.device

        # Project once at O(N_mol) and O(B_q)
        q_mol = self.q_proj(self.atom_ln(mol_atoms))  # (N_mol, A, d_ap)
        k_spec, v_spec = self.kv_proj(self.spec_ln(qp)).chunk(2, dim=-1)  # (B_q, P, d_ap) each

        cm_safe = cand_mol.clamp(0, max(0, N_mol - 1))
        q = q_mol[cm_safe].view(B_q * C, A, H, Dh).transpose(1, 2)  # (B*C, H, A, Dh)
        k = k_spec[:, None, :, :].expand(B_q, C, P, self.d_ap).reshape(B_q * C, P, H, Dh).transpose(1, 2)
        v = v_spec[:, None, :, :].expand(B_q, C, P, self.d_ap).reshape(B_q * C, P, H, Dh).transpose(1, 2)

        # QK RMSNorm for bf16/fp16 stability
        q = F.rms_norm(q, (Dh,)).to(v.dtype)
        k = F.rms_norm(k, (Dh,)).to(v.dtype)

        # Intensity-biased additive peak attention mask (B*C, H, 1, P)
        any_p = peak_valid.any(dim=-1, keepdim=True)  # (B_q, 1)
        safe_p = peak_valid | (~any_p & (torch.arange(P, device=dev)[None, :] == 0))
        log_w = torch.log(w.float().clamp(min=1e-4))  # (B_q, P)
        bias = self.w_bias_scale[None, :, None].float() * log_w[:, None, :]  # (B_q, H, P)
        neg_val = _neg_mask(v.dtype)
        bias = bias.masked_fill(~safe_p[:, None, :], neg_val).to(v.dtype)
        attn_bias = bias[:, None, :, None, :].expand(B_q, C, H, 1, P).reshape(B_q * C, H, 1, P)

        drop_p = self.dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p)  # (B*C, H, A, Dh)
        attn_out = attn_out.transpose(1, 2).reshape(B_q, C, A, self.d_ap)

        # 2-head masked attention pooling over valid atoms A
        a_valid = mol_atom_valid[cm_safe]  # (B_q, C, A)
        any_a = a_valid.any(dim=-1, keepdim=True)  # (B_q, C, 1)
        safe_a = a_valid | (~any_a & (torch.arange(A, device=dev)[None, None, :] == 0))
        pool_logits = self.atom_pool_q(attn_out).float()  # (B_q, C, A, 2)
        pool_logits = pool_logits.masked_fill(~safe_a[..., None], -1e9)
        pool_w = torch.softmax(pool_logits, dim=-2) * a_valid[..., None].float()  # (B_q, C, A, 2)
        pooled = torch.einsum("bcah,bcad->bchd", pool_w, attn_out.float()).reshape(B_q, C, 2 * self.d_ap)

        delta_h = self.out_proj(pooled.to(self.out_proj[0].weight.dtype)).float() * self.res_gate.float()[None, None, :]
        mask_bc = (cand_valid & any_p & any_a.squeeze(-1)).float()
        return (delta_h * mask_bc[..., None]).to(attn_out.dtype)


class PeakAtomCrossAttnV2(nn.Module):
    """2-Layer Zero-Prior-Bypass Peak-to-Atom Cross-Attention over Top-K observed & unexplained MS/MS peaks.

    Design guarantees (SpecUni v35-Unfrozen-PeakXAttn):
      1. Atoms query Top-K observed MS/MS peaks encoded with `(m/z, log_int, neutral_loss = pmz - mz, qp)`
         modulated by candidate-specific unexplained Head-1 residuals `(1 - resp, w_norm*(1 - resp), 1 - supp)`.
      2. Zero static-atom bypass: `u` accumulates strictly peak-retrieved context (`ctx`), preventing static
         molecular complexity priors from leaking into SwapGuard when the GNN trunk is unfrozen.
      3. Exact `0.0 ULP` candidate-permutation equivariance (no cross-candidate reduction inside the block).
      4. Feeds BOTH `h_base` (`r_cross` / `h_cand`) and `SpecUniDuelHead`'s `Z` (`s_duel`).
      5. T4-safe FP16 via fused `F.scaled_dot_product_attention` with QK RMSNorm and Top-K peak cap (`K <= 48`).
    """

    def __init__(
        self,
        d_mol: int,
        d_spec: int,
        d_cross: int,
        d_duel: int,
        d_ap: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        topk: int = 48,
        dropout: float = 0.10,
        gate_init: float = 0.05,
    ):
        super().__init__()
        assert d_ap % n_heads == 0, f"peak_atom_xattn_dim ({d_ap}) must be divisible by heads ({n_heads})"
        self.d_ap = int(d_ap)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_head = self.d_ap // self.n_heads
        self.topk = int(topk)
        self.dropout = float(dropout)

        self.atom_ln = nn.LayerNorm(d_mol)
        self.atom_in = nn.Linear(d_mol, self.d_ap, bias=False)
        self.spec_ln = nn.LayerNorm(d_spec)
        self.qp_proj = nn.Linear(d_spec, self.d_ap, bias=False)
        self.peak_phys_in = nn.Sequential(
            nn.LayerNorm(4),
            nn.Linear(4, self.d_ap),
            nn.SiLU(),
            nn.Linear(self.d_ap, self.d_ap),
        )

        self.q_lns = nn.ModuleList([nn.LayerNorm(self.d_ap) for _ in range(self.n_layers)])
        self.q_projs = nn.ModuleList([nn.Linear(self.d_ap, self.d_ap, bias=False) for _ in range(self.n_layers)])
        self.kv_projs = nn.ModuleList([nn.Linear(self.d_ap, 2 * self.d_ap, bias=False) for _ in range(self.n_layers)])
        self.unexpl_v_projs = nn.ModuleList([nn.Linear(3, self.d_ap, bias=False) for _ in range(self.n_layers)])
        self.unexpl_bias_projs = nn.ModuleList([nn.Linear(3, self.n_heads) for _ in range(self.n_layers)])
        self.w_bias_scales = nn.ParameterList(
            [nn.Parameter(torch.full((self.n_heads,), 0.25)) for _ in range(self.n_layers)]
        )
        self.o_projs = nn.ModuleList([nn.Linear(self.d_ap, self.d_ap, bias=False) for _ in range(self.n_layers)])
        self.u_lns = nn.ModuleList([nn.LayerNorm(self.d_ap) for _ in range(self.n_layers)])
        self.ffn_lns = nn.ModuleList([nn.LayerNorm(self.d_ap) for _ in range(self.n_layers)])
        self.ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d_ap, 2 * self.d_ap),
                    nn.SiLU(),
                    nn.Linear(2 * self.d_ap, self.d_ap),
                )
                for _ in range(self.n_layers)
            ]
        )
        for p_bias in self.unexpl_bias_projs:
            nn.init.zeros_(p_bias.weight)
            nn.init.zeros_(p_bias.bias)

        self.atom_pool_q = nn.Linear(self.d_ap, 2)
        self.out_h = nn.Sequential(nn.LayerNorm(2 * self.d_ap), nn.Linear(2 * self.d_ap, d_cross))
        self.out_duel = nn.Sequential(nn.LayerNorm(2 * self.d_ap), nn.Linear(2 * self.d_ap, d_duel))
        nn.init.normal_(self.out_h[-1].weight, std=0.02)
        nn.init.zeros_(self.out_h[-1].bias)
        nn.init.normal_(self.out_duel[-1].weight, std=0.02)
        nn.init.zeros_(self.out_duel[-1].bias)
        self.res_gate_h = nn.Parameter(torch.full((d_cross,), float(gate_init)))
        self.res_gate_duel = nn.Parameter(torch.full((d_duel,), float(gate_init)))

    def forward(
        self,
        *,
        mol_atoms: torch.Tensor,  # (N_mol, A, d_mol)
        mol_atom_valid: torch.Tensor,  # (N_mol, A) bool
        qp: torch.Tensor,  # (B_q, P, d_spec)
        peak_mz: torch.Tensor,  # (B_q, P)
        precursor_mz: torch.Tensor,  # (B_q,)
        w: torch.Tensor,  # (B_q, P)
        peak_valid: torch.Tensor,  # (B_q, P) bool
        resp_p: torch.Tensor,  # (B_q, C, P) detached Head-1 responsibility
        supp_p: torch.Tensor,  # (B_q, C, P) detached Head-1 hard 2-cut support
        cand_mol: torch.Tensor,  # (B_q, C) int64
        cand_valid: torch.Tensor,  # (B_q, C) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B_q, C = cand_mol.shape
        N_mol, A, _ = mol_atoms.shape
        P = int(qp.shape[1])
        H, Dh = self.n_heads, self.d_head
        dev = qp.device
        act_dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.atom_in.weight.dtype

        # 1. Top-K peak selection (100% candidate-independent, zero host sync)
        K_p = min(self.topk, P)
        if K_p < P:
            w_score = torch.where(peak_valid, w.float().clamp(min=0.0), torch.full_like(w.float(), -1.0))
            _, top_idx = torch.topk(w_score, k=K_p, dim=-1, largest=True, sorted=True)  # (B_q, K_p)
            qp_k = qp.gather(1, top_idx[..., None].expand(-1, -1, qp.shape[-1]))
            mz_k = peak_mz.gather(1, top_idx)
            pmz_k = precursor_mz.gather(1, top_idx) if precursor_mz.ndim == 2 else precursor_mz[:, None]
            w_k = w.gather(1, top_idx)
            pv_k = peak_valid.gather(1, top_idx)
            top_idx_c = top_idx[:, None, :].expand(B_q, C, K_p)
            resp_k = resp_p.detach().gather(2, top_idx_c)
            supp_k = supp_p.detach().gather(2, top_idx_c)
        else:
            qp_k, mz_k, w_k, pv_k = qp, peak_mz, w, peak_valid
            pmz_k = precursor_mz if precursor_mz.ndim == 2 else precursor_mz[:, None]
            resp_k, supp_k = resp_p.detach(), supp_p.detach()

        # 2. Explicit peak physics features (m/z, log_int, neutral_loss, nl_pos) + unexplained residuals
        with torch.autocast(dev.type, enabled=False):
            pv_f = pv_k.float()
            w_pos = w_k.float().clamp(min=0.0) * pv_f
            w_norm = w_pos / w_pos.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B_q, K_p)
            log_w_raw = torch.log(w_norm.clamp(min=1e-5))  # (B_q, K_p)
            mz_f = mz_k.float()
            pmz_f = pmz_k.float()
            nl_da = (pmz_f - mz_f).clamp(-50.0, 1000.0)
            peak_phys = torch.stack(
                (
                    (mz_f / 500.0).clamp(0.0, 4.0) * pv_f,
                    (log_w_raw / 10.0) * pv_f,
                    (nl_da / 500.0) * pv_f,
                    (nl_da > 0.5).float() * pv_f,
                ),
                dim=-1,
            )  # (B_q, K_p, 4)

            unexpl_soft = (1.0 - resp_k.float().clamp(0.0, 1.0)) * pv_f[:, None, :]
            unexpl_w = (w_norm[:, None, :] * unexpl_soft * 5.0).clamp(0.0, 5.0)
            unexpl_hard = (1.0 - supp_k.float().clamp(0.0, 1.0)) * pv_f[:, None, :]
            unexpl_feat_f = torch.stack((unexpl_soft, unexpl_w, unexpl_hard), dim=-1)  # (B_q, C, K_p, 3)

            any_p = pv_k.any(dim=-1, keepdim=True)  # (B_q, 1)
            safe_p = pv_k | (~any_p & (torch.arange(K_p, device=dev)[None, :] == 0))

        peak_base = self.peak_phys_in(peak_phys.to(act_dtype)) + self.qp_proj(self.spec_ln(qp_k.to(act_dtype)))
        unexpl_feat = unexpl_feat_f.to(act_dtype)

        # 3. Project unique atoms ONCE at O(N_mol), gather to (B_q, C, A, d_ap)
        h_atom_mol = self.atom_in(self.atom_ln(mol_atoms.to(act_dtype)))  # (N_mol, A, d_ap)
        cm_safe = cand_mol.clamp(0, max(0, N_mol - 1))
        h0 = h_atom_mol[cm_safe]  # (B_q, C, A, d_ap)

        # 4. 2-layer Zero-Prior-Bypass Atom-to-Peak Cross-Attention (Fused SDPA, T4-safe FP16)
        drop_p = self.dropout if self.training else 0.0
        neg_val = _neg_mask(act_dtype)
        u: torch.Tensor | None = None
        for li in range(self.n_layers):
            q_src = self.q_lns[li](h0) if u is None else self.q_lns[li](h0 + u)
            q = self.q_projs[li](q_src).view(B_q * C, A, H, Dh).transpose(1, 2)
            k_b, v_b = self.kv_projs[li](peak_base).chunk(2, dim=-1)  # (B_q, K_p, d_ap)
            k = k_b[:, None, :, :].expand(B_q, C, K_p, self.d_ap).reshape(B_q * C, K_p, H, Dh).transpose(1, 2)
            v_cand = v_b[:, None, :, :] + self.unexpl_v_projs[li](unexpl_feat)
            v = v_cand.reshape(B_q * C, K_p, H, Dh).transpose(1, 2)

            q = F.rms_norm(q, (Dh,)).to(v.dtype)
            k = F.rms_norm(k, (Dh,)).to(v.dtype)

            base_bias = self.w_bias_scales[li][None, :, None].float() * log_w_raw[:, None, :]  # (B_q, H, K_p)
            unexpl_bias = self.unexpl_bias_projs[li](unexpl_feat).permute(0, 1, 3, 2).float()  # (B_q, C, H, K_p)
            bias = (base_bias[:, None, :, :] + unexpl_bias).masked_fill(~safe_p[:, None, None, :], neg_val).to(v.dtype)
            attn_bias = bias.reshape(B_q * C, H, 1, K_p)

            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop_p)
            ctx = self.o_projs[li](ctx.transpose(1, 2).reshape(B_q, C, A, self.d_ap))
            u = self.u_lns[li](ctx) if u is None else self.u_lns[li](u + ctx)
            u = u + self.ffns[li](self.ffn_lns[li](u))

        assert u is not None
        # 5. 2-head masked attention pooling over valid atoms A (0.0 ULP permutation-equivariant)
        a_valid = mol_atom_valid[cm_safe]  # (B_q, C, A)
        any_a = a_valid.any(dim=-1, keepdim=True)  # (B_q, C, 1)
        safe_a = a_valid | (~any_a & (torch.arange(A, device=dev)[None, None, :] == 0))
        with torch.autocast(dev.type, enabled=False):
            pool_logits = self.atom_pool_q(u.to(self.atom_pool_q.weight.dtype)).float()  # (B_q, C, A, 2)
            pool_logits = pool_logits.masked_fill(~safe_a[..., None], -1e9)
            pool_w = torch.softmax(pool_logits, dim=-2) * a_valid[..., None].float()
            pooled = torch.einsum("bcah,bcad->bchd", pool_w, u.float()).reshape(B_q, C, 2 * self.d_ap)
            mask_bc = (cand_valid & any_p & any_a.squeeze(-1)).float()[..., None]
            delta_h = (
                self.out_h(pooled.to(self.out_h[0].weight.dtype)).float()
                * self.res_gate_h.float()[None, None, :]
                * mask_bc
            )
            delta_z_duel = (
                self.out_duel(pooled.to(self.out_duel[0].weight.dtype)).float()
                * self.res_gate_duel.float()[None, None, :]
                * mask_bc
            )
        return delta_h.to(u.dtype), delta_z_duel


class RegimeScoreScales(nn.Module):
    """Acquisition-conditioned 4-regime `beta_fwd(has_ce, is_multi)` & `beta_duel(has_ce, is_multi)` (SpecUni v36).

    Regimes (100% observable candidate-independent bag metadata, exact 0.0 ULP candidate-permutation invariant):
      0: `ce_present & multi_scan` -> `beta_fwd` init `1.00` (preserves razor-sharp multi-CE Head-1 `ll_fwd`!)
      1: `ce_present & 1_scan`     -> `beta_fwd` init `0.40`
      2: `ce_absent  & multi_scan` -> `beta_fwd` init `0.40`
      3: `ce_absent  & 1_scan`     -> `beta_fwd` init `0.40`
    """

    def __init__(self) -> None:
        super().__init__()
        inv100 = math.log(math.expm1(1.00))
        inv040 = math.log(math.expm1(0.40))
        self.beta_fwd_raw = nn.Parameter(torch.tensor([inv100, inv040, inv040, inv040], dtype=torch.float32))
        self.beta_duel_raw = nn.Parameter(torch.tensor([inv100, inv100, inv100, inv100], dtype=torch.float32))

    def forward(self, regime_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r = regime_id.long().clamp(0, 3)
        bf = F.softplus(self.beta_fwd_raw)[r][:, None]  # (B_q, 1)
        bd = F.softplus(self.beta_duel_raw)[r][:, None]  # (B_q, 1)
        return bf, bd


def compute_bag_regime_id(s_ce: torch.Tensor, sv_in: torch.Tensor) -> torch.Tensor:
    """Compute candidate-independent 4-regime index `(B_q,) in {0, 1, 2, 3}` from `(s_ce, sv_in)`.

    0: ce_present & multi_scan, 1: ce_present & 1_scan, 2: ce_absent & multi_scan, 3: ce_absent & 1_scan.
    """
    sv = sv_in.bool()
    is_multi = sv.sum(dim=-1) > 1
    ce_valid = torch.isfinite(s_ce) & (s_ce > 0.0)
    scan_has_ce = ce_valid.any(dim=-1) & sv if ce_valid.ndim == 3 else (ce_valid & sv)
    has_ce = scan_has_ce.any(dim=-1)
    return (~has_ce).long() * 2 + (~is_multi).long()


class SpecUniDuelHead(nn.Module):
    """Head 3: Spectrum-gated antisymmetric pairwise arbitrator over detached O[p,k], U[g,j,k], and h_cand diffs.

    Guarantees:
      - Exact algebraic antisymmetry: `A_neural(i, j | S) == -A_neural(j, i | S)`
      - Exact candidate-permutation equivariance
      - Bounded by `duel_bound = 3.0` and gated by candidate-symmetric `bag_spec_gate(S)`
      - Zero-init last layer -> exact step-0 parity (`s_duel == 0`)
    """

    def __init__(self, cfg: SpecUniConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_duel
        de = cfg.d_frag_emb
        dh = cfg.d_h_proj
        uw = N_WL_FEATURES  # 16
        scan_dim = 2 * MAX_CE_VALUES + 8

        obs_in = 9 + (N_PEAK_FEATURES + 4) + 2 * uw + 2 * de
        abs_in = 10 + 2 * uw + 2 * de

        self.scan_enc = nn.Sequential(nn.Linear(scan_dim, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.scan_obs_enc = nn.Linear(N_PREC_ISO_FEATURES, d, bias=False) if cfg.use_prec_iso_obs else None
        if self.scan_obs_enc is not None:
            nn.init.zeros_(self.scan_obs_enc.weight)
        if cfg.use_mass_self_cal:
            self.obs_mass_cal_in: nn.Linear | None = nn.Linear(4, d, bias=False)
            nn.init.zeros_(self.obs_mass_cal_in.weight)
            self.scan_mass_cal_in: nn.Sequential | None = nn.Sequential(
                nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d)
            )
            nn.init.zeros_(self.scan_mass_cal_in[-1].weight)
            nn.init.zeros_(self.scan_mass_cal_in[-1].bias)
        else:
            self.obs_mass_cal_in = None
            self.scan_mass_cal_in = None
        if cfg.use_bilat_unmatched:
            self.scan_bilat_in: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * N_BILAT_UNMATCHED_FEATURES, 32), nn.GELU(), nn.Linear(32, d)
            )
            nn.init.zeros_(self.scan_bilat_in[-1].weight)
            nn.init.zeros_(self.scan_bilat_in[-1].bias)
        else:
            self.scan_bilat_in = None
        self.obs_in = nn.Sequential(nn.Linear(obs_in, d), nn.LayerNorm(d), nn.SiLU())
        self.abs_in = nn.Sequential(nn.Linear(abs_in, d), nn.LayerNorm(d), nn.SiLU())

        self.obs_axial = nn.ModuleList(
            CandidateAxisBlock(d, cfg.duel_heads, layerscale_init=cfg.layerscale_init)
            for _ in range(cfg.duel_axial_layers)
        )
        self.abs_axial = nn.ModuleList(
            CandidateAxisBlock(d, cfg.duel_heads, layerscale_init=cfg.layerscale_init)
            for _ in range(cfg.duel_axial_layers)
        )

        if cfg.use_attn_pooling:
            self.obs_pool_q = nn.Linear(d, 4)
            self.obs_pool_alpha = nn.Parameter(torch.tensor([1.0, 0.5, 0.1, 0.0]))
            self.obs_pool_v = nn.Linear(d, d)
            self.obs_pool_out = nn.Linear(d, d)
            self.abs_pool_q = nn.Linear(d, 4)
            self.abs_pool_alpha = nn.Parameter(torch.tensor([1.0, 0.5, 0.1, 0.0]))
            self.abs_pool_v = nn.Linear(d, d)
            self.abs_pool_out = nn.Linear(d, d)
            # 1-layer Pre-Norm Cross-Scan Self-Attention (H=4) + 2-slot PMA
            self.xscan_heads = 4
            self.xscan_pair_mlp = nn.Sequential(nn.Linear(7, 16), nn.GELU(), nn.Linear(16, self.xscan_heads))
            nn.init.zeros_(self.xscan_pair_mlp[-1].weight)
            nn.init.zeros_(self.xscan_pair_mlp[-1].bias)
            self.xscan_ln = nn.LayerNorm(d)
            self.xscan_qkv = nn.Linear(d, 3 * d)
            self.xscan_out = nn.Linear(d, d)
            nn.init.zeros_(self.xscan_out.weight)
            nn.init.zeros_(self.xscan_out.bias)
            self.pma_q_scan = nn.Parameter(torch.randn(1, 2, d) * 0.02)
            self.pma_ln_kv = nn.LayerNorm(d)
            self.pma_q = nn.Linear(d, d)
            self.pma_kv = nn.Linear(d, 2 * d)
            self.pma_out = nn.Linear(d, d)
        else:
            self.obs_pool_q = nn.Linear(d, 1)
            self.abs_pool_q = nn.Linear(d, 1)
            self.obs_pool_alpha = self.obs_pool_v = self.obs_pool_out = None
            self.abs_pool_alpha = self.abs_pool_v = self.abs_pool_out = None
            self.xscan_heads = 0
            self.xscan_pair_mlp = self.xscan_ln = self.xscan_qkv = self.xscan_out = None
            self.pma_q_scan = self.pma_ln_kv = self.pma_q = self.pma_kv = self.pma_out = None
        self.scan_fuse = nn.Sequential(nn.Linear(2 * d + 6, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))

        self.ce_centers = nn.Parameter(torch.tensor([10.0, 25.0, 45.0]), requires_grad=False)
        self.ce_log_width = nn.Parameter(torch.tensor(math.log(12.0)))
        self.kinetics = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.kinetics[-1].weight)
        nn.init.zeros_(self.kinetics[-1].bias)
        self.kinetics_norm = nn.LayerNorm(d)

        self.rel_gate = nn.Sequential(nn.Linear(scan_dim + 2 * d + 3, d), nn.SiLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.rel_gate[-1].weight)
        nn.init.zeros_(self.rel_gate[-1].bias)

        self.spec_gate = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.spec_gate[-1].weight)
        nn.init.constant_(self.spec_gate[-1].bias, 1.0)  # sigmoid(1.0) = 0.73 open at init

        # Projected Head-2 h_cand diffs: Linear(256 -> 64)
        self.h_proj = nn.Sequential(nn.LayerNorm(cfg.d_cross), nn.Linear(cfg.d_cross, dh))

        # SpecUni v18-stepchange: Per-Peak Competitive Explanation Differential (`use_peak_duel=True`)
        self.peak_duel: PeakDuelBlock | None = (
            PeakDuelBlock(d_spec=cfg.d_spec, d_duel=d, d_pd=cfg.peak_duel_dim)
            if cfg.use_peak_duel
            else None
        )
        # SpecUni v26-PhysicsUpgrade: PeakDuel v2 O(K x P) per-peak explanation-residual comparative attention
        self.peak_residual_duel: PeakResidualDuelBlock | None = (
            PeakResidualDuelBlock(d_spec=cfg.d_spec, d_duel=d, d_pd=cfg.peak_duel_dim, n_heads=4, gate_init=0.05)
            if cfg.use_peak_residual_duel
            else None
        )

        # Pairwise duel MLP: 5*d (Z_i, Z_j, Z_i-Z_j, Z_i*Z_j, Zmax_i-Zmax_j) + 4*dh (h_i, h_j, h_i-h_j, h_i*h_j) + 12 D_ij
        pair_in = 5 * d + 4 * dh + 12
        self.duel_mlp = nn.Sequential(
            nn.Linear(pair_in, 2 * d),
            nn.LayerNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, 1, bias=False),
        )
        nn.init.zeros_(self.duel_mlp[-1].weight)

    def forward(
        self,
        *,
        group_bag: torch.Tensor,
        group_valid: torch.Tensor,
        group_real: torch.Tensor,
        n_bags: int,
        bag_cand_valid: torch.Tensor,
        spec_ll: torch.Tensor,
        explained: torch.Tensor,
        scan_feat: torch.Tensor,
        ce_vals: torch.Tensor,
        ce_known: torch.Tensor,
        scan_min_w: torch.Tensor,
        prec_mz: torch.Tensor,
        gpeak_group: torch.Tensor,
        gpeak_valid: torch.Tensor,
        gain: torch.Tensor,
        resp: torch.Tensor,
        supported: torch.Tensor,
        dmz_ppm: torch.Tensor,
        u_obs: torch.Tensor,
        e_obs: torch.Tensor,
        peak_w: torch.Tensor,
        peak_mz: torch.Tensor,
        peak_noise: torch.Tensor,
        peak_feat: torch.Tensor,
        top_mz: torch.Tensor,
        top_p: torch.Tensor,
        top_valid: torch.Tensor,
        top_u: torch.Tensor,
        top_e: torch.Tensor,
        h_cand: torch.Tensor,  # (B, K, d_cross)
        scan_adduct: torch.Tensor | None = None,
        scan_obs_feat: torch.Tensor | None = None,
        dmz_ppm_cal: torch.Tensor | None = None,
        scan_mass_cal: torch.Tensor | None = None,
        scan_bilat: torch.Tensor | None = None,
        peak_duel_resp: torch.Tensor | None = None,
        peak_duel_gain: torch.Tensor | None = None,
        peak_duel_supp: torch.Tensor | None = None,
        peak_duel_lpd: torch.Tensor | None = None,
        peak_duel_dmz: torch.Tensor | None = None,
        peak_duel_qp: torch.Tensor | None = None,
        peak_duel_w: torch.Tensor | None = None,
        peak_duel_pv: torch.Tensor | None = None,
        peak_xattn_duel: torch.Tensor | None = None,
        chunk_k: int = 32,
        presorted: bool = False,
        n_scans_cap: int | None = None,
    ) -> dict[str, torch.Tensor]:
        G, K = group_valid.shape
        B = n_bags
        dev = spec_ll.device
        dtype = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else self.scan_enc[0].weight.dtype

        # Strict detach firewall on all Head-1 physical evidence entering Head 3!
        spec_ll = spec_ll.detach()
        explained = explained.detach()
        gain = gain.detach()
        resp = resp.detach()
        supported = supported.detach()
        dmz_ppm = dmz_ppm.detach()
        top_p = top_p.detach()

        scan_emb = self.scan_enc(scan_feat.to(dtype))  # (G, d)
        if self.scan_obs_enc is not None and scan_obs_feat is not None:
            scan_emb = scan_emb + self.scan_obs_enc(scan_obs_feat.to(dtype))

        # 1. Observed Peak Differential Tensor O[p, k]
        pk_cand_ok = group_valid[gpeak_group] & gpeak_valid[:, None]
        gain_m = gain - _masked_mean_k(gain, pk_cand_ok, dim=1)
        gain_mx = gain - _masked_max_k(gain, pk_cand_ok, dim=1)
        resp_m = resp - _masked_mean_k(resp, pk_cand_ok, dim=1)
        supp_m = supported - _masked_mean_k(supported, pk_cand_ok, dim=1)
        dmz_m = dmz_ppm - _masked_mean_k(dmz_ppm, pk_cand_ok, dim=1)
        u_obs_m = u_obs - _masked_mean_k(u_obs, pk_cand_ok, dim=1)
        e_obs_m = e_obs - _masked_mean_k(e_obs, pk_cand_ok, dim=1)

        pmz_g = prec_mz[gpeak_group].clamp_min(1.0)
        p_meta = torch.cat(
            (
                peak_feat.float(),
                torch.stack((peak_w, peak_mz / 500.0, peak_mz / pmz_g, peak_noise / 6.0), dim=-1),
            ),
            dim=-1,
        )
        p_meta_k = p_meta[:, None, :].expand(-1, K, -1)
        obs_scalars = torch.stack(
            (gain.asinh(), gain_m.asinh(), gain_mx.asinh(), resp, resp_m, supported, supp_m, dmz_ppm, dmz_m),
            dim=-1,
        )
        O_raw = torch.cat((obs_scalars, p_meta_k, u_obs, u_obs_m, e_obs.float(), e_obs_m.float()), dim=-1)
        O_raw = O_raw.masked_fill(~pk_cand_ok[:, :, None], 0.0)
        H_obs = self.obs_in(O_raw.to(dtype)) + _gather_nd(scan_emb, gpeak_group, presorted=True)[:, None, :]
        if self.obs_mass_cal_in is not None and dmz_ppm_cal is not None:
            dmz_c = dmz_ppm_cal.detach()
            dmz_c_m = dmz_c - _masked_mean_k(dmz_c, pk_cand_ok, dim=1)
            cal_d = dmz_ppm - dmz_c
            cal_d_m = cal_d - _masked_mean_k(cal_d, pk_cand_ok, dim=1)
            obs_cal = torch.stack((dmz_c, dmz_c_m, cal_d, cal_d_m), dim=-1).masked_fill(~pk_cand_ok[:, :, None], 0.0)
            H_obs = H_obs + self.obs_mass_cal_in(obs_cal.to(dtype))
        H_obs = H_obs.masked_fill(~pk_cand_ok[:, :, None], 0.0)
        for layer in self.obs_axial:
            H_obs = layer(H_obs, pk_cand_ok)

        if self.cfg.use_attn_pooling and self.obs_pool_alpha is not None:
            d_duel = H_obs.shape[-1]
            hd_pool = d_duel // 4
            log_pw = torch.log(peak_w.clamp_min(1e-5))[:, None, None]
            obs_q = self.obs_pool_q(H_obs).float() + self.obs_pool_alpha[None, None, :] * log_pw
            obs_att = _seg_softmax(
                obs_q.reshape(-1, K * 4), gpeak_group, G, pk_cand_ok.repeat_interleave(4, dim=1), presorted=True
            ).view(-1, K, 4)
            v_obs = self.obs_pool_v(H_obs).view(-1, K, 4, hd_pool)
            z_obs = _seg_sum(
                (obs_att[:, :, :, None].to(v_obs.dtype) * v_obs).reshape(-1, K, d_duel),
                gpeak_group,
                G,
                presorted=True,
            )
            z_obs = self.obs_pool_out(z_obs)
        else:
            obs_q = self.obs_pool_q(H_obs).squeeze(-1).float() + torch.log(peak_w.clamp_min(1e-5))[:, None]
            obs_att = _seg_softmax(obs_q, gpeak_group, G, pk_cand_ok, presorted=True)
            z_obs = _seg_sum(obs_att[:, :, None].to(H_obs.dtype) * H_obs, gpeak_group, G, presorted=True)

        # 2. Comparative Predicted-ABSENT Falsification Tensor U[g, j, k]
        absent = build_comparative_absent_tensor(
            top_mz,
            top_p,
            top_valid,
            top_u,
            top_e,
            group_valid,
            prec_mz,
            absent_per_cand=self.cfg.absent_per_cand,
            prob_floor=self.cfg.absent_prob_floor,
            tol_ppm=self.cfg.absent_tol_ppm,
            tol_abs=self.cfg.absent_tol_abs,
            max_channels=self.cfg.max_absent_channels,
        )
        P_k = absent["P_k"]
        P_dm = absent["P_diff_mean"]
        P_dmin = absent["P_diff_min"]
        chan_w = absent["chan_w"]
        chan_valid = absent["chan_valid"]
        chan_mz = absent["chan_mz"]
        u_abs = absent["u_abs"]
        e_abs = absent["e_abs"]

        abs_cand_ok = group_valid[:, None, :] & chan_valid[:, :, None]
        floor_g = scan_min_w[:, None, None]
        P_above = (P_k - floor_g).clamp_min(0.0)
        P_above_m = torch.where(abs_cand_ok, P_above - _masked_mean_k(P_above, abs_cand_ok, dim=2), torch.zeros_like(P_above))
        logP = torch.log1p(P_k / 0.01)
        logP_m = logP - _masked_mean_k(logP, abs_cand_ok, dim=2)
        u_abs_m = u_abs - _masked_mean_k(u_abs, abs_cand_ok, dim=2)
        e_abs_m = e_abs - _masked_mean_k(e_abs, abs_cand_ok, dim=2)
        mz_500 = (chan_mz / 500.0)[:, :, None].expand(-1, -1, K)
        mz_rel = (chan_mz / prec_mz.clamp_min(1.0)[:, None])[:, :, None].expand(-1, -1, K)
        floor_b = floor_g.expand(-1, P_k.shape[1], K)

        abs_scalars = torch.stack((P_k, P_dm, P_dmin, P_above, P_above_m, logP, logP_m, mz_500, mz_rel, floor_b), dim=-1)
        U_raw = torch.cat((abs_scalars, u_abs, u_abs_m, e_abs.float(), e_abs_m.float()), dim=-1)
        U_raw = U_raw.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        H_abs = self.abs_in(U_raw.to(dtype)) + scan_emb[:, None, None, :]
        H_abs = H_abs.masked_fill(~abs_cand_ok[:, :, :, None], 0.0)
        for layer in self.abs_axial:
            H_abs = layer(H_abs, abs_cand_ok)

        p_max_j = _masked_max_k(P_k, abs_cand_ok, dim=2).squeeze(-1)
        abs_prior = torch.log((chan_w * p_max_j).clamp_min(1e-7))[:, :, None]
        any_abs_j = abs_cand_ok.any(dim=1, keepdim=True)
        if self.cfg.use_attn_pooling and self.abs_pool_alpha is not None:
            d_duel = H_abs.shape[-1]
            hd_pool = d_duel // 4
            abs_q = self.abs_pool_q(H_abs).float() + self.abs_pool_alpha[None, None, None, :] * abs_prior[..., None]
            abs_att = torch.softmax(abs_q.masked_fill(~(abs_cand_ok | ~any_abs_j)[..., None], -1e9), dim=1)
            abs_att = torch.where(abs_cand_ok[..., None], abs_att, torch.zeros_like(abs_att))
            v_abs = self.abs_pool_v(H_abs).view(G, -1, K, 4, hd_pool)
            z_abs = (abs_att[:, :, :, :, None].to(v_abs.dtype) * v_abs).sum(dim=1).reshape(G, K, d_duel)
            z_abs = self.abs_pool_out(z_abs)
        else:
            abs_q = self.abs_pool_q(H_abs).squeeze(-1).float() + abs_prior
            abs_att = torch.softmax(abs_q.masked_fill(~(abs_cand_ok | ~any_abs_j), -1e9), dim=1)
            abs_att = torch.where(abs_cand_ok, abs_att, torch.zeros_like(abs_att))
            z_abs = (abs_att[:, :, :, None].to(H_abs.dtype) * H_abs).sum(dim=1)

        # 3. Candidate-Symmetric Spectrum-Support Gate
        gv = group_valid & group_real[:, None]
        expl_max_g = _masked_max_k(explained, gv, dim=1).squeeze(1)
        expl_mean_g = _masked_mean_k(explained, gv, dim=1).squeeze(1)
        ll_max_g = _masked_max_k(spec_ll, gv, dim=1).squeeze(1)
        ll_mean_g = _masked_mean_k(spec_ll, gv, dim=1).squeeze(1)
        obs_gain_g = _seg_sum((peak_w[:, None] * gain).masked_fill(~pk_cand_ok, 0.0), gpeak_group, G, presorted=True)
        gain_max_g = _masked_max_k(obs_gain_g, gv, dim=1).squeeze(1)
        gate_in = torch.stack(
            (
                expl_max_g,
                expl_mean_g,
                (ll_max_g / 10.0).clamp(-3.0, 3.0),
                ((ll_max_g - ll_mean_g) / 10.0).clamp(0.0, 3.0),
                gain_max_g.asinh(),
            ),
            dim=-1,
        )
        spec_gate_g = torch.sigmoid(self.spec_gate(gate_in.to(dtype)).squeeze(-1).float())
        spec_gate_g = torch.where(group_real, spec_gate_g, torch.zeros_like(spec_gate_g))
        z_abs = z_abs * spec_gate_g[:, None, None].to(z_abs.dtype)

        ll_diff = torch.where(gv, spec_ll - ll_mean_g[:, None], torch.zeros_like(spec_ll))
        expl_diff = torch.where(gv, explained - expl_mean_g[:, None], torch.zeros_like(explained))
        abs_mass_g = (chan_w[:, :, None] * P_k).sum(dim=1) * spec_gate_g[:, None]
        abs_mass_diff = torch.where(gv, abs_mass_g - _masked_mean_k(abs_mass_g, gv, dim=1), torch.zeros_like(abs_mass_g))
        abs_max_diff = torch.where(gv, P_dmin.amax(dim=1) * spec_gate_g[:, None], torch.zeros_like(abs_mass_g))

        u_obs_scalar = u_obs[:, :, :4].mean(dim=-1)
        uniq_obs_g = _seg_sum((peak_w[:, None] * gain * u_obs_scalar).masked_fill(~pk_cand_ok, 0.0), gpeak_group, G, presorted=True)
        uniq_obs_diff = torch.where(gv, uniq_obs_g - _masked_mean_k(uniq_obs_g, gv, dim=1), torch.zeros_like(uniq_obs_g))
        u_abs_scalar = u_abs[:, :, :, :4].mean(dim=-1)
        uniq_abs_g = (chan_w[:, :, None] * P_k * u_abs_scalar).sum(dim=1) * spec_gate_g[:, None]
        uniq_abs_diff = torch.where(gv, uniq_abs_g - _masked_mean_k(uniq_abs_g, gv, dim=1), torch.zeros_like(uniq_abs_g))

        phys_g = torch.stack(
            (ll_diff.asinh(), expl_diff, abs_mass_diff, abs_max_diff, uniq_obs_diff.asinh(), uniq_abs_diff),
            dim=-1,
        )
        z_scan = self.scan_fuse(torch.cat((z_obs, z_abs, phys_g.to(dtype)), dim=-1))
        if self.scan_mass_cal_in is not None and scan_mass_cal is not None:
            smc = scan_mass_cal.detach().masked_fill(~gv[:, :, None], 0.0)
            z_scan = z_scan + self.scan_mass_cal_in(smc.to(dtype))
        if self.scan_bilat_in is not None and scan_bilat is not None:
            sb_raw = scan_bilat.detach().float().masked_fill(~gv[:, :, None], 0.0)
            sb_diff = (sb_raw - _masked_mean_k(sb_raw, gv, dim=1)) * gv[:, :, None].float()
            sb_in = torch.cat((sb_raw, sb_diff), dim=-1)
            z_scan = z_scan + self.scan_bilat_in(sb_in.to(dtype))
        z_scan = (z_scan - _masked_mean_k(z_scan, gv, dim=1)) * gv[:, :, None].to(dtype)

        # 4. 2D Multi-Scan Breakdown Kinetics & Scan-Reliability Gate
        ce_width = self.ce_log_width.exp().clamp(2.0, 50.0)
        rbf = torch.exp(-0.5 * ((ce_vals[:, :, None] - self.ce_centers[None, None, :]) / ce_width) ** 2)
        rbf = rbf * ce_known[:, :, None].float()
        ce_w = rbf.sum(dim=1)
        has_any_ce = ce_known.any(dim=-1, keepdim=True)
        ce_w = torch.where(has_any_ce, ce_w / ce_w.sum(dim=-1, keepdim=True).clamp_min(1e-6), torch.full_like(ce_w, 1.0 / 3.0))
        ce_w = ce_w * group_real[:, None].float()

        z_scan_f = z_scan.float()
        bag_cnt = _seg_sum(group_real.float(), group_bag, B, presorted=presorted).clamp_min(1.0)
        bag_mean = _seg_sum(z_scan_f * group_real[:, None, None].float(), group_bag, B, presorted=presorted) / bag_cnt[:, None, None]
        ce_den = _seg_sum(ce_w, group_bag, B, presorted=presorted).clamp_min(1e-6)  # (B, 3)
        b_low = _seg_sum(z_scan_f * ce_w[:, 0:1, None], group_bag, B, presorted=presorted) / ce_den[:, 0:1, None]
        b_mid = _seg_sum(z_scan_f * ce_w[:, 1:2, None], group_bag, B, presorted=presorted) / ce_den[:, 1:2, None]
        b_high = _seg_sum(z_scan_f * ce_w[:, 2:3, None], group_bag, B, presorted=presorted) / ce_den[:, 2:3, None]
        kin_in = torch.cat(
            (
                z_scan_f,
                _gather_nd(bag_mean, group_bag, presorted=presorted),
                _gather_nd(b_low - b_high, group_bag, presorted=presorted),
                _gather_nd(b_mid - b_high, group_bag, presorted=presorted),
            ),
            dim=-1,
        ).to(dtype)
        z_kin = self.kinetics_norm(z_scan + self.kinetics(kin_in))
        z_kin = (z_kin - _masked_mean_k(z_kin, gv, dim=1)) * gv[:, :, None].to(dtype)

        z_kin_f = z_kin.float()
        z_mean_k = _masked_mean_k(z_kin_f, gv, dim=1).squeeze(1)
        z_var_k = _masked_mean_k((z_kin_f - z_mean_k[:, None, :]) ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        ll_std_k = _masked_mean_k(ll_diff ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        expl_mean_k = _masked_mean_k(explained, gv, dim=1).squeeze(1)
        abs_std_k = _masked_mean_k(abs_mass_diff ** 2, gv, dim=1).squeeze(1).clamp_min(1e-8).sqrt()
        rel_in = torch.cat(
            (
                scan_feat.float(),
                z_mean_k,
                z_var_k,
                torch.stack((ll_std_k.asinh(), expl_mean_k, abs_std_k), dim=-1),
            ),
            dim=-1,
        ).to(dtype)
        rel_logit = self.rel_gate(rel_in).squeeze(-1).float()
        alpha_g = _seg_softmax(rel_logit, group_bag, B, group_real, presorted=presorted)
        ll_weight_g = alpha_g * bag_cnt[group_bag]

        if self.cfg.use_attn_pooling and self.xscan_qkv is not None and self.pma_q_scan is not None:
            # Cross-Scan Transformer (H=4) + 2-slot PMA over dense (B, S_max, K, d)
            S_max = max(int(self.cfg.s_max), int(n_scans_cap or 0))
            d_duel = z_kin.shape[-1]
            H_xs = self.xscan_heads
            hd_xs = d_duel // H_xs

            b_ar_g = torch.arange(B, device=dev)[None, :]
            g_ar = torch.arange(G, device=dev)
            bag_oh = (group_bag[:, None] == b_ar_g) & group_real[:, None]  # (G, B)
            g_spos = (bag_oh.long().cumsum(dim=0) - 1)[g_ar, group_bag.clamp(0, B - 1)]
            g_in_range = group_real & (g_spos >= 0) & (g_spos < S_max)
            flat_bs = torch.where(g_in_range, group_bag.clamp(0, B - 1) * S_max + g_spos.clamp(0, S_max - 1), B * S_max)

            z_dense = torch.zeros((B * S_max + 1, K, d_duel), dtype=z_kin.dtype, device=dev)
            z_dense.index_add_(0, flat_bs, z_kin.masked_fill(~g_in_range[:, None, None], 0.0))
            z_dense = z_dense[: B * S_max].view(B, S_max, K, d_duel)

            sv_dense = torch.zeros((B * S_max + 1,), dtype=torch.float32, device=dev)
            sv_dense.index_add_(0, flat_bs, g_in_range.float())
            s_valid_dense = sv_dense[: B * S_max].view(B, S_max) > 0.5

            rel_dense = torch.zeros((B * S_max + 1,), dtype=torch.float32, device=dev)
            rel_dense.index_add_(0, flat_bs, torch.where(g_in_range, rel_logit, torch.zeros_like(rel_logit)))
            rel_dense = rel_dense[: B * S_max].view(B, S_max)

            # Build scan-pair bias (B, 4, S_max, S_max) from (dCE, |dCE|, both_ce, same_pol, same_add, step_i, step_j)
            ce_cnt_g = ce_known.float().sum(dim=-1)
            ce_m_g = (ce_vals.float() * ce_known.float()).sum(dim=-1) / ce_cnt_g.clamp_min(1.0)
            has_ce_g = (ce_cnt_g > 0.5).float()
            pol_g = scan_feat[:, 2 * MAX_CE_VALUES].float()
            step_g = scan_feat[:, 2 * MAX_CE_VALUES + 5].float()
            add_g = scan_adduct.float() if scan_adduct is not None else torch.zeros((G,), dtype=torch.float32, device=dev)
            s_meta_g = torch.stack((ce_m_g, has_ce_g, pol_g, add_g, step_g), dim=-1)
            s_meta_dense = torch.zeros((B * S_max + 1, 5), dtype=torch.float32, device=dev)
            s_meta_dense.index_add_(0, flat_bs, s_meta_g * g_in_range[:, None].float())
            s_meta_dense = s_meta_dense[: B * S_max].view(B, S_max, 5)
            ce_m_d = s_meta_dense[..., 0]
            has_ce_d = s_meta_dense[..., 1] > 0.5
            pol_d = s_meta_dense[..., 2]
            add_d = s_meta_dense[..., 3]
            step_d = s_meta_dense[..., 4]

            both_ce_d = (has_ce_d[:, :, None] & has_ce_d[:, None, :]).float()
            dce_d = torch.where(both_ce_d > 0.5, (ce_m_d[:, None, :] - ce_m_d[:, :, None]) / 50.0, 0.0).clamp(-3.0, 3.0)
            same_pol_d = ((pol_d[:, :, None] - pol_d[:, None, :]).abs() < 0.5).float()
            same_add_d = ((add_d[:, :, None] - add_d[:, None, :]).abs() < 0.5).float()
            sp_feat = torch.stack(
                (
                    dce_d,
                    dce_d.abs(),
                    both_ce_d,
                    same_pol_d,
                    same_add_d,
                    step_d[:, :, None].expand(B, S_max, S_max),
                    step_d[:, None, :].expand(B, S_max, S_max),
                ),
                dim=-1,
            ).to(dtype)
            sp_bias = self.xscan_pair_mlp(sp_feat).permute(0, 3, 1, 2)  # (B, 4, S_max, S_max)

            z_bk = z_dense.permute(0, 2, 1, 3).reshape(B * K, S_max, d_duel)
            q_xs, k_xs, v_xs = (
                self.xscan_qkv(self.xscan_ln(z_bk))
                .view(B * K, S_max, 3, H_xs, hd_xs)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            q_xs, k_xs = F.rms_norm(q_xs, (hd_xs,)).to(v_xs.dtype), F.rms_norm(k_xs, (hd_xs,)).to(v_xs.dtype)
            eye_s = torch.eye(S_max, device=dev, dtype=torch.bool)[None, None, :, :]
            neg_xs = _neg_mask(q_xs.dtype)
            xs_bias = sp_bias.to(q_xs.dtype).masked_fill(~(s_valid_dense[:, None, None, :] | eye_s), neg_xs)
            xs_bias_bk = xs_bias[:, None].expand(B, K, H_xs, S_max, S_max).reshape(B * K, H_xs, S_max, S_max)
            # Explicit small-S (S_max=12) attention avoids Cutlass efficient-attention stride(-2)%8==0 crash in Inductor.
            xs_scale = hd_xs ** -0.5
            xs_logits = torch.matmul(q_xs.float(), k_xs.float().transpose(-2, -1)) * xs_scale + xs_bias_bk.float()
            a_xs = torch.matmul(F.softmax(xs_logits, dim=-1).to(v_xs.dtype), v_xs)
            z_bk = z_bk + self.xscan_out(a_xs.transpose(1, 2).reshape(B * K, S_max, d_duel))
            sv_bk = s_valid_dense[:, None, :].expand(B, K, S_max).reshape(B * K, S_max)
            z_bk = z_bk * sv_bk[:, :, None].to(z_bk.dtype)

            # 2-slot PMA cross-attending over scans with rel_logit as additive key bias
            q_pma = self.pma_q(self.pma_q_scan.to(z_bk.dtype)).expand(B * K, -1, -1)
            q_pma = q_pma.view(B * K, 2, H_xs, hd_xs).transpose(1, 2)
            k_pma, v_pma = (
                self.pma_kv(self.pma_ln_kv(z_bk))
                .view(B * K, S_max, 2, H_xs, hd_xs)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            q_pma, k_pma = F.rms_norm(q_pma, (hd_xs,)).to(v_pma.dtype), F.rms_norm(k_pma, (hd_xs,)).to(v_pma.dtype)
            any_s = s_valid_dense.any(dim=-1, keepdim=True)
            safe_s = s_valid_dense | (~any_s & (torch.arange(S_max, device=dev)[None, :] == 0))
            pma_bias = torch.where(safe_s, rel_dense, torch.full_like(rel_dense, neg_xs)).to(q_pma.dtype)
            pma_bias_bk = pma_bias[:, None, None, None, :].expand(B, K, H_xs, 2, S_max).reshape(B * K, H_xs, 2, S_max)
            pma_logits = torch.matmul(q_pma.float(), k_pma.float().transpose(-2, -1)) * xs_scale + pma_bias_bk.float()
            out_pma = torch.matmul(F.softmax(pma_logits, dim=-1).to(v_pma.dtype), v_pma)
            out_pma = self.pma_out(out_pma.transpose(1, 2).reshape(B * K, 2, d_duel)).view(B, K, 2, d_duel).float()
            out_pma = out_pma * any_s[:, None, None].float()

            Z = out_pma[:, :, 0, :]
            Z_max = out_pma[:, :, 1, :]
            Z = (Z - _masked_mean_k(Z, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
            Z_max = (Z_max - _masked_mean_k(Z_max, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
        else:
            Z = _seg_sum(alpha_g[:, None, None] * z_kin_f, group_bag, B, presorted=presorted)
            Z_max = _seg_max(alpha_g[:, None, None] * z_kin_f, group_bag, B, group_real)
            Z = (Z - _masked_mean_k(Z, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
            Z_max = (Z_max - _masked_mean_k(Z_max, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
        if (
            self.peak_duel is not None
            and peak_duel_resp is not None
            and peak_duel_gain is not None
            and peak_duel_qp is not None
            and peak_duel_w is not None
            and peak_duel_pv is not None
        ):
            Z = Z + self.peak_duel(
                resp_p=peak_duel_resp,
                gain_p=peak_duel_gain,
                qp=peak_duel_qp,
                w_in=peak_duel_w,
                pv_in=peak_duel_pv,
                cand_valid=bag_cand_valid,
            )
        if (
            self.peak_residual_duel is not None
            and peak_duel_resp is not None
            and peak_duel_gain is not None
            and peak_duel_supp is not None
            and peak_duel_lpd is not None
            and peak_duel_dmz is not None
            and peak_duel_qp is not None
            and peak_duel_w is not None
            and peak_duel_pv is not None
        ):
            Z = Z + self.peak_residual_duel(
                resp_p=peak_duel_resp,
                gain_p=peak_duel_gain,
                supp_p=peak_duel_supp,
                lpd_p=peak_duel_lpd,
                dmz_p=peak_duel_dmz,
                qp=peak_duel_qp,
                w_in=peak_duel_w,
                pv_in=peak_duel_pv,
                cand_valid=bag_cand_valid,
            )
        if peak_xattn_duel is not None:
            px_d = peak_xattn_duel.float()
            px_d = (px_d - _masked_mean_k(px_d, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()
            Z = Z + px_d
        LL = _seg_sum(ll_weight_g[:, None] * ll_diff, group_bag, B, presorted=presorted)
        LL = (LL - _masked_mean_k(LL, bag_cand_valid, dim=1)) * bag_cand_valid.float()
        abs_mass_bag = _seg_sum(alpha_g[:, None] * abs_mass_diff, group_bag, B, presorted=presorted)
        expl_bag = _seg_sum(alpha_g[:, None] * expl_diff, group_bag, B, presorted=presorted)

        # Projected Head-2 candidate states (centered per bag for permutation equivariance)
        H_p = self.h_proj(h_cand.to(dtype)).float()
        H_p = (H_p - _masked_mean_k(H_p, bag_cand_valid, dim=1)) * bag_cand_valid[:, :, None].float()

        # 5. Pairwise Differential Vector D_ij (direct when K <= chunk_k, chunked along K for wide K=128)
        pk_alpha = _gather_nd(alpha_g, gpeak_group, presorted=True) * peak_w * gpeak_valid.float()
        pk_bag = group_bag[gpeak_group]
        abs_w_g = alpha_g[:, None] * spec_gate_g[:, None] * chan_w

        if chunk_k >= K:
            dg = F.relu(gain[:, :, None] - gain[:, None, :])
            w_dg = pk_alpha[:, None, None] * dg
            obs_pair = _seg_sum(
                torch.stack((w_dg, w_dg * u_obs_scalar[:, :, None]), dim=-1),
                pk_bag,
                B,
                presorted=presorted,
            )
            pw_obs_win, pw_obs_uniq = obs_pair[..., 0], obs_pair[..., 1]
            dp = F.relu(P_k[:, :, :, None] - P_k[:, :, None, :])
            w_dp = (abs_w_g[:, :, None, None] * dp).sum(dim=1)
            w_dp_u = (abs_w_g[:, :, None, None] * dp * u_abs_scalar[:, :, :, None]).sum(dim=1)
            abs_pair = _seg_sum(torch.stack((w_dp, w_dp_u), dim=-1), group_bag, B, presorted=presorted)
            pw_abs_pen, pw_abs_uniq = abs_pair[..., 0], abs_pair[..., 1]
        else:
            pw_obs_win = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
            pw_obs_uniq = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
            pw_abs_pen = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
            pw_abs_uniq = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
            for i0 in range(0, K, chunk_k):
                i1 = min(i0 + chunk_k, K)
                dg = F.relu(gain[:, i0:i1, None] - gain[:, None, :])
                w_dg = pk_alpha[:, None, None] * dg
                obs_pair = _seg_sum(
                    torch.stack((w_dg, w_dg * u_obs_scalar[:, i0:i1, None]), dim=-1),
                    pk_bag,
                    B,
                    presorted=presorted,
                )
                pw_obs_win[:, i0:i1, :] = obs_pair[..., 0]
                pw_obs_uniq[:, i0:i1, :] = obs_pair[..., 1]
                dp = F.relu(P_k[:, :, i0:i1, None] - P_k[:, :, None, :])
                w_dp = (abs_w_g[:, :, None, None] * dp).sum(dim=1)
                w_dp_u = (abs_w_g[:, :, None, None] * dp * u_abs_scalar[:, :, i0:i1, None]).sum(dim=1)
                abs_pair = _seg_sum(torch.stack((w_dp, w_dp_u), dim=-1), group_bag, B, presorted=presorted)
                pw_abs_pen[:, i0:i1, :] = abs_pair[..., 0]
                pw_abs_uniq[:, i0:i1, :] = abs_pair[..., 1]

        ll_ij = LL[:, :, None] - LL[:, None, :]
        D_ij = torch.stack(
            (
                ll_ij.asinh(),
                ll_ij / 10.0,
                pw_obs_win.asinh(),
                pw_obs_win.transpose(1, 2).asinh(),
                pw_obs_uniq.asinh(),
                pw_obs_uniq.transpose(1, 2).asinh(),
                pw_abs_pen,
                pw_abs_pen.transpose(1, 2),
                pw_abs_uniq,
                pw_abs_uniq.transpose(1, 2),
                abs_mass_bag[:, :, None] - abs_mass_bag[:, None, :],
                expl_bag[:, :, None] - expl_bag[:, None, :],
            ),
            dim=-1,
        )

        # 6. Strictly Spectrum-Gated Antisymmetric Pairwise Arbitration A_neural(i, j | S)
        pair_ok = bag_cand_valid[:, :, None] & bag_cand_valid[:, None, :]
        eye_k = torch.eye(K, dtype=torch.bool, device=dev)[None, :, :]
        pair_off = pair_ok & ~eye_k

        if chunk_k >= K:
            zi = Z[:, :, None, :].expand(-1, -1, K, -1)
            zj = Z[:, None, :, :].expand(-1, K, -1, -1)
            zmi = Z_max[:, :, None, :] - Z_max[:, None, :, :]
            hi = H_p[:, :, None, :].expand(-1, -1, K, -1)
            hj = H_p[:, None, :, :].expand(-1, K, -1, -1)
            feat_ij = torch.cat((zi, zj, zi - zj, zi * zj, zmi, hi, hj, hi - hj, hi * hj, D_ij), dim=-1)
            g_raw = self.duel_mlp(feat_ij.to(dtype)).squeeze(-1).float()
        else:
            g_raw = torch.zeros((B, K, K), dtype=torch.float32, device=dev)
            for i0 in range(0, K, chunk_k):
                i1 = min(i0 + chunk_k, K)
                zi = Z[:, i0:i1, None, :].expand(-1, -1, K, -1)
                zj = Z[:, None, :, :].expand(-1, i1 - i0, -1, -1)
                zmi = Z_max[:, i0:i1, None, :] - Z_max[:, None, :, :]
                hi = H_p[:, i0:i1, None, :].expand(-1, -1, K, -1)
                hj = H_p[:, None, :, :].expand(-1, i1 - i0, -1, -1)
                feat_ij = torch.cat(
                    (zi, zj, zi - zj, zi * zj, zmi, hi, hj, hi - hj, hi * hj, D_ij[:, i0:i1, :, :]),
                    dim=-1,
                )
                g_raw[:, i0:i1, :] = self.duel_mlp(feat_ij.to(dtype)).squeeze(-1).float()

        bag_spec_gate = _seg_sum(alpha_g * spec_gate_g, group_bag, B, presorted=presorted)
        bound = float(self.cfg.duel_bound)
        raw_anti = g_raw - g_raw.transpose(1, 2)
        A_neural = (bound * torch.tanh(raw_anti / bound) * bag_spec_gate[:, None, None]).masked_fill(~pair_off, 0.0)

        n_rivals = (bag_cand_valid.sum(dim=1, keepdim=True) - 1).clamp_min(1).float()
        s_duel = A_neural.sum(dim=-1) / n_rivals
        s_duel = torch.where(bag_cand_valid, s_duel, torch.zeros_like(s_duel))
        return {
            "s_duel": s_duel,
            "A_neural": A_neural,
            "bag_spec_gate": bag_spec_gate,
            "rel_logit": rel_logit,
        }


@torch.no_grad()
def compute_mol_spd_and_arom(
    mol_bond_adj: torch.Tensor,  # (N_mol, A, A) int64 (0=none, 1..4=bond types, 5=self)
    atom_valid: torch.Tensor,  # (N_mol, A) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact clamped shortest-path distance `spd in {0..7}` and `same_arom_sys` on GPU via batched BMM.

    Zero RDKit, zero host-GPU syncs, `torch.compile(..., dynamic=True)` friendly.
    `spd == 0` for valid self-pairs, `1..6` for exact shortest path length, `7` for `>= 7` / unreachable / padded.
    """
    dev = mol_bond_adj.device
    A = mol_bond_adj.shape[1]
    valid_pair = atom_valid[:, :, None] & atom_valid[:, None, :]
    eye = torch.eye(A, device=dev, dtype=torch.bool)[None, :, :]
    r0 = eye & valid_pair
    adj1_b = (mol_bond_adj >= 1) & (mol_bond_adj <= 4) & valid_pair
    r1 = r0 | adj1_b

    with torch.autocast(dev.type, enabled=False):
        a1 = adj1_b.float()
        r2 = r1 | (torch.bmm(a1, a1) > 0.5)
        r2_f = r2.float()
        r3 = r2 | (torch.bmm(r2_f, a1) > 0.5)
        r4 = r3 | (torch.bmm(r2_f, r2_f) > 0.5)
        r4_f = r4.float()
        r5 = r4 | (torch.bmm(r4_f, a1) > 0.5)
        r6 = r5 | (torch.bmm(r4_f, r2_f) > 0.5)

        # Same aromatic ring or fused aromatic ring system (within <= 4 aromatic hops)
        ar1_b = (mol_bond_adj == 4) & valid_pair
        ar1 = ar1_b.float()
        ar2_b = ar1_b | (torch.bmm(ar1, ar1) > 0.5)
        ar2 = ar2_b.float()
        same_arom = (ar2_b | (torch.bmm(ar2, ar2) > 0.5)) & valid_pair & (~eye)

    spd = (
        7
        - r6.long()
        - r5.long()
        - r4.long()
        - r3.long()
        - r2.long()
        - r1.long()
        - r0.long()
    )
    spd = torch.where(valid_pair, spd, torch.full_like(spd, 7))
    return spd, same_arom


class AtomGraphormerBlock(nn.Module):
    """Pre-Norm Global Atom Self-Attention with QK-Norm, additive pair bias, and zero-init SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int = 8, ffn_mult: int = 4, dropout: float = 0.10):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.d_head)
        self.k_norm = nn.LayerNorm(self.d_head)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        d_ff = max(64, ((d_model * ffn_mult * 2 // 3 + 63) // 64) * 64)
        self.norm2 = nn.LayerNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        nn.init.zeros_(self.w3.weight)
        nn.init.zeros_(self.w3.bias)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,  # (N_mol, A, d_model)
        atom_valid: torch.Tensor,  # (N_mol, A) bool
        attn_bias: torch.Tensor,  # (N_mol, H, A, A) float (already masked with -1e4 on invalid keys)
    ) -> torch.Tensor:
        N, A, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(N, A, 3, self.n_heads, self.d_head).unbind(dim=2)
        q = self.q_norm(q).to(v.dtype).transpose(1, 2)
        k = self.k_norm(k).to(v.dtype).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias.to(v.dtype),
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).contiguous().view(N, A, D)
        x = x + self.drop(self.out_proj(attn))

        h1, h2 = self.w12(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(h1) * h2))
        return x * atom_valid[..., None].to(x.dtype)


class MolGraphormer(nn.Module):
    """Global Graph-Transformer on dense heavy-atom states `(N_mol, A_max, d_mol)` with SPD + bond + aromatic + hetero pair bias.

    Exact identity at initialization (all block residual output projections are zero-initialized), so warm-starting
    a converged SpecUni checkpoint with `use_mol_graphormer=True` is bit-exact at step 0.
    """

    def __init__(self, d_model: int, n_layers: int = 2, n_heads: int = 8, ffn_mult: int = 4, dropout: float = 0.10):
        super().__init__()
        self.n_heads = n_heads
        self.spd_emb = nn.Embedding(8, n_heads)
        self.bond_emb = nn.Embedding(6, n_heads)
        self.hetero_pair_emb = nn.Embedding(4, n_heads)
        self.arom_sys_emb = nn.Embedding(2, n_heads)
        self.layers = nn.ModuleList(
            AtomGraphormerBlock(d_model=d_model, n_heads=n_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(n_layers)
        )

    def forward(
        self,
        atom_states: torch.Tensor,  # (N_mol, A, d_mol)
        atom_valid: torch.Tensor,  # (N_mol, A) bool
        mol_bond_adj: torch.Tensor,  # (N_mol, A, A) int64
        mol_is_hetero: torch.Tensor | None = None,  # (N_mol, A) bool
        *,
        precomputed_spd_arom: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        dev = atom_states.device
        N, A, _ = atom_states.shape
        if precomputed_spd_arom is not None:
            spd, same_arom = precomputed_spd_arom
        else:
            spd, same_arom = compute_mol_spd_and_arom(mol_bond_adj, atom_valid)
        bond_code = mol_bond_adj.clamp(0, 5)
        if mol_is_hetero is None:
            het = torch.zeros((N, A), dtype=torch.long, device=dev)
        else:
            het = (mol_is_hetero & atom_valid).long()
        hetero_pair = het[:, :, None] * 2 + het[:, None, :]

        pair_bias = (
            self.spd_emb(spd)
            + self.bond_emb(bond_code)
            + self.hetero_pair_emb(hetero_pair)
            + self.arom_sys_emb(same_arom.long())
        ).permute(0, 3, 1, 2)  # (N, H, A, A)

        eye = torch.eye(A, device=dev, dtype=torch.bool)[None, None, :, :]
        attn_ok = atom_valid[:, None, None, :] | eye
        attn_bias = torch.where(attn_ok, pair_bias, pair_bias.new_tensor(-1e4))

        x = atom_states
        for layer in self.layers:
            x = layer(x, atom_valid, attn_bias)
        return x


class GrammarFreeNLChannel(nn.Module):
    """Grammar-Free Peak-to-Atom & Neutral-Loss Scoring Channel (`SpecUni v11-grammarfree`).

    Attacks 2-cut enumerator blindness (3+-cut cascades, ring rearrangements, retro-Diels-Alder,
    `[M+Na]+`/`[M+NH4]+` carrier-retaining losses, M+1/M+2 isotopes) via:
      1. `O(B_q)` rich continuous peak-loss query (`mz`, exact FP64 `nl = pmz - mz`, `mz/pmz`,
         exact Fourier features, `adduct`, `polarity`, `ce`, and multi-scan `qp` context).
      2. `O(N_mol)` K/V projection on `mol_atoms` + unmasked 4-head peak-to-atom SDPA over ALL
         valid candidate atoms (ZERO 2-cut `frag_atoms` mask!).
      3. Dual zero-init injection (exact step-0 warm-start parity):
         (a) `gf_to_x(h_gf)` residual into `x` right before `cross_layers[0]`;
         (b) `alpha_gf * sum_p(w_norm_p * delta_ll_gf)` candidate-centered log-likelihood
             residual into `r_cross` (automatically SwapGuard-regularized via `r_cross_perm`).
    """

    def __init__(
        self,
        d_spec: int,
        d_mol: int,
        d_cross: int,
        *,
        d_gf: int = 128,
        n_heads: int = 4,
        n_adducts: int = 22,
        n_fourier: int = 32,
        dropout: float = 0.10,
        unexplained_only: bool = False,
    ):
        super().__init__()
        if d_gf % n_heads != 0:
            raise ValueError(f"d_gf ({d_gf}) must be divisible by n_heads ({n_heads})")
        self.d_gf = d_gf
        self.n_heads = n_heads
        self.hd = d_gf // n_heads
        self.n_add_slots = max(32, int(n_adducts)) + 2
        self.unexplained_only = bool(unexplained_only)

        self.fourier = Fourier(n_fourier)
        peak_in_dim = 4 * n_fourier + 8
        self.peak_q_mlp = nn.Sequential(
            nn.Linear(peak_in_dim, 2 * d_gf),
            nn.GELU(),
            nn.Linear(2 * d_gf, d_gf),
        )
        self.qp_proj = nn.Linear(d_spec, d_gf, bias=False)
        self.adduct_emb = nn.Embedding(self.n_add_slots, d_gf)
        self.pol_emb = nn.Embedding(3, d_gf)
        self.q_ln = nn.LayerNorm(d_gf)
        self.q_proj = nn.Linear(d_gf, d_gf)

        self.mol_ln = nn.LayerNorm(d_mol)
        self.mol_kv_proj = nn.Linear(d_mol, 2 * d_gf)
        self.o_proj = nn.Linear(d_gf, d_gf)
        self.drop = nn.Dropout(dropout)
        self.ffn_ln = nn.LayerNorm(d_gf)
        self.ffn = nn.Sequential(
            nn.Linear(d_gf, 2 * d_gf),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_gf, d_gf),
        )
        self.h_ln = nn.LayerNorm(d_gf)

        # Injection (a): zero-init peak residual into x before cross_layers[0]
        self.gf_to_x = nn.Linear(d_gf, d_cross)
        nn.init.zeros_(self.gf_to_x.weight)
        nn.init.zeros_(self.gf_to_x.bias)

        # Injection (b): calibrated per-peak compatibility residual gated by zero-init alpha_gf
        self.ll_head = nn.Sequential(
            nn.LayerNorm(3 * d_gf),
            nn.Linear(3 * d_gf, d_gf),
            nn.GELU(),
            nn.Linear(d_gf, 1),
        )
        nn.init.normal_(self.ll_head[-1].weight, std=0.02)
        nn.init.zeros_(self.ll_head[-1].bias)
        self.alpha_gf = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        *,
        qp: torch.Tensor,  # (B_q, P, d_spec)
        mz: torch.Tensor,  # (B_q, P)
        pmz: torch.Tensor,  # (B_q, P)
        w: torch.Tensor,  # (B_q, P)
        peak_valid: torch.Tensor,  # (B_q, P)
        adduct: torch.Tensor,  # (B_q, P)
        polarity: torch.Tensor,  # (B_q, P)
        ce: torch.Tensor,  # (B_q, P, MAX_CE_VALUES)
        mol_atoms: torch.Tensor,  # (N_mol, A, d_mol)
        mol_atom_valid: torch.Tensor,  # (N_mol, A)
        cand_mol: torch.Tensor,  # (B_q, C)
        cand_valid: torch.Tensor,  # (B_q, C)
        out_dtype: torch.dtype,
        supported_mask: torch.Tensor | None = None,  # (B_q, C, P) float in [0, 1]; 1 = 2-cut supported
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B_q, P = mz.shape
        C = cand_mol.shape[1]
        N_mol, A, _ = mol_atoms.shape
        N_pair = B_q * C
        H, hd = self.n_heads, self.hd
        dev = mz.device

        # 1. O(B_q) continuous peak-loss query in FP64/FP32 for exact mDa precision
        with torch.autocast(dev.type, enabled=False):
            mz_d = mz.double().clamp(0.0, 2000.0)
            pmz_d = pmz.double().clamp(0.0, 2500.0)
            nl_d = (pmz_d - mz_d).clamp(-5.0, 2000.0)
            mass_ratio = (mz.float() / pmz.float().clamp_min(50.0)).clamp(0.0, 2.0)
            w_pos = w.float().clamp(min=0.0)
            log_w = torch.log(w_pos.clamp(min=1e-4)) / 10.0
            known_ce = torch.isfinite(ce) & (ce > 0.0)
            has_ce = known_ce.any(dim=-1).float()
            ce_mean = torch.where(known_ce, ce.float(), 0.0).sum(dim=-1) / known_ce.sum(dim=-1).clamp(min=1).float()
            ce_norm = (ce_mean / 100.0).clamp(-1.0, 3.0)
            is_iso = ((nl_d < 1.5) & (nl_d > -3.5)).float()
            p_feat = torch.cat(
                [
                    self.fourier(mz_d),
                    self.fourier(nl_d),
                    (mz_d / 1000.0).float()[..., None],
                    (nl_d / 1000.0).float()[..., None],
                    mass_ratio[..., None],
                    w_pos[..., None],
                    log_w[..., None],
                    has_ce[..., None],
                    ce_norm[..., None],
                    is_iso[..., None],
                ],
                dim=-1,
            )

        add_c = adduct.long().clamp(0, self.n_add_slots - 1)
        pol_c = polarity.long().clamp(0, 2)
        q_raw = (
            self.peak_q_mlp(p_feat.to(out_dtype))
            + self.qp_proj(qp.to(out_dtype))
            + self.adduct_emb(add_c).to(out_dtype)
            + self.pol_emb(pol_c).to(out_dtype)
        )
        q_gf = self.q_ln(q_raw) * peak_valid[..., None].to(out_dtype)  # (B_q, P, d_gf)
        q_proj_q = self.q_proj(q_gf)  # O(B_q): (B_q, P, d_gf)

        # 2. O(N_mol) K/V projection on mol_atoms + unmasked 4-head peak-to-atom SDPA
        kv_mol = self.mol_kv_proj(self.mol_ln(mol_atoms.to(out_dtype))) * mol_atom_valid[..., None].to(out_dtype)
        k_mol, v_mol = kv_mol.chunk(2, dim=-1)

        flat_cm = cand_mol.clamp(0, N_mol - 1).reshape(-1)
        k_pair = _gather_nd(k_mol, flat_cm)  # (N_pair, A, d_gf)
        v_pair = _gather_nd(v_mol, flat_cm)  # (N_pair, A, d_gf)
        a_valid = mol_atom_valid[flat_cm]  # (N_pair, A)

        q_pair = q_proj_q.unsqueeze(1).expand(B_q, C, P, self.d_gf).reshape(N_pair, P, self.d_gf)
        q_h = q_pair.view(N_pair, P, H, hd).transpose(1, 2)
        k_h = k_pair.view(N_pair, A, H, hd).transpose(1, 2)
        v_h = v_pair.view(N_pair, A, H, hd).transpose(1, 2)
        q_h = F.rms_norm(q_h, (hd,)).to(v_h.dtype)
        k_h = F.rms_norm(k_h, (hd,)).to(v_h.dtype)

        any_a = a_valid.any(dim=-1, keepdim=True)
        safe_a = a_valid | (~any_a & (torch.arange(A, device=dev)[None, :] == 0))
        h_attn = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=safe_a[:, None, None, :])

        p_valid_pair = peak_valid.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
        pair_mask = (any_a[:, None, :] & p_valid_pair[..., None]).to(out_dtype)
        h_gf = self.drop(self.o_proj(h_attn.transpose(1, 2).reshape(N_pair, P, self.d_gf))) * pair_mask
        h_gf = (h_gf + self.ffn(self.ffn_ln(h_gf))) * pair_mask

        # 3a. Peak-level residual into x before cross_layers[0] (exact 0.0 at step 0)
        dx_gf = self.gf_to_x(self.h_ln(h_gf)) * pair_mask

        # 3b. Calibrated per-peak compatibility residual into r_cross (exact 0.0 at step 0)
        with torch.autocast(dev.type, enabled=False):
            q_ctx = q_gf.float().unsqueeze(1).expand(B_q, C, P, self.d_gf).reshape(N_pair, P, self.d_gf)
            h_f = h_gf.float()
            inter = torch.cat([q_ctx, h_f, q_ctx * h_f], dim=-1)
            ll_dt = self.ll_head[0].weight.dtype
            delta_ll = 5.0 * torch.tanh(self.ll_head(inter.to(ll_dt)).float().squeeze(-1) / 5.0).view(B_q, C, P)
            if self.unexplained_only and supported_mask is not None:
                unexpl = 1.0 - supported_mask.float().clamp(0.0, 1.0)
                delta_ll = delta_ll * unexpl
            w_m = torch.where(peak_valid, w.float().clamp(min=0.0), torch.zeros_like(w, dtype=torch.float32))
            w_norm = w_m / w_m.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            ll_bag_raw = (delta_ll * w_norm[:, None, :]).sum(dim=-1)
            ll_bag_raw = torch.where(cand_valid, ll_bag_raw, torch.zeros_like(ll_bag_raw))
            ll_mean = _masked_mean_k(ll_bag_raw, cand_valid, dim=1)
            ll_bag = torch.where(cand_valid, ll_bag_raw - ll_mean, torch.zeros_like(ll_bag_raw))
            gf_ll_bag = self.alpha_gf.float() * ll_bag

        return dx_gf.to(out_dtype), gf_ll_bag


def _presorted_pair_chunks(
    pair_row: torch.Tensor, eff_n: int, pair_chunk: int
) -> list[tuple[int, int, int, int]]:
    """Compute row-aligned `(p0, p1, r_lo, r_hi)` slices over non-decreasing `pair_row[:eff_n]`."""
    if eff_n <= 0:
        return []
    pr_eff = pair_row[:eff_n]
    if eff_n <= pair_chunk:
        idx_t = torch.tensor([0, eff_n - 1], device=pair_row.device, dtype=torch.long)
        r0, r1 = pr_eff[idx_t].tolist()
        if int(r1) < int(r0):
            raise ValueError("presorted=True requires non-decreasing pair_row")
        return [(0, eff_n, int(r0), int(r1))]
    cands = torch.arange(pair_chunk - 1, eff_n - 1, pair_chunk, device=pair_row.device, dtype=torch.long)
    raw_ends = torch.searchsorted(pr_eff, pr_eff[cands], right=True).tolist()
    bounds = [0]
    prev = 0
    for e in raw_ends:
        ei = int(e)
        if ei > prev and ei < eff_n:
            bounds.append(ei)
            prev = ei
    bounds.append(eff_n)
    idx_lo = bounds[:-1]
    idx_hi = [b - 1 for b in bounds[1:]]
    idx_t = torch.tensor(idx_lo + idx_hi, device=pair_row.device, dtype=torch.long)
    r_vals = pr_eff[idx_t].tolist()
    n_c = len(idx_lo)
    chunks: list[tuple[int, int, int, int]] = []
    prev_hi = -1
    for i in range(n_c):
        r_lo = int(r_vals[i])
        r_hi = int(r_vals[n_c + i])
        if r_hi < r_lo or (i > 0 and r_lo <= prev_hi):
            raise ValueError("presorted=True requires non-decreasing pair_row")
        chunks.append((bounds[i], bounds[i + 1], r_lo, r_hi))
        prev_hi = r_hi
    return chunks


class SpecUni(nn.Module):
    """SpecUni v1: One unified 27.8M-param domain-free MS/MS identification model."""

    _INFER_PAIR_CHUNK: int = 32_768

    def __init__(self, cfg: SpecUniConfig):
        super().__init__()
        self.cfg = cfg

        # 1. Shared Molecule & Fragment-Tree Trunk + Head 1 (Forward-v5-Physics-v3)
        self.forward_v5 = ForwardPhysicsV5(cfg.to_physics_v5_config())
        self.atom_ln = nn.LayerNorm(cfg.d_mol)
        self.mol_graphormer: MolGraphormer | None = (
            MolGraphormer(
                d_model=cfg.d_mol,
                n_layers=cfg.mol_graphormer_layers,
                n_heads=cfg.mol_heads,
                ffn_mult=cfg.mol_ffn_mult,
                dropout=cfg.dropout,
            )
            if cfg.use_mol_graphormer
            else None
        )
        self.latent_ce_est = (
            LatentCEEstimator(n_energies=cfg.n_energies, in_dim=N_BREAKDOWN_FEATURES, hidden=64)
            if cfg.use_latent_ce
            else None
        )

        # Shared IonizeBayes sub-head on A_states + 54 zero-RDKit physchem descriptors
        self.ionize_head = IonizeSubHead(
            d_mol=cfg.d_mol,
            n_physchem=cfg.n_physchem,
            d_phys=cfg.d_ion_phys,
            d_trunk=cfg.d_ion_trunk,
            n_attn_heads=cfg.ion_attn_heads,
            hetero_clamp=cfg.ion_hetero_clamp,
            coupled_latent=cfg.ion_coupled_latent,
            dropout=cfg.ion_dropout,
            n_train_libs=cfg.n_train_libs,
        )

        # 2. Shared Multi-Scan Spectrum Trunk (O(B_q))
        tc_cfg = cfg.to_treecross_spec_config()
        self.spec = MultiScanBagEncoder(tc_cfg)
        self.bag_ion_cond = nn.Linear(N_BAG_ION_FEATURES, cfg.d_spec)
        nn.init.zeros_(self.bag_ion_cond.weight)
        nn.init.zeros_(self.bag_ion_cond.bias)

        # Fragment embedding adapter for Head 3 (detached projected -> d_frag_emb=32)
        self.duel_frag_proj = nn.Sequential(
            nn.LayerNorm(cfg.d_pair),
            nn.Linear(cfg.d_pair, cfg.d_frag_emb),
        )

        # 3. Head 2: TreeCross-v8-phys Bidirectional Cross-Attention + Flash v3 RAG
        d = cfg.d_cross
        self.q_in = nn.Linear(cfg.d_spec, d)
        self.ann_in = nn.Linear(N_ANN_FEATURES, d)
        self.frag_code_emb = nn.Embedding(N_FRAGMENT_CODES, d)
        self.frag_stat_in = nn.Linear(N_FRAGMENT_STATS, d)
        self.frag_pool_ln = nn.LayerNorm(cfg.d_mol)
        pool_blocks = 4 if cfg.use_cleaved_bond else 2
        self.frag_pool_proj = nn.Linear(pool_blocks * cfg.d_mol, d)
        self.cleaved_in = (
            nn.Sequential(nn.Linear(N_CLEAVED_FEATURES, d), nn.GELU(), nn.Linear(d, d))
            if cfg.use_cleaved_bond
            else None
        )
        if self.cleaved_in is not None:
            nn.init.zeros_(self.cleaved_in[-1].weight)
            nn.init.zeros_(self.cleaved_in[-1].bias)

        self.atom_in = nn.Linear(cfg.d_mol, d) if cfg.d_mol != d else nn.Identity()
        # 4-dim WL structural-diff channel on A_states (zero-init residual)
        self.wl_atom_in = nn.Linear(WL_RADII, d, bias=False)
        nn.init.zeros_(self.wl_atom_in.weight)

        # Detached Head-1 physical residuals (log_p_det_peak, gain, resp, supported, dmz_ppm) into Head 2
        self.phys_res_in = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, d))
        nn.init.zeros_(self.phys_res_in[-1].weight)
        nn.init.zeros_(self.phys_res_in[-1].bias)

        # SpecUni v14-masscal: Per-Scan Signed-PPM Self-Calibration zero-init projections into Head 2
        if cfg.use_mass_self_cal:
            self.mass_cal_peak_in: nn.Sequential | None = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, d))
            nn.init.zeros_(self.mass_cal_peak_in[-1].weight)
            nn.init.zeros_(self.mass_cal_peak_in[-1].bias)
            self.mass_cal_bag_in: nn.Sequential | None = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d))
            nn.init.zeros_(self.mass_cal_bag_in[-1].weight)
            nn.init.zeros_(self.mass_cal_bag_in[-1].bias)
        else:
            self.mass_cal_peak_in = None
            self.mass_cal_bag_in = None

        # SpecUni v26-PhysicsUpgrade: Explicit Bilateral Unexplained-Peak Penalty (`use_bilat_unmatched=True`)
        if cfg.use_bilat_unmatched:
            self.bilat_w_raw: nn.Parameter | None = nn.Parameter(
                torch.tensor(
                    [
                        math.log(math.exp(0.15) - 1.0),
                        math.log(math.exp(0.15) - 1.0),
                        math.log(math.exp(0.08) - 1.0),
                        math.log(math.exp(0.08) - 1.0),
                    ],
                    dtype=torch.float32,
                )
            )
            self.bilat_bag_in: nn.Sequential | None = nn.Sequential(
                nn.Linear(N_BILAT_UNMATCHED_FEATURES, 32), nn.GELU(), nn.Linear(32, d)
            )
            nn.init.zeros_(self.bilat_bag_in[-1].weight)
            nn.init.zeros_(self.bilat_bag_in[-1].bias)
        else:
            self.bilat_w_raw = None
            self.bilat_bag_in = None

        # SpecUni v11-grammarfree: Grammar-Free Peak-to-Atom & Neutral-Loss Scoring Channel
        self.grammar_free_nl: GrammarFreeNLChannel | None = (
            GrammarFreeNLChannel(
                d_spec=cfg.d_spec,
                d_mol=cfg.d_mol,
                d_cross=d,
                d_gf=cfg.grammar_free_dim,
                n_heads=cfg.grammar_free_heads,
                n_adducts=cfg.n_adducts,
                n_fourier=min(32, cfg.n_fourier),
                dropout=cfg.dropout,
                unexplained_only=cfg.gf_unexplained_only,
            )
            if cfg.use_grammar_free_nl
            else None
        )

        # SpecUni v18-stepchange: Fine-Grained Atom-to-Peak Cross-Attention (`use_atom_peak=True`)
        self.atom_peak: AtomPeakCrossAttn | None = (
            AtomPeakCrossAttn(
                d_mol=cfg.d_mol,
                d_spec=cfg.d_spec,
                d_cross=d,
                d_ap=cfg.atom_peak_dim,
                n_heads=cfg.atom_peak_heads,
                dropout=cfg.dropout,
                gate_init=cfg.atom_peak_gate_init,
            )
            if cfg.use_atom_peak
            else None
        )
        # SpecUni v35-Unfrozen-PeakXAttn: 2-Layer Zero-Prior-Bypass Peak-to-Atom Cross-Attention over Top-K peaks
        self.peak_atom_xattn: PeakAtomCrossAttnV2 | None = (
            PeakAtomCrossAttnV2(
                d_mol=cfg.d_mol,
                d_spec=cfg.d_spec,
                d_cross=d,
                d_duel=cfg.d_duel,
                d_ap=cfg.peak_atom_xattn_dim,
                n_layers=cfg.peak_atom_xattn_layers,
                n_heads=cfg.peak_atom_xattn_heads,
                topk=cfg.peak_atom_xattn_topk,
                dropout=cfg.dropout,
                gate_init=cfg.peak_atom_xattn_gate_init,
            )
            if cfg.use_peak_atom_xattn
            else None
        )

        self.mist_bias = MISTPairBias(cfg.cross_heads) if cfg.use_mist_bias else None
        self.cross_nl_bias = (
            NeutralLossPairBias(cfg.cross_heads, use_triangle=cfg.use_nl_triangle)
            if cfg.use_nl_pair_bias
            else None
        )
        self.frag_tree_bias: FragTreeCascadePairBias | None = (
            FragTreeCascadePairBias(cfg.cross_heads) if cfg.use_frag_tree_pair_bias else None
        )
        if cfg.use_in_context_library:
            self.in_ctx_fusion: LibraryAnalogFusion | None = LibraryAnalogFusion(
                d_model=d, width=32, dropout=0.1, separate_alignments=True
            )
            self.in_ctx_cov_proj: nn.Linear | None = nn.Linear(3, cfg.cross_heads, bias=False)
            nn.init.zeros_(self.in_ctx_cov_proj.weight)
        else:
            self.in_ctx_fusion = None
            self.in_ctx_cov_proj = None
        self.cross_rope = MassRoPE(cfg.cross_heads, d // cfg.cross_heads)
        self.cross_layers = nn.ModuleList(
            TreeCrossAxialLayer(
                d,
                cfg.cross_heads,
                cfg.cross_ffn_mult,
                cfg.dropout,
                atom_update=cfg.use_atom_update and (i < cfg.cross_layers - 1),
                comparative=cfg.use_comparative and (i >= 1),
                comp_same_formula_only=cfg.comp_same_formula_only,
                use_ssmax=cfg.use_ssmax,
                use_p2a_hit_bias=cfg.use_p2a_hit_bias,
                layerscale_init=cfg.layerscale_init,
            )
            for i in range(cfg.cross_layers)
        )
        self.peak_comp = PeakCompHead(d) if cfg.use_peak_comp else None
        self.peak_ln = nn.LayerNorm(d)
        if cfg.use_attn_pooling:
            self.peak_pool = None
            self.peak_pma_q = nn.Parameter(torch.randn(1, 4, d) * 0.02)
            self.peak_pma_cross = CrossAttn(d, cfg.cross_heads, dropout=cfg.dropout, use_ssmax=False)
            self.peak_pma_sa_ln = nn.LayerNorm(d)
            self.peak_pma_sa_qkv = nn.Linear(d, 3 * d)
            self.peak_pma_sa_out = nn.Linear(d, d)
            nn.init.zeros_(self.peak_pma_sa_out.weight)
            nn.init.zeros_(self.peak_pma_sa_out.bias)
            self.peak_out = nn.Linear(4 * d, d)
            self.atom_delta_ln = nn.LayerNorm(d)
            self.atom_delta_pool = nn.Linear(d, 4)
            self.atom_delta_proj = nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, d))
            nn.init.normal_(self.atom_delta_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.atom_delta_proj[-1].bias)
        else:
            self.peak_pool = nn.Linear(d, 4)
            self.peak_pma_q = self.peak_pma_cross = None
            self.peak_pma_sa_ln = self.peak_pma_sa_qkv = self.peak_pma_sa_out = None
            self.peak_out = nn.Linear(4 * d, d)
            self.atom_delta_ln = self.atom_delta_pool = None
            self.atom_delta_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
            nn.init.normal_(self.atom_delta_proj[-1].weight, std=0.02)
            nn.init.zeros_(self.atom_delta_proj[-1].bias)

        # IntensityBudget + 3 detached Head-1 bag scalars (LL_fwd_diff, explained, unmatched)
        self.budget_proj = (
            nn.Sequential(nn.Linear(N_BUDGET_FEATURES + 3, 64), nn.GELU(), nn.Linear(64, d))
            if cfg.use_intensity_budget
            else None
        )
        if self.budget_proj is not None:
            nn.init.zeros_(self.budget_proj[-1].weight)
            nn.init.zeros_(self.budget_proj[-1].bias)

        self.post_cand = (
            FormulaCandComparativeBlock(d, cfg.cross_heads) if cfg.use_comparative else None
        )
        self.lib_readout = (
            LibraryDonorReadout(
                d_model=d,
                d_lib=64,
                n_heads=4,
                dropout=cfg.rag_dropout,
                flash_analog=True,
                direct_logit=True,
                direct_gate_scale=cfg.rag_direct_gate_scale,
                use_exact_flash_feat=cfg.use_exact_flash_feat,
                use_c1_readout=cfg.use_c1_readout,
                c1_dropout=cfg.c1_dropout,
                c1_gate_scale=cfg.c1_gate_scale,
            )
            if cfg.use_library_rag
            else None
        )
        self.regio_refiner = (
            FormulaDonorDiffRefiner(
                d_model=d,
                d_reg=cfg.regio_refiner_dim,
                n_heads=cfg.regio_refiner_heads,
                dropout=cfg.dropout,
            )
            if (cfg.use_library_rag and cfg.use_regio_donor_refiner)
            else None
        )
        self.cross_final_ln = nn.LayerNorm(d)
        self.cross_score_head = nn.Linear(d, 1)
        nn.init.zeros_(self.cross_score_head.weight)
        nn.init.zeros_(self.cross_score_head.bias)

        # 3b. Optional 1-Step Analysis-by-Synthesis Recycling (SpecUni v8-recycle)
        if cfg.use_recycle:
            self.recycle_in = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, d))
            nn.init.zeros_(self.recycle_in[-1].weight)
            nn.init.zeros_(self.recycle_in[-1].bias)
            self.recycle_layer = TreeCrossAxialLayer(
                d,
                cfg.cross_heads,
                cfg.cross_ffn_mult,
                cfg.dropout,
                atom_update=False,
                comparative=cfg.use_comparative,
                comp_same_formula_only=cfg.comp_same_formula_only,
                use_ssmax=cfg.use_ssmax,
                use_p2a_hit_bias=cfg.use_p2a_hit_bias,
                layerscale_init=cfg.layerscale_init,
            )
            self.recycle_ln = nn.LayerNorm(d)
            self.recycle_head = nn.Linear(d, 1)
            nn.init.zeros_(self.recycle_head.weight)
            nn.init.zeros_(self.recycle_head.bias)
        else:
            self.recycle_in = None
            self.recycle_layer = None
            self.recycle_ln = None
            self.recycle_head = None

        # 4. Head 3: SpecDuel Antisymmetric Pairwise Arbitrator
        self.duel_head = SpecUniDuelHead(cfg)

        # 5. Head 4: Calibrated p_absent null-candidate head
        if cfg.use_absent_head:
            self.absent_q_att = nn.Linear(cfg.d_spec, 1)
            self.absent_q_proj = nn.Linear(cfg.d_spec, 128)
            # 128 (pooled qp) + 8 fit summary scalars
            self.absent_mlp = nn.Sequential(
                nn.LayerNorm(128 + 8),
                nn.Linear(128 + 8, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.absent_mlp[-1].weight)
            nn.init.zeros_(self.absent_mlp[-1].bias)
        else:
            self.absent_q_att = None
            self.absent_q_proj = None
            self.absent_mlp = None

        # 6. Unified score combination weights:
        #    When free_score_scales=True (v34+): beta_fwd = softplus(raw) init 0.35 (no >=1.0 floor!)
        #    and learnable beta_duel = softplus(raw) init 1.0 so s_duel is never drowned by ll_fwd + r_cross.
        #    Legacy (free_score_scales=False): beta_fwd = 1.0 + softplus(raw) >= 1.0, beta_duel = 1.0.
        if bool(getattr(cfg, "use_regime_score_scales", False)):
            self.beta_regime: RegimeScoreScales | None = RegimeScoreScales()
            self.beta_fwd_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
            self.beta_duel_raw: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        elif bool(getattr(cfg, "free_score_scales", False)):
            self.beta_regime = None
            self.beta_fwd_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.35))))
            self.beta_duel_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        else:
            self.beta_regime = None
            self.beta_fwd_raw = nn.Parameter(torch.tensor(-15.0))
            self.beta_duel_raw = None
        self.beta_ion_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.35) - 1.0)))
        self._head1_frozen = False
        self._latent_ce_frozen = False

    def freeze_head1(self, *, freeze_latent_ce: bool = False) -> int:
        """Freeze Head-1 (`self.forward_v5`, and optionally pretrained `self.latent_ce_est`) so `ll_fwd` runs under `torch.no_grad()`."""
        n_frozen = 0
        for p in self.forward_v5.parameters():
            p.requires_grad_(False)
            n_frozen += p.numel()
        self.forward_v5.eval()
        self._head1_frozen = True
        if freeze_latent_ce and self.latent_ce_est is not None:
            for p in self.latent_ce_est.parameters():
                p.requires_grad_(False)
                n_frozen += p.numel()
            self.latent_ce_est.eval()
            self._latent_ce_frozen = True
        return n_frozen

    def train(self, mode: bool = True) -> SpecUni:
        super().train(mode)
        if getattr(self, "_head1_frozen", False):
            self.forward_v5.eval()
        if getattr(self, "_latent_ce_frozen", False) and self.latent_ce_est is not None:
            self.latent_ce_est.eval()
        return self

    @property
    def beta_fwd(self) -> torch.Tensor:
        if self.beta_regime is not None:
            return F.softplus(self.beta_regime.beta_fwd_raw[0])
        if bool(getattr(self.cfg, "free_score_scales", False)):
            return F.softplus(self.beta_fwd_raw)
        return 1.0 + F.softplus(self.beta_fwd_raw)

    @property
    def beta_duel(self) -> torch.Tensor:
        if self.beta_regime is not None:
            return F.softplus(self.beta_regime.beta_duel_raw[0])
        if self.beta_duel_raw is not None:
            return F.softplus(self.beta_duel_raw)
        return self.beta_fwd_raw.new_ones(())

    @property
    def beta_ion(self) -> torch.Tensor:
        return F.softplus(self.beta_ion_raw)

    def load_forward_v5_warm_start(self, ckpt_path: Path) -> None:
        """Warm-start the shared molecule/fragment trunk & Head 1 from Forward-v5/v6 (`ema_fixed.pt` / `ema_best.pt`).

        If the checkpoint was trained with `ForwardPhysicsV5(use_latent_ce=True)` (e.g. `Forward-v6b`),
        transfers its 10 `latent_ce.*` tensors cleanly into `self.latent_ce_est` when enabled.
        """
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["weights"] if isinstance(ck, dict) and "weights" in ck else (
            ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        )
        lce_prefix = "latent_ce."
        has_lce_in_sd = any(k.startswith(lce_prefix) for k in sd)
        if has_lce_in_sd and not bool(getattr(self.forward_v5.cfg, "use_latent_ce", False)):
            fwd_sd = {k: v for k, v in sd.items() if not k.startswith(lce_prefix)}
            lce_sd = {k[len(lce_prefix) :]: v for k, v in sd.items() if k.startswith(lce_prefix)}
            missing, unexpected = self.forward_v5.load_state_dict(fwd_sd, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"Forward-v5 warm-start mismatch: missing={missing}, unexpected={unexpected}")
            if self.latent_ce_est is not None and lce_sd:
                lce_miss, lce_unexp = self.latent_ce_est.load_state_dict(lce_sd, strict=True)
                if lce_miss or lce_unexp:
                    raise RuntimeError(f"Forward latent_ce transfer mismatch: missing={lce_miss}, unexpected={lce_unexp}")
            return
        missing, unexpected = self.forward_v5.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Forward-v5 warm-start mismatch: missing={missing}, unexpected={unexpected}")

    def load_head1_from_specuni_ckpt(self, ckpt_path: Path, *, include_latent_ce: bool = False) -> int:
        """Load Head-1 (`forward_v5.*`) weights from a SpecUni checkpoint, leaving other modules freshly initialized.

        When `include_latent_ce=True` and `self.latent_ce_est` is enabled, also transfers `latent_ce_est.*`
        strictly when present with matching shapes (independent of `d_cross`).
        """
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        prefix = "forward_v5."
        fwd_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                sub_k = k[len(prefix) :]
                if sub_k.startswith("_orig_mod."):
                    sub_k = sub_k[len("_orig_mod.") :]
                fwd_sd[sub_k] = v
        if not fwd_sd:
            raise RuntimeError(f"No '{prefix}*' keys found in SpecUni checkpoint {ckpt_path}")
        missing, unexpected = self.forward_v5.load_state_dict(fwd_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"Head-1 load mismatch from {ckpt_path}: missing={missing}, unexpected={unexpected}")
        if include_latent_ce and self.latent_ce_est is not None:
            lce_prefix = "latent_ce_est."
            lce_sd: dict[str, torch.Tensor] = {}
            for k, v in sd.items():
                if k.startswith(lce_prefix):
                    sub_k = k[len(lce_prefix) :]
                    if sub_k.startswith("_orig_mod."):
                        sub_k = sub_k[len("_orig_mod.") :]
                    lce_sd[sub_k] = v
            if lce_sd:
                cur_lce = self.latent_ce_est.state_dict()
                if set(lce_sd.keys()) == set(cur_lce.keys()) and all(
                    lce_sd[k].shape == cur_lce[k].shape for k in cur_lce
                ):
                    self.latent_ce_est.load_state_dict(lce_sd, strict=True)
        return len(fwd_sd)

    def load_latent_ce_from_specuni_ckpt(self, ckpt_path: Path) -> int:
        """Load shape-matching `latent_ce_est.*` weights from a SpecUni checkpoint (returns tensor count)."""
        if self.latent_ce_est is None:
            return 0
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        prefix = "latent_ce_est."
        cur = self.latent_ce_est.state_dict()
        lce_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(prefix):
                sub_k = k[len(prefix) :]
                if sub_k.startswith("_orig_mod."):
                    sub_k = sub_k[len("_orig_mod.") :]
                if sub_k in cur and cur[sub_k].shape == v.shape:
                    lce_sd[sub_k] = v
        if not lce_sd:
            return 0
        missing, unexpected = self.latent_ce_est.load_state_dict(lce_sd, strict=False)
        if unexpected:
            raise RuntimeError(f"LatentCE load unexpected keys from {ckpt_path}: {unexpected}")
        return len(lce_sd)

    def compute_bilat_unmatched_score(
        self,
        bilat_bag: torch.Tensor | None,  # (B_q, C, 4)
        cand_valid: torch.Tensor,  # (B_q, C) bool
    ) -> torch.Tensor | None:
        """Compute non-positive calibrated bilateral unexplained-peak penalty `(B_q, C)`."""
        if self.bilat_w_raw is None or bilat_bag is None:
            return None
        w = F.softplus(self.bilat_w_raw.float())  # (4,) > 0
        sc = (bilat_bag.detach().float() * w[None, None, :]).sum(dim=-1)
        return torch.where(cand_valid, sc, torch.zeros_like(sc))

    def load_head1_and_duel_from_specuni_ckpt(self, ckpt_path: Path) -> tuple[int, int, list[str]]:
        """Load `forward_v5.*` (strictly) AND compatible `duel_head.*` weights from a SpecUni checkpoint.

        New submodules (e.g. `duel_head.peak_duel.*`) and all other modules (`cross_layers.*`, `atom_peak.*`,
        `spec.*`, `absent_*`, `ionize_head.*`, etc.) remain freshly initialized.
        """
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck

        # 1. Strict bit-exact Head-1 (forward_v5.*) load
        fwd_prefix = "forward_v5."
        fwd_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(fwd_prefix):
                sub_k = k[len(fwd_prefix) :]
                if sub_k.startswith("_orig_mod."):
                    sub_k = sub_k[len("_orig_mod.") :]
                fwd_sd[sub_k] = v
        if not fwd_sd:
            raise RuntimeError(f"No '{fwd_prefix}*' keys found in SpecUni checkpoint {ckpt_path}")
        missing_f, unexpected_f = self.forward_v5.load_state_dict(fwd_sd, strict=True)
        if missing_f or unexpected_f:
            raise RuntimeError(f"Head-1 load mismatch from {ckpt_path}: missing={missing_f}, unexpected={unexpected_f}")

        # 2. Compatible duel_head.* load (shape-matched, leaving new peak_duel.* fresh)
        duel_prefix = "duel_head."
        cur_duel = self.duel_head.state_dict()
        duel_sd: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(duel_prefix):
                sub_k = k[len(duel_prefix) :]
                if sub_k.startswith("_orig_mod."):
                    sub_k = sub_k[len("_orig_mod.") :]
                if sub_k in cur_duel and cur_duel[sub_k].shape == v.shape:
                    duel_sd[sub_k] = v
        if not duel_sd:
            raise RuntimeError(f"No compatible '{duel_prefix}*' keys found in SpecUni checkpoint {ckpt_path}")
        missing_d, unexpected_d = self.duel_head.load_state_dict(duel_sd, strict=False)
        if unexpected_d:
            raise RuntimeError(f"Duel-head unexpected keys from {ckpt_path}: {unexpected_d}")
        return len(fwd_sd), len(duel_sd), list(missing_d)

    def enable_library_rag(self) -> None:
        """Attach Flash v3 LibraryDonorReadout (Stage 2b) + optional FormulaDonorDiffRefiner if not already enabled."""
        if self.lib_readout is None:
            self.cfg.use_library_rag = True
            self.lib_readout = LibraryDonorReadout(
                d_model=self.cfg.d_cross,
                d_lib=64,
                n_heads=4,
                dropout=self.cfg.rag_dropout,
                flash_analog=True,
                direct_logit=True,
                direct_gate_scale=self.cfg.rag_direct_gate_scale,
                use_exact_flash_feat=self.cfg.use_exact_flash_feat,
                use_c1_readout=self.cfg.use_c1_readout,
                c1_dropout=self.cfg.c1_dropout,
                c1_gate_scale=self.cfg.c1_gate_scale,
            )
            self.lib_readout.train(self.training)
        if self.cfg.use_regio_donor_refiner and self.regio_refiner is None:
            self.regio_refiner = FormulaDonorDiffRefiner(
                d_model=self.cfg.d_cross,
                d_reg=self.cfg.regio_refiner_dim,
                n_heads=self.cfg.regio_refiner_heads,
                dropout=self.cfg.dropout,
            )
            self.regio_refiner.train(self.training)

    def encode_molecules_once(
        self,
        mol_batch: dict[str, torch.Tensor],
        physchem: torch.Tensor,  # (N_mol, 54) float32
        *,
        mol_bond_adj: torch.Tensor | None = None,  # (N_mol, A_max, A_max) int64
        mol_is_hetero: torch.Tensor | None = None,  # (N_mol, A_max) bool
        precomputed_spd_arom: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> MolTrunkOut:
        """Run shared pure-graph MoleculeEncoder + optional MolGraphormer + FragmentCascade + IonizeSubHead ONCE (`O(N_mol)`).

        ZERO `domain_id`, ZERO `lib_id`, ZERO `CountFP` enter this method.
        """
        fwd = self.forward_v5
        head1_frozen = bool(getattr(self, "_head1_frozen", False))
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in mol_batch.items()}
        atom_mask = indexed["tok_kind"] == 2
        with torch.no_grad() if head1_frozen else contextlib.nullcontext():
            atom_h, glob = fwd.mol(
                indexed["tok_feat"],
                indexed["tok_kind"],
                indexed["pair_code"],
                indexed["mol_tok"],
            )
            # Zero global and padding tokens so downstream pooling sees heavy atoms ONLY.
            atom_h = atom_h * atom_mask[:, None].to(atom_h.dtype)

        # 1. Gather dense heavy-atom states A_states (N_mol, A_max, d_mol) — strictly excluding glob!
        n_mols = glob.shape[0]
        A_max = self.cfg.a_max
        dev = atom_h.device
        mol_tok = indexed["mol_tok"]  # (N_mol,) index of global token; heavy atoms are +1..+mol_atoms
        mol_atoms = indexed["mol_atoms"]  # (N_mol,)
        a_ar = torch.arange(A_max, device=dev)[None, :]  # (1, A_max)
        atom_valid = a_ar < mol_atoms[:, None].clamp(max=A_max)  # (N_mol, A_max)
        T = atom_h.shape[0]
        tok_idx = (mol_tok[:, None] + 1 + a_ar).clamp(0, T - 1)
        atom_states_in = self.atom_ln(_gather_nd(atom_h, tok_idx)) * atom_valid[..., None].to(atom_h.dtype)

        if self.mol_graphormer is not None:
            if mol_bond_adj is None:
                raise ValueError("mol_bond_adj must be provided to encode_molecules_once when use_mol_graphormer=True")
            atom_states = self.mol_graphormer(
                atom_states_in,
                atom_valid,
                mol_bond_adj[:n_mols],
                mol_is_hetero[:n_mols] if mol_is_hetero is not None else None,
                precomputed_spd_arom=precomputed_spd_arom,
            )
            # Zero-init residual back into packed atom_h so Head 1 (fragment_pool + cut_mlp -> projected)
            # also receives global topology while remaining bit-exact at step 0.
            delta_atoms = (atom_states - atom_states_in) * atom_valid[..., None].to(atom_states.dtype)
            atom_h = atom_h.index_add(
                0,
                tok_idx.reshape(-1),
                delta_atoms.reshape(-1, atom_h.shape[-1]).to(atom_h.dtype),
            )
            atom_h = atom_h * atom_mask[:, None].to(atom_h.dtype)
        else:
            atom_states = atom_states_in

        # 2. FragmentEncoding pooling + cut_mlp + formula_lin + frag_mlp + 2L FragmentCascadeBlock
        frag_ctx = torch.no_grad() if (head1_frozen and self.mol_graphormer is None) else contextlib.nullcontext()
        with frag_ctx:
            d = fwd.cfg.d_model
            rows, L = indexed["pair_code"].shape[:2]
            indexed["chunk_row"].shape[0]
            lo, hi = indexed["frag_lo"], indexed["frag_hi"]
            fm = indexed["frag_mol"]
            chunk_row = indexed["chunk_row"]
            act = torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else atom_h.dtype

            with torch.autocast(dev.type, enabled=False):
                h32 = atom_h.float()
                base = 10.0 * torch.tanh(fwd.pool_q(h32) / 10.0)
                P_heads = base.shape[-1]
                value = fwd.pool_v(h32).view(T, P_heads, d // P_heads)
                w_p = torch.exp(base) * atom_mask[:, None]
                wv = (w_p[..., None] * value).view(T, d)
                pooled = fragment_pool(
                    h32.view(rows, L, d),
                    w_p.view(rows, L, P_heads),
                    wv.view(rows, L, d),
                    lo,
                    hi,
                    indexed["frag_base"],
                    chunk_row,
                    fm,
                    indexed["tok_mol"],
                    mol_atoms,
                    output_dtype=act,
                )

            first, second = fwd.cut_mlp[0], fwd.cut_mlp[2]
            w_in, w_out, w_bond = first.weight.split(d, 1)
            bond_tok = indexed["bond_tok"]
            B_bnd = bond_tok.shape[0]
            a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()
            bond_table = torch.cat([e.weight for e in fwd.bond_feat_emb]) @ w_bond.T
            bond_emb = multi_hot(indexed["bond_feat"], [e.num_embeddings for e in fwd.bond_feat_emb]).to(act) @ bond_table.to(act)
            ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
            g_cut = fwd.cut_mlp[1](ends + bond_emb.repeat_interleave(2, 0) + first.bias.to(act))
            with torch.autocast(dev.type, enabled=False):
                cut_db = F.linear(g_cut.float(), second.weight, second.bias)
            cb = indexed["frag_cut_bonds"]
            cb_valid = cb >= 0
            cbs = cb.clamp(min=0)
            bu = indexed["bond_u"][cbs]
            u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
            directed = torch.where(cb_valid, 2 * cbs + (~u_in).long(), 2 * B_bnd)

            with torch.autocast(dev.type, enabled=False):
                fv = indexed["formula_vec"].float()
                form_feat = fwd.formula_lin(torch.cat([torch.log1p(fv), (fv > 0).float()], dim=-1))
            cuts_feat = fwd.cuts_emb(indexed["frag_cuts"].clamp(0, 3))
            cut_pad = torch.cat([cut_db, cut_db.new_zeros(1, d)], dim=0)
            cut_sum = gather(cut_pad, directed.flatten()).view(lo.shape[0], directed.shape[1], d).sum(dim=1)
            form_slot = gather(form_feat, indexed["frag_formula"])
            frag_in = torch.cat(
                [pooled.to(act), cut_sum.to(act), form_slot.to(act), cuts_feat.to(act), gather(glob, fm).to(act)],
                dim=-1,
            )
            frag = fwd.frag_mlp(frag_in)
            projected = fwd.frag_proj(frag)
            if fwd.cfg.frag_layers:
                projected = fwd.fragment_context(projected, indexed, glob)

        # 3. IonizeSubHead directly on shared dense heavy-atom states + 54 zero-RDKit physchem descriptors (zero sync!)
        theta_ion = self.ionize_head.forward_dense(atom_states, atom_valid, physchem[:n_mols])

        return MolTrunkOut(
            atom_states=atom_states,
            atom_valid=atom_valid,
            glob=glob,
            projected=projected,
            theta_ion=theta_ion,
        )

    def encode_spectrum_once(
        self,
        spec_batch: dict[str, torch.Tensor],
        bag_ion_feat: torch.Tensor | None = None,  # (B_q, 16) scale-invariant BagObservation summary
        *,
        nl_static_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run candidate-independent dead-scan veto, soft grass (tau=0.01), and MultiScanBagEncoder ONCE (`O(B_q)`)."""
        mz = spec_batch["mz"]
        w_in = spec_batch["w"]
        pv_in = spec_batch["peak_valid"]
        sv_in = spec_batch["s_valid"]
        se_in = spec_batch["s_energy"]

        if self.cfg.cross_grass_tau > 0.0:
            w_in, se_in = _apply_soft_grass_and_energy(
                mz, spec_batch["pmz"], w_in, pv_in, spec_batch["scan_idx"], sv_in, self.cfg.cross_grass_tau
            )
        if self.cfg.use_dead_scan_veto and "ann" in spec_batch:
            pv_in, sv_in, se_in = _apply_dead_scan_veto(
                w_in,
                pv_in,
                spec_batch["scan_idx"],
                sv_in,
                se_in,
                spec_batch["ann"],
                min_expl=self.cfg.dead_scan_min_expl,
                good_thresh=self.cfg.dead_scan_good_thresh,
            )

        qp, z_spec, _, _, _ = self.spec(
            mz,
            spec_batch["pmz"],
            w_in,
            pv_in,
            spec_batch["scan_idx"],
            spec_batch["adduct"],
            spec_batch["polarity"],
            spec_batch["ce"],
            sv_in,
            spec_batch["s_add"],
            spec_batch["s_pol"],
            spec_batch["s_ce"],
            se_in,
            s_prec_iso=spec_batch.get("s_prec_iso"),
            nl_static_feat=nl_static_feat,
        )
        if bag_ion_feat is not None:
            qp = qp + self.bag_ion_cond(bag_ion_feat.to(qp.dtype))[:, None, :] * pv_in[..., None].to(qp.dtype)
        return qp, z_spec, w_in, pv_in, sv_in, se_in

    def run_head1_forward(
        self,
        mol_out: MolTrunkOut,
        fwd_batch: dict[str, torch.Tensor],
        fwd_physical: dict[str, torch.Tensor],
        *,
        edges: int,
        hits: int = 8,
        row_wl_u: torch.Tensor | None = None,
        presorted: bool = True,
        delta_ppm: float = 0.0,
        return_tta_cache: bool = False,
        ce_orig: torch.Tensor | None = None,
        rel_log_bpi: torch.Tensor | None = None,
        precomputed_match=None,
        overflow_stats: dict[str, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Head 1: Domain-blind Forward-v5-v3 emission + single fused match_likelihood + top-32 absent ions."""
        # Legacy path (`clean_head1_math=False`): preserves 0.0 ULP exact parity with v1..v28 checkpoints.
        # Under `clean_head1_math=True`, only the frozen `forward_v5` emission/matching block runs under
        # `torch.no_grad()` inside `_run_head1_forward_impl`, keeping trainable `duel_frag_proj` in `_head1_post`
        # differentiable even when `latent_ce_est is None`.
        if (
            (not self.cfg.clean_head1_math)
            and getattr(self, "_head1_frozen", False)
            and self.latent_ce_est is None
        ):
            with torch.no_grad():
                return self._run_head1_forward_impl(
                    mol_out,
                    fwd_batch,
                    fwd_physical,
                    edges=edges,
                    hits=hits,
                    row_wl_u=row_wl_u,
                    presorted=presorted,
                    delta_ppm=delta_ppm,
                    return_tta_cache=return_tta_cache,
                    ce_orig=ce_orig,
                    rel_log_bpi=rel_log_bpi,
                    precomputed_match=precomputed_match,
                    overflow_stats=overflow_stats,
                )
        return self._run_head1_forward_impl(
            mol_out,
            fwd_batch,
            fwd_physical,
            edges=edges,
            hits=hits,
            row_wl_u=row_wl_u,
            presorted=presorted,
            delta_ppm=delta_ppm,
            return_tta_cache=return_tta_cache,
            ce_orig=ce_orig,
            rel_log_bpi=rel_log_bpi,
            precomputed_match=precomputed_match,
            overflow_stats=overflow_stats,
        )

    def _run_head1_forward_impl(
        self,
        mol_out: MolTrunkOut,
        fwd_batch: dict[str, torch.Tensor],
        fwd_physical: dict[str, torch.Tensor],
        *,
        edges: int,
        hits: int = 8,
        row_wl_u: torch.Tensor | None = None,
        presorted: bool = True,
        delta_ppm: float = 0.0,
        return_tta_cache: bool = False,
        ce_orig: torch.Tensor | None = None,
        rel_log_bpi: torch.Tensor | None = None,
        precomputed_match=None,
        overflow_stats: dict[str, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        fwd = self.forward_v5
        clean_math = bool(self.cfg.clean_head1_math)
        ambient_grad = torch.is_grad_enabled()
        latent_ce_trainable = (self.latent_ce_est is not None) and not bool(getattr(self, "_latent_ce_frozen", False))
        head1_no_grad = clean_math and bool(getattr(self, "_head1_frozen", False)) and (not latent_ce_trainable)
        indexed = {k: v.long() if k in INDEX_FIELDS else v for k, v in fwd_batch.items()}
        full = fwd_batch | fwd_physical
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        R = row_spec.shape[0]
        dev = row_spec.device
        spec_valid_b = fwd_batch["spec_valid"].bool()

        ce_hat: torch.Tensor | None = None
        ce_true_eff: torch.Tensor | None = None
        ce_has_true: torch.Tensor | None = None
        scan_obs_feat: torch.Tensor | None = None
        slot_max_logit: torch.Tensor | None = None
        row_emb_precomputed: torch.Tensor | None = None
        pair_emb_weights: torch.Tensor | None = None
        tta_match_tup = None
        pair_frag_idx = indexed["pair_frag"]
        n_pairs = int(pair_frag_idx.shape[0])
        projected = mol_out.projected
        SL = projected.shape[0]
        pair_chunk = self._INFER_PAIR_CHUNK

        with torch.no_grad() if head1_no_grad else contextlib.nullcontext():
            with torch.autocast(dev.type, enabled=False):
                ce_eff, live, log_pi, has_ce = fwd.obs.calibrate_ce(
                    indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
                )
                w_safe, f_obs = grass_safe_weights(
                    fwd_batch["peak_w"], fwd_batch["peak_spec"], fwd_batch["spec_valid"], fwd.cfg.grass_tau, presorted=presorted
                )
                if self.latent_ce_est is not None or self.cfg.use_prec_iso_obs:
                    S_inst = int(fwd_batch["spec_valid"].shape[0])
                    ps_inst = indexed["peak_spec"]
                    pv_inst = (
                        (ps_inst >= 0)
                        & (ps_inst < S_inst)
                        & fwd_batch["spec_valid"][ps_inst.clamp(0, max(0, S_inst - 1))]
                        & (fwd_batch["peak_w"] > 0)
                    )
                    breakdown_feat, prec_iso_feat = compute_scan_obs_stats(
                        full["peak_mz"],
                        fwd_batch["peak_w"],
                        pv_inst,
                        ps_inst,
                        fwd_batch["precursor_mz"],
                        full["spec_charge"],
                        S_inst,
                        rel_log_bpi=rel_log_bpi,
                        presorted=presorted,
                    )
                    if self.cfg.use_prec_iso_obs:
                        scan_obs_feat = prec_iso_feat
                    if self.latent_ce_est is not None:
                        # Base missing-CE quadrature nodes & weights from obs model (exact step-0 parity when delta == 0)
                        nan_ce = torch.full_like(indexed["ce"], float("nan"))
                        base_ce_quad, _, base_log_pi, _ = fwd.obs.calibrate_ce(
                            nan_ce, indexed["precursor_mz"], indexed["domain_id"]
                        )
                        ce_latent, log_pi_latent, ce_hat = self.latent_ce_est(
                            breakdown_feat, base_ce_quad, base_log_pi
                        )
                        is_known_ce = has_ce > 0.5
                        ce_eff = torch.where(is_known_ce[:, None], ce_eff, ce_latent)
                        log_pi = torch.where(is_known_ce[:, None], log_pi, log_pi_latent)
                        # Auxiliary target calibrated CE_eff from original un-dropped ce (strictly detached)
                        ce_ref = indexed["ce"] if ce_orig is None else ce_orig
                        with torch.no_grad():
                            ce_eff_o, live_o, log_pi_o, has_ce_o = fwd.obs.calibrate_ce(
                                ce_ref, indexed["precursor_mz"], indexed["domain_id"]
                            )
                            pi_o = torch.where(live_o, torch.exp(log_pi_o.clamp(min=-30.0)), torch.zeros_like(ce_eff_o))
                            ce_true_eff = (pi_o * torch.where(live_o, ce_eff_o, torch.zeros_like(ce_eff_o))).sum(dim=-1)
                            ce_has_true = (has_ce_o > 0.5).float() * fwd_batch["spec_valid"].float()
                cond_base = fwd.base_cond(indexed["adduct_id"], indexed["mode"], indexed["precursor_mz"])
                gamma_base, beta_base = fwd.film(cond_base).chunk(2, dim=-1)
                gamma_e, beta_e = fwd.energy_cond(ce_eff, has_ce)

                full_w = full | {"peak_w": w_safe}
                eff_edges = precomputed_match_edges(precomputed_match) if precomputed_match is not None else int(edges)
                eff_hits = int(hits)
                item_valid_r: torch.Tensor | None = None
                iv_match_clean: torch.Tensor | None = None
                match_tup_clean = None
                if clean_math:
                    if precomputed_match is not None:
                        match_tup_clean = precomputed_match
                    elif (not self.training) and (not torch.is_grad_enabled()):
                        match_tup_clean, eff_edges, eff_hits, m_stats = compact_match_exact(
                            full_w, edges=eff_edges, hits=eff_hits
                        )
                        if overflow_stats is not None:
                            for _k, _v in m_stats.items():
                                overflow_stats[_k] = int(overflow_stats.get(_k, 0)) + int(_v)
                        if m_stats["edge_overflow_remaining"] > 0:
                            raise RuntimeError(
                                f"SpecUni Head-1 compact_match edge overflow persisted: {m_stats} (edges={eff_edges})"
                            )
                    else:
                        match_tup_clean = compact_match(full_w, edges=eff_edges, hits=eff_hits)
                    tta_match_tup = match_tup_clean
                    iv_match_clean = match_tup_clean[0]["item_valid"] if dev.type == "cpu" else match_tup_clean[0]
                    if self.cfg.use_attn_pooling:
                        j_items = torch.arange(ITEMS, device=dev)
                        item_valid_r = ((iv_match_clean[:, None] >> j_items[None, :]) & 1) != 0

            K_E = ce_eff.shape[1]
            use_ckpt = fwd.cfg.checkpoint_energies and self.training and torch.is_grad_enabled()
            # Precompute `1 + tanh(gamma)` on O(S) spectra instead of O(n_pairs) fragments (0.0 ULP exact)
            scale_base = 1.0 + torch.tanh(gamma_base)
            sb_spec = torch.cat((scale_base, beta_base), dim=-1)
            scale_e = 1.0 + torch.tanh(gamma_e)
            if not self.training and not ambient_grad and presorted:
                # Separate trailing dummy-row padding pairs (`pair_row == R - 1`) and align chunks to `pair_row`
                # boundaries so NO row straddles two chunks: 0.0 ULP exact match to unchunked `segment_lse_2d`,
                # zero `torch.sort(400k)`, zero full-R `logaddexp`, and <0.7 GiB peak VRAM even on giant H1 bags!
                n_real = int(torch.searchsorted(pair_row, R - 1, right=False).item())
                n_pad = n_pairs - n_real
                can_compress_pad = (
                    n_pad > 1
                    and bool(
                        (
                            (pair_frag_idx[n_real:] == pair_frag_idx[n_real])
                            & (pair_spec[n_real:] == pair_spec[n_real])
                        )
                        .all()
                        .item()
                    )
                )
                eff_n = n_real if can_compress_pad else n_pairs
                if clean_math:
                    active_ks = [k for k in range(K_E) if bool((live[:, k] & spec_valid_b).any().item())] or [0]
                else:
                    active_ks = (
                        list(range(K_E))
                        if self.cfg.use_attn_pooling
                        else [k for k in range(K_E) if bool(live[:, k].any().item())]
                    )
                row_logits_k = torch.full((K_E, R, ITEMS), -torch.inf, dtype=torch.float32, device=dev)
                frag_emb_chunk: torch.Tensor | None = None
                if self.cfg.use_attn_pooling:
                    if clean_math:
                        with torch.autocast(dev.type, enabled=False):
                            frag_emb_chunk = self.duel_frag_proj(projected.detach().float())
                            row_emb_precomputed = torch.zeros(
                                (R, frag_emb_chunk.shape[-1]), dtype=frag_emb_chunk.dtype, device=dev
                            )
                    else:
                        slot_max_logit = torch.full((SL,), -torch.inf, dtype=torch.float32, device=dev)
                n_ak = len(active_ks)
                use_fused_e = n_ak > 0 and fwd._can_use_fused_energy_triton(projected)
                if use_fused_e:
                    eff_scales = [(scale_base * scale_e[:, k]).float().contiguous() for k in active_ks]
                    eff_betas = [(beta_base * scale_e[:, k] + beta_e[:, k]).float().contiguous() for k in active_ks]
                    fused_w_pack = fwd._prepare_fused_energy_weights(projected)
                else:
                    eff_scales, eff_betas, fused_w_pack = [], [], None
                if eff_n > 0 and n_ak > 0:
                    chunks = _presorted_pair_chunks(pair_row, eff_n, pair_chunk)
                    live_ak = live[:, active_ks].contiguous() if row_emb_precomputed is not None else None
                    lpi_ak = (
                        torch.where(live_ak, log_pi[:, active_ks], torch.zeros_like(log_pi[:, active_ks])).contiguous()
                        if live_ak is not None
                        else None
                    )
                    for p0, p1, r_lo, r_hi in chunks:
                        ps_c = pair_spec[p0:p1]
                        pf_c = pair_frag_idx[p0:p1]
                        pr_c = pair_row[p0:p1]
                        r_span = r_hi - r_lo + 1
                        if use_fused_e:
                            capped_c = fwd._energy_capped_folded_into(
                                projected, pf_c, ps_c, eff_scales, eff_betas, fused_w_pack
                            )
                        else:
                            px_c = gather(projected, pf_c)
                            sb_c = gather(sb_spec, ps_c, presorted=True)
                            sc_c, b_c = sb_c.chunk(2, dim=-1)
                            hp_c = px_c * sc_c + b_c
                            hi_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                            per_k_c = [
                                fwd._energy_capped(hi_c, scale_e[:, k], beta_e[:, k], ps_c, scale_precomputed=True)
                                for k in active_ks
                            ]
                            with torch.autocast(dev.type, enabled=False):
                                capped_c = per_k_c[0] if n_ak == 1 else torch.cat(per_k_c, dim=-1)
                        with torch.autocast(dev.type, enabled=False):
                            pr_rel = pr_c - r_lo
                            if row_emb_precomputed is not None and frag_emb_chunk is not None and item_valid_r is not None:
                                assert live_ak is not None and lpi_ak is not None
                                live_c = live_ak[ps_c]
                                lpi_c = lpi_ak[ps_c]
                                iv_c = item_valid_r[pr_c]
                                real_c = (pr_c < R - 1) & spec_valid_b[ps_c]
                                mask_c = live_c[:, :, None] & iv_c[:, None, :] & real_c[:, None, None]
                                sc_pair_c = capped_c.detach().float().view(-1, n_ak, ITEMS) + lpi_c[:, :, None]
                                pair_sc_c = sc_pair_c.masked_fill(~mask_c, -torch.inf).amax(dim=(1, 2))
                                pair_ok_c = real_c & pair_sc_c.isfinite()
                                pair_w_c = _seg_softmax(
                                    pair_sc_c.clamp(-30.0, 30.0), pr_rel, r_span, pair_ok_c, presorted=True
                                )
                                row_emb_precomputed[r_lo : r_hi + 1] = _seg_sum(
                                    pair_w_c[:, None].to(frag_emb_chunk.dtype) * frag_emb_chunk[pf_c],
                                    pr_rel,
                                    r_span,
                                    presorted=True,
                                )
                            elif slot_max_logit is not None:
                                slot_max_logit.scatter_reduce_(
                                    0, pf_c, capped_c.detach().float().amax(dim=-1), reduce="amax", include_self=True
                                )
                            pooled_c = segment_lse_2d(
                                capped_c, pr_rel, r_span, presorted=True, all_finite=True
                            )
                            if n_ak == K_E:
                                row_logits_k[:, r_lo : r_hi + 1, :] = pooled_c.view(r_span, K_E, ITEMS).permute(1, 0, 2)
                            else:
                                pooled_v = pooled_c.view(r_span, n_ak, ITEMS).permute(1, 0, 2)
                                for ak_i, k in enumerate(active_ks):
                                    row_logits_k[k, r_lo : r_hi + 1, :] = pooled_v[ak_i]
                if can_compress_pad and n_ak > 0:
                    ps_p = pair_spec[n_real : n_real + 1]
                    pf_p = pair_frag_idx[n_real : n_real + 1]
                    if use_fused_e:
                        capped_p = fwd._energy_capped_folded_into(
                            projected, pf_p, ps_p, eff_scales, eff_betas, fused_w_pack
                        )
                    else:
                        px_p = gather(projected, pf_p)
                        sc_p, b_p = gather(sb_spec, ps_p, presorted=True).chunk(2, dim=-1)
                        hp_p = px_p * sc_p + b_p
                        hi_p = hp_p if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_p)
                        per_k_p = [
                            fwd._energy_capped(hi_p, scale_e[:, k], beta_e[:, k], ps_p, scale_precomputed=True)
                            for k in active_ks
                        ]
                        with torch.autocast(dev.type, enabled=False):
                            capped_p = per_k_p[0] if n_ak == 1 else torch.cat(per_k_p, dim=-1)
                    with torch.autocast(dev.type, enabled=False):
                        if slot_max_logit is not None:
                            slot_max_logit.scatter_reduce_(
                                0, pf_p, capped_p.detach().float().amax(dim=-1), reduce="amax", include_self=True
                            )
                        pad_lse = capped_p.view(n_ak, ITEMS) + math.log(float(n_pad))
                        if n_ak == K_E:
                            row_logits_k[:, R - 1, :] = pad_lse
                        else:
                            for ak_i, k in enumerate(active_ks):
                                row_logits_k[k, R - 1, :] = pad_lse[ak_i]
            elif not self.training and (not ambient_grad if clean_math else True) and n_pairs > pair_chunk:
                # Fallback for non-presorted eval batches
                row_logits_k = torch.full((K_E, R, ITEMS), -torch.inf, dtype=torch.float32, device=dev)
                pair_score_fb: torch.Tensor | None = None
                if self.cfg.use_attn_pooling:
                    if clean_math:
                        pair_score_fb = torch.full((n_pairs,), -torch.inf, dtype=torch.float32, device=dev)
                    else:
                        slot_max_logit = torch.full((SL,), -torch.inf, dtype=torch.float32, device=dev)
                for p0 in range(0, n_pairs, pair_chunk):
                    p1 = min(p0 + pair_chunk, n_pairs)
                    ps_c = pair_spec[p0:p1]
                    pf_c = pair_frag_idx[p0:p1]
                    pr_c = pair_row[p0:p1]
                    px_c = gather(projected, pf_c)
                    sc_c, b_c = gather(sb_spec, ps_c, presorted=False).chunk(2, dim=-1)
                    hp_c = px_c * sc_c + b_c
                    hi_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                    with torch.autocast(dev.type, enabled=False):
                        if pair_score_fb is not None and item_valid_r is not None:
                            iv_c = item_valid_r[pr_c]
                            real_c = (pr_c < R - 1) & spec_valid_b[ps_c]
                            best_c = torch.full((p1 - p0,), -torch.inf, dtype=torch.float32, device=dev)
                            for k in range(K_E):
                                ck = fwd._energy_capped(hi_c, scale_e[:, k], beta_e[:, k], ps_c, scale_precomputed=True)
                                live_k_c = live[ps_c, k]
                                lpi_k_c = torch.where(live_k_c, log_pi[ps_c, k], torch.zeros_like(log_pi[ps_c, k]))
                                mask_k_c = (live_k_c & real_c)[:, None] & iv_c
                                sc_k_c = (ck.detach().float() + lpi_k_c[:, None]).masked_fill(~mask_k_c, -torch.inf).amax(dim=-1)
                                best_c = torch.maximum(best_c, sc_k_c)
                                sub = segment_lse_2d(ck, pr_c, R, presorted=False, all_finite=True)
                                row_logits_k[k] = torch.logaddexp(row_logits_k[k], sub)
                            pair_score_fb[p0:p1] = best_c
                        else:
                            for k in range(K_E):
                                ck = fwd._energy_capped(hi_c, scale_e[:, k], beta_e[:, k], ps_c, scale_precomputed=True)
                                if slot_max_logit is not None:
                                    slot_max_logit.scatter_reduce_(
                                        0, pf_c, ck.detach().float().amax(dim=-1), reduce="amax", include_self=True
                                    )
                                sub = segment_lse_2d(ck, pr_c, R, presorted=False, all_finite=True)
                                row_logits_k[k] = torch.logaddexp(row_logits_k[k], sub)
                if pair_score_fb is not None:
                    with torch.autocast(dev.type, enabled=False):
                        pair_real_fb = (pair_row < R - 1) & spec_valid_b[pair_spec]
                        pair_ok_fb = pair_real_fb & pair_score_fb.isfinite()
                        pair_w_fb = _seg_softmax(
                            pair_score_fb.clamp(-30.0, 30.0), pair_row, R, pair_ok_fb, presorted=False
                        )
                        frag_emb_fb = self.duel_frag_proj(projected.detach().float())
                        row_emb_precomputed = torch.zeros(
                            (R, frag_emb_fb.shape[-1]), dtype=frag_emb_fb.dtype, device=dev
                        )
                        for p0 in range(0, n_pairs, pair_chunk):
                            p1 = min(p0 + pair_chunk, n_pairs)
                            row_emb_precomputed.index_add_(
                                0,
                                pair_row[p0:p1],
                                pair_w_fb[p0:p1, None].to(frag_emb_fb.dtype) * frag_emb_fb[pair_frag_idx[p0:p1]],
                            )
            else:
                if head1_no_grad and fwd._can_use_fused_energy_triton(projected):
                    eff_scales = [(scale_base * scale_e[:, k]).float().contiguous() for k in range(K_E)]
                    eff_betas = [(beta_base * scale_e[:, k] + beta_e[:, k]).float().contiguous() for k in range(K_E)]
                    fused_w_pack = fwd._prepare_fused_energy_weights(projected)
                    with torch.autocast(dev.type, enabled=False):
                        capped_all = fwd._energy_capped_folded_into(
                            projected, pair_frag_idx, pair_spec, eff_scales, eff_betas, fused_w_pack
                        )
                else:
                    pair_x = gather(projected, pair_frag_idx)
                    sc_base, b_base = gather(sb_spec, pair_spec, presorted=presorted).chunk(2, dim=-1)
                    h_pair = pair_x * sc_base + b_base
                    h_in = h_pair if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(h_pair)
                    per_k = []
                    for k in range(K_E):
                        sk, bk = scale_e[:, k], beta_e[:, k]
                        if use_ckpt:
                            ck = grad_checkpoint(fwd._energy_capped, h_in, gamma_e[:, k], bk, pair_spec, use_reentrant=False)
                        else:
                            ck = fwd._energy_capped(h_in, sk, bk, pair_spec, scale_precomputed=True)
                        per_k.append(ck)
                    with torch.autocast(dev.type, enabled=False):
                        capped_all = per_k[0] if K_E == 1 else torch.cat(per_k, dim=-1)
                with torch.autocast(dev.type, enabled=False):
                    if self.cfg.use_attn_pooling:
                        if clean_math and item_valid_r is not None:
                            with torch.no_grad():
                                live_p = live[pair_spec]
                                lpi_p = log_pi.detach()[pair_spec]
                                iv_p = item_valid_r[pair_row]
                                pair_real = (pair_row < R - 1) & spec_valid_b[pair_spec]
                                mask_p = live_p[:, :, None] & iv_p[:, None, :] & pair_real[:, None, None]
                                sc_pair = capped_all.detach().float().view(-1, K_E, ITEMS) + torch.where(
                                    live_p, lpi_p, torch.zeros_like(lpi_p)
                                )[:, :, None]
                                pair_score = sc_pair.masked_fill(~mask_p, -torch.inf).amax(dim=(1, 2))
                                pair_ok = pair_real & pair_score.isfinite()
                                pair_emb_weights = _seg_softmax(
                                    pair_score.clamp(-30.0, 30.0), pair_row, R, pair_ok, presorted=presorted
                                )
                        else:
                            slot_max_logit = torch.full((SL,), -torch.inf, dtype=torch.float32, device=dev)
                            slot_max_logit.scatter_reduce_(
                                0, pair_frag_idx, capped_all.detach().float().amax(dim=-1), reduce="amax", include_self=True
                            )
                    pooled = segment_lse_2d(capped_all, pair_row, R, presorted=presorted, all_finite=True)
                    row_logits_k = pooled.view(R, K_E, ITEMS).permute(1, 0, 2)

            noise = fwd.noise_logits(indexed, cond_base, ce_eff=ce_eff, live=live, has_ce=has_ce).contiguous()

            # Single fused match_likelihood -> spec_ll, explained, peak_signal, edge_table
            with torch.autocast(dev.type, enabled=False):
                offset_eff = fwd.obs.offset_ppm if delta_ppm == 0.0 else (fwd.obs.offset_ppm + float(delta_ppm))
                if clean_math:
                    assert iv_match_clean is not None and match_tup_clean is not None
                    log_p_det, item_valid = fwd.combine_energies_and_observe(
                        row_logits_k,
                        iv_match_clean,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live,
                        log_pi,
                        f_obs,
                        presorted=presorted,
                    )
                    log_p_all = log_p_det
                    measured = match_likelihood(
                        full_w,
                        log_p_det.contiguous(),
                        noise,
                        offset_eff,
                        fwd.obs.log_sigma_ppm,
                        fwd.obs.log_sigma_abs,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=True,
                        edge_table=True,
                        precomputed_match=match_tup_clean,
                    )
                elif not torch.is_grad_enabled():
                    if precomputed_match is not None:
                        match_tup = precomputed_match
                        eff_edges = precomputed_match_edges(match_tup)
                    else:
                        match_tup, eff_edges, eff_hits, m_stats = compact_match_exact(
                            full_w, edges=eff_edges, hits=eff_hits
                        )
                        if overflow_stats is not None:
                            for _k, _v in m_stats.items():
                                overflow_stats[_k] = int(overflow_stats.get(_k, 0)) + int(_v)
                        if m_stats["edge_overflow_remaining"] > 0:
                            raise RuntimeError(
                                f"SpecUni Head-1 compact_match edge overflow persisted: {m_stats} (edges={eff_edges})"
                            )
                    tta_match_tup = match_tup
                    iv_match = match_tup[0]["item_valid"] if dev.type == "cpu" else match_tup[0]
                    log_p_all, log_p_det, item_valid = fwd.combine_energies_dual_observe(
                        row_logits_k,
                        iv_match,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live,
                        log_pi,
                        f_obs,
                        presorted=presorted,
                    )
                    measured = match_likelihood(
                        full_w,
                        log_p_all.contiguous(),
                        noise,
                        offset_eff,
                        fwd.obs.log_sigma_ppm,
                        fwd.obs.log_sigma_abs,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=True,
                        edge_table=True,
                        precomputed_match=match_tup,
                    )
                else:
                    all_bits = torch.full((R,), (1 << ITEMS) - 1, dtype=torch.int64, device=dev)
                    log_p_all, _ = fwd.combine_energies_and_observe(
                        row_logits_k,
                        all_bits,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live,
                        log_pi,
                        f_obs,
                        presorted=presorted,
                    )
                    measured = match_likelihood(
                        full_w,
                        log_p_all.contiguous(),
                        noise,
                        offset_eff,
                        fwd.obs.log_sigma_ppm,
                        fwd.obs.log_sigma_abs,
                        edges=eff_edges,
                        hits=eff_hits,
                        per_peak=True,
                        peak_signal=True,
                        edge_table=True,
                        precomputed_match=precomputed_match,
                    )
                    iv = measured["item_valid"]
                    log_p_det, item_valid = fwd.combine_energies_and_observe(
                        row_logits_k,
                        iv,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live,
                        log_pi,
                        f_obs,
                        presorted=presorted,
                    )
                e_peak = measured["e_peak"].long()
                e_item = measured["e_item"].long()
                e_dmz = measured["e_dmz"].float()
                e_mz = measured["e_mz"].float()
                n_edges = measured["edges"]
                smooth_log_m, unmatched_mass = fwd.censored_absence_score(
                    log_p_det, item_valid, e_item, n_edges, row_spec, full["spec_valid"], presorted=presorted
                )
                spec_ll = measured["spec_ll"]
                bilateral_ll = spec_ll + fwd.cfg.absence_weight * smooth_log_m
                explained = measured["explained"]

        with torch.autocast(dev.type, enabled=False):
            # Per-observed-peak physical residuals + top-T absent ions + scan features
            # Runs OUTSIDE `head1_no_grad` so `duel_frag_proj` trains properly under `freeze_head1()`.
            (
                gain, resp, supported, dmz_ppm, log_p_det_peak, u_obs, e_obs,
                top_mz, top_p, top_valid, top_u, top_e, top_row,
                scan_feat, ce_clean, ce_known, scan_min_w,
                e_row, ew, real_e,
            ) = self._head1_post(
                indexed["peak_spec"],
                fwd_batch["spec_valid"],
                measured["peak_signal"],
                fwd_batch["log_range"],
                noise,
                e_peak,
                e_item,
                e_dmz,
                e_mz,
                n_edges,
                log_p_det.detach(),
                item_valid,
                row_spec,
                projected.detach(),
                fwd_physical["slot_formula"].long(),
                int(fwd_physical.get("n_formulas", fwd_batch["formula_vec"].shape[0])),
                fwd_physical["row_formula"].long(),
                row_wl_u,
                full["row_mass"],
                full["spec_charge"],
                full["spec_carrier_mass"],
                fwd_batch["ce"],
                fwd_batch["precursor_mz"],
                w_safe,
                slot_max_logit=slot_max_logit,
                row_emb_precomputed=row_emb_precomputed,
                pair_emb_weights=pair_emb_weights,
                pair_frag_idx=pair_frag_idx if pair_emb_weights is not None else None,
                pair_row=pair_row if pair_emb_weights is not None else None,
                presorted=presorted,
            )
            peak_spec = indexed["peak_spec"]
            if self.cfg.use_mass_self_cal:
                dmz_ppm_cal, delta_s_hat, ppm_mad, ppm_cal_gain = compute_mass_self_cal(
                    e_dmz, e_mz, e_peak, real_e, ew, peak_spec, w_safe, supported, fwd_batch["spec_valid"]
                )
                mass_cal_inst = torch.stack((delta_s_hat / 10.0, ppm_mad / 10.0, ppm_cal_gain / 10.0), dim=-1)
            else:
                dmz_ppm_cal = delta_s_hat = ppm_mad = ppm_cal_gain = mass_cal_inst = None

            if self.cfg.use_bilat_unmatched:
                bilat_unm_feat: torch.Tensor | None = compute_bilat_unmatched_features(
                    peak_spec, fwd_batch["spec_valid"], w_safe, resp, supported, presorted=presorted
                )
            else:
                bilat_unm_feat = None

            multice_bilateral_ll: torch.Tensor | None = None
            multice_bilat_unm: torch.Tensor | None = None
            missing_ce_inst: torch.Tensor | None = None
            if (not self.training) and self.cfg.use_zeroce_multice_head1:
                ce_chk = indexed["ce"] if ce_orig is None else ce_orig
                has_ce_chk = (torch.isfinite(ce_chk) & (ce_chk > 0.0)).any(dim=-1)
                missing_ce_mask = (~has_ce_chk) & fwd_batch["spec_valid"]
                if bool(missing_ce_mask.any().item()):
                    multice_bilateral_ll, multice_bilat_unm = self._eval_head1_multice_views(
                        projected=projected,
                        gb_spec=sb_spec,
                        cond_base=cond_base,
                        indexed=indexed,
                        full=full,
                        fwd_batch=fwd_batch,
                        w_safe=w_safe,
                        f_obs=f_obs,
                        offset_eff=offset_eff,
                        missing_ce=missing_ce_mask,
                        bilateral_ll_0=bilateral_ll,
                        bilat_unm_0=bilat_unm_feat,
                        edges=eff_edges,
                        hits=eff_hits,
                        presorted=presorted,
                        precomputed_match=tta_match_tup,
                        scale_precomputed=True,
                        overflow_stats=overflow_stats,
                    )
                    missing_ce_inst = missing_ce_mask

        out_d = {
            "spec_ll": spec_ll,
            "bilateral_ll": bilateral_ll,
            "smooth_log_m": smooth_log_m,
            "explained": explained,
            "unmatched_mass": unmatched_mass,
            "gain": gain,
            "resp": resp,
            "supported": supported.float(),
            "dmz_ppm": dmz_ppm,
            "log_p_det_peak": log_p_det_peak,
            "noise": noise,
            "u_obs": u_obs,
            "e_obs": e_obs,
            "top_mz": top_mz,
            "top_p": top_p,
            "top_valid": top_valid,
            "top_u": top_u,
            "top_e": top_e,
            "top_row": top_row,
            "scan_feat": scan_feat,
            "ce_vals": ce_clean,
            "ce_known": ce_known,
            "scan_min_w": scan_min_w,
            "precursor_mz": fwd_batch["precursor_mz"],
            "peak_w": w_safe,
            "peak_mz": full["peak_mz"].float(),
            "peak_feat": fwd_batch["peak_feat"],
            "peak_spec": peak_spec,
            "e_peak": e_peak,
            "e_row": e_row,
            "ew": ew,
            "real_e": real_e,
            "adduct_id": indexed["adduct_id"],
        }
        if scan_obs_feat is not None:
            out_d["scan_obs_feat"] = scan_obs_feat
        if dmz_ppm_cal is not None:
            out_d["dmz_ppm_cal"] = dmz_ppm_cal
            out_d["delta_s_hat"] = delta_s_hat
            out_d["ppm_mad"] = ppm_mad
            out_d["ppm_cal_gain"] = ppm_cal_gain
            out_d["mass_cal_inst"] = mass_cal_inst
        if bilat_unm_feat is not None:
            out_d["bilat_unm_feat"] = bilat_unm_feat
        if multice_bilateral_ll is not None:
            out_d["multice_bilateral_ll"] = multice_bilateral_ll
            out_d["missing_ce_inst"] = missing_ce_inst
            if multice_bilat_unm is not None:
                out_d["multice_bilat_unm"] = multice_bilat_unm
        if ce_hat is not None:
            out_d["ce_hat"] = ce_hat
            out_d["ce_true_eff"] = ce_true_eff
            out_d["ce_has_true"] = ce_has_true
        if return_tta_cache:
            out_d["_tta_log_p_all"] = log_p_all
            out_d["_tta_row_logits_k"] = row_logits_k
            out_d["_tta_live"] = live
            out_d["_tta_log_pi"] = log_pi
            out_d["_tta_f_obs"] = f_obs
            out_d["_tta_smooth_log_m"] = smooth_log_m
            if tta_match_tup is not None:
                out_d["_tta_match_tup"] = tta_match_tup
        return out_d

    def _head1_post(
        self,
        peak_spec: torch.Tensor,
        spec_valid: torch.Tensor,
        signal: torch.Tensor,
        log_range: torch.Tensor,
        noise: torch.Tensor,
        e_peak: torch.Tensor,
        e_item: torch.Tensor,
        e_dmz: torch.Tensor,
        e_mz: torch.Tensor,
        n_edges: torch.Tensor,
        log_p_det_d: torch.Tensor,
        item_valid: torch.Tensor,
        row_spec: torch.Tensor,
        projected_d: torch.Tensor,
        slot_form: torch.Tensor,
        U: int,
        row_formula: torch.Tensor,
        row_wl_u: torch.Tensor | None,
        row_mass: torch.Tensor,
        spec_charge: torch.Tensor,
        spec_carrier_mass: torch.Tensor,
        ce: torch.Tensor,
        precursor_mz: torch.Tensor,
        w_safe: torch.Tensor,
        slot_max_logit: torch.Tensor | None = None,
        row_emb_precomputed: torch.Tensor | None = None,
        pair_emb_weights: torch.Tensor | None = None,
        pair_frag_idx: torch.Tensor | None = None,
        pair_row: torch.Tensor | None = None,
        presorted: bool = True,
    ):
        """Compiled Head-1 post-processing: per-peak residuals, fragment emb, top-T absent ions, scan features."""
        dev = peak_spec.device
        S = spec_valid.shape[0]
        Q = peak_spec.shape[0]
        R = row_spec.shape[0]

        peak_valid = spec_valid[peak_spec] & (peak_spec < S - 1)
        supported = signal.isfinite() & peak_valid
        log_ratio = torch.where(supported, signal + log_range[peak_spec], torch.full_like(signal, -40.0))
        gain = torch.where(supported, F.softplus(log_ratio - noise), torch.zeros_like(signal))
        resp = torch.where(supported, torch.sigmoid(log_ratio - noise), torch.zeros_like(signal))

        real_e = torch.arange(e_peak.shape[0], device=dev) < n_edges
        e_row = torch.where(real_e, e_item // ITEMS, R - 1)
        e_col = torch.where(real_e, e_item % ITEMS, 0)
        e_logp = log_p_det_d[e_row, e_col].clamp(min=-30.0, max=0.0)
        e_ppm = (e_dmz.abs() / e_mz.clamp_min(1.0) * 1e6).clamp(max=30.0)
        e_score = e_logp - 0.05 * e_ppm
        ew = _seg_softmax(e_score, e_peak, Q, real_e, presorted=True)

        log_p_det_peak = _seg_sum(ew * e_logp, e_peak, Q, presorted=True)
        log_p_det_peak = torch.where(supported, log_p_det_peak, torch.full_like(log_p_det_peak, -15.0))
        dmz_ppm = _seg_sum(ew * (e_ppm / 15.0), e_peak, Q, presorted=True)
        dmz_ppm = torch.where(supported, dmz_ppm, torch.zeros_like(dmz_ppm))

        # Fragment embeddings for Head 3 (detached trunk -> trainable duel_frag_proj)
        if row_emb_precomputed is not None:
            row_emb = row_emb_precomputed
        elif pair_emb_weights is not None and pair_frag_idx is not None and pair_row is not None:
            frag_emb = self.duel_frag_proj(projected_d)
            row_emb = _seg_sum(
                pair_emb_weights[:, None].to(frag_emb.dtype) * _gather_nd(frag_emb, pair_frag_idx),
                pair_row,
                R,
                presorted=presorted,
            )
        else:
            slot_real = slot_form < U
            frag_emb = self.duel_frag_proj(projected_d)
            if self.cfg.use_attn_pooling and slot_max_logit is not None:
                # Legacy emission-weighted pooling per formula (kept for 0.0 ULP v1..v28 parity)
                slot_score = torch.where(slot_max_logit.isfinite(), slot_max_logit.clamp(-30.0, 30.0), torch.zeros_like(slot_max_logit))
                slot_w = _seg_softmax(slot_score, slot_form.clamp(max=U - 1), U, slot_real)
                form_emb = _seg_sum(slot_w[:, None].to(frag_emb.dtype) * frag_emb, slot_form.clamp(max=U - 1), U)
            else:
                form_cnt = _seg_sum(slot_real.float(), slot_form.clamp(max=U - 1), U).clamp_min(1.0)
                form_emb = _seg_sum(frag_emb.masked_fill(~slot_real[:, None], 0.0), slot_form.clamp(max=U - 1), U) / form_cnt[:, None].to(frag_emb.dtype)
            row_emb = _gather_nd(form_emb, row_formula)

        e_obs = _seg_sum(ew[:, None].to(row_emb.dtype) * _gather_nd(row_emb, e_row), e_peak, Q, presorted=True)
        e_obs = e_obs.masked_fill(~supported[:, None], 0.0)
        if row_wl_u is None:
            row_wl_u = torch.zeros((R, N_WL_FEATURES), dtype=torch.float32, device=dev)
        u_obs = _seg_sum(ew[:, None] * row_wl_u[e_row], e_peak, Q, presorted=True)
        u_obs = u_obs.masked_fill(~supported[:, None], 0.0)

        # Top-T predicted-but-ABSENT ions per instance via exact int64 radix sort (detached log_p_det!)
        item_ok = item_valid & (spec_valid[row_spec] & (row_spec < S - 1))[:, None]
        item_obs = torch.zeros(R * ITEMS, dtype=torch.bool, device=dev)
        safe_item = torch.where(real_e, e_item, 0)
        item_obs.scatter_(0, safe_item, real_e)
        absent_ok = item_ok & ~item_obs.view(R, ITEMS)

        abs_logp = log_p_det_d.masked_fill(~absent_ok, -torch.inf)
        best_abs_logp, best_abs_col = abs_logp.max(dim=-1)
        row_has_abs = absent_ok.any(dim=-1) & best_abs_logp.isfinite()
        best_abs_logp = torch.where(row_has_abs, best_abs_logp.clamp(-31.0, 0.0), torch.full_like(best_abs_logp, -31.0))

        shift_c, loss_c, carrier_c = columns(dev, torch.float64)
        best_abs_mz = item_mz(
            row_mass,
            spec_charge[row_spec].to(torch.float64),
            spec_carrier_mass[row_spec],
            shift_c[best_abs_col],
            loss_c[best_abs_col],
            carrier_c[best_abs_col],
        )

        T_ion = self.cfg.top_ions
        neg_lp_q = ((-best_abs_logp.clamp(-31.0, 0.0)) * 65536.0).to(torch.int64)
        neg_lp_q = torch.where(row_has_abs, neg_lp_q, torch.full_like(neg_lp_q, (1 << 31) - 1))
        sort_key = (row_spec.to(torch.int64) << 32) | neg_lp_q
        order = torch.argsort(sort_key)

        row_counts = _seg_sum(torch.ones(R, dtype=torch.int64, device=dev), row_spec, S, presorted=True)
        row_starts = torch.cumsum(row_counts, dim=0) - row_counts
        t_ar = torch.arange(T_ion, device=dev)[None, :]
        in_seg = (t_ar < row_counts[:, None]) & spec_valid[:, None]
        pos = (row_starts[:, None] + t_ar).clamp(max=R - 1)
        top_row = order[pos]
        top_valid = in_seg & row_has_abs[top_row]
        top_logp = torch.where(top_valid, _gather_nd(best_abs_logp, top_row), torch.full((S, T_ion), -31.0, device=dev))
        top_p = torch.where(top_valid, torch.exp(top_logp.clamp(max=0.0)), torch.zeros_like(top_logp))
        top_mz = torch.where(top_valid, best_abs_mz[top_row], torch.zeros((S, T_ion), dtype=torch.float64, device=dev))
        top_u = row_wl_u[top_row].masked_fill(~top_valid[:, :, None], 0.0)
        top_e = _gather_nd(row_emb, top_row).masked_fill(~top_valid[:, :, None], 0.0)

        # Scan features for Head 3
        ce_known = ce.isfinite() & (ce > 0.0)
        ce_clean = ce.masked_fill(~ce_known, 0.0).float()
        ce_cnt = ce_known.sum(dim=-1).float()
        ce_mean = ce_clean.sum(dim=-1) / ce_cnt.clamp_min(1.0)
        has_ce_f = (ce_cnt > 0.5).float()
        ce_lo = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, 1e4)).amin(dim=-1) * has_ce_f
        ce_hi = torch.where(ce_known, ce.float(), torch.full_like(ce_clean, -1e4)).amax(dim=-1) * has_ce_f
        ce_span = ((ce_hi - ce_lo).clamp_min(0.0) * has_ce_f) / 100.0
        is_stepped = (ce_cnt > 1.5).float()

        pw_valid = torch.where(peak_valid, w_safe, torch.full_like(w_safe, 1e4))
        scan_min_w = _seg_max(-pw_valid, peak_spec, S, peak_valid)
        scan_min_w = torch.where(scan_min_w < 0.0, (-scan_min_w).clamp(0.0, 1.0), torch.zeros_like(scan_min_w))
        pw_sq = torch.where(peak_valid, w_safe.square(), torch.zeros_like(w_safe))
        scan_conc = _seg_sum(pw_sq, peak_spec, S, presorted=True).clamp(0.0, 1.0)

        scan_feat = torch.cat(
            (
                ce_clean / 100.0,
                ce_known.float(),
                spec_charge[:, None].float(),
                precursor_mz[:, None] / 500.0,
                has_ce_f[:, None],
                (ce_mean * has_ce_f)[:, None] / 100.0,
                ce_span[:, None],
                is_stepped[:, None],
                scan_min_w[:, None],
                scan_conc[:, None],
            ),
            dim=-1,
        )
        return (
            gain, resp, supported, dmz_ppm, log_p_det_peak, u_obs, e_obs,
            top_mz, top_p, top_valid, top_u, top_e, top_row,
            scan_feat, ce_clean, ce_known, scan_min_w,
            e_row, ew, real_e,
        )

    @torch.no_grad()
    def score_head1_delta_ppm_only(
        self,
        fwd_ev: dict[str, torch.Tensor],
        fwd_batch: dict[str, torch.Tensor],
        fwd_physical: dict[str, torch.Tensor],
        *,
        delta_ppm: float,
        edges: int,
        hits: int = 8,
        presorted: bool = True,
    ) -> torch.Tensor:
        """Ultra-fast (~1.5 ms) Head-1 bilateral_ll at shifted `delta_ppm`, reusing cached `log_p_all` & `noise`."""
        fwd = self.forward_v5
        full = fwd_batch | fwd_physical
        row_spec = fwd_batch["row_spec"].long()
        dev = row_spec.device
        with torch.autocast(dev.type, enabled=False):
            offset_eff = fwd.obs.offset_ppm + float(delta_ppm)
            match_tup = fwd_ev.get("_tta_match_tup")
            smooth_cached = fwd_ev.get("_tta_smooth_log_m")
            eff_edges = precomputed_match_edges(match_tup) if match_tup is not None else int(edges)
            eff_hits = int(hits)
            if match_tup is not None and smooth_cached is not None:
                # Geometry (`_compact_op`: item_valid, e_item, edges), `log_p_det`, and `censored_absence_score`
                # are strictly invariant to `delta_ppm`; only `_edge_op`'s Gaussian mass error changes (0.0 ULP exact).
                measured = match_likelihood(
                    full | {"peak_w": fwd_ev["peak_w"]},
                    fwd_ev["_tta_log_p_all"].contiguous(),
                    fwd_ev["noise"],
                    offset_eff,
                    fwd.obs.log_sigma_ppm,
                    fwd.obs.log_sigma_abs,
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=False,
                    edge_table=False,
                    precomputed_match=match_tup,
                )
                return measured["spec_ll"] + fwd.cfg.absence_weight * smooth_cached
            full_w = full | {"peak_w": fwd_ev["peak_w"]}
            if match_tup is None:
                match_tup, eff_edges, eff_hits, m_stats = compact_match_exact(
                    full_w, edges=eff_edges, hits=eff_hits
                )
                if m_stats["edge_overflow_remaining"] > 0:
                    raise RuntimeError(f"SpecUni delta_ppm compact_match edge overflow persisted: {m_stats}")
            measured = match_likelihood(
                full_w,
                fwd_ev["_tta_log_p_all"].contiguous(),
                fwd_ev["noise"],
                offset_eff,
                fwd.obs.log_sigma_ppm,
                fwd.obs.log_sigma_abs,
                edges=eff_edges,
                hits=eff_hits,
                per_peak=True,
                peak_signal=False,
                edge_table=True,
                precomputed_match=match_tup,
            )
            log_p_det, item_valid = fwd.combine_energies_and_observe(
                fwd_ev["_tta_row_logits_k"],
                measured["item_valid"],
                full["row_mass"],
                full["spec_pmz"],
                row_spec,
                full["domain_id"],
                fwd_ev["_tta_live"],
                fwd_ev["_tta_log_pi"],
                fwd_ev["_tta_f_obs"],
                presorted=presorted,
            )
            smooth_log_m, _ = fwd.censored_absence_score(
                log_p_det,
                item_valid,
                measured["e_item"].long(),
                measured["edges"],
                row_spec,
                full["spec_valid"],
                presorted=presorted,
            )
            return measured["spec_ll"] + fwd.cfg.absence_weight * smooth_log_m

    @torch.no_grad()
    def _eval_head1_multice_views(
        self,
        *,
        projected: torch.Tensor,
        gb_spec: torch.Tensor,
        cond_base: torch.Tensor,
        indexed: dict[str, torch.Tensor],
        full: dict[str, torch.Tensor],
        fwd_batch: dict[str, torch.Tensor],
        w_safe: torch.Tensor,
        f_obs: torch.Tensor,
        offset_eff: torch.Tensor,
        missing_ce: torch.Tensor,
        bilateral_ll_0: torch.Tensor,
        bilat_unm_0: torch.Tensor | None,
        edges: int,
        hits: int = 8,
        presorted: bool = True,
        ce_grid: tuple[float, ...] = _MULTICE_ZEROCE_GRID,
        precomputed_match: tuple | None = None,
        scale_precomputed: bool = False,
        overflow_stats: dict[str, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Eval-only Head-1 Multi-CE {10,20,40,60} eV views for missing-CE scans reusing `projected` ONCE."""
        fwd = self.forward_v5
        row_spec = indexed["row_spec"]
        pair_row = indexed["pair_row"]
        pair_spec = row_spec[pair_row]
        pair_frag_idx = indexed["pair_frag"]
        peak_spec = indexed["peak_spec"]
        R = int(row_spec.shape[0])
        S_inst = int(fwd_batch["spec_valid"].shape[0])
        n_pairs = int(pair_frag_idx.shape[0])
        dev = row_spec.device
        pair_chunk = self._INFER_PAIR_CHUNK
        if scale_precomputed:
            sb_spec = gb_spec
        else:
            g0, b0 = gb_spec.chunk(2, dim=-1)
            sb_spec = torch.cat((1.0 + torch.tanh(g0), b0), dim=-1)

        full_w = full | {"peak_w": w_safe}
        if precomputed_match is not None:
            match_tup = precomputed_match
            eff_edges = precomputed_match_edges(match_tup)
            eff_hits = int(hits)
        else:
            match_tup, eff_edges, eff_hits, m_stats = compact_match_exact(
                full_w, edges=int(edges), hits=int(hits)
            )
            if overflow_stats is not None:
                for _k, _v in m_stats.items():
                    overflow_stats[_k] = int(overflow_stats.get(_k, 0)) + int(_v)
            if m_stats["edge_overflow_remaining"] > 0:
                raise RuntimeError(
                    f"SpecUni multice compact_match edge overflow persisted: {m_stats} (edges={eff_edges})"
                )
        iv_match = match_tup[0]["item_valid"] if dev.type == "cpu" else match_tup[0]

        ll_views: list[torch.Tensor] = [bilateral_ll_0.float()]
        bu_views: list[torch.Tensor] | None = [bilat_unm_0.float()] if bilat_unm_0 is not None else None

        # Pre-compute aligned chunk bounds ONCE across all CE grid views (at most 1 D2H sync)
        can_compress_pad = False
        n_real = n_pairs
        n_pad = 0
        chunks_tta: list[tuple[int, int, int, int]] | None = None
        if presorted:
            n_real = int(torch.searchsorted(pair_row, R - 1, right=False).item())
            n_pad = n_pairs - n_real
            can_compress_pad = (
                n_pad > 1
                and bool(
                    (
                        (pair_frag_idx[n_real:] == pair_frag_idx[n_real])
                        & (pair_spec[n_real:] == pair_spec[n_real])
                    )
                    .all()
                    .item()
                )
            )
            eff_n = n_real if can_compress_pad else n_pairs
            chunks_tta = _presorted_pair_chunks(pair_row, eff_n, pair_chunk)

        use_fused_e = fwd._can_use_fused_energy_triton(projected)
        fused_w_pack = fwd._prepare_fused_energy_weights(projected) if use_fused_e else None
        sb_scale_base, sb_beta_base = sb_spec.chunk(2, dim=-1)

        for e_val in ce_grid:
            ce_v = indexed["ce"].clone()
            fill_v = torch.full_like(ce_v, float("nan"))
            fill_v[:, 0] = float(e_val)
            ce_v = torch.where(missing_ce[:, None], fill_v, ce_v)

            with torch.autocast(dev.type, enabled=False):
                ce_eff_v, live_v, log_pi_v, has_ce_v = fwd.obs.calibrate_ce(
                    ce_v, indexed["precursor_mz"], indexed["domain_id"]
                )
                gamma_e_v, beta_e_v = fwd.energy_cond(ce_eff_v, has_ce_v)
                scale_e_v = 1.0 + torch.tanh(gamma_e_v)
                K_E = int(ce_eff_v.shape[1])
                sv_b = fwd_batch["spec_valid"].bool()
                active_ks = [k for k in range(K_E) if bool((live_v[:, k] & sv_b).any().item())] or [0]

            row_logits_k_v = torch.full((K_E, R, ITEMS), -torch.inf, dtype=torch.float32, device=dev)
            n_ak = len(active_ks)
            if chunks_tta is not None and n_ak > 0:
                if use_fused_e:
                    eff_scales_v = [(sb_scale_base * scale_e_v[:, k]).float().contiguous() for k in active_ks]
                    eff_betas_v = [
                        (sb_beta_base * scale_e_v[:, k] + beta_e_v[:, k]).float().contiguous() for k in active_ks
                    ]
                else:
                    eff_scales_v, eff_betas_v = [], []
                for p0, p1, r_lo, r_hi in chunks_tta:
                    ps_c = pair_spec[p0:p1]
                    pf_c = pair_frag_idx[p0:p1]
                    pr_c = pair_row[p0:p1]
                    r_span = r_hi - r_lo + 1
                    if use_fused_e:
                        capped_c = fwd._energy_capped_folded_into(
                            projected, pf_c, ps_c, eff_scales_v, eff_betas_v, fused_w_pack
                        )
                    else:
                        px_c = gather(projected, pf_c)
                        sc_c, b_c = gather(sb_spec, ps_c, presorted=True).chunk(2, dim=-1)
                        hp_c = px_c * sc_c + b_c
                        hi_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                        per_k_c = [
                            fwd._energy_capped(hi_c, scale_e_v[:, k], beta_e_v[:, k], ps_c, scale_precomputed=True)
                            for k in active_ks
                        ]
                        with torch.autocast(dev.type, enabled=False):
                            capped_c = per_k_c[0] if n_ak == 1 else torch.cat(per_k_c, dim=-1)
                    with torch.autocast(dev.type, enabled=False):
                        pooled_c = segment_lse_2d(capped_c, pr_c - r_lo, r_span, presorted=True, all_finite=True)
                        pooled_v = pooled_c.view(r_span, n_ak, ITEMS).permute(1, 0, 2)
                        for ak_i, k in enumerate(active_ks):
                            row_logits_k_v[k, r_lo : r_hi + 1, :] = pooled_v[ak_i]
                if can_compress_pad:
                    ps_p = pair_spec[n_real : n_real + 1]
                    pf_p = pair_frag_idx[n_real : n_real + 1]
                    if use_fused_e:
                        capped_p = fwd._energy_capped_folded_into(
                            projected, pf_p, ps_p, eff_scales_v, eff_betas_v, fused_w_pack
                        )
                    else:
                        px_p = gather(projected, pf_p)
                        sc_p, b_p = gather(sb_spec, ps_p, presorted=True).chunk(2, dim=-1)
                        hp_p = px_p * sc_p + b_p
                        hi_p = hp_p if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_p)
                        per_k_p = [
                            fwd._energy_capped(hi_p, scale_e_v[:, k], beta_e_v[:, k], ps_p, scale_precomputed=True)
                            for k in active_ks
                        ]
                        with torch.autocast(dev.type, enabled=False):
                            capped_p = per_k_p[0] if n_ak == 1 else torch.cat(per_k_p, dim=-1)
                    with torch.autocast(dev.type, enabled=False):
                        pad_lse = capped_p.view(n_ak, ITEMS) + math.log(float(n_pad))
                        for ak_i, k in enumerate(active_ks):
                            row_logits_k_v[k, R - 1, :] = pad_lse[ak_i]
            elif n_pairs > pair_chunk:
                for p0 in range(0, n_pairs, pair_chunk):
                    p1 = min(p0 + pair_chunk, n_pairs)
                    ps_c = pair_spec[p0:p1]
                    pf_c = pair_frag_idx[p0:p1]
                    pr_c = pair_row[p0:p1]
                    px_c = gather(projected, pf_c)
                    sc_c, b_c = gather(sb_spec, ps_c, presorted=False).chunk(2, dim=-1)
                    hp_c = px_c * sc_c + b_c
                    hi_c = hp_c if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(hp_c)
                    with torch.autocast(dev.type, enabled=False):
                        for k in active_ks:
                            ck = fwd._energy_capped(hi_c, scale_e_v[:, k], beta_e_v[:, k], ps_c, scale_precomputed=True)
                            sub = segment_lse_2d(ck, pr_c, R, presorted=False, all_finite=False)
                            row_logits_k_v[k] = torch.logaddexp(row_logits_k_v[k], sub)
            else:
                pair_x = gather(projected, pair_frag_idx)
                sc_base, b_base = gather(sb_spec, pair_spec, presorted=presorted).chunk(2, dim=-1)
                h_pair = pair_x * sc_base + b_base
                h_in = h_pair if fwd.cfg.energy_before_hidden else fwd.item_hidden_pre(h_pair)
                with torch.autocast(dev.type, enabled=False):
                    for k in active_ks:
                        ck = fwd._energy_capped(h_in, scale_e_v[:, k], beta_e_v[:, k], pair_spec, scale_precomputed=True)
                        row_logits_k_v[k] = segment_lse_2d(ck, pair_row, R, presorted=presorted, all_finite=True)

            noise_v = fwd.noise_logits(indexed, cond_base, ce_eff=ce_eff_v, live=live_v, has_ce=has_ce_v).contiguous()
            with torch.autocast(dev.type, enabled=False):
                if self.cfg.clean_head1_math:
                    log_p_det_v, item_valid_v = fwd.combine_energies_and_observe(
                        row_logits_k_v,
                        iv_match,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live_v,
                        log_pi_v,
                        f_obs,
                        presorted=presorted,
                    )
                    log_p_match_v = log_p_det_v
                else:
                    log_p_match_v, log_p_det_v, item_valid_v = fwd.combine_energies_dual_observe(
                        row_logits_k_v,
                        iv_match,
                        full["row_mass"],
                        full["spec_pmz"],
                        row_spec,
                        full["domain_id"],
                        live_v,
                        log_pi_v,
                        f_obs,
                        presorted=presorted,
                    )
                measured_v = match_likelihood(
                    full_w,
                    log_p_match_v.contiguous(),
                    noise_v,
                    offset_eff,
                    fwd.obs.log_sigma_ppm,
                    fwd.obs.log_sigma_abs,
                    edges=eff_edges,
                    hits=eff_hits,
                    per_peak=True,
                    peak_signal=(bu_views is not None),
                    edge_table=True,
                    precomputed_match=match_tup,
                )
                smooth_log_m_v, _ = fwd.censored_absence_score(
                    log_p_det_v,
                    item_valid_v,
                    measured_v["e_item"].long(),
                    measured_v["edges"],
                    row_spec,
                    full["spec_valid"],
                    presorted=presorted,
                )
                bilat_v = measured_v["spec_ll"] + fwd.cfg.absence_weight * smooth_log_m_v
                ll_views.append(torch.where(missing_ce, bilat_v.float(), bilateral_ll_0.float()))
                if bu_views is not None:
                    pv_v = fwd_batch["spec_valid"][peak_spec] & (peak_spec < S_inst - 1)
                    sig_v = measured_v["peak_signal"]
                    supp_v = sig_v.isfinite() & pv_v
                    lr_v = torch.where(supp_v, sig_v + fwd_batch["log_range"][peak_spec], torch.full_like(sig_v, -40.0))
                    resp_v = torch.where(supp_v, torch.sigmoid(lr_v - noise_v), torch.zeros_like(lr_v))
                    bu_v = compute_bilat_unmatched_features(
                        peak_spec, fwd_batch["spec_valid"], w_safe, resp_v, supp_v, presorted=presorted
                    )
                    bu_views.append(torch.where(missing_ce[:, None], bu_v.float(), bilat_unm_0.float()))

        return torch.stack(ll_views, dim=0), (torch.stack(bu_views, dim=0) if bu_views is not None else None)

    def _cleaved_bond_features(
        self,
        frag_mask: torch.Tensor,
        a_raw: torch.Tensor,
        a_valid: torch.Tensor,
        b_adj: torch.Tensor,
        is_hetero: torch.Tensor,
        n_atoms: torch.Tensor,
        frag_code: torch.Tensor,
        frag_stat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = a_raw.dtype
        m = frag_mask.to(dtype)
        m_cnt = m.float().sum(dim=-1)
        matched = m_cnt > 0.5
        not_full_union = matched & (m_cnt < (n_atoms[:, None] - 0.5))
        not_m = (a_valid[:, None, :] & (~(m > 0.5))).to(dtype)

        a_s = (b_adj == 1).to(dtype)
        a_m = ((b_adj == 2) | (b_adj == 3)).to(dtype)
        a_ar = (b_adj == 4).to(dtype)
        a_all = a_s + a_m + a_ar
        a_het = a_all * (is_hetero[:, :, None] | is_hetero[:, None, :]).to(dtype)

        # Single packed bmm replaces 5 separate (N, P, A) @ (N, A, A) launches!
        m_all4 = torch.bmm(m, torch.cat([a_s, a_m, a_ar, a_het], dim=-1)).view(
            m.shape[0], m.shape[1], 4, m.shape[2]
        )
        ms, mm, mar, mhet = m_all4.unbind(dim=2)
        ma = ms + mm + mar
        deg = a_all.sum(dim=-1)
        out_border = ((ma > 0.5) & (not_m > 0.5) & not_full_union[..., None]).to(dtype)
        in_border = (((deg[:, None, :] - ma) > 0.5) & (m > 0.5) & not_full_union[..., None]).to(dtype)

        in_b_mean = torch.bmm(in_border, a_raw) / in_border.sum(dim=-1, keepdim=True).clamp(min=1.0)
        out_b_mean = torch.bmm(out_border, a_raw) / out_border.sum(dim=-1, keepdim=True).clamp(min=1.0)

        c_s = (ms * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_m = (mm * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_ar = (mar * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_het = (mhet * not_m).float().sum(dim=-1).clamp(min=0.0)
        c_tot = (c_s + c_m + c_ar).clamp(min=0.0)

        g_nf = not_full_union.float()
        is_hit = (frag_code > 0) & matched
        best_cuts = torch.where(is_hit, (frag_code - 1).clamp(min=0) // 10, 0).float()
        cleaved_ratio = (c_tot / best_cuts.clamp(min=1.0)).clamp(max=4.0) * g_nf
        is_unambig = torch.exp(-frag_stat[..., 0].float().clamp(min=0.0)) * is_hit.float()
        het_frac = (c_het / c_tot.clamp(min=1.0)).clamp(max=1.0) * g_nf

        c_feat = torch.stack(
            [
                torch.log1p(c_s) * g_nf,
                torch.log1p(c_m) * g_nf,
                torch.log1p(c_ar) * g_nf,
                torch.log1p(c_het) * g_nf,
                cleaved_ratio,
                is_unambig,
                g_nf,
                het_frac,
            ],
            dim=-1,
        )
        return in_b_mean, out_b_mean, c_feat

    def _intensity_budget_features(
        self,
        w_pair: torch.Tensor,
        pmz_pair: torch.Tensor,
        p_valid: torch.Tensor,
        scan_idx_pair: torch.Tensor,
        n_scans_cap: int,
        ann_matched: torch.Tensor,
        frag_code: torch.Tensor,
        frag_stat: torch.Tensor,
        n_frags_pair: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(w_pair.device.type, enabled=False):
            w_p = w_pair.float().clamp(min=0.0) * p_valid.float()
            w_sum = w_p.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            w_bag = w_p / w_sum

            is_hit = (frag_code > 0) & p_valid
            c_m1 = (frag_code - 1).clamp(min=0)
            cuts = c_m1 // 10
            abs_dh = ((c_m1 % 10) // 2 - 2).abs()

            hit_0 = is_hit & (cuts == 0)
            hit_1 = is_hit & (cuts == 1)
            hit_2c = is_hit & (cuts >= 2) & (abs_dh <= 1)
            hit_2h = is_hit & (cuts >= 2) & (abs_dh >= 2)
            sub_only = (~is_hit) & ann_matched & p_valid
            unmatched = (~is_hit) & (~ann_matched) & p_valid

            w_0 = (w_bag * hit_0.float()).sum(dim=-1)
            w_1 = (w_bag * hit_1.float()).sum(dim=-1)
            w_2c = (w_bag * hit_2c.float()).sum(dim=-1)
            w_2h = (w_bag * hit_2h.float()).sum(dim=-1)
            w_sub = (w_bag * sub_only.float()).sum(dim=-1)
            w_unm = (w_bag * unmatched.float()).sum(dim=-1)

            pmz_m = (pmz_pair.float() * p_valid.float()).sum(dim=-1) / p_valid.float().sum(dim=-1).clamp(min=1.0)
            exp_rand = (n_frags_pair.float() * 0.04 / pmz_m.clamp(min=100.0)).clamp(0.0, 0.5)
            w_2c_excess = (w_2c - exp_rand).clamp(min=0.0)

            is_unambig = torch.exp(-frag_stat[..., 0].float().clamp(min=0.0)) * is_hit.float()
            w_hit_tot = (w_bag * is_hit.float()).sum(dim=-1)
            w_abs_err = (w_bag * frag_stat[..., 2].float().abs() * is_hit.float()).sum(dim=-1) / w_hit_tot.clamp(min=1e-4)
            w_unambig = (w_bag * is_unambig).sum(dim=-1)

            N = w_p.shape[0]
            S = max(1, int(n_scans_cap))
            si = scan_idx_pair.clamp(0, S - 1)
            sc_tot = torch.zeros((N, S), dtype=torch.float32, device=w_p.device).scatter_add_(1, si, w_p)
            sc_hit = torch.zeros((N, S), dtype=torch.float32, device=w_p.device).scatter_add_(1, si, w_p * is_hit.float())
            sc_ok = sc_tot > 1e-5
            e_s = torch.where(sc_ok, sc_hit / sc_tot.clamp(min=1e-6), 0.0)
            n_sc = sc_ok.float().sum(dim=-1).clamp(min=1.0)
            e_mean = e_s.sum(dim=-1) / n_sc
            e_min = torch.where(sc_ok, e_s, 1e9).amin(dim=-1)
            e_min = torch.where(sc_ok.any(dim=-1), e_min, 0.0)
            e_max = torch.where(sc_ok, e_s, -1e9).amax(dim=-1)
            e_max = torch.where(sc_ok.any(dim=-1), e_max, 0.0)
            e_var = (torch.where(sc_ok, (e_s - e_mean[:, None]).square(), 0.0).sum(dim=-1) / n_sc).clamp(min=0.0)
            e_std = torch.sqrt(e_var + 1e-6)

            return torch.stack(
                [w_0, w_1, w_2c, w_2h, w_sub, w_unm, w_2c_excess, w_abs_err, w_unambig, e_min, e_mean, e_max, e_std],
                dim=-1,
            )

    def _head2_pre(
        self,
        qp: torch.Tensor,
        mz: torch.Tensor,
        w: torch.Tensor,
        peak_valid: torch.Tensor,
        scan_idx: torch.Tensor,
        ce: torch.Tensor,
        ann: torch.Tensor,
        mol_atoms: torch.Tensor,
        mol_atom_valid: torch.Tensor,
        mol_bond_adj: torch.Tensor,
        mol_is_hetero: torch.Tensor,
        mol_n_frags: torch.Tensor,
        cand_mol: torch.Tensor,
        cand_valid: torch.Tensor,
        frag_code: torch.Tensor,
        frag_stat: torch.Tensor,
        frag_atoms: torch.Tensor,
        phys_res_peak: torch.Tensor,
        u_atom_cand: torch.Tensor | None,
        cand_formula_id: torch.Tensor | None,
        pmz: torch.Tensor | None = None,
        mass_cal_peak: torch.Tensor | None = None,
        tta_h2_cache: dict | None = None,
        nl_static_feat: torch.Tensor | None = None,
    ):
        B_q, P = mz.shape
        C = cand_mol.shape[1]
        N_mol = mol_atoms.shape[0]
        A = frag_atoms.shape[-1]
        N_pair = B_q * C
        act_dt = torch.get_autocast_dtype(mz.device.type) if torch.is_autocast_enabled(mz.device.type) else qp.dtype
        cache_sig = (act_dt, B_q, C, P, A)

        pv_ref = tta_h2_cache.get("peak_valid_ref") if tta_h2_cache is not None else None
        can_reuse = (
            tta_h2_cache is not None
            and (not torch.is_grad_enabled())
            and pv_ref is not None
            and tta_h2_cache.get("sig") == cache_sig
            and ((peak_valid is pv_ref) or bool(torch.equal(peak_valid, pv_ref)))
        )

        if can_reuse:
            assert tta_h2_cache is not None
            qp_proj = self.q_in(qp).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
            p_valid_pair = tta_h2_cache["p_valid_pair"]
            a_valid = tta_h2_cache["a_valid"]
            b_adj = tta_h2_cache["b_adj"]
            frag_mask = tta_h2_cache["frag_mask"]
            a_init = tta_h2_cache["a_init"]
            cos_p = tta_h2_cache["cos_p"]
            sin_p = tta_h2_cache["sin_p"]
            cand_attn_mask = tta_h2_cache["cand_attn_mask"]
            si_pair = tta_h2_cache["si_pair"]
            ann_matched_p = tta_h2_cache["ann_matched_p"]
            fc_flat = tta_h2_cache["fc_flat"]
            fs_flat = tta_h2_cache["fs_flat"]
            n_frags_p = tta_h2_cache["n_frags_p"]
            n_atoms = tta_h2_cache["n_atoms"]
            bt_cached = tta_h2_cache["bt"]
            pv_f = p_valid_pair[..., None].to(qp_proj.dtype)
            x = (qp_proj + tta_h2_cache["x_static_pre"]) * pv_f
            comp_cached = tta_h2_cache.get("comp_flat")
            if comp_cached is not None:
                x = x + comp_cached
            w_pair = w.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            tta_h2_cache["_last_hit"] = True
        else:
            flat_cm = cand_mol.clamp(0, N_mol - 1).reshape(-1)
            a_raw = _gather_nd(mol_atoms, flat_cm)
            a_valid = mol_atom_valid[flat_cm]
            b_adj = mol_bond_adj[flat_cm]
            is_het = mol_is_hetero[flat_cm]
            n_frags_p = mol_n_frags[flat_cm]
            n_atoms = a_valid.float().sum(dim=-1)

            frag_mask = (frag_atoms.reshape(N_pair, P, A).bool() & a_valid[:, None, :]).to(a_raw.dtype)
            matched = frag_mask.sum(dim=-1, keepdim=True) > 0.5
            rest_mask = ((a_valid[:, None, :] & (~(frag_mask > 0.5))) & matched).to(a_raw.dtype)
            in_mean = torch.bmm(frag_mask, a_raw) / frag_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            out_mean = torch.bmm(rest_mask, a_raw) / rest_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

            fc_flat = frag_code.reshape(N_pair, P).long().clamp(0, N_FRAGMENT_CODES - 1)
            fs_flat = frag_stat.reshape(N_pair, P, N_FRAGMENT_STATS).float()

            if self.cfg.use_cleaved_bond and self.cleaved_in is not None:
                in_b, out_b, c_feat = self._cleaved_bond_features(
                    frag_mask, a_raw, a_valid, b_adj, is_het, n_atoms, fc_flat, fs_flat
                )
                frag_pool = self.frag_pool_proj(
                    torch.cat(
                        [
                            self.frag_pool_ln(in_mean),
                            self.frag_pool_ln(out_mean),
                            self.frag_pool_ln(in_b),
                            self.frag_pool_ln(out_b),
                        ],
                        dim=-1,
                    )
                )
                cleaved_emb = self.cleaved_in(c_feat.to(in_mean.dtype))
            else:
                frag_pool = self.frag_pool_proj(
                    torch.cat([self.frag_pool_ln(in_mean), self.frag_pool_ln(out_mean)], dim=-1)
                )
                cleaved_emb = None

            qp_proj = self.q_in(qp).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
            if ann.dim() == 3:
                ann_feat_q = annotation_features(ann)
                ann_proj = self.ann_in(ann_feat_q).unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
                ann_matched_p = (ann[..., A_MATCHED] > 0).unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            else:
                ann_flat = ann.reshape(N_pair, P, -1)
                ann_proj = self.ann_in(annotation_features(ann_flat))
                ann_matched_p = ann_flat[..., A_MATCHED] > 0

            if not torch.is_grad_enabled():
                f_code = F.embedding(fc_flat, self.frag_code_emb.weight.to(qp_proj.dtype))
            else:
                fc_oh = F.one_hot(fc_flat, N_FRAGMENT_CODES).to(qp_proj.dtype)
                f_code = fc_oh @ self.frag_code_emb.weight.to(qp_proj.dtype)
            f_stat = self.frag_stat_in(fs_flat.to(qp_proj.dtype))
            p_valid_pair = peak_valid.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            w_pair = w.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            si_pair = scan_idx.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)

            # Detached Head-1 physical residuals on each peak
            pr_flat = phys_res_peak.reshape(N_pair, P, 5).to(qp_proj.dtype)
            phys_emb = self.phys_res_in(pr_flat)

            x_static_pre = ann_proj + f_code + f_stat + frag_pool + phys_emb
            if self.mass_cal_peak_in is not None and mass_cal_peak is not None:
                x_static_pre = x_static_pre + self.mass_cal_peak_in(mass_cal_peak.reshape(N_pair, P, 2).to(qp_proj.dtype))
            if cleaved_emb is not None:
                x_static_pre = x_static_pre + cleaved_emb
            pv_f = p_valid_pair[..., None].to(qp_proj.dtype)
            x = (qp_proj + x_static_pre) * pv_f

            cos_q, sin_q = self.cross_rope.angles(mz)
            cos_p = cos_q.repeat_interleave(C, dim=0)
            sin_p = sin_q.repeat_interleave(C, dim=0)

            a_init = self.atom_in(a_raw)
            if u_atom_cand is not None:
                u_flat = u_atom_cand.reshape(N_pair, A, WL_RADII).to(a_init.dtype)
                a_init = a_init + self.wl_atom_in(u_flat)
            a_init = a_init * a_valid[..., None].to(x.dtype)

            formula_attention = self.cfg.use_comparative and self.cfg.comp_same_formula_only
            peers = (
                _formula_group_mask(cand_valid, cand_formula_id)
                if formula_attention or (self.peak_comp is not None and cand_formula_id is not None)
                else None
            )
            cand_attn_mask = _allow_self(peers) if formula_attention else None

            comp_flat = None
            if self.peak_comp is not None:
                valid = cand_valid[..., None] & p_valid_pair.view(B_q, C, P)
                lq_d = phys_res_peak[..., 0].float()  # detached log_p_det_peak!
                comp = self.peak_comp(
                    frag_code, frag_stat, valid, lq_d, peers if cand_formula_id is not None else None, x.dtype
                )
                comp_flat = comp.reshape_as(x).to(x.dtype)
                x = x + comp_flat

            bt_cached = (
                self.frag_tree_bias(frag_mask, n_atoms, mz, peak_valid, B_q, C).to(x.dtype)
                if self.frag_tree_bias is not None
                else None
            )

            if tta_h2_cache is not None and not torch.is_grad_enabled():
                tta_h2_cache.clear()
                tta_h2_cache["sig"] = cache_sig
                tta_h2_cache["peak_valid_ref"] = peak_valid
                tta_h2_cache["x_static_pre"] = x_static_pre
                tta_h2_cache["comp_flat"] = comp_flat
                tta_h2_cache["p_valid_pair"] = p_valid_pair
                tta_h2_cache["a_valid"] = a_valid
                tta_h2_cache["b_adj"] = b_adj
                tta_h2_cache["frag_mask"] = frag_mask
                tta_h2_cache["frag_mask_t"] = frag_mask.transpose(1, 2).contiguous()
                tta_h2_cache["a_init"] = a_init
                tta_h2_cache["cos_p"] = cos_p
                tta_h2_cache["sin_p"] = sin_p
                tta_h2_cache["cand_attn_mask"] = cand_attn_mask
                tta_h2_cache["si_pair"] = si_pair
                tta_h2_cache["ann_matched_p"] = ann_matched_p
                tta_h2_cache["fc_flat"] = fc_flat
                tta_h2_cache["fs_flat"] = fs_flat
                tta_h2_cache["n_frags_p"] = n_frags_p
                tta_h2_cache["n_atoms"] = n_atoms
                tta_h2_cache["bt"] = bt_cached
                # Cap per-layer bias caches at <= 512 MiB so wide chunks stay T4-safe (16 GiB VRAM).
                n_layers_h2 = len(self.cross_layers)
                elem_bytes = torch.empty((), dtype=act_dt).element_size()
                est_layer_cache_bytes = n_layers_h2 * N_pair * self.cfg.cross_heads * (2 * P * A + A * A) * elem_bytes
                tta_h2_cache["layer_caches"] = (
                    [{} for _ in self.cross_layers] if est_layer_cache_bytes <= 512 * 1024 * 1024 else None
                )
                if cand_attn_mask is not None:
                    mask_c = cand_attn_mask[:, None].repeat_interleave(P, dim=0)
                    tta_h2_cache["cand_attn_bias"] = (
                        torch.zeros(mask_c.shape, device=x.device, dtype=act_dt)
                        .masked_fill(~mask_c, _neg_mask(act_dt))
                        .contiguous()
                    )
                else:
                    tta_h2_cache["cand_attn_bias"] = None
                tta_h2_cache["_last_hit"] = True

        eye_p = torch.eye(P, device=x.device, dtype=torch.bool)[None, None, :, :]
        neg_p = _neg_mask(x.dtype)
        bnl = (
            self.cross_nl_bias(mz, pmz, w, peak_valid, static_feat=nl_static_feat).to(x.dtype)
            if self.cross_nl_bias is not None
            else None
        )
        if self.mist_bias is not None:
            if ann.dim() == 3:
                bm = self.mist_bias(ann, w, ce, peak_valid).to(x.dtype)
                if bnl is not None:
                    bm = bm + bnl
                bm = bm.clamp(min=neg_p)
                bm = bm.masked_fill(~(peak_valid[:, None, None, :] | eye_p), neg_p)
                pair_bias = bm.unsqueeze(1).expand(B_q, C, -1, P, P).reshape(N_pair, -1, P, P).contiguous()
            else:
                ce_p = ce.unsqueeze(1).expand(B_q, C, P, -1).reshape(N_pair, P, -1)
                bm = self.mist_bias(ann.reshape(N_pair, P, -1), w_pair, ce_p, p_valid_pair).to(x.dtype)
                if bnl is not None:
                    bm = bm + bnl.unsqueeze(1).expand(B_q, C, -1, P, P).reshape(N_pair, -1, P, P)
                bm = bm.clamp(min=neg_p)
                pair_bias = bm.masked_fill(~(p_valid_pair[:, None, None, :] | eye_p), neg_p).contiguous()
        else:
            pair_bias = bnl if bnl is not None else torch.zeros((B_q, self.cfg.cross_heads, P, P), dtype=x.dtype, device=x.device)
            pair_bias = pair_bias.masked_fill(~(peak_valid[:, None, None, :] | eye_p), neg_p)
            pair_bias = pair_bias.unsqueeze(1).expand(B_q, C, -1, P, P).reshape(N_pair, -1, P, P).contiguous()
        if bt_cached is not None:
            pair_bias = (pair_bias + bt_cached).clamp(min=neg_p)
            pair_bias = pair_bias.masked_fill(~(p_valid_pair[:, None, None, :] | eye_p), neg_p).contiguous()

        return (
            x, a_init, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, cos_p, sin_p,
            cand_attn_mask, w_pair, si_pair, ann_matched_p, fc_flat, fs_flat, n_frags_p, n_atoms,
        )

    def _pool_peaks(self, x: torch.Tensor, p_valid_pair: torch.Tensor) -> torch.Tensor:
        """Pool peak states `(N_pair, P, d)` -> `(N_pair, d)` via 4-slot Peak PMA or 4-head peak_pool."""
        N_pair = p_valid_pair.shape[0]
        x_ln = self.peak_ln(x)
        if self.cfg.use_attn_pooling and self.peak_pma_q is not None and self.peak_pma_cross is not None:
            q_slots = self.peak_pma_q.to(x_ln.dtype).expand(N_pair, -1, -1)
            slots = self.peak_pma_cross(q_slots, x_ln, p_valid_pair)  # (N_pair, 4, d)
            H_s = self.cfg.cross_heads
            hd_s = slots.shape[-1] // H_s
            q_s, k_s, v_s = (
                self.peak_pma_sa_qkv(self.peak_pma_sa_ln(slots))
                .view(N_pair, 4, 3, H_s, hd_s)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            q_s, k_s = F.rms_norm(q_s, (hd_s,)).to(v_s.dtype), F.rms_norm(k_s, (hd_s,)).to(v_s.dtype)
            sa_s = F.scaled_dot_product_attention(q_s, k_s, v_s).transpose(1, 2).reshape(N_pair, 4, -1)
            slots = slots + self.peak_pma_sa_out(sa_s)
            return self.peak_out(slots.reshape(N_pair, -1))
        att = self.peak_pool(x_ln).float().masked_fill(~p_valid_pair[..., None], -1e9)
        pw = F.softmax(att, dim=1).to(x_ln.dtype)
        return self.peak_out(torch.einsum("nph,npd->nhd", pw, x_ln).reshape(N_pair, -1))

    def _head2_post(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        a_init: torch.Tensor,
        p_valid_pair: torch.Tensor,
        a_valid: torch.Tensor,
        n_atoms: torch.Tensor,
        w_pair: torch.Tensor,
        pmz: torch.Tensor,
        si_pair: torch.Tensor,
        n_scans_cap: int,
        ann_matched_p: torch.Tensor,
        fc_flat: torch.Tensor,
        fs_flat: torch.Tensor,
        n_frags_p: torch.Tensor,
        phys_bag_summary: torch.Tensor,
        B_q: int,
        C: int,
        mass_cal_bag: torch.Tensor | None = None,
        bilat_bag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N_pair, P = p_valid_pair.shape
        h_peak = self._pool_peaks(x, p_valid_pair)
        if self.cfg.use_attn_pooling and self.peak_pma_q is not None and self.peak_pma_cross is not None:
            # 4-head attention pooling over atom_delta = a - a_init
            delta_a = (a - a_init) * a_valid[..., None].to(a.dtype)
            da_ln = self.atom_delta_ln(delta_a)
            att_a = self.atom_delta_pool(da_ln).float().masked_fill(~a_valid[..., None], -1e9)
            any_a = a_valid.any(dim=1, keepdim=True)
            att_a = att_a.masked_fill(~any_a[..., None], 0.0)
            aw = F.softmax(att_a, dim=1).to(da_ln.dtype) * a_valid[..., None].to(da_ln.dtype)
            h_atom_delta = torch.einsum("nah,nad->nhd", aw, da_ln).reshape(N_pair, -1)
            h_flat = h_peak + self.atom_delta_proj(h_atom_delta)
        else:
            h_atom_delta = ((a - a_init) * a_valid[..., None].to(a.dtype)).sum(dim=1) / n_atoms.clamp(min=1.0)[:, None].to(a.dtype)
            h_flat = h_peak + self.atom_delta_proj(h_atom_delta)

        if self.cfg.use_intensity_budget and self.budget_proj is not None:
            pmz_pair = pmz.unsqueeze(1).expand(B_q, C, P).reshape(N_pair, P)
            b_feat = self._intensity_budget_features(
                w_pair, pmz_pair, p_valid_pair, si_pair, n_scans_cap, ann_matched_p, fc_flat, fs_flat, n_frags_p
            )
            b_feat = torch.cat([b_feat, phys_bag_summary.reshape(N_pair, 3).float()], dim=-1)
            h_flat = h_flat + self.budget_proj(b_feat.to(h_flat.dtype))
        if self.mass_cal_bag_in is not None and mass_cal_bag is not None:
            h_flat = h_flat + self.mass_cal_bag_in(mass_cal_bag.reshape(N_pair, 3).to(h_flat.dtype))
        if self.bilat_bag_in is not None and bilat_bag is not None:
            h_flat = h_flat + self.bilat_bag_in(bilat_bag.reshape(N_pair, N_BILAT_UNMATCHED_FEATURES).to(h_flat.dtype))
        return h_flat.view(B_q, C, -1)

    def _apply_in_context_library(
        self,
        x: torch.Tensor,  # (B_q * C, P, d)
        pair_bias: torch.Tensor,  # (B_q * C, H, P, P)
        p_valid_pair: torch.Tensor,  # (B_q * C, P)
        peak_valid: torch.Tensor,  # (B_q, P)
        cand_valid: torch.Tensor,  # (B_q, C)
        lib_peak: torch.Tensor,  # (B_q, P, R_peak, 7)
        lib_peak_valid: torch.Tensor,  # (B_q, P, R_peak)
        lib_direct: torch.Tensor,  # (B_q, P, R_peak)
        lib_donor: torch.Tensor,  # (B_q, R, 6)
        lib_pair: torch.Tensor,  # (B_q, C, R, 17)
        lib_same_key: torch.Tensor,  # (B_q, C, R)
        lib_donor_valid: torch.Tensor | None,  # (B_q, R) | None
        lib_same_metric_key: torch.Tensor | None,  # (B_q, C, R) | None
        B_q: int,
        C: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Peak-level In-Context Library cross-attention + Rank-4 Co-Variation pair bias.

        Fully torch.compile-friendly (zero .item(), zero host-GPU syncs):
          - Independent bag-level conditioning dropout (p=in_ctx_drop_prob) on analog_ok and exact_ok.
          - Strict same_metric_key masking on the analog branch (`analog_ok &= ~same_metric_key`).
          - Exact NoRAG parity when donor_valid=False or step-0 zero-init.
        """
        assert self.in_ctx_fusion is not None and self.in_ctx_cov_proj is not None
        P = peak_valid.shape[1]
        r_peak = lib_peak.shape[2]
        if r_peak == 0:
            return x, pair_bias
        dev = x.device

        measured = lib_peak_valid.bool() & peak_valid[:, :, None]  # (B_q, P, R_peak)
        if lib_donor_valid is not None:
            measured = measured & lib_donor_valid[:, None, :r_peak].bool()
        donor_valid_p = measured.any(dim=1)  # (B_q, R_peak)
        pair_valid = cand_valid[:, :, None] & donor_valid_p[:, None, :]  # (B_q, C, R_peak)

        if self.training and self.cfg.in_ctx_drop_prob > 0.0:
            p_drop = float(self.cfg.in_ctx_drop_prob)
            keep_analog = torch.rand((B_q, 1, 1), device=dev) >= p_drop
            keep_exact = torch.rand((B_q, 1, 1), device=dev) >= p_drop
        else:
            keep_analog = torch.ones((B_q, 1, 1), dtype=torch.bool, device=dev)
            keep_exact = keep_analog

        same_key_p = lib_same_key[:, :, :r_peak].bool() & pair_valid
        analog_ok = pair_valid & (~same_key_p) & keep_analog
        if lib_same_metric_key is not None:
            analog_ok = analog_ok & (~lib_same_metric_key[:, :, :r_peak].bool())
        exact_ok = same_key_p & keep_exact

        ev = LibraryEvidence(
            peak=lib_peak,
            peak_valid=measured,
            direct=lib_direct.bool(),
            donor=lib_donor,
            pair=lib_pair,
            same_key=lib_same_key.bool(),
            donor_valid=lib_donor_valid,
            same_metric_key=lib_same_metric_key,
        )
        dx = self.in_ctx_fusion(
            x.view(B_q, C, P, -1),
            ev,
            peak_valid,
            cand_valid,
            analog_ok=analog_ok,
            exact_ok=exact_ok,
        )
        x = (x + dx.reshape_as(x)) * p_valid_pair[..., None].to(x.dtype)

        # Rank-4 Co-Variation Pair Bias (O(B_q), <0.01 ms): C_dir, C_shf, C_cross
        cov_mask = measured & keep_analog  # (B_q, P, R_peak)
        peak_cov = lib_peak.float().masked_fill(~cov_mask[..., None], 0.0)
        s_dir = peak_cov[..., 1]  # (B_q, P, R_peak)
        s_shf = peak_cov[..., 3]  # (B_q, P, R_peak)
        r_scale = 1.0 / float(max(1, r_peak))
        c_dir = torch.bmm(s_dir, s_dir.transpose(1, 2)) * r_scale
        c_shf = torch.bmm(s_shf, s_shf.transpose(1, 2)) * r_scale
        c_cross = torch.bmm(s_dir, s_shf.transpose(1, 2)) * r_scale
        cov_feat = torch.stack((c_dir, c_shf, c_cross), dim=-1)  # (B_q, P, P, 3)
        cov_bias = (
            self.in_ctx_cov_proj(cov_feat.to(self.in_ctx_cov_proj.weight.dtype))
            .permute(0, 3, 1, 2)
            .to(pair_bias.dtype)
        )  # (B_q, H, P, P)
        pp_valid = peak_valid[:, None, :, None] & peak_valid[:, None, None, :]
        cov_bias = cov_bias.masked_fill(~pp_valid, 0.0)
        neg_p = _neg_mask(pair_bias.dtype)
        pair_bias = (pair_bias.view(B_q, C, -1, P, P) + cov_bias[:, None]).clamp(min=neg_p).reshape(B_q * C, -1, P, P)
        return x, pair_bias

    def run_head2_cross(
        self,
        qp: torch.Tensor,  # (B_q, P, d_spec)
        mz: torch.Tensor,
        pmz: torch.Tensor,
        w: torch.Tensor,
        peak_valid: torch.Tensor,
        scan_idx: torch.Tensor,
        ce: torch.Tensor,
        ann: torch.Tensor,
        n_scans_cap: int,
        mol_atoms: torch.Tensor,  # (N_mol, A, d_mol)
        mol_atom_valid: torch.Tensor,
        mol_bond_adj: torch.Tensor,
        mol_is_hetero: torch.Tensor,
        mol_n_frags: torch.Tensor,
        cand_mol: torch.Tensor,  # (B_q, C)
        cand_valid: torch.Tensor,  # (B_q, C)
        frag_code: torch.Tensor,  # (B_q, C, P)
        frag_stat: torch.Tensor,  # (B_q, C, P, 3)
        frag_atoms: torch.Tensor,  # (B_q, C, P, A)
        phys_res_peak: torch.Tensor,  # (B_q, C, P, 5) DETACHED Head-1 (log_p_det, gain, resp, supported, dmz_ppm)
        phys_bag_summary: torch.Tensor,  # (B_q, C, 3) DETACHED Head-1 (ll_fwd_diff, explained, unmatched)
        u_atom_cand: torch.Tensor | None = None,  # (B_q, C, A, 4) zero-RDKit WL uniqueness
        cand_formula_id: torch.Tensor | None = None,
        library: LibraryEvidence | None = None,
        adduct: torch.Tensor | None = None,
        polarity: torch.Tensor | None = None,
        mass_cal_peak: torch.Tensor | None = None,
        mass_cal_bag: torch.Tensor | None = None,
        bilat_bag: torch.Tensor | None = None,
        checkpoint_layers: bool = False,
        return_recycle_ctx: bool = False,
        tta_h2_cache: dict | None = None,
        nl_static_feat: torch.Tensor | None = None,
    ) -> tuple:
        """Head 2: TreeCrossAxialLayer + PeakCompHead + FormulaCandComparativeBlock + Flash v3 RAG."""
        B_q = mz.shape[0]
        C = cand_mol.shape[1]

        # Strict detach firewall on Head-1 physical residuals entering Head 2!
        phys_res_peak = phys_res_peak.detach()
        phys_bag_summary = phys_bag_summary.detach()
        if mass_cal_peak is not None:
            mass_cal_peak = mass_cal_peak.detach()
        if mass_cal_bag is not None:
            mass_cal_bag = mass_cal_bag.detach()
        if bilat_bag is not None:
            bilat_bag = bilat_bag.detach()

        (
            x, a_init, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, cos_p, sin_p,
            cand_attn_mask, w_pair, si_pair, ann_matched_p, fc_flat, fs_flat, n_frags_p, n_atoms,
        ) = self._head2_pre(
            qp, mz, w, peak_valid, scan_idx, ce, ann,
            mol_atoms, mol_atom_valid, mol_bond_adj, mol_is_hetero, mol_n_frags,
            cand_mol, cand_valid, frag_code, frag_stat, frag_atoms,
            phys_res_peak, u_atom_cand, cand_formula_id, pmz=pmz, mass_cal_peak=mass_cal_peak,
            tta_h2_cache=tta_h2_cache, nl_static_feat=nl_static_feat,
        )
        gf_ll_bag: torch.Tensor | None = None
        self._last_gf_ll_bag = None
        if self.grammar_free_nl is not None:
            dx_gf, gf_ll_bag = self.grammar_free_nl(
                qp=qp,
                mz=mz,
                pmz=pmz,
                w=w,
                peak_valid=peak_valid,
                adduct=adduct if adduct is not None else torch.zeros_like(scan_idx),
                polarity=polarity if polarity is not None else torch.zeros_like(scan_idx),
                ce=ce,
                mol_atoms=mol_atoms,
                mol_atom_valid=mol_atom_valid,
                cand_mol=cand_mol,
                cand_valid=cand_valid,
                out_dtype=x.dtype,
                supported_mask=phys_res_peak[..., 3],
            )
            x = x + dx_gf
        if self.in_ctx_fusion is not None and library is not None:
            x, pair_bias = self._apply_in_context_library(
                x,
                pair_bias,
                p_valid_pair,
                peak_valid,
                cand_valid,
                library.peak,
                library.peak_valid,
                library.direct,
                library.donor,
                library.pair,
                library.same_key,
                library.donor_valid,
                library.same_metric_key,
                B_q,
                C,
            )
        a = a_init
        use_lcache = (
            tta_h2_cache is not None
            and (not torch.is_grad_enabled())
            and bool(tta_h2_cache.get("_last_hit", False))
        )
        frag_mask_t = (
            tta_h2_cache["frag_mask_t"]
            if use_lcache
            else frag_mask.transpose(1, 2).contiguous()
        )
        layer_caches = tta_h2_cache.get("layer_caches") if use_lcache else None
        cand_attn_bias_c = tta_h2_cache.get("cand_attn_bias") if use_lcache else None

        for li, layer in enumerate(self.cross_layers):
            if checkpoint_layers and self.training and torch.is_grad_enabled():
                def _run_layer(_x, _a, _pv, _av, _ba, _fm, _fmt, _pb, _c, _s, _cv, _lay=layer):
                    return _lay(
                        _x, _a, _pv, _av, _ba, _fm, _pb, self.cross_rope, _c, _s, B_q, C, _cv, cand_attn_mask,
                        pair_bias_preclamped=True,
                        frag_mask_t=_fmt,
                    )

                x, a = grad_checkpoint(
                    _run_layer,
                    x, a, p_valid_pair, a_valid, b_adj, frag_mask, frag_mask_t, pair_bias, cos_p, sin_p, cand_valid,
                    use_reentrant=False,
                )
            else:
                x, a = layer(
                    x, a, p_valid_pair, a_valid, b_adj, frag_mask, pair_bias, self.cross_rope,
                    cos_p, sin_p, B_q, C, cand_valid, cand_attn_mask, pair_bias_preclamped=True,
                    frag_mask_t=frag_mask_t,
                    layer_cache=(layer_caches[li] if layer_caches is not None else None),
                    cand_attn_bias=cand_attn_bias_c,
                )

        h_base = self._head2_post(
            x, a, a_init, p_valid_pair, a_valid, n_atoms,
            w_pair, pmz, si_pair, n_scans_cap, ann_matched_p, fc_flat, fs_flat, n_frags_p,
            phys_bag_summary, B_q, C, mass_cal_bag=mass_cal_bag, bilat_bag=bilat_bag,
        )
        if self.atom_peak is not None:
            delta_ap = self.atom_peak(
                mol_atoms=mol_atoms,
                mol_atom_valid=mol_atom_valid,
                qp=qp,
                w=w,
                peak_valid=peak_valid,
                cand_mol=cand_mol,
                cand_valid=cand_valid,
            )
            h_base = h_base + delta_ap.to(h_base.dtype)
        self._last_peak_xattn_duel: torch.Tensor | None = None
        if self.peak_atom_xattn is not None:
            delta_h_px, delta_z_px = self.peak_atom_xattn(
                mol_atoms=mol_atoms,
                mol_atom_valid=mol_atom_valid,
                qp=qp,
                peak_mz=mz,
                precursor_mz=pmz,
                w=w,
                peak_valid=peak_valid,
                resp_p=phys_res_peak[..., 2],
                supp_p=phys_res_peak[..., 3],
                cand_mol=cand_mol,
                cand_valid=cand_valid,
            )
            h_base = h_base + delta_h_px.to(h_base.dtype)
            self._last_peak_xattn_duel = delta_z_px
        h = h_base
        lib_out: LibraryReadoutOut | None = None
        if self.lib_readout is not None and library is not None:
            lib_out = self.lib_readout.forward_detailed(
                library, peak_valid, cand_valid, cand_valid, w, cand_formula_id=cand_formula_id
            )
            h = h + lib_out.pooled.to(h.dtype)
        if self.post_cand is not None:
            if cand_attn_mask is None:
                cand_attn_mask = _allow_self(_formula_group_mask(cand_valid, cand_formula_id))
            h = self.post_cand(h, cand_valid, cand_attn_mask)

        with torch.autocast(x.device.type, enabled=False):
            r_cross = self.cross_score_head(self.cross_final_ln(h.float())).squeeze(-1)
            if lib_out is not None and lib_out.r_lib is not None:
                r_cross = r_cross + lib_out.r_lib.float()
            if gf_ll_bag is not None:
                r_cross = r_cross + gf_ll_bag
                self._last_gf_ll_bag = gf_ll_bag
            r_cross = torch.where(cand_valid, r_cross, torch.zeros_like(r_cross))
        if return_recycle_ctx:
            rec_ctx = {
                "x_last": x,
                "a_last": a,
                "p_valid_pair": p_valid_pair,
                "a_valid": a_valid,
                "b_adj": b_adj,
                "frag_mask": frag_mask,
                "pair_bias": pair_bias,
                "cos_p": cos_p,
                "sin_p": sin_p,
                "cand_attn_mask": cand_attn_mask,
            }
            return h, r_cross, lib_out, h_base, rec_ctx
        return h, r_cross, lib_out, h_base

    def run_recycle(
        self,
        *,
        rec_ctx: dict[str, torch.Tensor | None],
        h_cand_0: torch.Tensor,  # (B_q, C, d_cross)
        r_cross_0: torch.Tensor,  # (B_q, C)
        ll_fwd: torch.Tensor,  # (B_q, C)
        ll_ion: torch.Tensor,  # (B_q, C)
        w_in: torch.Tensor,  # (B_q, P)
        pv_in: torch.Tensor,  # (B_q, P)
        resp_p: torch.Tensor,  # (B_q, C, P) detached float32 (0 where unmatched/pad)
        gain_p: torch.Tensor,  # (B_q, C, P) detached float32 (0 where unmatched/pad)
        lpd_p: torch.Tensor,  # (B_q, C, P) detached float32 (0 where unmatched/pad)
        cand_valid: torch.Tensor,  # (B_q, C)
        cand_formula_id: torch.Tensor | None,
        checkpoint_layers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-Step Analysis-by-Synthesis Recycling (SpecUni v8-recycle).

        Computes the detached Pass-0 posterior & consensus peak explanation, feeds the 6-dim
        unexplained/rival residual into one comparative `TreeCrossAxialLayer` (with strict
        stop-grad on Pass-0 states), and returns `(h_rec, r_rec)`. At eval time when
        `C > recycle_eval_k > 0`, runs only on the top-`recycle_eval_k` finalists by `score_0`.
        """
        assert self.recycle_in is not None and self.recycle_layer is not None
        assert self.recycle_ln is not None and self.recycle_head is not None
        B_q, C, P = resp_p.shape
        N_pair = B_q * C
        dev = h_cand_0.device

        # 1. Detached Pass-0 posterior & consensus peak explanation in FP32
        with torch.autocast(dev.type, enabled=False):
            score_0 = (self.beta_fwd * ll_fwd + self.beta_ion * ll_ion + r_cross_0).detach().float()
            temp = max(float(self.cfg.recycle_temp), 1e-4)
            p_0 = F.softmax(score_0.masked_fill(~cand_valid, -1e9) / temp, dim=-1)
            p_0 = torch.where(cand_valid, p_0, torch.zeros_like(p_0))

            resp_cons = (p_0[:, :, None] * resp_p).sum(dim=1)  # (B_q, P)
            gain_cons = (p_0[:, :, None] * gain_p).sum(dim=1)  # (B_q, P)
            lpd_cons = (p_0[:, :, None] * lpd_p).sum(dim=1)  # (B_q, P)

            unexpl_res = (w_in.float()[:, None, :] * (1.0 - resp_cons[:, None, :])).expand(B_q, C, P)
            rival_gain = (gain_p - gain_cons[:, None, :]).asinh()
            rival_resp = resp_p - resp_cons[:, None, :]
            rival_lpd = ((lpd_p - lpd_cons[:, None, :]) / 5.0).clamp(-2.0, 2.0)
            p0_cand = p_0[:, :, None].expand(B_q, C, P)
            ent = -(p_0 * p_0.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(C, 2))
            p0_ent = ent[:, None, None].expand(B_q, C, P)

            pair_mask = (pv_in[:, None, :] & cand_valid[:, :, None])[..., None].float()
            R_rec = torch.stack([unexpl_res, rival_gain, rival_resp, rival_lpd, p0_cand, p0_ent], dim=-1) * pair_mask

        x_last = rec_ctx["x_last"].detach()
        a_last = rec_ctx["a_last"].detach()
        p_valid_pair = rec_ctx["p_valid_pair"]
        a_valid = rec_ctx["a_valid"]
        b_adj = rec_ctx["b_adj"]
        frag_mask = rec_ctx["frag_mask"]
        pair_bias = rec_ctx["pair_bias"].detach()
        cos_p = rec_ctx["cos_p"]
        sin_p = rec_ctx["sin_p"]
        cand_attn_mask = rec_ctx["cand_attn_mask"]

        # 2. Optional Top-K_rec eval slicing (runs only on top finalists when not training)
        k_eval = int(self.cfg.recycle_eval_k)
        use_slice = (not self.training) and (k_eval > 0) and (k_eval < C)
        if use_slice:
            top_idx = torch.topk(score_0.masked_fill(~cand_valid, -1e9), k=k_eval, dim=1).indices  # (B_q, K_rec)
            flat_idx = (torch.arange(B_q, device=dev)[:, None] * C + top_idx).reshape(-1)
            x_sub = x_last[flat_idx]
            a_sub = a_last[flat_idx]
            R_sub = R_rec.reshape(N_pair, P, 6)[flat_idx]
            pv_sub = p_valid_pair[flat_idx]
            av_sub = a_valid[flat_idx]
            ba_sub = b_adj[flat_idx]
            fm_sub = frag_mask[flat_idx]
            pb_sub = pair_bias[flat_idx]
            cos_sub = cos_p[flat_idx]
            sin_sub = sin_p[flat_idx]
            cv_sub = cand_valid.gather(1, top_idx)
            cfid_sub = cand_formula_id.gather(1, top_idx) if cand_formula_id is not None else None
            cam_sub = (
                _allow_self(_formula_group_mask(cv_sub, cfid_sub))
                if (self.cfg.use_comparative and self.cfg.comp_same_formula_only)
                else None
            )
            C_run = k_eval
        else:
            top_idx = None
            x_sub = x_last
            a_sub = a_last
            R_sub = R_rec.reshape(N_pair, P, 6)
            pv_sub = p_valid_pair
            av_sub = a_valid
            ba_sub = b_adj
            fm_sub = frag_mask
            pb_sub = pair_bias
            cos_sub = cos_p
            sin_sub = sin_p
            cv_sub = cand_valid
            cam_sub = cand_attn_mask
            C_run = C

        # 3. 1-Layer Recycled Refinement
        x_rec = x_sub + self.recycle_in(R_sub.to(x_sub.dtype))
        x_rec = x_rec * pv_sub[..., None].to(x_rec.dtype)

        if checkpoint_layers and self.training and torch.is_grad_enabled():
            def _run_rec(_x, _a, _pv, _av, _ba, _fm, _pb, _c, _s, _cv):
                return self.recycle_layer(
                    _x, _a, _pv, _av, _ba, _fm, _pb, self.cross_rope, _c, _s, B_q, C_run, _cv, cam_sub,
                    pair_bias_preclamped=True,
                )

            x_rec_out, _ = grad_checkpoint(
                _run_rec,
                x_rec, a_sub, pv_sub, av_sub, ba_sub, fm_sub, pb_sub, cos_sub, sin_sub, cv_sub,
                use_reentrant=False,
            )
        else:
            x_rec_out, _ = self.recycle_layer(
                x_rec, a_sub, pv_sub, av_sub, ba_sub, fm_sub, pb_sub, self.cross_rope,
                cos_sub, sin_sub, B_q, C_run, cv_sub, cam_sub, pair_bias_preclamped=True,
            )

        h_rec_sub = self._pool_peaks(x_rec_out, pv_sub).view(B_q, C_run, -1)
        h_rec_sub = h_rec_sub * cv_sub[..., None].to(h_rec_sub.dtype)

        with torch.autocast(dev.type, enabled=False):
            r_rec_sub = self.recycle_head(self.recycle_ln(h_rec_sub.float())).squeeze(-1)
            r_rec_sub = torch.where(cv_sub, r_rec_sub, torch.zeros_like(r_rec_sub))

        if use_slice and top_idx is not None:
            h_rec = torch.zeros_like(h_cand_0)
            h_rec.scatter_(1, top_idx[..., None].expand(-1, -1, h_cand_0.shape[-1]), h_rec_sub.to(h_cand_0.dtype))
            r_rec = torch.zeros_like(r_cross_0)
            r_rec.scatter_(1, top_idx, r_rec_sub.to(r_cross_0.dtype))
            return h_rec, r_rec

        return h_rec_sub.to(h_cand_0.dtype), r_rec_sub.to(r_cross_0.dtype)

    @staticmethod
    def _max_valid_lib_sim(library: LibraryEvidence | None, cand_valid: torch.Tensor) -> torch.Tensor | None:
        """Return masked per-query max library similarity `(B_q,)` without leaking padded/quarantined donor slots."""
        if library is None:
            return None
        max_lib_sim = None
        if hasattr(library, "donor") and library.donor is not None and library.donor.shape[1] > 0:
            sim = library.donor[..., 0].float()
            d_valid = getattr(library, "donor_valid", None)
            if d_valid is None and getattr(library, "peak_valid", None) is not None:
                pv = library.peak_valid
                if pv.ndim == 3 and pv.shape[2] == sim.shape[1]:
                    d_valid = pv.any(dim=1)
            if d_valid is not None:
                sim = torch.where(d_valid.bool() & torch.isfinite(sim), sim, torch.zeros_like(sim))
            else:
                sim = torch.where(torch.isfinite(sim), sim, torch.zeros_like(sim))
            max_lib_sim = sim.amax(dim=1)
        if getattr(library, "c1_feat", None) is not None:
            c1_raw = library.c1_feat[..., 1].float()
            c1_p = torch.where(cand_valid & torch.isfinite(c1_raw), c1_raw, torch.zeros_like(c1_raw)).amax(dim=1)
            max_lib_sim = c1_p if max_lib_sim is None else torch.maximum(max_lib_sim, c1_p)
        return max_lib_sim

    def forward_rag_from_base(
        self,
        *,
        h_base: torch.Tensor,  # (B_q, C, d_cross)
        qp: torch.Tensor,  # (B_q, P, d_spec)
        w: torch.Tensor,  # (B_q, P)
        peak_valid: torch.Tensor,  # (B_q, P)
        cand_valid: torch.Tensor,  # (B_q, C)
        cand_formula_id: torch.Tensor | None,
        ll_fwd: torch.Tensor,  # (B_q, C)
        ll_ion: torch.Tensor,  # (B_q, C)
        s_duel: torch.Tensor,  # (B_q, C)
        explained_bag: torch.Tensor,  # (B_q, C)
        unmatched_bag: torch.Tensor,  # (B_q, C)
        bag_spec_gate: torch.Tensor,  # (B_q,)
        library: LibraryEvidence | None,
        r_rec: torch.Tensor | None = None,  # (B_q, C) cached recycled delta when use_recycle=True
        r_gf: torch.Tensor | None = None,  # (B_q, C) cached Grammar-Free NL residual when use_grammar_free_nl=True
        s_bilat: torch.Tensor | None = None,  # (B_q, C) cached bilateral unexplained-peak score when use_bilat_unmatched=True
        score_0: torch.Tensor | None = None,  # (B_q, C) detached norag score for C1 readout & FormulaDonorDiffRefiner
        score_0_c1: torch.Tensor | None = None,  # (B_q, C) optional OOS-noised score_0 strictly for C1 calibration
        regime_id: torch.Tensor | None = None,  # (B_q,) optional 4-regime index for beta_regime
    ) -> SpecUniOut:
        """Fast frozen-trunk Stage-2b / RAG readout directly from cached `h_base` + Head 1/3 outputs."""
        cand_attn_mask = _allow_self(_formula_group_mask(cand_valid, cand_formula_id)) if self.post_cand is not None else None
        need_s0 = bool(
            self.lib_readout is not None
            and library is not None
            and (self.lib_readout.use_c1_readout or self.regio_refiner is not None)
        )
        if need_s0 and score_0 is None:
            with torch.no_grad(), torch.autocast(h_base.device.type, enabled=False):
                h_nr = self.post_cand(h_base.float(), cand_valid, cand_attn_mask) if self.post_cand is not None else h_base.float()
                rc_nr = self.cross_score_head(self.cross_final_ln(h_nr.float())).squeeze(-1)
                if r_rec is not None:
                    rc_nr = rc_nr + r_rec.float()
                if r_gf is not None:
                    rc_nr = rc_nr + r_gf.float()
                rc_nr = torch.where(cand_valid, rc_nr, torch.zeros_like(rc_nr))
                score_0 = self.combine_scores(
                    ll_fwd, ll_ion, rc_nr, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id
                )
        specuni_ctx = None
        if self.lib_readout is not None and library is not None and self.lib_readout.use_c1_readout:
            s0_for_c1 = score_0 if score_0_c1 is None else score_0_c1
            assert s0_for_c1 is not None
            specuni_ctx = (s0_for_c1.detach(), explained_bag.detach(), bag_spec_gate.detach())

        h = h_base
        lib_out: LibraryReadoutOut | None = None
        with torch.autocast(h_base.device.type, enabled=False):
            h_f = h.float()
            if self.lib_readout is not None and library is not None:
                lib_out = self.lib_readout.forward_detailed(
                    library, peak_valid, cand_valid, cand_valid, w.float(),
                    cand_formula_id=cand_formula_id, specuni_ctx=specuni_ctx,
                )
                h_f = h_f + lib_out.pooled.float()
            if self.post_cand is not None:
                h_f = self.post_cand(h_f, cand_valid, cand_attn_mask)
            h = h_f
            r_cross = self.cross_score_head(self.cross_final_ln(h.float())).squeeze(-1)
            if lib_out is not None and lib_out.r_lib is not None:
                r_cross = r_cross + lib_out.r_lib.float()
            r_regio: torch.Tensor | None = None
            if (
                self.regio_refiner is not None
                and library is not None
                and lib_out is not None
                and score_0 is not None
            ):
                r_regio = self.regio_refiner(
                    h_base.float(),
                    score_0,
                    lib_out,
                    library,
                    peak_valid,
                    cand_valid,
                    cand_formula_id,
                )
                r_cross = r_cross + r_regio
            if r_rec is not None:
                r_cross = r_cross + r_rec.float()
            if r_gf is not None:
                r_cross = r_cross + r_gf.float()
            r_cross = torch.where(cand_valid, r_cross, torch.zeros_like(r_cross))
            score = self.combine_scores(ll_fwd, ll_ion, r_cross, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id)
            score_fwd_detached = self.combine_scores(
                ll_fwd.detach(), ll_ion, r_cross, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id
            )
            max_lib_sim = self._max_valid_lib_sim(library, cand_valid)
            z_absent, p_absent = self.run_head4_absent(
                qp, peak_valid, score, cand_valid, explained_bag, unmatched_bag, bag_spec_gate, max_lib_sim=max_lib_sim
            )
        B_q, C = cand_valid.shape
        return SpecUniOut(
            score=score,
            ll_fwd=ll_fwd,
            ll_ion=ll_ion,
            r_cross=r_cross,
            s_duel=s_duel,
            A_neural=torch.zeros((B_q, C, C), dtype=torch.float32, device=h.device),
            bag_spec_gate=bag_spec_gate,
            z_absent=z_absent,
            p_absent=p_absent,
            h_cand=h,
            explained_bag=explained_bag,
            unmatched_bag=unmatched_bag,
            lib_out=lib_out,
            h_base=h_base,
            s_bilat=s_bilat,
            r_regio=r_regio,
            score_fwd_detached=score_fwd_detached,
        )

    def run_head4_absent(
        self,
        qp: torch.Tensor,  # (B_q, P, d_spec)
        peak_valid: torch.Tensor,  # (B_q, P)
        score: torch.Tensor,  # (B_q, C)
        cand_valid: torch.Tensor,  # (B_q, C)
        explained_bag: torch.Tensor,  # (B_q, C)
        unmatched_bag: torch.Tensor,  # (B_q, C)
        bag_spec_gate: torch.Tensor,  # (B_q,)
        max_lib_sim: torch.Tensor | None = None,  # (B_q,)
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Head 4: Calibrated null-candidate logit `z_absent` and `p_absent = sigmoid(z_absent - lse_cand)`."""
        if self.absent_q_att is None or self.absent_q_proj is None or self.absent_mlp is None:
            return None, None
        dev = qp.device
        with torch.autocast(dev.type, enabled=False):
            qp_f = qp.float()
            att_l = self.absent_q_att(qp.to(self.absent_q_att.weight.dtype)).squeeze(-1).float()
            att_l = att_l.masked_fill(~peak_valid, -1e9)
            att_w = F.softmax(att_l, dim=1) * peak_valid.float()
            q_pool = self.absent_q_proj((att_w[:, :, None] * qp_f).sum(dim=1).to(self.absent_q_proj.weight.dtype)).float()

            has_any = cand_valid.any(dim=1)
            sc_f = score.detach().float()
            sc_m = sc_f.masked_fill(~cand_valid, -1e9)
            max_sc = torch.where(has_any, sc_m.amax(dim=1), torch.zeros((qp.shape[0],), device=dev))
            lse_sc = torch.where(has_any, torch.logsumexp(sc_m, dim=1), torch.zeros((qp.shape[0],), device=dev))
            # Gap between top-1 and top-2 candidate score
            if sc_f.shape[1] >= 2:
                top2 = sc_m.topk(2, dim=1).values
                gap_sc = torch.where(cand_valid.sum(dim=1) >= 2, (top2[:, 0] - top2[:, 1]).clamp(0.0, 20.0), torch.zeros_like(max_sc))
            else:
                gap_sc = torch.zeros_like(max_sc)

            max_expl = torch.where(
                has_any,
                explained_bag.detach().float().masked_fill(~cand_valid, -1e9).amax(dim=1),
                torch.zeros_like(max_sc),
            )
            min_unm = torch.where(
                has_any,
                unmatched_bag.detach().float().masked_fill(~cand_valid, 1e9).amin(dim=1),
                torch.ones_like(max_sc),
            )
            lib_s = (
                max_lib_sim.detach().float()
                if max_lib_sim is not None
                else torch.zeros_like(max_sc)
            )
            n_c = torch.log1p(cand_valid.float().sum(dim=1))

            fit_summary = torch.stack(
                [
                    (max_sc / 10.0).clamp(-3.0, 3.0),
                    (lse_sc / 10.0).clamp(-3.0, 3.0),
                    gap_sc / 5.0,
                    max_expl.clamp(0.0, 1.0),
                    min_unm.clamp(0.0, 1.0),
                    bag_spec_gate.detach().float(),
                    lib_s.clamp(0.0, 1.0),
                    n_c / 5.0,
                ],
                dim=-1,
            )
            delta_abs = self.absent_mlp(torch.cat([q_pool, fit_summary], dim=-1).to(self.absent_mlp[0].weight.dtype)).squeeze(-1).float()
            z_absent = lse_sc + delta_abs
            logit_abs = torch.where(has_any, z_absent - lse_sc, torch.full_like(lse_sc, 20.0))
            p_absent = torch.sigmoid(logit_abs)
        return z_absent, p_absent

    def combine_scores(
        self,
        ll_fwd: torch.Tensor,
        ll_ion: torch.Tensor,
        r_cross: torch.Tensor,
        s_duel: torch.Tensor,
        cand_valid: torch.Tensor,
        *,
        s_bilat: torch.Tensor | None = None,
        regime_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unified score: `beta_fwd * LL_fwd + beta_ion * LL_ion + r_cross + beta_duel * s_duel (+ s_bilat)`."""
        if self.beta_regime is not None and regime_id is not None:
            bf, bd = self.beta_regime(regime_id)
        else:
            bf, bd = self.beta_fwd, self.beta_duel
        sc = (
            bf * ll_fwd.float()
            + self.beta_ion * ll_ion.float()
            + r_cross.float()
            + bd * s_duel.float()
        )
        if s_bilat is not None:
            sc = sc + s_bilat.float()
        return torch.where(cand_valid, sc, torch.zeros_like(sc))

    def score_ionize(
        self,
        theta_ion: torch.Tensor,  # (N_mol, 33)
        cand_mol: torch.Tensor,  # (B_q, C)
        cand_valid: torch.Tensor,  # (B_q, C)
        ion_obs: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute `LL_ion (B_q, C)` from `theta_ion` and scale-invariant `BagObservation` tensors."""
        B_q, C = cand_mol.shape
        if ion_obs is None or not ion_obs:
            return torch.zeros((B_q, C), dtype=torch.float32, device=cand_mol.device)
        N_mol = theta_ion.shape[0]
        th_c = theta_ion[cand_mol.clamp(0, N_mol - 1)]  # (B_q, C, 33)
        ll_ion = score_ionize_bag_torch(
            th_c,
            self.ionize_head.log_sigma_base,
            self.ionize_head.get_nu(),
            **ion_obs,
        )
        return torch.where(cand_valid, ll_ion, torch.zeros_like(ll_ion))

    def forward_unified(
        self,
        *,
        mol_out: MolTrunkOut,
        spec_batch: dict[str, torch.Tensor],
        fwd_ev: dict[str, torch.Tensor],
        # Alignment between ragged instances (S,) / peaks (Q,) and bag grid (B_q, C) / (B_q, P)
        cand_mol: torch.Tensor,  # (B_q, C)
        cand_valid: torch.Tensor,  # (B_q, C)
        cand_formula_id: torch.Tensor | None,
        mol_bond_adj: torch.Tensor,  # (N_mol, A, A)
        mol_is_hetero: torch.Tensor,  # (N_mol, A)
        mol_n_frags: torch.Tensor,  # (N_mol,)
        frag_code: torch.Tensor,  # (B_q, C, P)
        frag_stat: torch.Tensor,  # (B_q, C, P, 3)
        frag_atoms: torch.Tensor,  # (B_q, C, P, A)
        u_atom_cand: torch.Tensor | None,  # (B_q, C, A, 4)
        # Head 1 -> Head 2 peak residual mapping & bag-level LL_fwd aggregation
        inst_to_bag: torch.Tensor,  # (S,) int64 in [0, B_q)
        inst_to_cand: torch.Tensor,  # (S,) int64 in [0, C)
        inst_valid: torch.Tensor,  # (S,) bool
        grid_peak_idx: torch.Tensor,  # (B_q, C, P) int64 flat index into Q (-1 where unmatched/pad)
        # Head 3 group alignment
        group_bag: torch.Tensor,  # (G,) int64 in [0, B_q)
        group_inst: torch.Tensor,  # (G, C) int64 instance index in [0, S)
        group_valid: torch.Tensor,  # (G, C) bool
        group_real: torch.Tensor,  # (G,) bool
        gpeak_group: torch.Tensor,  # (P_grp,) int64
        gpeak_valid: torch.Tensor,  # (P_grp,) bool
        gp_idx: torch.Tensor,  # (P_grp, C) int64 flat index into Q
        rep_inst: torch.Tensor,  # (G,) int64
        rep_gp: torch.Tensor,  # (P_grp,) int64
        bag_ion_feat: torch.Tensor | None = None,
        ion_obs: dict[str, torch.Tensor] | None = None,
        library: LibraryEvidence | None = None,
        chunk_k: int = 32,
        qp_precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        presorted: bool = False,
        tta_h2_cache: dict | None = None,
        nl_static_feat: torch.Tensor | None = None,
    ) -> SpecUniOut:
        """Full unified forward pass combining Shared Trunks + Heads 1, 2, 3, 4."""
        B_q, C = cand_mol.shape
        spec_batch["mz"].shape[1]
        dev = cand_mol.device

        # 1. Shared Spectrum Trunk (O(B_q))
        if qp_precomputed is not None:
            qp, z_spec, w_in, pv_in, sv_in, _ = qp_precomputed
        else:
            qp, z_spec, w_in, pv_in, sv_in, _ = self.encode_spectrum_once(
                spec_batch, bag_ion_feat=bag_ion_feat, nl_static_feat=nl_static_feat
            )
        n_scans_cap = int(sv_in.shape[1])

        # 2. Aggregate Head-1 bilateral LL, explained, unmatched across scans of each (bag, cand)
        with torch.autocast(dev.type, enabled=False):
            flat_bc = (inst_to_bag.clamp(0, B_q - 1) * C + inst_to_cand.clamp(0, C - 1)).long()
            iv_f = inst_valid.float()
            cnt_bc = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(0, flat_bc, iv_f).clamp(min=1.0)
            ll_fwd_sum = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc, fwd_ev["bilateral_ll"].float() * iv_f
            )
            expl_sum = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc, fwd_ev["explained"].float() * iv_f
            )
            unm_sum = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(
                0, flat_bc, fwd_ev["unmatched_mass"].float() * iv_f
            )
            ll_fwd = (ll_fwd_sum / cnt_bc).view(B_q, C)
            ll_fwd = torch.where(cand_valid, ll_fwd, torch.zeros_like(ll_fwd))
            explained_bag = (expl_sum / cnt_bc).view(B_q, C)
            unmatched_bag = (unm_sum / cnt_bc).view(B_q, C)

            # SpecUni v26-PhysicsUpgrade: Aggregate 4-dim bilateral unexplained-peak penalty & optional eval-only Multi-CE Zero-CE Head-1 marginalization
            bilat_bag: torch.Tensor | None = None
            if self.cfg.use_bilat_unmatched and "bilat_unm_feat" in fwd_ev:
                bf_inst = fwd_ev["bilat_unm_feat"].detach().float() * iv_f[:, None]
                bf_sum = torch.zeros((B_q * C, N_BILAT_UNMATCHED_FEATURES), dtype=torch.float32, device=dev).scatter_add_(
                    0, flat_bc[:, None].expand(-1, N_BILAT_UNMATCHED_FEATURES), bf_inst
                )
                bilat_bag = (bf_sum / cnt_bc[:, None]).view(B_q, C, N_BILAT_UNMATCHED_FEATURES)
                bilat_bag = bilat_bag * cand_valid[..., None].float()

            if (not self.training) and "multice_bilateral_ll" in fwd_ev:
                mc_ll_inst = fwd_ev["multice_bilateral_ll"].float()  # (V, S)
                V_mc = int(mc_ll_inst.shape[0])
                mc_ll_list = []
                for v_i in range(V_mc):
                    v_sum = torch.zeros(B_q * C, dtype=torch.float32, device=dev).scatter_add_(
                        0, flat_bc, mc_ll_inst[v_i] * iv_f
                    )
                    mc_ll_list.append(torch.where(cand_valid, (v_sum / cnt_bc).view(B_q, C), torch.zeros_like(ll_fwd)))
                ll_mc_stack = torch.stack(mc_ll_list, dim=0)  # (V, B_q, C)

                bu_mc_stack: torch.Tensor | None = None
                eff_mc_stack = ll_mc_stack
                if bilat_bag is not None and "multice_bilat_unm" in fwd_ev:
                    mc_bu_inst = fwd_ev["multice_bilat_unm"].float()  # (V, S, 4)
                    bu_list = []
                    eff_list = []
                    for v_i in range(V_mc):
                        bv_sum = torch.zeros(
                            (B_q * C, N_BILAT_UNMATCHED_FEATURES), dtype=torch.float32, device=dev
                        ).scatter_add_(
                            0, flat_bc[:, None].expand(-1, N_BILAT_UNMATCHED_FEATURES), mc_bu_inst[v_i] * iv_f[:, None]
                        )
                        bv = (bv_sum / cnt_bc[:, None]).view(B_q, C, N_BILAT_UNMATCHED_FEATURES) * cand_valid[..., None].float()
                        bu_list.append(bv)
                        sb_v = self.compute_bilat_unmatched_score(bv, cand_valid)
                        eff_list.append(ll_mc_stack[v_i] + (sb_v if sb_v is not None else 0.0))
                    bu_mc_stack = torch.stack(bu_list, dim=0)  # (V, B_q, C, 4)
                    eff_mc_stack = torch.stack(eff_list, dim=0)

                # Query-shared candidate-permutation-invariant Bayesian posterior over {stock, 10, 20, 40, 60} eV
                lse_mc = torch.logsumexp(eff_mc_stack.masked_fill(~cand_valid[None], -1e9), dim=2)  # (V, B_q)
                prior_t = torch.tensor(_MULTICE_ZEROCE_PRIOR[:V_mc], dtype=torch.float32, device=dev).clamp(min=1e-6).log()[:, None]
                w_mc = F.softmax(prior_t + 0.25 * (lse_mc - lse_mc[0:1]).clamp(-20.0, 20.0), dim=0)  # (V, B_q)
                # Apply ONLY to bags containing at least one missing-CE scan (exact identity on known-CE bags!)
                bag_has_miss = torch.zeros(B_q, dtype=torch.float32, device=dev).scatter_add_(
                    0, inst_to_bag.clamp(0, B_q - 1).long(), (fwd_ev["missing_ce_inst"] & inst_valid).float()
                ) > 0.5
                ll_fwd_mc = torch.where(cand_valid, (w_mc[:, :, None] * ll_mc_stack).sum(dim=0), torch.zeros_like(ll_fwd))
                ll_fwd = torch.where(bag_has_miss[:, None], ll_fwd_mc, ll_fwd)
                if bu_mc_stack is not None and bilat_bag is not None:
                    bilat_mc = (w_mc[:, :, None, None] * bu_mc_stack).sum(dim=0) * cand_valid[..., None].float()
                    bilat_bag = torch.where(bag_has_miss[:, None, None], bilat_mc, bilat_bag)

            s_bilat = self.compute_bilat_unmatched_score(bilat_bag, cand_valid)

            # Head 1b: IonizeBayes LL (0.0 on absent channels)
            ll_ion = self.score_ionize(mol_out.theta_ion, cand_mol, cand_valid, ion_obs=ion_obs)

            # Gather DETACHED per-peak physical residuals onto (B_q, C, P, 5) for Head 2!
            Q = fwd_ev["gain"].shape[0]
            gp_valid = grid_peak_idx >= 0
            gp_safe = grid_peak_idx.clamp(0, Q - 1)
            gp_valid_f = gp_valid.float()
            lpd_raw = fwd_ev["log_p_det_peak"].detach()[gp_safe]
            gain_raw = fwd_ev["gain"].detach()[gp_safe]
            resp_raw = fwd_ev["resp"].detach()[gp_safe]
            lpd_p = lpd_raw / 10.0
            gain_p = gain_raw.asinh()
            resp_p = resp_raw
            supp_p = fwd_ev["supported"].detach()[gp_safe]
            dmz_p = fwd_ev["dmz_ppm"].detach()[gp_safe]
            phys_res_peak = torch.stack([lpd_p, gain_p, resp_p, supp_p, dmz_p], dim=-1) * gp_valid_f[..., None]

            ll_mean_q = _masked_mean_k(ll_fwd.detach(), cand_valid, dim=1)
            ll_diff_q = torch.where(cand_valid, (ll_fwd.detach() - ll_mean_q).asinh(), torch.zeros_like(ll_fwd))
            phys_bag_summary = torch.stack([ll_diff_q, explained_bag.detach(), unmatched_bag.detach()], dim=-1)

            mass_cal_peak: torch.Tensor | None = None
            mass_cal_bag: torch.Tensor | None = None
            if self.cfg.use_mass_self_cal and "dmz_ppm_cal" in fwd_ev:
                dmz_cal_p = fwd_ev["dmz_ppm_cal"].detach()[gp_safe]
                mass_cal_peak = torch.stack([dmz_cal_p, dmz_p - dmz_cal_p], dim=-1) * gp_valid_f[..., None]
                mc_inst = fwd_ev["mass_cal_inst"].detach().float() * iv_f[:, None]
                mc_sum = torch.zeros((B_q * C, 3), dtype=torch.float32, device=dev).scatter_add_(
                    0, flat_bc[:, None].expand(-1, 3), mc_inst
                )
                mass_cal_bag = (mc_sum / cnt_bc[:, None]).view(B_q, C, 3)
                mass_cal_bag = mass_cal_bag * cand_valid[..., None].float()

        # 3. Head 2: TreeCross-v8-phys Bidirectional Cross-Attention + Flash v3 RAG
        if self.cfg.use_recycle:
            h_cand_0, r_cross_0, lib_out, h_base, rec_ctx = self.run_head2_cross(
                qp,
                spec_batch["mz"],
                spec_batch["pmz"],
                w_in,
                pv_in,
                spec_batch["scan_idx"],
                spec_batch["ce"],
                spec_batch["ann"],
                n_scans_cap,
                mol_out.atom_states,
                mol_out.atom_valid,
                mol_bond_adj,
                mol_is_hetero,
                mol_n_frags,
                cand_mol,
                cand_valid,
                frag_code,
                frag_stat,
                frag_atoms,
                phys_res_peak,
                phys_bag_summary,
                u_atom_cand=u_atom_cand,
                cand_formula_id=cand_formula_id,
                library=library,
                adduct=spec_batch["adduct"],
                polarity=spec_batch["polarity"],
                mass_cal_peak=mass_cal_peak,
                mass_cal_bag=mass_cal_bag,
                bilat_bag=bilat_bag,
                checkpoint_layers=self.cfg.grad_checkpoint_layers,
                return_recycle_ctx=True,
                tta_h2_cache=tta_h2_cache,
                nl_static_feat=nl_static_feat,
            )
            # 3b. 1-Step Analysis-by-Synthesis Recycling (between Head 2 and Head 3!)
            h_rec, r_rec = self.run_recycle(
                rec_ctx=rec_ctx,
                h_cand_0=h_cand_0,
                r_cross_0=r_cross_0,
                ll_fwd=ll_fwd,
                ll_ion=ll_ion,
                w_in=w_in,
                pv_in=pv_in,
                resp_p=(resp_raw.float() * gp_valid_f),
                gain_p=(gain_raw.float() * gp_valid_f),
                lpd_p=(lpd_raw.float() * gp_valid_f),
                cand_valid=cand_valid,
                cand_formula_id=cand_formula_id,
                checkpoint_layers=self.cfg.grad_checkpoint_layers,
            )
            h_cand = h_cand_0 + h_rec
            r_cross = r_cross_0 + r_rec
        else:
            h_cand, r_cross, lib_out, h_base = self.run_head2_cross(
                qp,
                spec_batch["mz"],
                spec_batch["pmz"],
                w_in,
                pv_in,
                spec_batch["scan_idx"],
                spec_batch["ce"],
                spec_batch["ann"],
                n_scans_cap,
                mol_out.atom_states,
                mol_out.atom_valid,
                mol_bond_adj,
                mol_is_hetero,
                mol_n_frags,
                cand_mol,
                cand_valid,
                frag_code,
                frag_stat,
                frag_atoms,
                phys_res_peak,
                phys_bag_summary,
                u_atom_cand=u_atom_cand,
                cand_formula_id=cand_formula_id,
                library=library,
                adduct=spec_batch["adduct"],
                polarity=spec_batch["polarity"],
                mass_cal_peak=mass_cal_peak,
                mass_cal_bag=mass_cal_bag,
                bilat_bag=bilat_bag,
                checkpoint_layers=self.cfg.grad_checkpoint_layers,
                tta_h2_cache=tta_h2_cache,
                nl_static_feat=nl_static_feat,
            )
            r_cross_0 = None
            r_rec = None

        # 4. Head 3: SpecDuel Antisymmetric Pairwise Arbitrator
        duel_out = self.duel_head(
            group_bag=group_bag,
            group_valid=group_valid,
            group_real=group_real,
            n_bags=B_q,
            bag_cand_valid=cand_valid,
            spec_ll=fwd_ev["spec_ll"].detach()[group_inst],
            explained=fwd_ev["explained"].detach()[group_inst],
            scan_feat=fwd_ev["scan_feat"][rep_inst],
            ce_vals=fwd_ev["ce_vals"][rep_inst],
            ce_known=fwd_ev["ce_known"][rep_inst],
            scan_min_w=fwd_ev["scan_min_w"][rep_inst],
            prec_mz=fwd_ev["precursor_mz"][rep_inst],
            gpeak_group=gpeak_group,
            gpeak_valid=gpeak_valid,
            gain=fwd_ev["gain"].detach()[gp_idx],
            resp=fwd_ev["resp"].detach()[gp_idx],
            supported=fwd_ev["supported"].detach()[gp_idx],
            dmz_ppm=fwd_ev["dmz_ppm"].detach()[gp_idx],
            u_obs=fwd_ev["u_obs"][gp_idx],
            e_obs=_gather_nd(fwd_ev["e_obs"], gp_idx),
            peak_w=fwd_ev["peak_w"][rep_gp],
            peak_mz=fwd_ev["peak_mz"][rep_gp],
            peak_noise=fwd_ev["noise"].detach()[rep_gp],
            peak_feat=fwd_ev["peak_feat"][rep_gp],
            top_mz=fwd_ev["top_mz"][group_inst],
            top_p=fwd_ev["top_p"].detach()[group_inst],
            top_valid=fwd_ev["top_valid"][group_inst],
            top_u=fwd_ev["top_u"][group_inst],
            top_e=_gather_nd(fwd_ev["top_e"], group_inst),
            h_cand=h_cand,
            scan_adduct=fwd_ev["adduct_id"][rep_inst] if "adduct_id" in fwd_ev else None,
            scan_obs_feat=fwd_ev["scan_obs_feat"][rep_inst] if "scan_obs_feat" in fwd_ev else None,
            dmz_ppm_cal=fwd_ev["dmz_ppm_cal"].detach()[gp_idx] if "dmz_ppm_cal" in fwd_ev else None,
            scan_mass_cal=fwd_ev["mass_cal_inst"].detach()[group_inst] if "mass_cal_inst" in fwd_ev else None,
            scan_bilat=fwd_ev["bilat_unm_feat"].detach()[group_inst] if "bilat_unm_feat" in fwd_ev else None,
            peak_duel_resp=(resp_raw.float() * gp_valid_f) if (self.duel_head.peak_duel is not None or self.duel_head.peak_residual_duel is not None) else None,
            peak_duel_gain=(gain_raw.float() * gp_valid_f) if (self.duel_head.peak_duel is not None or self.duel_head.peak_residual_duel is not None) else None,
            peak_duel_supp=(supp_p.float() * gp_valid_f) if self.duel_head.peak_residual_duel is not None else None,
            peak_duel_lpd=(lpd_p.float() * gp_valid_f) if self.duel_head.peak_residual_duel is not None else None,
            peak_duel_dmz=(
                (fwd_ev["dmz_ppm_cal"].detach()[gp_safe].float() if "dmz_ppm_cal" in fwd_ev else dmz_p.float()) * gp_valid_f
            ) if self.duel_head.peak_residual_duel is not None else None,
            peak_duel_qp=qp if (self.duel_head.peak_duel is not None or self.duel_head.peak_residual_duel is not None) else None,
            peak_duel_w=w_in if (self.duel_head.peak_duel is not None or self.duel_head.peak_residual_duel is not None) else None,
            peak_duel_pv=pv_in if (self.duel_head.peak_duel is not None or self.duel_head.peak_residual_duel is not None) else None,
            peak_xattn_duel=getattr(self, "_last_peak_xattn_duel", None),
            chunk_k=chunk_k,
            presorted=presorted,
            n_scans_cap=int(sv_in.shape[1]),
        )
        s_duel = duel_out["s_duel"]
        A_neural = duel_out["A_neural"]
        bag_spec_gate = duel_out["bag_spec_gate"]

        # 5. Optional direct-path FormulaDonorDiffRefiner + unified score
        regime_id = compute_bag_regime_id(spec_batch["s_ce"], sv_in) if self.beta_regime is not None else None
        if self.regio_refiner is not None and library is not None and lib_out is not None:
            with torch.no_grad():
                cam_nr = _allow_self(_formula_group_mask(cand_valid, cand_formula_id)) if self.post_cand is not None else None
                h_nr = self.post_cand(h_base, cand_valid, cam_nr) if self.post_cand is not None else h_base
                with torch.autocast(h_base.device.type, enabled=False):
                    rc_nr = self.cross_score_head(self.cross_final_ln(h_nr.float())).squeeze(-1)
                    if r_rec is not None:
                        rc_nr = rc_nr + r_rec.float()
                    r_gf_cur = getattr(self, "_last_gf_ll_bag", None)
                    if r_gf_cur is not None:
                        rc_nr = rc_nr + r_gf_cur.float()
                    rc_nr = torch.where(cand_valid, rc_nr, torch.zeros_like(rc_nr))
                    score_0_nr = self.combine_scores(
                        ll_fwd, ll_ion, rc_nr, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id
                    )
            with torch.autocast(h_base.device.type, enabled=False):
                r_regio = self.regio_refiner(
                    h_base.float(), score_0_nr, lib_out, library, pv_in, cand_valid, cand_formula_id
                )
                r_cross = torch.where(cand_valid, r_cross.float() + r_regio, torch.zeros_like(r_cross, dtype=torch.float32))
        score = self.combine_scores(ll_fwd, ll_ion, r_cross, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id)
        score_fwd_detached = self.combine_scores(
            ll_fwd.detach(), ll_ion, r_cross, s_duel, cand_valid, s_bilat=s_bilat, regime_id=regime_id
        )

        # 6. Head 4: Calibrated p_absent
        max_lib_sim = self._max_valid_lib_sim(library, cand_valid)
        z_absent, p_absent = self.run_head4_absent(
            qp, pv_in, score, cand_valid, explained_bag, unmatched_bag, bag_spec_gate, max_lib_sim=max_lib_sim
        )

        return SpecUniOut(
            score=score,
            ll_fwd=ll_fwd,
            ll_ion=ll_ion,
            r_cross=r_cross,
            s_duel=s_duel,
            A_neural=A_neural,
            bag_spec_gate=bag_spec_gate,
            z_absent=z_absent,
            p_absent=p_absent,
            h_cand=h_cand,
            explained_bag=explained_bag,
            unmatched_bag=unmatched_bag,
            rel_logit=duel_out["rel_logit"],
            lib_out=lib_out,
            bilateral_ll_inst=fwd_ev["bilateral_ll"],
            theta_ion=mol_out.theta_ion,
            z_spec=z_spec,
            h_base=h_base,
            qp=qp,
            r_cross_0=r_cross_0,
            r_rec=r_rec,
            r_gf=getattr(self, "_last_gf_ll_bag", None),
            ce_hat=fwd_ev.get("ce_hat"),
            ce_true_eff=fwd_ev.get("ce_true_eff"),
            ce_has_true=fwd_ev.get("ce_has_true"),
            mass_cal_bag=mass_cal_bag,
            s_bilat=s_bilat,
            score_fwd_detached=score_fwd_detached,
        )
