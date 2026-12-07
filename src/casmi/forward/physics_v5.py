"""Forward-v5-Physics: Domain-blind chemistry, low-DOF instrument observation head, true stepped-CE mixture,
grass-safe peak weighting, and floor-calibrated bilateral censored-spectrum likelihood.

Architectural separation:
1. Chemistry trunk (`MoleculeEncoder`, `FragmentEncoding`, `FragmentCascadeBlock` with `v4.5` hybrid DAG,
   `BaseChemCondition`, `EnergyFiLM`, `item_hidden_pre`, `item_out`):
   - ZERO `domain_id` and ZERO `lib_id` inputs.
   - Conditioned strictly on molecular graph, adduct, polarity, precursor m/z, and calibrated scalar
     effective collision energy `CE_eff`.
2. Low-DOF Instrument Observation Head (`InstrumentObservationHead`, 14 scalars/domain):
   - Effective collision energy calibration: `(ce_scale, ce_gamma, ce_shift, ce_default)` (4/domain).
   - Smooth 4-DOF mass transmission `T_dom(row_mass / prec_mz)` anchored at `rho = 0.5` (4/domain).
   - Censored detection floor `(floor_shift, log_detect_slope)` anchored to each scan's observed floor (2/domain).
   - Mass-error calibration `(offset_ppm[dom, 2], log_sigma_ppm[dom], log_sigma_abs[dom])` (4/domain).
3. True Stepped-CE Mixture (`K_E = 3`):
   - Runs molecule/cascade/base-pair trunk ONCE; evaluates energy-conditioned readout for up to `K_E = 3`
     energies (`[min, mid, max]` when `n_ce > 3`, exact when `n_ce <= 3`), normalizes each `P_k(item | G, E_k)`,
     and mixes `P_raw = sum_k pi_k P_k`. Single-CE scans reduce identically to `k = 0`.
4. Grass-safe peak weights + Floor-calibrated bilateral censored-spectrum objective:
   - Suppresses `<1%` relative-intensity timsTOF grass via `w_safe ~ peak_w * rel / (rel + grass_tau)`.
   - Applies censored detection `d_i = sigmoid((log P_raw_i - log f_eff(s)) / sigma_det)` and renormalizes
     to `P_det`.
   - Computes observed-peak likelihood `spec_ll` via `match_likelihood`'s exact fused kernels AND exact
     log-matched detectable mass `smooth_log_M_det` via `casmi.kernels.item_presence`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import expand, match
from casmi.forward.cascade import CascadeContext, FragmentCascadeBlock, _build_byte_table
from casmi.forward.data import ITEMS
from casmi.forward.likelihood import mixture_likelihood
from casmi.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    ForwardConfig,
    FragmentEncoding,
    MoleculeEncoder,
    PeakNoise,
)
from casmi.kernels.gather import gather, segment_amax, segment_pool
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.spectra import MAX_CE_VALUES

EV_DOMAINS = frozenset({"timstof", "qtof", "qqq"})
N_TRANS_BASIS = 4
N_BREAKDOWN_FEATURES = 9

# Pure-physics SpecDenoise ABC constants (exact match to `casmi.specuni.denoise`, avoiding circular import)
_DENOISE_RINGING_MIN_DA: float = 0.05
_DENOISE_RINGING_MAX_DA: float = 0.55
_DENOISE_ABOVE_PMZ_DA: float = 0.45
_DENOISE_DEFECT_POS_SLOPE: float = 0.00112
_DENOISE_DEFECT_POS_INTERCEPT: float = 0.04
_DENOISE_DEFECT_NEG_SLOPE: float = 0.00105
_DENOISE_DEFECT_NEG_INTERCEPT: float = 0.04
_DENOISE_MIN_PEAKS_KEEP: int = 2


def _parse_denoise_flags(mode: str) -> tuple[bool, bool, bool]:
    """Return `(filter_ringing, filter_above_pmz, filter_mass_defect)` for `mode`."""
    m = mode.strip().lower().replace("+", "")
    if m in ("", "raw", "none", "off"):
        return (False, False, False)
    if m == "a":
        return (True, False, False)
    if m == "b":
        return (False, True, False)
    if m == "c":
        return (False, False, True)
    if m == "ab":
        return (True, True, False)
    if m == "ac":
        return (True, False, True)
    if m == "bc":
        return (False, True, True)
    if m == "abc":
        return (True, True, True)
    raise ValueError(f"Unknown denoise mode: {mode!r} (expected raw, A, B, C, AB, AC, BC, ABC)")


@dataclass
class PhysicsV5Config(ForwardConfig):
    """Configuration for `ForwardPhysicsV5` (inherits `ForwardConfig`, enforces candidate-blind peak gate & no lib)."""

    library: bool = False
    noise_gate: str = "peak"
    frag_layers: int = 2
    frag_heads: int = 4
    frag_cascade: bool = True
    frag_cascade_dag: bool | str = "hybrid"
    n_energies: int = 3
    grass_tau: float = 0.01
    censored_floor: bool = True
    absence_weight: float = 0.5
    absence_floor_nats: float = -6.0
    checkpoint_energies: bool = True
    checkpoint_cascade: bool = False
    energy_before_hidden: bool = False
    ce_noise_summary: bool = False
    ce_param_temp: float = 1.0
    no_ce_quadrature: bool = False
    learned_stepped_weights: bool = False
    denoise_mode: str = "raw"
    use_latent_ce: bool = False
    ce_aux_weight: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.library:
            raise ValueError("ForwardPhysicsV5 forbids library embeddings (library must be False)")
        if self.noise_gate != "peak":
            raise ValueError("ForwardPhysicsV5 requires candidate-blind peak noise gate")
        if self.n_energies < 1 or self.n_energies > MAX_CE_VALUES:
            raise ValueError(f"n_energies must be in 1..{MAX_CE_VALUES}, got {self.n_energies}")
        if self.grass_tau < 0.0:
            raise ValueError("grass_tau must be nonnegative")
        if self.absence_weight < 0.0:
            raise ValueError("absence_weight must be nonnegative")
        if self.absence_floor_nats >= 0.0:
            raise ValueError("absence_floor_nats must be strictly negative")
        if self.ce_param_temp <= 0.0:
            raise ValueError(f"ce_param_temp must be strictly positive, got {self.ce_param_temp}")
        if self.frag_layers > 0 and not self.frag_cascade:
            raise ValueError("ForwardPhysicsV5 requires frag_cascade=True when frag_layers > 0")
        if self.frag_cascade_modes != 0:
            raise ValueError("ForwardPhysicsV5 does not support frag_cascade_modes != 0")
        if self.rearrangement_terms != 0:
            raise ValueError("ForwardPhysicsV5 does not support rearrangement_terms != 0")
        if self.no_ce_quadrature and self.n_energies < 2:
            raise ValueError("no_ce_quadrature requires n_energies >= 2")
        _parse_denoise_flags(self.denoise_mode)
        if self.use_latent_ce and not self.no_ce_quadrature:
            raise ValueError("use_latent_ce requires no_ce_quadrature=True")
        if self.ce_aux_weight < 0.0:
            raise ValueError("ce_aux_weight must be nonnegative")


def safe_row_lse(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-wise logsumexp over `mask` (last dim); all-False/non-finite rows return -inf with exact zero gradient."""
    valid = mask & torch.isfinite(x)
    has = valid.any(dim=-1)
    x_m = torch.where(valid, x, torch.full_like(x, -torch.inf))
    m = x_m.amax(dim=-1)
    m_safe = torch.where(has, m, torch.zeros_like(m)).detach()
    diff = torch.where(valid, x - m_safe.unsqueeze(-1), torch.zeros_like(x))
    s = torch.where(valid, torch.exp(diff), torch.zeros_like(x)).sum(dim=-1)
    return torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf)


def safe_dim_lse(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """NaN-safe logsumexp along `dim` over `mask`; all-False/non-finite slices return -inf with exact zero gradient."""
    valid = mask & torch.isfinite(x)
    has = valid.any(dim=dim)
    x_m = torch.where(valid, x, torch.full_like(x, -torch.inf))
    m = x_m.amax(dim=dim)
    m_safe = torch.where(has, m, torch.zeros_like(m)).detach()
    diff = torch.where(valid, x - m_safe.unsqueeze(dim), torch.zeros_like(x))
    s = torch.where(valid, torch.exp(diff), torch.zeros_like(x)).sum(dim=dim)
    return torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf)


def segment_lse_1d(src: torch.Tensor, idx: torch.Tensor, size: int, *, presorted: bool = True) -> torch.Tensor:
    """Deterministic, atomic-free, NaN-safe logsumexp of 1D `src` grouped by `idx` in [0, size)."""
    valid = torch.isfinite(src)
    safe_src = torch.where(valid, src, torch.full_like(src, -torch.inf))
    m = segment_amax(safe_src, idx, size)  # detached, no backward
    shifted = torch.where(valid, src - m[idx], torch.zeros_like(src))
    exp_v = torch.where(valid, torch.exp(shifted), torch.zeros_like(src))
    s = segment_pool(exp_v[:, None], idx, size, presorted=presorted)[:, 0]
    has = s > 0
    return torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m, -torch.inf)


def segment_lse_2d(
    src: torch.Tensor, idx: torch.Tensor, size: int, *, presorted: bool = True, all_finite: bool = False
) -> torch.Tensor:
    """Deterministic, atomic-free, NaN-safe logsumexp of 2D `(M, C)` `src` grouped by `idx` in [0, size)."""
    if all_finite:
        m = segment_amax(src, idx, size)  # (size, C), detached; 0 where empty
        exp_v = torch.exp(src - m[idx])
    else:
        valid = torch.isfinite(src)
        safe_src = torch.where(valid, src, torch.full_like(src, -torch.inf))
        m = segment_amax(safe_src, idx, size)
        shifted = torch.where(valid, src - m[idx], torch.zeros_like(src))
        exp_v = torch.where(valid, torch.exp(shifted), torch.zeros_like(src))
    s = segment_pool(exp_v, idx, size, presorted=presorted)
    has = s > 0
    return torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m, -torch.inf)


def spec_denoise_keep_mask(
    peak_mz: torch.Tensor,
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_pmz: torch.Tensor,
    spec_charge: torch.Tensor,
    spec_valid: torch.Tensor,
    denoise_mode: str = "raw",
    *,
    presorted: bool = True,
) -> torch.Tensor:
    """Pure-physics GPU SpecDenoise mask (exact parity with `casmi.specuni.denoise`, atomic-free, graph-safe).

    Applies Filters A (ringing sidelobes `0.05 < |mz - pmz| < 0.55`), B (`mz <= pmz + 0.45`), and C
    (chemically allowed organic/halo/alkali mass-defect envelope for `|charge| == 1`) with exact
    per-spectrum fallback to all valid positive peaks whenever fewer than `min_peaks_keep` (2) survive.
    """
    S = spec_valid.shape[0]
    w = peak_w.float()
    ps = peak_spec.long()
    valid_p = spec_valid[ps] & (w > 0.0)
    f_ring, f_above, f_defect = _parse_denoise_flags(denoise_mode)
    if not (f_ring or f_above or f_defect):
        return valid_p

    mz = peak_mz.double()
    pmz_p = spec_pmz.double()[ps]
    has_pmz = torch.isfinite(pmz_p) & (pmz_p > 0.0)
    keep = valid_p
    if f_ring:
        delta = (mz - pmz_p).abs()
        is_ring = has_pmz & (delta > _DENOISE_RINGING_MIN_DA) & (delta < _DENOISE_RINGING_MAX_DA)
        keep = keep & (~is_ring)
    if f_above:
        ok_b = (~has_pmz) | (mz <= (pmz_p + _DENOISE_ABOVE_PMZ_DA))
        keep = keep & ok_b
    if f_defect:
        is_z1 = spec_charge[ps].abs() == 1
        frac = mz - torch.floor(mz)
        max_pos = _DENOISE_DEFECT_POS_SLOPE * mz + _DENOISE_DEFECT_POS_INTERCEPT
        max_neg = _DENOISE_DEFECT_NEG_SLOPE * mz + _DENOISE_DEFECT_NEG_INTERCEPT
        ok_c = (frac <= max_pos) | (frac >= (1.0 - max_neg))
        keep = keep & ((~is_z1) | ok_c)

    n_keep = segment_pool(keep.float()[:, None], ps, S, presorted=presorted)[:, 0]
    w_keep = segment_pool(torch.where(keep, w, torch.zeros_like(w))[:, None], ps, S, presorted=presorted)[:, 0]
    use_filtered = ((n_keep >= float(_DENOISE_MIN_PEAKS_KEEP)) & (w_keep > 0.0)).float()
    use_f_p = gather(use_filtered[:, None], ps, presorted=presorted)[:, 0] > 0.5
    return torch.where(use_f_p, keep, valid_p)


def grass_safe_weights(
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_valid: torch.Tensor,
    tau: float = 0.01,
    *,
    presorted: bool = True,
    peak_keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Suppress `<1%` noise grass on dense timsTOF scans and return `(w_safe (Q,), f_obs (S,))` in matched units.

    `peak_w` is `sqrt(I_p) / sum sqrt(I_q)` so relative linear intensity is `(peak_w / max_w_s)^2`.
    With `tau > 0`, `w_safe ~ peak_w * rel / (rel + tau)` renormalized per spectrum; `tau == 0` keeps `peak_w`
    renormalized over `peak_keep`. `f_obs(s)` is the weakest positive `w_safe` peak weight of spectrum `s`,
    clamped to `[1e-4, 0.25]`.
    """
    S = spec_valid.shape[0]
    w = peak_w.float()
    ps = peak_spec.long()
    valid_p = spec_valid[ps] & (w > 0)
    if peak_keep is not None:
        valid_p = valid_p & peak_keep.bool()
    w_pos = torch.where(valid_p, w, torch.zeros_like(w))
    if tau > 0.0:
        max_w = segment_amax(w_pos, ps, S).clamp(min=1e-12)
        rel = (w_pos / gather(max_w[:, None], ps, presorted=presorted)[:, 0]).square()
        raw = torch.where(valid_p, w_pos * (rel / (rel + tau)), torch.zeros_like(w))
        tot = segment_pool(raw[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-12)
        w_safe = torch.where(valid_p, raw / gather(tot[:, None], ps, presorted=presorted)[:, 0], torch.zeros_like(w))
    elif peak_keep is not None:
        tot = segment_pool(w_pos[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-12)
        w_safe = torch.where(valid_p, w_pos / gather(tot[:, None], ps, presorted=presorted)[:, 0], torch.zeros_like(w))
    else:
        w_safe = w_pos
    pos_min = torch.where(valid_p & (w_safe > 0), w_safe, torch.full_like(w_safe, float("inf")))
    f_obs = torch.full((S,), float("inf"), device=w.device, dtype=torch.float32)
    f_obs = f_obs.scatter_reduce(0, ps, pos_min, reduce="amin", include_self=True)
    f_obs = torch.where(torch.isfinite(f_obs), f_obs, torch.full_like(f_obs, 0.01)).clamp(min=1e-4, max=0.25)
    return w_safe, f_obs


def compute_breakdown_features(
    peak_mz: torch.Tensor,
    w_safe: torch.Tensor,
    peak_keep: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_pmz: torch.Tensor,
    spec_charge: torch.Tensor,
    *,
    presorted: bool = True,
) -> torch.Tensor:
    """Strictly candidate-blind, domain-free 9-dim per-scan fragmentation breakdown features `(S, 9)` in FP32."""
    S = spec_pmz.shape[0]
    ps = peak_spec.long()
    pv = peak_keep.bool() & (w_safe.float() > 0.0)
    w = torch.where(pv, w_safe.float().clamp(min=0.0), torch.zeros_like(w_safe.float()))
    w_tot = segment_pool(w[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-8)

    mz_d = peak_mz.double()
    pmz_d = spec_pmz.double()
    pmz_p = pmz_d[ps]

    is_m0 = pv & ((mz_d - pmz_p).abs() <= 0.015)
    w_m0 = segment_pool(torch.where(is_m0, w, torch.zeros_like(w))[:, None], ps, S, presorted=presorted)[:, 0]
    prec_surv = (w_m0 / w_tot).clamp(0.0, 1.0)

    pmz_s = spec_pmz.float().clamp(min=50.0)
    mz_f = peak_mz.float()
    mean_mz = segment_pool(torch.where(pv, w * mz_f, torch.zeros_like(w))[:, None], ps, S, presorted=presorted)[:, 0] / w_tot
    w_mean_ratio = (mean_mz / pmz_s).clamp(0.0, 1.2)

    is_frag = pv & (mz_d < (pmz_p - 0.5))
    max_frag_mz = segment_amax(torch.where(is_frag, mz_f, torch.zeros_like(mz_f)), ps, S)
    max_frag_ratio = (max_frag_mz / pmz_s).clamp(0.0, 1.0)

    n_pk = segment_pool(pv.float()[:, None], ps, S, presorted=presorted)[:, 0]
    log_npk = torch.log1p(n_pk) / 5.0

    w_tot_p = gather(w_tot[:, None], ps, presorted=presorted)[:, 0]
    p_norm = (w / w_tot_p).clamp(min=1e-8)
    ent_terms = torch.where(pv, -p_norm * torch.log(p_norm), torch.zeros_like(w))
    spec_ent = segment_pool(ent_terms[:, None], ps, S, presorted=presorted)[:, 0].clamp(0.0, 10.0) / 5.0

    is_lo = pv & (mz_d < (0.5 * pmz_p))
    frac_below_half = (
        segment_pool(torch.where(is_lo, w, torch.zeros_like(w))[:, None], ps, S, presorted=presorted)[:, 0] / w_tot
    ).clamp(0.0, 1.0)

    zeros = torch.zeros_like(prec_surv)
    return torch.stack(
        (
            prec_surv,
            w_mean_ratio,
            max_frag_ratio,
            log_npk,
            spec_ent,
            frac_below_half,
            zeros,
            (pmz_s / 500.0).clamp(0.0, 4.0),
            spec_charge.float().clamp(-2.0, 2.0),
        ),
        dim=-1,
    )


class ForwardLatentCEEstimator(nn.Module):
    """Amortized per-scan latent CE_eff quadrature estimator from observable spectrum breakdown statistics.

    Strictly candidate-blind (SwapGuard-safe) and zero-initialized so step-0 behavior matches
    `obs.quadrature_nodes()` identically. Returns `(ce_lat, log_pi_lat, ce_hat_aux)` where
    `ce_hat_aux` detaches `base_ce_quad` / `base_log_pi` so auxiliary Huber supervision trains
    only the amortized estimator while bilateral NLL trains both domain quadrature and residuals.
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
        breakdown_feat: torch.Tensor,
        base_ce_quad: torch.Tensor,
        base_log_pi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(breakdown_feat.float())
        delta_ce = 45.0 * torch.tanh(self.delta_ce_head(h) / 45.0)
        delta_pi = 4.0 * torch.tanh(self.delta_pi_head(h) / 4.0)
        ce_lat = (base_ce_quad + delta_ce).clamp(min=2.0, max=180.0)
        log_pi_lat = F.log_softmax(base_log_pi + delta_pi, dim=-1)
        ce_aux = (base_ce_quad.detach() + delta_ce).clamp(min=2.0, max=180.0)
        pi_aux = F.softmax(base_log_pi.detach() + delta_pi, dim=-1)
        ce_hat_aux = (pi_aux * ce_aux).sum(dim=-1)
        return ce_lat, log_pi_lat, ce_hat_aux


class BaseChemCondition(nn.Module):
    """Domain-blind, library-blind base chemical condition: strictly `(adduct_id, mode, precursor_mz)`."""

    def __init__(self, cfg: PhysicsV5Config):
        super().__init__()
        d = cfg.d_model
        self.adduct = nn.Embedding(cfg.n_adducts + 1, d)
        self.mode = nn.Embedding(2, d)
        self.pmz = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, adduct_id: torch.Tensor, mode: torch.Tensor, precursor_mz: torch.Tensor) -> torch.Tensor:
        unk = self.adduct.num_embeddings - 1
        ad = torch.where((adduct_id >= 0) & (adduct_id < self.adduct.num_embeddings), adduct_id, torch.full_like(adduct_id, unk))
        mode_c = mode.clamp(0, self.mode.num_embeddings - 1)
        pmz_f = precursor_mz.float().clamp(min=1.0)
        pmz_feat = torch.stack((pmz_f / 1000.0, torch.log(pmz_f / 300.0)), dim=-1)
        h = self.adduct(ad) + self.mode(mode_c) + self.pmz(pmz_feat)
        return self.out(h)


class EnergyFiLM(nn.Module):
    """Domain-blind continuous collision-energy FiLM: strictly `(ce_eff, has_ce)` -> `(gamma_e, beta_e)`."""

    def __init__(self, d_pair: int):
        super().__init__()
        self.d_pair = d_pair
        self.register_buffer("freqs", torch.exp(torch.linspace(0.0, math.log(100.0), 8)), persistent=False)
        self.net = nn.Sequential(
            nn.Linear(3 + 16, d_pair),
            nn.GELU(),
            nn.Linear(d_pair, d_pair),
            nn.LayerNorm(d_pair),
            nn.GELU(),
            nn.Linear(d_pair, 2 * d_pair),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ce_eff: torch.Tensor, has_ce: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`ce_eff`: (S, K_E) float32; `has_ce`: (S,) float32 -> `(gamma, beta)` each `(S, K_E, d_pair)`."""
        e = ce_eff.float()
        has = has_ce.float()[:, None].expand_as(e)
        ang = (e / 100.0).unsqueeze(-1) * (self.freqs * math.pi)
        feats = torch.cat(
            (
                has.unsqueeze(-1),
                (e / 100.0).unsqueeze(-1),
                (torch.log1p(e.clamp(min=0.0)) / 5.0).unsqueeze(-1),
                torch.sin(ang),
                torch.cos(ang),
            ),
            dim=-1,
        )
        gamma, beta = self.net(feats).chunk(2, dim=-1)
        return gamma, beta


def _dom_lookup(table: torch.Tensor, dom: torch.Tensor) -> torch.Tensor:
    """Atomic-free small-table lookup via one-hot matmul (`(S, D) @ (D, ...)`)."""
    n = table.shape[0]
    flat = table.reshape(n, -1)
    dom_c = dom.long().clamp(0, n - 1)
    out = F.one_hot(dom_c, n).to(flat.dtype) @ flat
    return out.view(*dom.shape, *table.shape[1:])


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y)) if y < 20.0 else y


class InstrumentObservationHead(nn.Module):
    """Low-DOF physical instrument observation model (12–20 scalars per domain, ZERO high-dim embeddings)."""

    def __init__(
        self,
        n_domains: int = len(DOMAINS),
        n_energies: int = 3,
        ce_param_temp: float = 1.0,
        censored_floor: bool = True,
        no_ce_quadrature: bool = False,
        learned_stepped_weights: bool = False,
    ):
        super().__init__()
        self.n_domains = n_domains
        self.n_energies = n_energies
        self.ce_param_temp = float(ce_param_temp)
        self.no_ce_quadrature = bool(no_ce_quadrature)
        self.learned_stepped_weights = bool(learned_stepped_weights)
        ev = torch.tensor([d in EV_DOMAINS for d in DOMAINS[:n_domains]], dtype=torch.bool)
        # 1. Effective CE calibration (4 scalars/domain): softplus(scale_raw) * (pmz/500)^(-gamma) * CE + shift.
        # Inverse softplus of 0.75 (eV) vs 1.0 (NCE):
        scale_init = torch.where(
            ev,
            torch.full((n_domains,), math.log(math.exp(0.75) - 1.0)),
            torch.full((n_domains,), math.log(math.e - 1.0)),
        )
        # gamma = 1.2 * sigmoid(gamma_raw): ~0.5 for eV domains, ~0.05 for NCE domains.
        gamma_init = torch.where(
            ev,
            torch.full((n_domains,), math.log(0.5 / 0.7)),
            torch.full((n_domains,), math.log(0.05 / 1.15)),
        )
        self.ce_scale_raw = nn.Parameter(scale_init)
        self.ce_gamma_raw = nn.Parameter(gamma_init)
        self.ce_shift_raw = nn.Parameter(torch.zeros(n_domains))
        self.ce_default_raw = nn.Parameter(torch.zeros(n_domains), requires_grad=not no_ce_quadrature)
        # Optional v3: learned K-point quadrature for missing-CE scans (`[15, 35, 65]` init, strictly ascending >=5 eV gap)
        if no_ce_quadrature:
            if n_energies == 3:
                targets = (15.0, 35.0, 65.0)
            else:
                targets = tuple(15.0 + 50.0 * k / (n_energies - 1) for k in range(n_energies))
            gaps = [targets[0]] + [targets[k] - targets[k - 1] for k in range(1, n_energies)]
            # inc = 5.0 + 4.0 * softplus(raw) => softplus(raw) = (gap - 5.0) / 4.0
            raw_init = torch.tensor([_inv_softplus(max((g - 5.0) / 4.0, 0.25)) for g in gaps], dtype=torch.float32)
            self.ce_quad_raw = nn.Parameter(raw_init[None, :].expand(n_domains, n_energies).clone())
            self.quad_pi_logits = nn.Parameter(torch.zeros(n_domains, n_energies))
        else:
            self.ce_quad_raw = None
            self.quad_pi_logits = None
        # Optional v3: learned energy-dependent mixture weights for stepped-CE scans (2 scalars/domain, zero-init = uniform)
        if learned_stepped_weights:
            self.step_pi_w = nn.Parameter(torch.zeros(n_domains, 2))
        else:
            self.step_pi_w = None
        # 2. Smooth 4-DOF mass transmission T_dom(rho) anchored T(0.5) = 0 (4 scalars/domain, zero-init).
        self.trans_w = nn.Parameter(torch.zeros(n_domains, N_TRANS_BASIS))
        # 3. Censored detection floor (2 scalars/domain; frozen when censored_floor=False).
        self.floor_shift = nn.Parameter(torch.zeros(n_domains), requires_grad=censored_floor)
        self.log_detect_slope = nn.Parameter(torch.full((n_domains,), math.log(0.5)), requires_grad=censored_floor)
        # 4. Mass-error calibration (4 scalars/domain).
        self.offset_ppm = nn.Parameter(torch.zeros(n_domains, 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((n_domains,), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.full((n_domains,), math.log(5e-4)))

    def quadrature_nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(ce_quad (D, K), log_pi_quad (D, K))` for `no_ce_quadrature=True`."""
        assert self.ce_quad_raw is not None and self.quad_pi_logits is not None
        inc = 5.0 + 4.0 * F.softplus(self.ce_quad_raw)
        ce_quad = torch.cumsum(inc, dim=-1).clamp(max=180.0)
        log_pi_quad = F.log_softmax(self.quad_pi_logits, dim=-1)
        return ce_quad, log_pi_quad

    def calibrate_ce(
        self, ce: torch.Tensor, precursor_mz: torch.Tensor, domain_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map raw NaN-padded `ce` `(S, MAX_CE_VALUES)` to `(ce_eff, live, log_pi, has_ce)` for `K_E` slots.

        Exact for `n_ce in {1, 2, 3}`; evenly spaced `[min, mid, max]` for `n_ce > 3`; permutation-invariant.
        When `no_ce_quadrature=True`, missing-CE scans marginalize across all `K_E` learned quadrature nodes.
        When `learned_stepped_weights=True`, stepped-CE scans weight energies smoothly by `ce_eff`.
        """
        K = self.n_energies
        dev = ce.device
        known = torch.isfinite(ce) & (ce > 0.0)
        n = known.sum(dim=1)  # (S,)
        srt = torch.sort(torch.where(known, ce.float(), torch.full_like(ce.float(), float("inf"))), dim=1).values
        k = torch.arange(K, device=dev)
        if K == 1:
            pick = torch.zeros((ce.shape[0], 1), dtype=torch.long, device=dev)
        else:
            spread = torch.round(k[None, :] * (n[:, None] - 1).clamp(min=0) / (K - 1)).long()
            pick = torch.where(n[:, None] > K, spread, k[None, :]).clamp(max=ce.shape[1] - 1)
        has_any = n > 0
        e_raw = torch.where(has_any[:, None] & (k[None, :] < n.clamp(max=K)[:, None]), torch.take_along_dim(srt, pick, 1), 0.0)
        dom = domain_id.long()
        scale = _dom_lookup(F.softplus(self.ce_scale_raw), dom)
        gamma = _dom_lookup(1.2 * torch.sigmoid(self.ce_gamma_raw), dom)
        shift_div = 20.0 / self.ce_param_temp
        shift = _dom_lookup(20.0 * torch.tanh(self.ce_shift_raw / shift_div), dom)
        mass_fac = (precursor_mz.float().clamp(min=50.0) / 500.0).pow(-gamma)
        calibrated = ((scale * mass_fac)[:, None] * e_raw + shift[:, None]).clamp(min=0.0, max=200.0)

        live_known = k[None, :] < n.clamp(max=K)[:, None]
        if self.learned_stepped_weights:
            assert self.step_pi_w is not None
            u_e = (calibrated - 40.0) / 40.0
            sw = _dom_lookup(self.step_pi_w, dom)  # (S, 2)
            raw_pi = 2.0 * torch.tanh((sw[:, 0:1] * u_e + sw[:, 1:2] * u_e.square()) / 2.0)
            z_pi = safe_row_lse(raw_pi, live_known)
            z_safe = torch.where(torch.isfinite(z_pi), z_pi, torch.zeros_like(z_pi))
            log_pi_known = torch.where(live_known, raw_pi - z_safe[:, None], torch.full_like(calibrated, -torch.inf))
        else:
            n_act_k = live_known.sum(dim=1).clamp(min=1).float()
            log_pi_known = torch.where(live_known, -torch.log(n_act_k)[:, None], torch.full_like(calibrated, -torch.inf))

        if self.no_ce_quadrature:
            ce_quad_tbl, log_pi_quad_tbl = self.quadrature_nodes()
            ce_missing = _dom_lookup(ce_quad_tbl, dom)  # (S, K)
            log_pi_missing = _dom_lookup(log_pi_quad_tbl, dom)  # (S, K)
            live_missing = torch.ones_like(live_known)
        else:
            ce0_div = 30.0 / self.ce_param_temp
            ce0 = _dom_lookup(30.0 + 30.0 * torch.tanh(self.ce_default_raw / ce0_div), dom).clamp(min=0.0, max=200.0)
            ce_missing = ce0[:, None].expand_as(calibrated)
            live_missing = (k[None, :] == 0).expand_as(live_known)
            log_pi_missing = torch.where(live_missing, torch.zeros_like(calibrated), torch.full_like(calibrated, -torch.inf))

        ce_eff = torch.where(has_any[:, None], calibrated, ce_missing)
        live = torch.where(has_any[:, None], live_known, live_missing)
        log_pi = torch.where(has_any[:, None], log_pi_known, log_pi_missing)
        return ce_eff, live, log_pi, has_any.float()

    def transmission(
        self,
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        row_spec: torch.Tensor,
        domain_id: torch.Tensor,
        *,
        presorted: bool = True,
    ) -> torch.Tensor:
        """Smooth 4-DOF mass transmission `T_dom(rho)` `(R,)` float32, anchored `T(0.5) == 0`, bounded `[-4, 4]`."""
        rs = row_spec.long()
        pmz = gather(spec_pmz.float().clamp(min=1.0)[:, None], rs, presorted=presorted)[:, 0]
        rho = (row_mass.float() / pmz).clamp(min=0.0, max=1.0)
        u = 2.0 * rho - 1.0  # [-1, 1], 0 at rho = 0.5
        u2 = u * u
        basis = torch.stack((u, u2, u * (u2 - 0.5), u2 * (u2 - 1.0)), dim=-1)  # (R, 4), all 0 at u=0
        # Atomic-free: map domain -> spectrum via one-hot matmul, then presorted gather to rows!
        spec_w = _dom_lookup(self.trans_w, domain_id.long())  # (S, 4)
        w = gather(spec_w, rs, presorted=presorted)  # (R, 4)
        raw = (basis * w).sum(dim=-1)
        return 4.0 * torch.tanh(raw / 4.0)

    def floor_params(self, f_obs: torch.Tensor, domain_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-spectrum `(log_f_eff (S,), sigma_det (S,))` anchored to `f_obs`."""
        dom = domain_id.long()
        shift = _dom_lookup(1.5 * torch.tanh(self.floor_shift / 1.5), dom)
        log_f_eff = torch.log(f_obs.float().clamp(min=1e-4)) + shift
        sigma_det = _dom_lookup(torch.exp(self.log_detect_slope.clamp(min=-1.5, max=1.5)), dom)
        return log_f_eff, sigma_det


_DUAL_OBSERVE_TRITON = None


def _get_dual_observe_triton():
    """Lazy-compiled Triton kernels fusing Pass 1 & Pass 2 of `combine_energies_dual_observe`.

    Eliminates ~45 eager elementwise kernels and ~2.5 GB of intermediate HBM traffic per call
    at <= 1e-6 FP32 parity for K in {1, 2, 3} and ITEMS == 16.
    """
    global _DUAL_OBSERVE_TRITON
    if _DUAL_OBSERVE_TRITON is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _dual_pass1_kernel(
            rl_ptr,
            iv_ptr,
            trans_ptr,
            out_ptr,
            R,
            stride_k,
            K_C: tl.constexpr,
            ITEMS_C: tl.constexpr,
            ITEMS_PAD: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = r < R
            r64 = r.to(tl.int64)
            j = tl.arange(0, ITEMS_PAD)
            mask_j = j < ITEMS_C
            mask_rj = mask_r[:, None] & mask_j[None, :]
            iv_r = tl.load(iv_ptr + r64, mask=mask_r, other=0).to(tl.int64)
            iv_bit = (((iv_r[:, None] >> j[None, :].to(tl.int64)) & 1) != 0) & mask_j[None, :]
            tr_r = tl.load(trans_ptr + r64, mask=mask_r, other=0.0).to(tl.float32)
            neg_inf = float("-inf")
            for k in tl.static_range(K_C):
                rl = tl.load(
                    rl_ptr + k * stride_k + r64[:, None] * ITEMS_C + j[None, :],
                    mask=mask_rj,
                    other=neg_inf,
                ).to(tl.float32)
                fin = mask_j[None, :] & (rl == rl) & (rl > -3.4e38) & (rl < 3.4e38)
                lk_a = tl.where(fin, rl + tr_r[:, None], neg_inf)
                m_a = tl.max(lk_a, axis=1)
                has_a = (m_a == m_a) & (m_a > -3.4e38) & (m_a < 3.4e38)
                ok_a = fin & has_a[:, None]
                s_a = tl.sum(tl.where(ok_a, tl.exp(tl.where(ok_a, lk_a - m_a[:, None], 0.0)), 0.0), axis=1)
                lse_a = tl.where(has_a & (s_a > 0.0), m_a + tl.log(tl.where(s_a > 0.0, s_a, 1.0)), neg_inf)
                tl.store(out_ptr + r64 * (2 * K_C) + k, lse_a, mask=mask_r)

                vk = fin & iv_bit
                lk_i = tl.where(vk, rl + tr_r[:, None], neg_inf)
                m_i = tl.max(lk_i, axis=1)
                has_i = (m_i == m_i) & (m_i > -3.4e38) & (m_i < 3.4e38)
                ok_i = vk & has_i[:, None]
                s_i = tl.sum(tl.where(ok_i, tl.exp(tl.where(ok_i, lk_i - m_i[:, None], 0.0)), 0.0), axis=1)
                lse_i = tl.where(has_i & (s_i > 0.0), m_i + tl.log(tl.where(s_i > 0.0, s_i, 1.0)), neg_inf)
                tl.store(out_ptr + r64 * (2 * K_C) + (K_C + k), lse_i, mask=mask_r)

        @triton.jit
        def _dual_pass2_kernel(
            rl_ptr,
            iv_ptr,
            trans_ptr,
            rs_ptr,
            live_ptr,
            lpi_ptr,
            z_ptr,
            out_all_ptr,
            out_iv_ptr,
            out_viv_ptr,
            out_vall_ptr,
            R,
            stride_k,
            K_C: tl.constexpr,
            ITEMS_C: tl.constexpr,
            ITEMS_PAD: tl.constexpr,
            WRITE_VALID_ALL: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = r < R
            r64 = r.to(tl.int64)
            j = tl.arange(0, ITEMS_PAD)
            mask_j = j < ITEMS_C
            mask_rj = mask_r[:, None] & mask_j[None, :]
            rs_r = tl.load(rs_ptr + r64, mask=mask_r, other=0).to(tl.int64)
            iv_r = tl.load(iv_ptr + r64, mask=mask_r, other=0).to(tl.int64)
            iv_bit = (((iv_r[:, None] >> j[None, :].to(tl.int64)) & 1) != 0) & mask_j[None, :]
            tr_r = tl.load(trans_ptr + r64, mask=mask_r, other=0.0).to(tl.float32)

            neg_inf = float("-inf")
            m_a = tl.full((BLOCK_R, ITEMS_PAD), neg_inf, dtype=tl.float32)
            s_a = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.float32)
            v_a = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.int1)
            any_la = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.int1)

            m_i = tl.full((BLOCK_R, ITEMS_PAD), neg_inf, dtype=tl.float32)
            s_i = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.float32)
            v_i = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.int1)
            any_li = tl.zeros((BLOCK_R, ITEMS_PAD), dtype=tl.int1)

            for k in tl.static_range(K_C):
                rl = tl.load(
                    rl_ptr + k * stride_k + r64[:, None] * ITEMS_C + j[None, :],
                    mask=mask_rj,
                    other=neg_inf,
                ).to(tl.float32)
                lk_flag = tl.load(live_ptr + rs_r * K_C + k, mask=mask_r, other=0) != 0
                lpi = tl.load(lpi_ptr + rs_r * K_C + k, mask=mask_r, other=0.0).to(tl.float32)
                pi_eff = tl.where(lk_flag, lpi, 0.0)
                za = tl.load(z_ptr + rs_r * (2 * K_C) + k, mask=mask_r, other=0.0).to(tl.float32)
                zi = tl.load(z_ptr + rs_r * (2 * K_C) + (K_C + k), mask=mask_r, other=0.0).to(tl.float32)

                fin = mask_j[None, :] & (rl == rl) & (rl > -3.4e38) & (rl < 3.4e38)
                la = lk_flag[:, None] & fin
                li = la & iv_bit
                any_la = any_la | la
                any_li = any_li | li

                ta = rl + tr_r[:, None] - za[:, None] + pi_eff[:, None]
                ta_ok = la & (ta == ta) & (ta > -3.4e38) & (ta < 3.4e38)
                new_m_a = tl.where(ta_ok, tl.maximum(m_a, ta), m_a)
                s_a = tl.where(v_a, s_a * tl.exp(tl.where(v_a, m_a - new_m_a, -1e9)), 0.0) + tl.where(
                    ta_ok, tl.exp(tl.where(ta_ok, ta - new_m_a, -1e9)), 0.0
                )
                m_a = new_m_a
                v_a = v_a | ta_ok

                ti = rl + tr_r[:, None] - zi[:, None] + pi_eff[:, None]
                ti_ok = li & (ti == ti) & (ti > -3.4e38) & (ti < 3.4e38)
                new_m_i = tl.where(ti_ok, tl.maximum(m_i, ti), m_i)
                s_i = tl.where(v_i, s_i * tl.exp(tl.where(v_i, m_i - new_m_i, -1e9)), 0.0) + tl.where(
                    ti_ok, tl.exp(tl.where(ti_ok, ti - new_m_i, -1e9)), 0.0
                )
                m_i = new_m_i
                v_i = v_i | ti_ok

            lp_a = tl.where(v_a & (s_a > 0.0), m_a + tl.log(tl.where(s_a > 0.0, s_a, 1.0)), neg_inf)
            lp_i = tl.where(v_i & (s_i > 0.0), m_i + tl.log(tl.where(s_i > 0.0, s_i, 1.0)), neg_inf)
            tl.store(out_all_ptr + r64[:, None] * ITEMS_C + j[None, :], lp_a, mask=mask_rj)
            tl.store(out_iv_ptr + r64[:, None] * ITEMS_C + j[None, :], lp_i, mask=mask_rj)
            tl.store(out_viv_ptr + r64[:, None] * ITEMS_C + j[None, :], any_li, mask=mask_rj)
            if WRITE_VALID_ALL:
                tl.store(out_vall_ptr + r64[:, None] * ITEMS_C + j[None, :], any_la, mask=mask_rj)

        _DUAL_OBSERVE_TRITON = (_dual_pass1_kernel, _dual_pass2_kernel)
    return _DUAL_OBSERVE_TRITON


_ENERGY_FUSED_TRITON = None


def _get_energy_fused_triton():
    """Lazy-compiled Triton kernels fusing Head-1/Forward-v5 pair-chunk FiLM+GELU and LayerNorm+GELU+item_out+tanh.

    Cuts per-chunk HBM traffic ~8.5x (eliminating `sb_spec` gather, `hp_c` write/read, `gb_k` gather,
    FP32 intermediate GELU/LayerNorm/GELU buffers, and `torch.cat(per_k_c)`), while matching exact FP32
    LayerNorm + erf GELU + `item_out` (`ieee` FP32 dot) + `LOGIT_CAP * tanh(raw / LOGIT_CAP)`.
    """
    global _ENERGY_FUSED_TRITON
    if _ENERGY_FUSED_TRITON is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _film_gelu_gather_kernel(
            proj_ptr,
            pf_ptr,
            ps_ptr,
            sc_ptr,
            b_ptr,
            out_ptr,
            N,
            stride_proj,
            stride_s,
            stride_out,
            D: tl.constexpr,
            BLOCK_R: tl.constexpr,
        ):
            r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = r < N
            d = tl.arange(0, D)
            pf = tl.load(pf_ptr + r, mask=mask_r, other=0).to(tl.int64)
            ps = tl.load(ps_ptr + r, mask=mask_r, other=0).to(tl.int64)
            px = tl.load(
                proj_ptr + pf[:, None] * stride_proj + d[None, :],
                mask=mask_r[:, None],
                other=0.0,
            ).to(tl.float32)
            sc = tl.load(
                sc_ptr + ps[:, None] * stride_s + d[None, :],
                mask=mask_r[:, None],
                other=0.0,
            ).to(tl.float32)
            bi = tl.load(
                b_ptr + ps[:, None] * stride_s + d[None, :],
                mask=mask_r[:, None],
                other=0.0,
            ).to(tl.float32)
            x = px * sc + bi
            g = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865475))
            tl.store(
                out_ptr + r.to(tl.int64)[:, None] * stride_out + d[None, :],
                g.to(out_ptr.dtype.element_ty),
                mask=mask_r[:, None],
            )

        @triton.jit
        def _ln_gelu_out_cap_kernel(
            y_ptr,
            ln_w_ptr,
            ln_b_ptr,
            out_w_t_ptr,
            out_b_ptr,
            dst_ptr,
            N,
            stride_y,
            stride_dst,
            col_off,
            eps,
            logit_cap,
            D: tl.constexpr,
            ITEMS_C: tl.constexpr,
            BLOCK_R: tl.constexpr,
            BLOCK_J: tl.constexpr,
        ):
            r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
            mask_r = r < N
            r64 = r.to(tl.int64)
            d = tl.arange(0, D)
            y = tl.load(
                y_ptr + r64[:, None] * stride_y + d[None, :],
                mask=mask_r[:, None],
                other=0.0,
            ).to(tl.float32)
            mean = tl.sum(y, axis=1) / D
            diff = y - mean[:, None]
            var = tl.sum(diff * diff, axis=1) / D
            rstd = 1.0 / tl.sqrt(var + eps)
            ln_w = tl.load(ln_w_ptr + d).to(tl.float32)
            ln_b = tl.load(ln_b_ptr + d).to(tl.float32)
            h = diff * rstd[:, None] * ln_w[None, :] + ln_b[None, :]
            hk = 0.5 * h * (1.0 + tl.erf(h * 0.7071067811865475))
            for j0 in tl.static_range(0, ITEMS_C, BLOCK_J):
                j = j0 + tl.arange(0, BLOCK_J)
                mask_j = j < ITEMS_C
                w_t = tl.load(
                    out_w_t_ptr + d[:, None] * ITEMS_C + j[None, :],
                    mask=mask_j[None, :],
                    other=0.0,
                ).to(tl.float32)
                b_o = tl.load(out_b_ptr + j, mask=mask_j, other=0.0).to(tl.float32)
                raw = tl.dot(hk, w_t, input_precision="ieee") + b_o[None, :]
                z = raw / logit_cap
                az = tl.abs(z)
                e = tl.exp(-2.0 * az)
                th = (1.0 - e) / (1.0 + e)
                capped = logit_cap * tl.where(z >= 0.0, th, -th)
                tl.store(
                    dst_ptr + r64[:, None] * stride_dst + (col_off + j[None, :]),
                    capped,
                    mask=mask_r[:, None] & mask_j[None, :],
                )

        _ENERGY_FUSED_TRITON = (_film_gelu_gather_kernel, _ln_gelu_out_cap_kernel)
    return _ENERGY_FUSED_TRITON


class ForwardPhysicsV5(FragmentEncoding, nn.Module):
    """Domain-blind physics forward model with stepped-CE mixture and bilateral censored-spectrum likelihood."""

    def __init__(self, cfg: PhysicsV5Config):
        super().__init__()
        self.cfg = cfg
        self.pair_lse_backend = "scatter"
        self.mol = MoleculeEncoder(cfg)
        self.base_cond = BaseChemCondition(cfg)
        self._build_pooling(cfg)
        self._build_pair_v5(cfg)
        self._build_query_pooling(cfg)
        self.obs = InstrumentObservationHead(
            len(DOMAINS),
            n_energies=cfg.n_energies,
            ce_param_temp=cfg.ce_param_temp,
            censored_floor=cfg.censored_floor,
            no_ce_quadrature=cfg.no_ce_quadrature,
            learned_stepped_weights=cfg.learned_stepped_weights,
        )
        if cfg.ce_noise_summary:
            d = cfg.d_model
            self.ce_noise_proj = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.ce_noise_proj[-1].weight)
            nn.init.zeros_(self.ce_noise_proj[-1].bias)
        else:
            self.ce_noise_proj = None
        self.latent_ce = ForwardLatentCEEstimator(n_energies=cfg.n_energies) if cfg.use_latent_ce else None

    def _build_pair_v5(self, cfg: PhysicsV5Config) -> None:
        d, dp = cfg.d_model, cfg.d_pair
        self.frag_proj = nn.Linear(d, dp)
        if cfg.frag_layers:
            self.frag_set = nn.ModuleList(
                FragmentCascadeBlock(
                    dp,
                    cfg.frag_heads,
                    cfg.ffn_mult,
                    cfg.qk_norm,
                    cfg.zero_init,
                    cfg.relu2,
                    ssmax=cfg.frag_cascade_scale,
                    exact_dag=cfg.frag_cascade_dag,
                )
                for _ in range(cfg.frag_layers)
            )
            if cfg.frag_cascade_dag is not True:
                self.register_buffer("cascade_byte_table", _build_byte_table(), persistent=True)
        else:
            self.frag_set = nn.ModuleList()
        self.film = nn.Linear(d, 2 * dp)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden_pre = nn.Sequential(nn.GELU(), nn.Linear(dp, dp), nn.LayerNorm(dp))
        self.energy_cond = EnergyFiLM(dp)
        self.item_out = nn.Linear(dp, ITEMS)
        self.peak_noise = PeakNoise(cfg)

    @property
    def per_peak_noise(self) -> bool:
        return True

    @property
    def output_layers(self):
        if self.latent_ce is not None:
            return (self.item_out, self.latent_ce.trunk[3])
        return (self.item_out,)

    def fragment_context(self, x: torch.Tensor, batch: dict[str, torch.Tensor], glob: torch.Tensor) -> torch.Tensor:
        if not self.cfg.frag_layers:
            return x
        fm, lo, hi = batch["frag_mol"], batch["frag_lo"], batch["frag_hi"]
        chunk_len = lo.shape[0] // batch["chunk_row"].shape[0]
        x = x.float()
        ctx = CascadeContext.build(
            fm,
            lo,
            hi,
            batch["mol_atoms"],
            batch["frag_formula"],
            batch["frag_cuts"],
            chunk_len,
            glob.shape[0],
            batch["formula_vec"].shape[0],
            None if self.cfg.frag_cascade_dag is True else self.cascade_byte_table,
            scale_invariant=self.cfg.frag_cascade_scale,
            asymmetric=self.cfg.frag_cascade_asym,
            exact_dag=self.cfg.frag_cascade_dag,
            head_dim=self.cfg.d_pair // self.cfg.frag_heads,
        )
        use_ckpt = self.cfg.checkpoint_cascade and self.training and torch.is_grad_enabled()
        for block in self.frag_set:
            if use_ckpt:
                x = rematerialize(
                    lambda t, _b=block: _b(t, ctx), x, use_reentrant=False, preserve_rng_state=False
                )
            else:
                x = block(x, ctx)
        return x

    def _energy_capped(
        self,
        h_in: torch.Tensor,
        gamma_k: torch.Tensor,
        beta_k: torch.Tensor,
        pair_spec: torch.Tensor,
        *,
        scale_precomputed: bool = False,
        presorted: bool = False,
    ) -> torch.Tensor:
        gb = gather(torch.cat((gamma_k, beta_k), dim=-1), pair_spec, presorted=presorted)
        gk, bk = gb.chunk(2, dim=-1)
        scale = gk if scale_precomputed else (1.0 + torch.tanh(gk))
        mod = h_in * scale + bk
        hk = F.gelu(self.item_hidden_pre(mod)) if self.cfg.energy_before_hidden else F.gelu(mod)
        with torch.autocast(hk.device.type, enabled=False):
            raw = self.item_out(hk.float())
            return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    @staticmethod
    def _fused_energy_triton_blocks(dp: int, device: torch.device) -> tuple[int, int, int, int]:
        """Return `(block_g, block_ln, block_j, required_smem_bytes)` sized safely for `device`.

        Tiled `BLOCK_J = 16` requires exact shared memory `4 * (block_ln + block_j) * dp` bytes on SM75+
        (`24 KiB` for `D=128`, `32–48 KiB` for `D=256`, `64 KiB` for `D=512`).
        """
        props = torch.cuda.get_device_properties(device)
        max_smem = int(getattr(props, "shared_memory_per_block", 49152))
        block_g = 32 if dp <= 256 else 16
        block_j = 16
        # Keep BLOCK_R=16 for D>=256 so (BLOCK_R, D) float32 stays in registers without local-memory spills.
        block_ln = 32 if (dp <= 128 and 4 * (32 + block_j) * dp < max_smem) else 16
        req_smem = 4 * (block_ln + block_j) * dp
        return block_g, block_ln, block_j, req_smem

    def _can_use_fused_energy_triton(self, projected: torch.Tensor) -> bool:
        if not (projected.is_cuda and (not torch.is_grad_enabled()) and self.cfg.energy_before_hidden):
            return False
        dp = int(projected.shape[-1])
        if dp not in (64, 128, 256, 512) or not (1 <= ITEMS <= 64):
            return False
        props = torch.cuda.get_device_properties(projected.device)
        max_smem = int(getattr(props, "shared_memory_per_block_optin", getattr(props, "shared_memory_per_block", 49152)))
        base_smem = int(getattr(props, "shared_memory_per_block", 49152))
        # Stay strictly within hardware default shared memory on SM<80 (T4 SM75 = 48 KiB default / 64 KiB opt-in).
        smem_budget = base_smem if int(getattr(props, "major", 0)) < 8 else max_smem
        _, _, _, req_smem = self._fused_energy_triton_blocks(dp, projected.device)
        if req_smem > smem_budget:
            return False
        seq = self.item_hidden_pre
        return (
            isinstance(seq, nn.Sequential)
            and len(seq) == 3
            and isinstance(seq[0], nn.GELU)
            and getattr(seq[0], "approximate", "none") == "none"
            and isinstance(seq[1], nn.Linear)
            and isinstance(seq[2], nn.LayerNorm)
            and seq[1].in_features == dp
            and seq[1].out_features == dp
            and seq[2].weight is not None
            and seq[2].bias is not None
            and isinstance(self.item_out, nn.Linear)
            and self.item_out.in_features == dp
            and self.item_out.out_features == ITEMS
            and self.item_out.bias is not None
        )

    def _prepare_fused_energy_weights(self, projected: torch.Tensor):
        """Prepare once-per-batch contiguous weights for `_energy_capped_folded_into`."""
        lin_pre = self.item_hidden_pre[1]
        gemm_dtype = (
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else lin_pre.weight.dtype
        )
        ln = self.item_hidden_pre[2]
        w_pre = lin_pre.weight.to(gemm_dtype)
        b_pre = lin_pre.bias.to(gemm_dtype) if lin_pre.bias is not None else None
        ln_w = ln.weight.detach().float().contiguous()
        ln_b = ln.bias.detach().float().contiguous()
        out_w_t = self.item_out.weight.detach().float().t().contiguous()
        out_b = self.item_out.bias.detach().float().contiguous()
        return (gemm_dtype, w_pre, b_pre, ln_w, ln_b, float(ln.eps), out_w_t, out_b)

    def _energy_capped_folded_into(
        self,
        projected: torch.Tensor,
        pf: torch.Tensor,
        ps: torch.Tensor,
        eff_scales: list[torch.Tensor],
        eff_betas: list[torch.Tensor],
        weights_pack,
    ) -> torch.Tensor:
        """Fused folded-FiLM -> GELU -> Linear -> LayerNorm -> GELU -> item_out -> cap for all active energies."""
        import triton

        film_gelu_k, ln_gelu_out_k = _get_energy_fused_triton()
        gemm_dtype, w_pre, b_pre, ln_w, ln_b, ln_eps, out_w_t, out_b = weights_pack
        N = int(pf.shape[0])
        D = int(projected.shape[-1])
        n_ak = len(eff_scales)
        out_capped = torch.empty((N, n_ak * ITEMS), device=projected.device, dtype=torch.float32)
        if N == 0 or n_ak == 0:
            return out_capped
        u_buf = torch.empty((N, D), device=projected.device, dtype=gemm_dtype)
        block_g, block_ln, block_j, _ = self._fused_energy_triton_blocks(D, projected.device)
        grid_g = (triton.cdiv(N, block_g),)
        grid_ln = (triton.cdiv(N, block_ln),)
        proj_c = projected if projected.is_contiguous() else projected.contiguous()
        pf_c = pf if pf.is_contiguous() else pf.contiguous()
        ps_c = ps if ps.is_contiguous() else ps.contiguous()
        for ak_i in range(n_ak):
            sc_k = eff_scales[ak_i].contiguous()
            b_k = eff_betas[ak_i].contiguous()
            film_gelu_k[grid_g](
                proj_c,
                pf_c,
                ps_c,
                sc_k,
                b_k,
                u_buf,
                N,
                proj_c.stride(0),
                sc_k.stride(0),
                u_buf.stride(0),
                D=D,
                BLOCK_R=block_g,
                num_warps=4,
            )
            with torch.autocast("cuda", enabled=False):
                y = F.linear(u_buf, w_pre, b_pre)
            y_c = y if y.is_contiguous() else y.contiguous()
            ln_gelu_out_k[grid_ln](
                y_c,
                ln_w,
                ln_b,
                out_w_t,
                out_b,
                out_capped,
                N,
                y_c.stride(0),
                out_capped.stride(0),
                ak_i * ITEMS,
                ln_eps,
                float(LOGIT_CAP),
                D=D,
                ITEMS_C=ITEMS,
                BLOCK_R=block_ln,
                BLOCK_J=block_j,
                num_warps=4,
            )
        return out_capped

    def chem_energy_logits(
        self,
        batch: dict[str, torch.Tensor],
        ce_eff: torch.Tensor,
        has_ce: torch.Tensor,
        *,
        presorted: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure domain-blind chemistry: returns `(row_logits_k (K_E, R, ITEMS), glob, cond_base)`.

        Zero `domain_id` and zero `lib_id` enter this method.
        """
        frag, glob = self.fragment_states(batch)
        with torch.autocast(frag.device.type, enabled=False):
            cond_base = self.base_cond(batch["adduct_id"], batch["mode"], batch["precursor_mz"])
            gamma_base, beta_base = self.film(cond_base).chunk(2, dim=-1)
            gamma_e, beta_e = self.energy_cond(ce_eff, has_ce)  # (S, K_E, dp)
        row_spec = batch["row_spec"]
        pair_row = batch["pair_row"]
        pair_spec = row_spec[pair_row]
        R = row_spec.shape[0]
        projected = self.frag_proj(frag)
        if self.cfg.frag_layers:
            projected = self.fragment_context(projected, batch, glob)
        pair_x = projected[batch["pair_frag"]]
        h_pair = pair_x * (1.0 + torch.tanh(gamma_base[pair_spec])) + beta_base[pair_spec]
        h_in = h_pair if self.cfg.energy_before_hidden else self.item_hidden_pre(h_pair)

        use_ckpt = self.cfg.checkpoint_energies and self.training and torch.is_grad_enabled()
        K = ce_eff.shape[1]
        per_k = []
        for k in range(K):
            gk, bk = gamma_e[:, k], beta_e[:, k]
            if use_ckpt:
                ck = rematerialize(self._energy_capped, h_in, gk, bk, pair_spec, use_reentrant=False)
            else:
                ck = self._energy_capped(h_in, gk, bk, pair_spec)
            per_k.append(ck)
        with torch.autocast(frag.device.type, enabled=False):
            capped_all = per_k[0] if K == 1 else torch.cat(per_k, dim=-1)  # (P, K * ITEMS)
            pooled = segment_lse_2d(capped_all, pair_row, R, presorted=presorted, all_finite=True)
            row_logits_k = pooled.view(R, K, ITEMS).permute(1, 0, 2)
        return row_logits_k, glob, cond_base

    def noise_logits(
        self,
        batch: dict[str, torch.Tensor],
        cond_base: torch.Tensor,
        ce_eff: torch.Tensor | None = None,
        live: torch.Tensor | None = None,
        has_ce: torch.Tensor | None = None,
        *,
        peak_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Candidate-blind per-peak noise gate logits `(Q,)` in FP32.

        When `ce_noise_summary=True`, domain enters strictly through `obs.calibrate_ce`'s low-DOF scalars.
        """
        with torch.autocast(cond_base.device.type, enabled=False):
            cond_noise = cond_base.float()
            if self.ce_noise_proj is not None and ce_eff is not None and live is not None and has_ce is not None:
                e = ce_eff.float()
                e_min = torch.where(live, e, torch.full_like(e, 1e9)).amin(dim=1)
                e_max = torch.where(live, e, torch.full_like(e, -1e9)).amax(dim=1)
                e_mean = torch.where(live, e, torch.zeros_like(e)).sum(dim=1) / live.sum(dim=1).clamp(min=1).float()
                feats = torch.stack(
                    (
                        has_ce.float(),
                        e_min / 100.0,
                        e_max / 100.0,
                        (e_max - e_min).clamp(min=0.0) / 100.0,
                        torch.log1p(e_mean.clamp(min=0.0)) / 5.0,
                    ),
                    dim=-1,
                )
                cond_noise = cond_noise + self.ce_noise_proj(feats)
            raw = self.peak_noise(batch["peak_feat"], batch["peak_spec"], cond_noise, peak_valid=peak_valid)
            return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)

    def combine_energies_and_observe(
        self,
        row_logits_k: torch.Tensor,
        iv: torch.Tensor,
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        row_spec: torch.Tensor,
        domain_id: torch.Tensor,
        live: torch.Tensor,
        log_pi: torch.Tensor,
        f_obs: torch.Tensor,
        *,
        presorted: bool = True,
        chunk_r: int = 250_000,
        trans: torch.Tensor | None = None,
        prune_live: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply smooth 4-DOF transmission, stepped-CE mixture, and censored detection floor.

        Returns `(log_P_det (R, ITEMS), item_valid_mask (R, ITEMS))` in float32.
        """
        dev = row_logits_k.device
        K, R, _ = row_logits_k.shape
        S = domain_id.shape[0]
        rs = row_spec.long()
        j = torch.arange(ITEMS, device=dev)
        item_valid = ((iv[:, None] >> j[None, :]) & 1) != 0
        # Dummy row R-1 keeps bit 0 valid for safe padding.
        if trans is None:
            trans = self.obs.transmission(row_mass, spec_pmz, rs, domain_id, presorted=presorted)  # (R,)
        if prune_live and not torch.is_grad_enabled() and not torch.compiler.is_compiling() and K > 1:
            live_k_any = live.any(dim=0).tolist()
            active_ks = [k for k, ok in enumerate(live_k_any) if ok]
            if active_ks and len(active_ks) < K:
                row_logits_k = row_logits_k[active_ks]
                live = live[:, active_ks]
                log_pi = log_pi[:, active_ks]
                K = len(active_ks)
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling() and chunk_r < R:
            # Exact chunked inference along independent row axis R to avoid >20 GiB (K, R, ITEMS) intermediates
            # on giant heavy-NP bags (e.g. H1 bag_id=13 with ~925k fragments x 12 scans).
            row_lse_k = torch.empty((K, R), device=dev, dtype=row_logits_k.dtype)
            for r0 in range(0, R, chunk_r):
                r1 = min(R, r0 + chunk_r)
                rl_c = row_logits_k[:, r0:r1, :]
                vk_c = item_valid[None, r0:r1, :] & torch.isfinite(rl_c)
                lk_c = torch.where(vk_c, rl_c, torch.zeros_like(rl_c)) + trans[None, r0:r1, None]
                row_lse_k[:, r0:r1] = safe_row_lse(lk_c, vk_c)
            spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), rs, S, presorted=presorted, all_finite=False)
            z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
            log_p_raw = torch.empty((R, ITEMS), device=dev, dtype=row_logits_k.dtype)
            valid_out = torch.empty((R, ITEMS), device=dev, dtype=torch.bool)
            for r0 in range(0, R, chunk_r):
                r1 = min(R, r0 + chunk_r)
                rl_c = row_logits_k[:, r0:r1, :]
                rs_c = rs[r0:r1]
                vk_c = item_valid[None, r0:r1, :] & torch.isfinite(rl_c)
                lk_c = torch.where(vk_c, rl_c, torch.zeros_like(rl_c)) + trans[None, r0:r1, None]
                row_z_c = z_safe[rs_c].transpose(0, 1)
                row_live_c = live[rs_c].transpose(0, 1)
                row_log_pi_c = log_pi[rs_c].transpose(0, 1)
                live_k_c = row_live_c[:, :, None] & vk_c
                pi_k_c = torch.where(row_live_c, row_log_pi_c, torch.zeros_like(row_log_pi_c))[:, :, None]
                term_k_c = lk_c - row_z_c[:, :, None] + pi_k_c
                if K == 1:
                    log_p_raw[r0:r1] = torch.where(
                        live_k_c[0] & torch.isfinite(term_k_c[0]), term_k_c[0], -torch.inf
                    )
                    valid_out[r0:r1] = live_k_c[0]
                else:
                    log_p_raw[r0:r1] = safe_dim_lse(term_k_c, live_k_c, dim=0)
                    valid_out[r0:r1] = live_k_c.any(dim=0)
        else:
            vk = item_valid[None, :, :] & torch.isfinite(row_logits_k)  # (K, R, ITEMS)
            lk = torch.where(vk, row_logits_k, torch.zeros_like(row_logits_k)) + trans[None, :, None]
            row_lse_k = safe_row_lse(lk, vk)  # (K, R)
            spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), rs, S, presorted=presorted, all_finite=False)  # (S, K)
            z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
            row_z = gather(z_safe, rs, presorted=presorted).transpose(0, 1)  # (K, R)
            row_live = live[rs].transpose(0, 1)  # (K, R)
            row_log_pi = gather(log_pi, rs, presorted=presorted).transpose(0, 1)  # (K, R)
            live_k = row_live[:, :, None] & vk  # (K, R, ITEMS)
            pi_k = torch.where(row_live, row_log_pi, torch.zeros_like(row_log_pi))[:, :, None]
            term_k = lk - row_z[:, :, None] + pi_k
            if (not torch.is_grad_enabled()) and K == 1:
                log_p_raw = torch.where(live_k[0] & torch.isfinite(term_k[0]), term_k[0], -torch.inf)
                valid_out = live_k[0]
            else:
                log_p_raw = safe_dim_lse(term_k, live_k, dim=0)  # (R, ITEMS)
                valid_out = live_k.any(dim=0)

        if not self.cfg.censored_floor:
            return log_p_raw, valid_out

        log_f_eff, sigma_det = self.obs.floor_params(f_obs, domain_id)
        row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
        row_sig = gather(sigma_det[:, None], rs, presorted=presorted)
        safe_raw = torch.where(valid_out, log_p_raw, torch.zeros_like(log_p_raw))
        log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
        det_unnorm = torch.where(valid_out, safe_raw + log_d, -torch.inf)
        det_row_lse = safe_row_lse(det_unnorm, valid_out)
        det_z = segment_lse_1d(det_row_lse, rs, S, presorted=presorted)
        det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
        log_p_det = torch.where(valid_out, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)
        return log_p_det, valid_out

    @torch.no_grad()
    def combine_energies_dual_observe(
        self,
        row_logits_k: torch.Tensor,
        iv: torch.Tensor,
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        row_spec: torch.Tensor,
        domain_id: torch.Tensor,
        live: torch.Tensor,
        log_pi: torch.Tensor,
        f_obs: torch.Tensor,
        *,
        presorted: bool = True,
        chunk_r: int = 250_000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused inference-only computation of BOTH `(log_p_all, log_p_det, item_valid)` in ONE pass.

        Exact 0.0 ULP match to calling `combine_energies_and_observe(..., all_bits)` followed by
        `combine_energies_and_observe(..., iv)`, sharing `transmission`, `lk`, `segment_lse_2d`,
        and skipping dead energy slots (`~live.any(dim=0)`).
        """
        dev = row_logits_k.device
        K, R, _ = row_logits_k.shape
        if R == 0:
            empty_f = torch.empty((0, ITEMS), device=dev, dtype=torch.float32)
            empty_b = torch.empty((0, ITEMS), device=dev, dtype=torch.bool)
            return empty_f, empty_f.clone(), empty_b
        S = domain_id.shape[0]
        rs = row_spec.long()
        trans = self.obs.transmission(row_mass, spec_pmz, rs, domain_id, presorted=presorted)  # (R,)

        if K > 1:
            live_k_any = live.any(dim=0).tolist()
            active_ks = [k for k, ok in enumerate(live_k_any) if ok]
            if active_ks and len(active_ks) < K:
                row_logits_k = row_logits_k[active_ks]
                live = live[:, active_ks]
                log_pi = log_pi[:, active_ks]
                K = len(active_ks)

        if (
            dev.type == "cuda"
            and (not torch.is_grad_enabled())
            and R > 0
            and (1 <= ITEMS <= 64)
            and K in (1, 2, 3)
            and row_logits_k.dtype == torch.float32
        ):
            import triton

            p1_kern, p2_kern = _get_dual_observe_triton()
            items_pad = max(16, 1 << (ITEMS - 1).bit_length())
            rl_c = row_logits_k.contiguous()
            iv_c = iv.to(torch.int64).contiguous()
            tr_c = trans.float().contiguous()
            rs_c = rs.contiguous()
            live_c = live.to(torch.uint8).contiguous()
            lpi_c = log_pi.float().contiguous()
            stride_k = int(rl_c.stride(0))
            row_lse_both = torch.empty((R, 2 * K), device=dev, dtype=torch.float32)
            block_r = 32 if items_pad > 32 else 64
            grid = (triton.cdiv(R, block_r),)
            p1_kern[grid](
                rl_c, iv_c, tr_c, row_lse_both, R, stride_k,
                K_C=K, ITEMS_C=ITEMS, ITEMS_PAD=items_pad, BLOCK_R=block_r,
            )

            spec_z_both = segment_lse_2d(row_lse_both, rs_c, S, presorted=presorted, all_finite=False)
            z_safe_both = torch.where(torch.isfinite(spec_z_both), spec_z_both, torch.zeros_like(spec_z_both)).contiguous()

            log_p_all = torch.empty((R, ITEMS), device=dev, dtype=torch.float32)
            log_p_iv = torch.empty((R, ITEMS), device=dev, dtype=torch.float32)
            valid_iv = torch.empty((R, ITEMS), device=dev, dtype=torch.bool)
            valid_all = torch.empty((R, ITEMS), device=dev, dtype=torch.bool) if self.cfg.censored_floor else valid_iv
            p2_kern[grid](
                rl_c,
                iv_c,
                tr_c,
                rs_c,
                live_c,
                lpi_c,
                z_safe_both,
                log_p_all,
                log_p_iv,
                valid_iv,
                valid_all,
                R,
                stride_k,
                K_C=K,
                ITEMS_C=ITEMS,
                ITEMS_PAD=items_pad,
                WRITE_VALID_ALL=bool(self.cfg.censored_floor),
                BLOCK_R=block_r,
            )
            if not self.cfg.censored_floor:
                return log_p_all, log_p_iv, valid_iv
        else:
            j = torch.arange(ITEMS, device=dev)
            item_valid = ((iv[:, None] >> j[None, :]) & 1) != 0
            # Pass 1: row_lse for BOTH all_bits and iv in a single chunked pass over row_logits_k
            row_lse_both = torch.empty((R, 2 * K), device=dev, dtype=row_logits_k.dtype)
            step_r = chunk_r if chunk_r < R else R
            for r0 in range(0, R, step_r):
                r1 = min(R, r0 + step_r)
                rl_c = row_logits_k[:, r0:r1, :]
                fin_c = torch.isfinite(rl_c)
                tr_c = trans[None, r0:r1, None]
                lk_all_c = torch.where(fin_c, rl_c, torch.zeros_like(rl_c)) + tr_c
                vk_iv_c = item_valid[None, r0:r1, :] & fin_c
                lk_iv_c = torch.where(vk_iv_c, rl_c, torch.zeros_like(rl_c)) + tr_c
                row_lse_both[r0:r1, :K] = safe_row_lse(lk_all_c, fin_c).transpose(0, 1)
                row_lse_both[r0:r1, K:] = safe_row_lse(lk_iv_c, vk_iv_c).transpose(0, 1)

            spec_z_both = segment_lse_2d(row_lse_both, rs, S, presorted=presorted, all_finite=False)
            z_safe_both = torch.where(torch.isfinite(spec_z_both), spec_z_both, torch.zeros_like(spec_z_both))
            z_all_safe = z_safe_both[:, :K]
            z_iv_safe = z_safe_both[:, K:]

            # Pass 2: compute log_p_raw_all and log_p_raw_iv together
            log_p_all = torch.empty((R, ITEMS), device=dev, dtype=row_logits_k.dtype)
            log_p_iv = torch.empty((R, ITEMS), device=dev, dtype=row_logits_k.dtype)
            valid_iv = torch.empty((R, ITEMS), device=dev, dtype=torch.bool)
            valid_all = torch.empty((R, ITEMS), device=dev, dtype=torch.bool) if self.cfg.censored_floor else None
            for r0 in range(0, R, step_r):
                r1 = min(R, r0 + step_r)
                rl_c = row_logits_k[:, r0:r1, :]
                rs_c = rs[r0:r1]
                fin_c = torch.isfinite(rl_c)
                tr_c = trans[None, r0:r1, None]
                lk_all_c = torch.where(fin_c, rl_c, torch.zeros_like(rl_c)) + tr_c
                vk_iv_c = item_valid[None, r0:r1, :] & fin_c
                lk_iv_c = torch.where(vk_iv_c, rl_c, torch.zeros_like(rl_c)) + tr_c

                row_live_c = live[rs_c].transpose(0, 1)
                row_log_pi_c = log_pi[rs_c].transpose(0, 1)
                pi_k_c = torch.where(row_live_c, row_log_pi_c, torch.zeros_like(row_log_pi_c))[:, :, None]
                rz_all_c = z_all_safe[rs_c].transpose(0, 1)[:, :, None]
                rz_iv_c = z_iv_safe[rs_c].transpose(0, 1)[:, :, None]

                live_all_c = row_live_c[:, :, None] & fin_c
                live_iv_c = row_live_c[:, :, None] & vk_iv_c
                term_all_c = lk_all_c - rz_all_c + pi_k_c
                term_iv_c = lk_iv_c - rz_iv_c + pi_k_c
                if K == 1:
                    log_p_all[r0:r1] = torch.where(
                        live_all_c[0] & torch.isfinite(term_all_c[0]), term_all_c[0], -torch.inf
                    )
                    log_p_iv[r0:r1] = torch.where(
                        live_iv_c[0] & torch.isfinite(term_iv_c[0]), term_iv_c[0], -torch.inf
                    )
                    valid_iv[r0:r1] = live_iv_c[0]
                    if valid_all is not None:
                        valid_all[r0:r1] = live_all_c[0]
                else:
                    log_p_all[r0:r1] = safe_dim_lse(term_all_c, live_all_c, dim=0)
                    log_p_iv[r0:r1] = safe_dim_lse(term_iv_c, live_iv_c, dim=0)
                    valid_iv[r0:r1] = live_iv_c.any(dim=0)
                    if valid_all is not None:
                        valid_all[r0:r1] = live_all_c.any(dim=0)

            if not self.cfg.censored_floor:
                return log_p_all, log_p_iv, valid_iv

        assert valid_all is not None
        log_f_eff, sigma_det = self.obs.floor_params(f_obs, domain_id)
        row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
        row_sig = gather(sigma_det[:, None], rs, presorted=presorted)

        def _apply_floor(lp_raw: torch.Tensor, v_out: torch.Tensor) -> torch.Tensor:
            safe_raw = torch.where(v_out, lp_raw, torch.zeros_like(lp_raw))
            log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
            det_unnorm = torch.where(v_out, safe_raw + log_d, -torch.inf)
            det_row_lse = safe_row_lse(det_unnorm, v_out)
            det_z = segment_lse_1d(det_row_lse, rs, S, presorted=presorted)
            det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
            return torch.where(v_out, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)

        return _apply_floor(log_p_all, valid_all), _apply_floor(log_p_iv, valid_iv), valid_iv

    def apply_latent_ce(
        self,
        ce_eff: torch.Tensor,
        log_pi: torch.Tensor,
        has_ce: torch.Tensor,
        domain_id: torch.Tensor,
        peak_mz: torch.Tensor,
        w_safe: torch.Tensor,
        peak_keep: torch.Tensor,
        peak_spec: torch.Tensor,
        spec_pmz: torch.Tensor,
        spec_charge: torch.Tensor,
        spec_valid: torch.Tensor,
        *,
        ce_true: torch.Tensor | None = None,
        presorted: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply amortized `ForwardLatentCEEstimator` strictly on missing-CE scans (`has_ce == 0`).

        Returns `(ce_eff_out, log_pi_out, ce_aux_per_spec)` where `ce_aux_per_spec` is SmoothL1 loss
        on known pre-dropout `ce_true > 0` scans (zeros when disabled or `ce_true is None`).
        """
        S = spec_valid.shape[0]
        if self.latent_ce is None:
            return ce_eff, log_pi, torch.zeros(S, device=ce_eff.device, dtype=torch.float32)

        breakdown_feat = compute_breakdown_features(
            peak_mz, w_safe, peak_keep, peak_spec, spec_pmz, spec_charge, presorted=presorted
        )
        ce_quad_tbl, log_pi_quad_tbl = self.obs.quadrature_nodes()
        dom = domain_id.long()
        base_ce = _dom_lookup(ce_quad_tbl, dom)
        base_lp = _dom_lookup(log_pi_quad_tbl, dom)
        ce_lat, lp_lat, ce_hat_aux = self.latent_ce(breakdown_feat, base_ce, base_lp)
        has_any = has_ce > 0.5
        ce_out = torch.where(has_any[:, None], ce_eff, ce_lat)
        lp_out = torch.where(has_any[:, None], log_pi, lp_lat)

        if ce_true is not None and self.cfg.ce_aux_weight > 0.0:
            with torch.no_grad():
                ce_t, _, lp_t, has_t = self.obs.calibrate_ce(ce_true, spec_pmz.float(), domain_id)
                pi_t = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp(max=0.0)), torch.zeros_like(lp_t))
                ce_target = (pi_t * ce_t).sum(dim=-1)
                ce_valid = (has_t > 0.5) & spec_valid.bool()
            raw_aux = F.smooth_l1_loss(ce_hat_aux / 50.0, ce_target / 50.0, beta=0.2, reduction="none")
            ce_aux_per_spec = torch.where(ce_valid, raw_aux, torch.zeros_like(raw_aux))
        else:
            ce_aux_per_spec = torch.zeros(S, device=ce_eff.device, dtype=torch.float32)
        return ce_out, lp_out, ce_aux_per_spec

    def censored_absence_score(
        self,
        log_p_det: torch.Tensor,
        item_valid: torch.Tensor,
        e_item: torch.Tensor,
        n_edges: torch.Tensor,
        row_spec: torch.Tensor,
        spec_valid: torch.Tensor,
        *,
        presorted: bool = True,
        e_peak: torch.Tensor | None = None,
        peak_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact smooth log-matched detectable mass `smooth_log_M_det (S,)` and `unmatched_mass (S,)`."""
        R, dev = log_p_det.shape[0], log_p_det.device
        S = spec_valid.shape[0]
        rs = row_spec.long()
        ei_use = e_item
        if peak_keep is not None and e_peak is not None:
            q_max = peak_keep.shape[0] - 1
            ep_ok = peak_keep[e_peak.long().clamp(min=0, max=q_max)]
            ei_use = torch.where(ep_ok, e_item, torch.full_like(e_item, (R - 1) * ITEMS))
        present_bits = item_presence(ei_use, n_edges, R, ITEMS)
        j = torch.arange(ITEMS, device=dev)
        matched = (((present_bits[:, None] >> j[None, :]) & 1) != 0) & item_valid
        row_match_lse = safe_row_lse(log_p_det, matched)
        raw_log_m = segment_lse_1d(row_match_lse, rs, S, presorted=presorted)
        has_match = torch.isfinite(raw_log_m) & spec_valid
        floor_v = self.cfg.absence_floor_nats
        shift = math.log1p(math.exp(floor_v))
        raw_safe = torch.where(has_match, raw_log_m.clamp(max=0.0), torch.full_like(raw_log_m, -100.0))
        floor_t = torch.full_like(raw_log_m, floor_v)
        smooth_log_m = torch.where(spec_valid, torch.logaddexp(raw_safe, floor_t) - shift, torch.zeros_like(raw_log_m))
        matched_prob = torch.where(has_match, torch.exp(raw_log_m.clamp(max=0.0)), torch.zeros_like(raw_log_m))
        unmatched_mass = torch.where(spec_valid, (1.0 - matched_prob).clamp(min=0.0, max=1.0), torch.zeros_like(raw_log_m))
        return smooth_log_m, unmatched_mass

    def forward_matched(
        self,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        *,
        edges: int,
        hits: int = 4,
        presorted: bool = True,
        ce_true: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass from expanded ragged batch `(batch, matching)` through exact matching & bilateral loss."""
        full = batch | matching
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        dev = indexed["row_spec"].device
        denoise_on = self.cfg.denoise_mode.strip().lower() not in ("", "raw", "none", "off")

        with torch.autocast(dev.type, enabled=False):
            peak_keep = spec_denoise_keep_mask(
                full["peak_mz"],
                batch["peak_w"],
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                self.cfg.denoise_mode,
                presorted=presorted,
            )
            w_safe, f_obs = grass_safe_weights(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                self.cfg.grass_tau,
                presorted=presorted,
                peak_keep=peak_keep if denoise_on else None,
            )
            ce_eff, live, log_pi, has_ce = self.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
            ce_eff, log_pi, ce_aux_per_spec = self.apply_latent_ce(
                ce_eff,
                log_pi,
                has_ce,
                indexed["domain_id"],
                full["peak_mz"],
                w_safe,
                peak_keep,
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                ce_true=ce_true,
                presorted=presorted,
            )

        row_logits_k, _glob, cond_base = self.chem_energy_logits(indexed, ce_eff, has_ce, presorted=presorted)
        t = self.noise_logits(
            indexed,
            cond_base,
            ce_eff=ce_eff,
            live=live,
            has_ce=has_ce,
            peak_valid=peak_keep if denoise_on else None,
        )

        with torch.autocast(dev.type, enabled=False):
            if dev.type == "cuda":
                iv, ep, ei, dm, emz, info = _compact_op(
                    full["row_mass"],
                    full["row_h"],
                    full["row_o"],
                    full["row_spec"],
                    full["spec_charge"],
                    full["spec_carrier_mass"],
                    full["spec_carrier_h"],
                    full["spec_pmz"],
                    full["spec_valid"],
                    full["peak_spec"],
                    full["peak_mz"],
                    edges,
                    hits,
                    None,
                    None,
                )
                log_p_det, item_valid = self.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=presorted,
                )
                transpose = torch.is_grad_enabled() and any(
                    x.requires_grad
                    for x in (log_p_det, t, self.obs.offset_ppm, self.obs.log_sigma_ppm, self.obs.log_sigma_abs)
                )
                edge_out, *_ = _edge_op(
                    log_p_det.contiguous(),
                    t.contiguous(),
                    iv,
                    full["row_spec"],
                    full["peak_spec"],
                    w_safe.contiguous(),
                    full["domain_id"],
                    full["mode"],
                    full["log_range"],
                    ep,
                    ei,
                    dm,
                    emz,
                    self.obs.offset_ppm,
                    self.obs.log_sigma_ppm,
                    self.obs.log_sigma_abs,
                    full["spec_valid"],
                    None,
                    True,
                    transpose,
                    False,
                )
                spec_ll, explained = edge_out[:, 0], edge_out[:, 1]
                n_edges, edge_overflow, hit_overflow = info[0], info[1], info[2]
            else:
                fields, info = match(full, edges, hits)
                fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
                iv = fields["item_valid"]
                log_p_det, item_valid = self.combine_energies_and_observe(
                    row_logits_k,
                    iv,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=presorted,
                )
                lik = mixture_likelihood(
                    (full | fields) | {"peak_w": w_safe},
                    log_p_det,
                    t,
                    self.obs.offset_ppm,
                    self.obs.log_sigma_ppm,
                    self.obs.log_sigma_abs,
                    per_peak=True,
                )
                spec_ll, explained = lik["spec_ll"], lik["explained"]
                ep = fields["e_peak"]
                ei = fields["e_item"]
                n_edges = info["edges"]
                edge_overflow = info["edge_overflow"]
                hit_overflow = info["hit_overflow"]

            smooth_log_m, unmatched_mass = self.censored_absence_score(
                log_p_det,
                item_valid,
                ei,
                n_edges,
                full["row_spec"],
                full["spec_valid"],
                presorted=presorted,
                e_peak=ep if denoise_on else None,
                peak_keep=peak_keep if denoise_on else None,
            )
            bilateral_ll = spec_ll + self.cfg.absence_weight * smooth_log_m

        return {
            "spec_ll": spec_ll,
            "smooth_log_m": smooth_log_m,
            "bilateral_ll": bilateral_ll,
            "ce_aux_loss": ce_aux_per_spec,
            "unmatched_mass": unmatched_mass,
            "explained": explained,
            "noise_gate": t.detach(),
            "edges": n_edges,
            "edge_overflow": edge_overflow,
            "hit_overflow": hit_overflow,
        }


class RaggedForwardV5(nn.Module):
    """Static-shape CUDA-graph / `torch.compile` wrapper for `ForwardPhysicsV5` on `RaggedShape` batches."""

    def __init__(self, model: ForwardPhysicsV5, shape, hits: int = 4, *, ce_missing: float = 0.35):
        super().__init__()
        from casmi.e2s.kpack import SIZE_BITS, size_class

        self.model = model
        self.shape = shape
        self.hits = size_class(hits, SIZE_BITS["hits"])
        self.ce_missing = ce_missing

    def _forward_tensor(self, v: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ce_true = None
        if self.training:
            ce_true_u = v["s_ce"]
            mask = (
                (v["ce_drop"] > 0)[:, None]
                if "ce_drop" in v
                else torch.rand((self.shape.uspectra, 1), device=v["s_ce"].device) < self.ce_missing
            )
            v = v | {"s_ce": v["s_ce"].masked_fill(mask, torch.nan)}
        batch, matching = expand(v, self.shape)
        if self.training and self.model.cfg.use_latent_ce and self.model.cfg.ce_aux_weight > 0.0:
            ce_true = torch.where(
                batch["spec_valid"][:, None],
                ce_true_u[matching["inst_spec"]],
                math.nan,
            )
        out = self.model.forward_matched(
            batch, matching, edges=self.shape.edges, hits=self.hits, presorted=True, ce_true=ce_true
        )
        if "fit_weight" in v:
            out["weighted_bilateral"] = (out["bilateral_ll"] * v["fit_weight"]).sum()
            out["weighted_ll"] = (out["spec_ll"] * v["fit_weight"]).sum()
            out["weighted_ce_aux"] = (out["ce_aux_loss"] * v["fit_weight"]).sum()
        else:
            out["weighted_ce_aux"] = out["ce_aux_loss"].sum()
        return out

    def _validate_forward(self, batch, *, amp_dtype=None):
        return "scatter"

    def _static_forward(self):
        return self._forward_tensor, self._validate_forward

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._forward_tensor(batch)
