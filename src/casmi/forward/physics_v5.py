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

from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.data.domains import DOMAINS
from casmi.e2s.gpumatch import columns, expand, match
from casmi.forward.cascade import CascadeContext, FragmentCascadeBlock, _build_byte_table
from casmi.forward.data import ITEM_MODES, ITEMS, ITEMS_V8, ITEMS_V10, items_for_mode
from casmi.forward.isotopes import ISOTOPES, WEIGHT_SUMS, order_log_shares, pair_weights
from casmi.forward.likelihood import mixture_likelihood
from casmi.forward.model import (
    _FP16_FRAGMENT_HIDDEN_TILE_BYTES,
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    ForwardConfig,
    FragmentEncoding,
    MoleculeEncoder,
    PeakNoise,
    _bounded_fragment_sum,
    multi_hot,
    rows_to_chunks,
)
from casmi.forward.pooling import fragment_attention
from casmi.kernels.energy_head import fused_film_gelu_multi_k, fused_ln_gelu_out_cap, fused_segment_lse_nd
from casmi.kernels.frag_mlp import fragment_mlp
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather, segment_amax, segment_pool, segment_sum
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import _compact_op, _edge_op
from casmi.spectra import MAX_CE_VALUES
from torch.library import triton_op, wrap_triton

I_C = ELEMENT_INDEX["C"]
I_H = ELEMENT_INDEX["H"]
I_N = ELEMENT_INDEX["N"]
I_O = ELEMENT_INDEX["O"]

LOCAL_FG_NAMES: tuple[str, ...] = (
    "aliphatic_OH",
    "phenolic_OH",
    "carboxyl_COOH",
    "ester_lactone",
    "ketone_aldehyde",
    "methoxy_OCH3",
    "ether_O",
    "glycosidic_OCO",
    "primary_amine",
    "amide",
    "ring_O_het",
    "alpha_CH_to_OH_or_CO",
)
N_LOCAL_FG: int = len(LOCAL_FG_NAMES)  # 12
N_LOCAL_FG_POOLED: int = N_LOCAL_FG * 3  # 36: inside (12), outside (12), cut_adjacent (12)

EV_DOMAINS = frozenset({"timstof", "qtof", "qqq"})
N_TRANS_BASIS = 4
N_BREAKDOWN_FEATURES = 9

# Forward-v7 Upgrade 1: ms-pred geometric abs-sines periods (period 2 = exact H parity / nitrogen rule)
ABS_SINE_PERIODS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

# Forward-v7 Upgrade 2: Enveda timsTOF exact integer ion-count floor & smooth shot-noise weighting
COUNT_DETECT_FLOOR_COUNTS: float = 9.0
COUNT_SHOT_NOISE_K0: float = 18.0
COUNT_SHOT_NOISE_W_MIN: float = 0.25
COUNT_RESID_ABS_TOL: float = 1e-2
COUNT_RESID_REL_TOL: float = 2.5e-7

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
    use_isotope_envelope: bool = False
    adducts: tuple[str, ...] = ()
    use_nl_abs_sines: bool = False
    use_count_noise: bool = False
    items_mode: str = "v8_42"
    use_local_fg: bool = False
    stepped_weight_mlp: bool = False

    def __post_init__(self):
        if isinstance(self.adducts, list):
            self.adducts = tuple(self.adducts)
        super().__post_init__()
        if self.items_mode not in ITEM_MODES:
            raise ValueError(f"items_mode must be one of {ITEM_MODES}, got {self.items_mode!r}")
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
        if self.use_isotope_envelope and not self.adducts:
            raise ValueError("use_isotope_envelope requires non-empty adducts tuple")
        if self.use_isotope_envelope and self.items_mode != "v8_42":
            raise ValueError("use_isotope_envelope is only supported with items_mode='v8_42'")


class _SafeRowLSE(torch.autograd.Function):
    """Row-wise masked logsumexp along last dim; backward uses exp(x - out) so only (x, mask, out) are saved."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask & torch.isfinite(x)
        has = valid.any(dim=-1)
        x_m = torch.where(valid, x, torch.full_like(x, -torch.inf))
        m = x_m.amax(dim=-1)
        m_safe = torch.where(has, m, torch.zeros_like(m))
        diff = torch.where(valid, x - m_safe.unsqueeze(-1), torch.zeros_like(x))
        s = torch.where(valid, torch.exp(diff), torch.zeros_like(x)).sum(dim=-1)
        out = torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf)
        ctx.save_for_backward(x, mask, out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, mask, out = ctx.saved_tensors
        valid = mask & torch.isfinite(x)
        has = valid.any(dim=-1)
        out_safe = torch.where(has, out, torch.zeros_like(out)).unsqueeze(-1)
        grad_safe = torch.where(has, grad, torch.zeros_like(grad)).unsqueeze(-1)
        w = torch.where(valid, torch.exp(torch.where(valid, x - out_safe, torch.zeros_like(x))), torch.zeros_like(x))
        return grad_safe * w, None


class _SafeDimLSE(torch.autograd.Function):
    """Masked logsumexp along `dim`; backward uses exp(x - out) so only (x, mask, out) are saved."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        valid = mask & torch.isfinite(x)
        has = valid.any(dim=dim)
        x_m = torch.where(valid, x, torch.full_like(x, -torch.inf))
        m = x_m.amax(dim=dim)
        m_safe = torch.where(has, m, torch.zeros_like(m))
        diff = torch.where(valid, x - m_safe.unsqueeze(dim), torch.zeros_like(x))
        s = torch.where(valid, torch.exp(diff), torch.zeros_like(x)).sum(dim=dim)
        out = torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf)
        ctx.save_for_backward(x, mask, out)
        ctx.dim = dim
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, mask, out = ctx.saved_tensors
        dim = ctx.dim
        valid = mask & torch.isfinite(x)
        has = valid.any(dim=dim)
        out_safe = torch.where(has, out, torch.zeros_like(out)).unsqueeze(dim)
        grad_safe = torch.where(has, grad, torch.zeros_like(grad)).unsqueeze(dim)
        w = torch.where(valid, torch.exp(torch.where(valid, x - out_safe, torch.zeros_like(x))), torch.zeros_like(x))
        return grad_safe * w, None, None


class _SafeDim0LSEWithRowBias(torch.autograd.Function):
    """Fused `safe_dim_lse(x + bias[:, :, None], row_live[:, :, None] & item_valid[None] & isfinite(x), dim=0)`.

    Avoids materializing `(K, R, ITEMS)` `lk`, `term_k`, `live_k`, `diff`, and `exp(diff)` intermediates (~2.0 GiB on b0/b1).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bias: torch.Tensor,
        item_valid: torch.Tensor,
        row_live: torch.Tensor,
    ) -> torch.Tensor:
        term = x + bias[:, :, None]
        valid = row_live[:, :, None] & item_valid[None, :, :] & torch.isfinite(x) & torch.isfinite(term)
        has = valid.any(dim=0)
        t_m = torch.where(valid, term, torch.full_like(term, -torch.inf))
        m = t_m.amax(dim=0)
        m_safe = torch.where(has, m, torch.zeros_like(m))
        diff = torch.where(valid, term - m_safe[None, :, :], torch.zeros_like(term))
        s = torch.where(valid, torch.exp(diff), torch.zeros_like(term)).sum(dim=0)
        out = torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m_safe, -torch.inf)
        ctx.save_for_backward(x, bias, item_valid, row_live, out)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, bias, item_valid, row_live, out = ctx.saved_tensors
        term = x + bias[:, :, None]
        valid = row_live[:, :, None] & item_valid[None, :, :] & torch.isfinite(x) & torch.isfinite(term)
        has = valid.any(dim=0)
        out_safe = torch.where(has, out, torch.zeros_like(out))[None, :, :]
        grad_safe = torch.where(has, grad, torch.zeros_like(grad))[None, :, :]
        w = torch.where(valid, torch.exp(torch.where(valid, term - out_safe, torch.zeros_like(term))), torch.zeros_like(term))
        d_term = grad_safe * w
        d_bias = d_term.sum(dim=-1)
        return d_term, d_bias, None, None


class _SegmentLSE2DAllFinite(torch.autograd.Function):
    """Exact atomic-free 2D segment logsumexp for finite inputs; saves `(exp_v, s, idx)` and skips `exp` in backward."""

    @staticmethod
    def forward(ctx, src: torch.Tensor, idx: torch.Tensor, size: int, presorted: bool) -> torch.Tensor:
        m = segment_amax(src, idx, size)
        exp_v = torch.exp(src - m[idx])
        s = segment_sum(exp_v, idx, size, presorted)
        has = s > 0
        out = torch.where(has, torch.log(torch.where(has, s, torch.ones_like(s))) + m, -torch.inf)
        ctx.save_for_backward(exp_v, s, idx)
        ctx.size = size
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        exp_v, s, idx = ctx.saved_tensors
        has = s > 0
        safe_s = torch.where(has, s, torch.ones_like(s))
        g_over_s = torch.where(has, grad / safe_s, torch.zeros_like(grad))
        inside = (idx >= 0) & (idx < ctx.size)
        d_src = g_over_s.index_select(0, idx.clamp(0, ctx.size - 1)) * exp_v * inside[:, None].to(exp_v.dtype)
        return d_src, None, None, None


def safe_row_lse(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Row-wise logsumexp over `mask` (last dim); all-False/non-finite rows return -inf with exact zero gradient."""
    return _SafeRowLSE.apply(x, mask)


def safe_dim_lse(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """NaN-safe logsumexp along `dim` over `mask`; all-False/non-finite slices return -inf with exact zero gradient."""
    return _SafeDimLSE.apply(x, mask, dim)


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
        if presorted and src.is_cuda:
            return fused_segment_lse_nd(src, idx, size, presorted=True)
        return _SegmentLSE2DAllFinite.apply(src, idx, size, presorted)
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

    with torch.no_grad():
        agg = segment_sum(
            torch.stack((keep.float(), torch.where(keep, w, torch.zeros_like(w))), dim=-1),
            ps,
            S,
            presorted=presorted,
        )
        use_filtered = (agg[:, 0] >= float(_DENOISE_MIN_PEAKS_KEEP)) & (agg[:, 1] > 0.0)
        return torch.where(use_filtered[ps], keep, valid_p)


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
    with torch.no_grad():
        S = spec_valid.shape[0]
        w = peak_w.float()
        ps = peak_spec.long()
        valid_p = spec_valid[ps] & (w > 0)
        if peak_keep is not None:
            valid_p = valid_p & peak_keep.bool()
        w_pos = torch.where(valid_p, w, torch.zeros_like(w))
        if tau > 0.0:
            max_w = segment_amax(w_pos, ps, S).clamp(min=1e-12)
            rel = (w_pos / max_w[ps]).square()
            raw = torch.where(valid_p, w_pos * (rel / (rel + tau)), torch.zeros_like(w))
            tot = segment_sum(raw[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-12)
            w_safe = torch.where(valid_p, raw / tot[ps], torch.zeros_like(w))
        elif peak_keep is not None:
            tot = segment_sum(w_pos[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-12)
            w_safe = torch.where(valid_p, w_pos / tot[ps], torch.zeros_like(w))
        else:
            w_safe = w_pos
        pos_min = torch.where(valid_p & (w_safe > 0), w_safe, torch.full_like(w_safe, float("inf")))
        f_obs = torch.full((S,), float("inf"), device=w.device, dtype=torch.float32)
        f_obs = f_obs.scatter_reduce(0, ps, pos_min, reduce="amin", include_self=True)
        f_obs = torch.where(torch.isfinite(f_obs), f_obs, torch.full_like(f_obs, 0.01)).clamp(min=1e-4, max=0.25)
        return w_safe, f_obs


def encode_formula_abs_sines(counts: torch.Tensor, *, freqs: torch.Tensor | None = None) -> torch.Tensor:
    """ms-pred abs-sines + log1p formula count encoding: `(..., E) -> (..., E * (1 + len(ABS_SINE_PERIODS)))` in FP32.

    Computes `|sin(pi * count / period)|` across geometric periods `[2, 4, 8, 16, 32, 64]` concatenated with
    `log1p(count)`. Period `2` directly encodes exact mod-2 parity (H parity / nitrogen rule), while periods
    `4..64` preserve full resolution at C40+. Computed strictly in FP32 so BF16 autocast never rounds trig angles.
    """
    with torch.autocast(counts.device.type, enabled=False):
        c = counts.float().clamp(min=0.0)
        if freqs is None:
            freqs = torch.tensor(
                [math.pi / p for p in ABS_SINE_PERIODS],
                device=c.device,
                dtype=torch.float32,
            )
        else:
            freqs = freqs.to(device=c.device, dtype=torch.float32)
        sines = torch.abs(torch.sin(c.unsqueeze(-1) * freqs)).reshape(*c.shape[:-1], -1)
        return torch.cat((torch.log1p(c), sines), dim=-1)


def detect_count_spectra(
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_valid: torch.Tensor,
    spec_bpi: torch.Tensor | None,
    *,
    presorted: bool = True,
    peak_keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detect integer ion-count spectra (e.g. Enveda timsTOF) and return `(is_count (S,) bool, peak_cnt (Q,) float32)`.

    For each valid scan `s` with finite `BPI > 0`, reconstructs relative linear intensity `rel = (peak_w / max_w_s)^2`
    in FP64, computes `cnt = rel * BPI`, and marks `is_count[s] = True` iff every valid positive peak satisfies
    `|cnt - round(cnt)| < max(1e-2, BPI * 2.5e-7)`.
    """
    S = spec_valid.shape[0]
    Q = peak_w.shape[0]
    dev = peak_w.device
    if spec_bpi is None:
        return torch.zeros(S, device=dev, dtype=torch.bool), torch.zeros(Q, device=dev, dtype=torch.float32)

    with torch.no_grad():
        ps = peak_spec.long()
        w = peak_w.float()
        valid_p = spec_valid[ps] & (w > 0.0)
        if peak_keep is not None:
            valid_p = valid_p & peak_keep.bool()
        w_pos = torch.where(valid_p, w, torch.zeros_like(w))
        max_w = segment_amax(w_pos, ps, S).clamp(min=1e-12)
        max_w_p = gather(max_w[:, None], ps, presorted=presorted)[:, 0]
        rel64 = (w_pos.double() / max_w_p.double()).square()

        bpi64 = spec_bpi.double()
        bpi_ok = spec_valid.bool() & torch.isfinite(bpi64) & (bpi64 > 0.0)
        bpi_safe = torch.where(bpi_ok, bpi64, torch.zeros_like(bpi64))
        bpi_p = bpi_safe[ps]
        cnt64 = torch.where(valid_p, rel64 * bpi_p, torch.zeros_like(rel64))
        resid32 = torch.where(valid_p, (cnt64 - torch.round(cnt64)).abs(), torch.zeros_like(cnt64)).float()
        max_resid = segment_amax(resid32, ps, S)
        has_pk = segment_amax(valid_p.float(), ps, S) > 0.5
        thresh = torch.clamp(bpi_safe * COUNT_RESID_REL_TOL, min=COUNT_RESID_ABS_TOL).float()
        is_count = bpi_ok & has_pk & (max_resid < thresh)
        return is_count, cnt64.float()


def apply_count_noise_weights(
    w_safe: torch.Tensor,
    peak_cnt: torch.Tensor,
    is_count: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_valid: torch.Tensor,
    *,
    k0: float = COUNT_SHOT_NOISE_K0,
    w_min: float = COUNT_SHOT_NOISE_W_MIN,
    presorted: bool = True,
) -> torch.Tensor:
    """Apply smooth shot-noise precision factor `clamp(cnt / (cnt + k0), w_min, 1.0)` on `is_count` scans.

    Renormalizes per scan so scan-level loss scale is unchanged; leaves `is_count == False` scans bit-for-bit unchanged.
    """
    S = spec_valid.shape[0]
    ps = peak_spec.long()
    is_cnt_p = is_count[ps] & spec_valid[ps]
    cnt = peak_cnt.float().clamp(min=0.0)
    w_cnt = (cnt / (cnt + float(k0))).clamp(min=float(w_min), max=1.0)
    raw = torch.where(is_cnt_p, w_safe * w_cnt, w_safe)
    tot = segment_pool(raw[:, None], ps, S, presorted=presorted)[:, 0].clamp(min=1e-12)
    w_renorm = raw / gather(tot[:, None], ps, presorted=presorted)[:, 0]
    return torch.where(is_cnt_p, w_renorm, w_safe)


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
    with torch.no_grad():
        S = spec_pmz.shape[0]
        ps = peak_spec.long()
        w_raw = w_safe.float()
        pv = peak_keep.bool() & (w_raw > 0.0)
        z0 = torch.zeros_like(w_raw)
        w = torch.where(pv, w_raw.clamp(min=0.0), z0)

        mz_d = peak_mz.double()
        pmz_d = spec_pmz.double()
        pmz_p = pmz_d[ps]

        is_m0 = pv & ((mz_d - pmz_p).abs() <= 0.015)
        is_lo = pv & (mz_d < (0.5 * pmz_p))
        mz_f = peak_mz.float()

        # Single 5-column segment_sum replaces 5 separate 1-column segment_pool calls on the same `ps`.
        agg5 = segment_sum(
            torch.stack(
                (
                    w,
                    torch.where(is_m0, w, z0),
                    torch.where(pv, w * mz_f, z0),
                    pv.float(),
                    torch.where(is_lo, w, z0),
                ),
                dim=-1,
            ),
            ps,
            S,
            presorted=presorted,
        )
        w_tot = agg5[:, 0].clamp(min=1e-8)
        prec_surv = (agg5[:, 1] / w_tot).clamp(0.0, 1.0)

        pmz_s = spec_pmz.float().clamp(min=50.0)
        w_mean_ratio = ((agg5[:, 2] / w_tot) / pmz_s).clamp(0.0, 1.2)

        is_frag = pv & (mz_d < (pmz_p - 0.5))
        max_frag_mz = segment_amax(torch.where(is_frag, mz_f, torch.zeros_like(mz_f)), ps, S)
        max_frag_ratio = (max_frag_mz / pmz_s).clamp(0.0, 1.0)

        log_npk = torch.log1p(agg5[:, 3]) / 5.0

        p_norm = (w / w_tot[ps]).clamp(min=1e-8)
        ent_terms = torch.where(pv, -p_norm * torch.log(p_norm), z0)
        spec_ent = segment_sum(ent_terms[:, None], ps, S, presorted=presorted)[:, 0].clamp(0.0, 10.0) / 5.0

        frac_below_half = (agg5[:, 4] / w_tot).clamp(0.0, 1.0)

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
        use_isotope_envelope: bool = False,
    ):
        super().__init__()
        self.n_domains = n_domains
        self.n_energies = n_energies
        self.ce_param_temp = float(ce_param_temp)
        self.no_ce_quadrature = bool(no_ce_quadrature)
        self.learned_stepped_weights = bool(learned_stepped_weights)
        self.use_isotope_envelope = bool(use_isotope_envelope)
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
        # 5. Optional conserved M+1/M+2 precursor isotope transmission (2 scalars/domain: 0 < t2 <= t1 <= 1.2).
        if use_isotope_envelope:
            self.iso_logit_t1 = nn.Parameter(torch.zeros(n_domains))
            self.iso_logit_t2 = nn.Parameter(torch.zeros(n_domains))
        else:
            self.iso_logit_t1 = None
            self.iso_logit_t2 = None

    def isotope_log_transmission(self, domain_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-spectrum `(log_t1 (S,), log_t2 (S,))` precursor M+1/M+2 transmission relative to M+0."""
        assert self.iso_logit_t1 is not None and self.iso_logit_t2 is not None
        dom = domain_id.long()
        t1_tbl = (1.2 * torch.sigmoid(self.iso_logit_t1)).clamp(min=1e-12)
        t2_tbl = (t1_tbl * torch.sigmoid(self.iso_logit_t2)).clamp(min=1e-12)
        return _dom_lookup(torch.log(t1_tbl), dom), _dom_lookup(torch.log(t2_tbl), dom)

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


@torch.no_grad()
def compute_atom_fg_tags(
    tok_feat: torch.Tensor,
    tok_kind: torch.Tensor,
    bond_tok: torch.Tensor,
    bond_feat: torch.Tensor,
) -> torch.Tensor:
    """Compute 12 per-atom binary functional-group reactivity tags in O(A + B) on GPU (zero molstore rebuild).

    Tags (`LOCAL_FG_NAMES`):
      0: aliphatic_OH        1: phenolic_OH         2: carboxyl_COOH       3: ester_lactone
      4: ketone_aldehyde     5: methoxy_OCH3        6: ether_O             7: glycosidic_OCO
      8: primary_amine       9: amide              10: ring_O_het         11: alpha_CH_to_OH_or_CO
    """
    T = int(tok_feat.shape[0])
    dev = tok_feat.device
    if T == 0:
        return torch.zeros((0, N_LOCAL_FG), device=dev, dtype=torch.float32)

    tf = tok_feat.long()
    is_atom = tok_kind.long() == 2
    elem = tf[:, 0]
    deg = tf[:, 1]
    n_h = tf[:, 2]
    chg = tf[:, 3]  # formal_charge + 2 (1 = -1, 2 = 0, 3 = +1)
    is_arom = is_atom & (tf[:, 4] > 0)
    in_ring = is_atom & (tf[:, 5] > 0)
    is_sp3 = is_atom & (tf[:, 7] == 3)

    is_C = is_atom & (elem == I_C)
    is_N = is_atom & (elem == I_N)
    is_O = is_atom & (elem == I_O)

    is_OH_O = is_O & (deg == 1) & (n_h >= 1)
    is_neg_O = is_O & (deg == 1) & (chg == 1)
    is_divalent_O = is_O & (deg == 2) & (n_h == 0) & (~is_arom)
    is_ch3_C = is_C & is_sp3 & (deg == 1) & (n_h == 3)

    B = int(bond_tok.shape[0])
    if B > 0:
        bt = bond_feat[:, 0].long()
        u = bond_tok[:, 0].long().clamp(0, T - 1)
        v = bond_tok[:, 1].long().clamp(0, T - 1)
        b_valid = (bt > 0) & is_atom[u] & is_atom[v]
        src = torch.cat((u, v), dim=0)
        dst = torch.cat((v, u), dim=0)
        bt2 = torch.cat((bt, bt), dim=0)
        bv2 = torch.cat((b_valid, b_valid), dim=0)

        s_single = bv2 & (bt2 == 1)
        s_double = bv2 & (bt2 == 2)
        msg1 = torch.stack(
            (
                (s_double & is_O[src]).float(),                  # 0: nbr_dbl_O
                (s_single & is_O[src]).float(),                  # 1: nbr_single_O
                (bv2 & is_C[src]).float(),                       # 2: nbr_any_C
                (bv2 & is_C[src] & is_arom[src]).float(),        # 3: nbr_arom_C
                (bv2 & is_C[src] & (~is_arom[src])).float(),     # 4: nbr_aliph_C
                (s_single & is_ch3_C[src]).float(),              # 5: nbr_ch3_C
                (s_single & is_N[src]).float(),                  # 6: nbr_single_N
                (bv2 & is_N[src]).float(),                       # 7: nbr_any_N
                (s_single & is_OH_O[src]).float(),               # 8: nbr_OH_O
                (s_single & is_neg_O[src]).float(),              # 9: nbr_neg_O
                (s_single & is_divalent_O[src]).float(),         # 10: nbr_divalent_O
            ),
            dim=-1,
        )
        hop1 = torch.zeros((T, 11), device=dev, dtype=torch.float32)
        hop1.index_add_(0, dst, msg1)
    else:
        hop1 = torch.zeros((T, 11), device=dev, dtype=torch.float32)
        src = dst = bt2 = bv2 = None
        s_single = None

    nbr_dbl_O = hop1[:, 0] >= 0.5
    nbr_single_O = hop1[:, 1]
    nbr_any_C = hop1[:, 2] >= 0.5
    nbr_arom_C = hop1[:, 3] >= 0.5
    nbr_aliph_C = hop1[:, 4] >= 0.5
    nbr_ch3_C = hop1[:, 5] >= 0.5
    nbr_single_N = hop1[:, 6] >= 0.5
    nbr_any_N = hop1[:, 7] >= 0.5
    nbr_OH_O = hop1[:, 8] >= 0.5
    nbr_neg_O = hop1[:, 9] >= 0.5
    nbr_divalent_O = hop1[:, 10] >= 0.5

    is_carbonyl_C = is_C & nbr_dbl_O
    is_carboxyl_C = is_carbonyl_C & (nbr_OH_O | nbr_neg_O)
    is_ester_C = is_carbonyl_C & (~is_carboxyl_C) & nbr_divalent_O
    is_amide_C = is_carbonyl_C & (~is_carboxyl_C) & (~is_ester_C) & nbr_single_N
    is_ketone_ald_C = (
        is_carbonyl_C
        & (~is_carboxyl_C)
        & (~is_ester_C)
        & (~is_amide_C)
        & (nbr_single_O < 0.5)
        & (~nbr_any_N)
    )
    is_glycosidic_C = is_C & is_sp3 & (nbr_single_O >= 1.5)
    is_aliph_carbinol_C = is_C & (~is_arom) & (~is_carbonyl_C) & nbr_OH_O

    if B > 0:
        assert src is not None and dst is not None and bv2 is not None and s_single is not None
        msg2 = torch.stack(
            (
                (bv2 & is_carbonyl_C[src]).float(),              # 0: nbr_carbonyl_C
                (bv2 & is_carboxyl_C[src]).float(),              # 1: nbr_carboxyl_C
                (bv2 & is_ester_C[src]).float(),                 # 2: nbr_ester_C
                (bv2 & is_amide_C[src]).float(),                 # 3: nbr_amide_C
                (bv2 & is_ketone_ald_C[src]).float(),            # 4: nbr_ketone_ald_C
                (bv2 & is_glycosidic_C[src]).float(),            # 5: nbr_glycosidic_C
                (s_single & is_aliph_carbinol_C[src]).float(),   # 6: nbr_aliph_carbinol_C
            ),
            dim=-1,
        )
        hop2 = torch.zeros((T, 7), device=dev, dtype=torch.float32)
        hop2.index_add_(0, dst, msg2)
    else:
        hop2 = torch.zeros((T, 7), device=dev, dtype=torch.float32)

    nbr_carbonyl_C = hop2[:, 0] >= 0.5
    nbr_carboxyl_C = hop2[:, 1] >= 0.5
    nbr_ester_C = hop2[:, 2] >= 0.5
    nbr_amide_C = hop2[:, 3] >= 0.5
    nbr_ketone_ald_C = hop2[:, 4] >= 0.5
    nbr_glycosidic_C = hop2[:, 5] >= 0.5
    nbr_aliph_carbinol_C = hop2[:, 6] >= 0.5

    t_aliphatic_OH = is_OH_O & nbr_aliph_C & (~nbr_arom_C) & (~nbr_carboxyl_C)
    t_phenolic_OH = is_OH_O & nbr_arom_C
    t_carboxyl_COOH = is_carboxyl_C | (is_O & nbr_carboxyl_C)
    t_ester_lactone = is_ester_C | (is_O & nbr_ester_C)
    t_ketone_aldehyde = is_ketone_ald_C | (is_O & (deg == 1) & nbr_ketone_ald_C)
    t_methoxy_OCH3 = is_divalent_O & nbr_ch3_C & (~nbr_ester_C)
    t_ether_O = is_divalent_O & (~nbr_ester_C) & (~t_methoxy_OCH3) & nbr_any_C
    t_glycosidic_OCO = is_glycosidic_C | (is_O & nbr_glycosidic_C)
    t_primary_amine = is_N & (deg == 1) & (n_h >= 2) & (~nbr_amide_C)
    t_amide = is_amide_C | (is_N & nbr_amide_C) | (is_O & (deg == 1) & nbr_amide_C)
    t_ring_O_het = is_O & in_ring
    t_alpha_CH = is_C & (n_h >= 1) & (is_aliph_carbinol_C | nbr_carbonyl_C | nbr_aliph_carbinol_C)

    tags = torch.stack(
        (
            t_aliphatic_OH,
            t_phenolic_OH,
            t_carboxyl_COOH,
            t_ester_lactone,
            t_ketone_aldehyde,
            t_methoxy_OCH3,
            t_ether_O,
            t_glycosidic_OCO,
            t_primary_amine,
            t_amide,
            t_ring_O_het,
            t_alpha_CH,
        ),
        dim=-1,
    )
    return torch.where(is_atom[:, None], tags.float(), torch.zeros((T, N_LOCAL_FG), device=dev, dtype=torch.float32))


_LOCAL_FG_POOL_TRITON = None


def _get_local_fg_pool_triton():
    global _LOCAL_FG_POOL_TRITON
    if _LOCAL_FG_POOL_TRITON is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _local_fg_in_out_kernel(
            fg_ptr,
            mol_fg_ptr,
            lo_ptr,
            hi_ptr,
            base_ptr,
            row_ptr,
            fm_ptr,
            out_ptr,
            L: tl.constexpr,
            F_CHUNK: tl.constexpr,
            BF: tl.constexpr,
            BK: tl.constexpr,
        ):
            chunk = tl.program_id(0)
            tile = tl.program_id(1)
            f_off = tile * BF + tl.arange(0, BF)
            valid = f_off < F_CHUNK
            f = chunk * F_CHUNK + f_off
            f64 = f.to(tl.int64)
            lo = tl.load(lo_ptr + f64, mask=valid, other=0)
            hi = tl.load(hi_ptr + f64, mask=valid, other=0)
            base = tl.load(base_ptr + f64, mask=valid, other=0).to(tl.int32)
            row = tl.load(row_ptr + chunk).to(tl.int32)
            d = tl.arange(0, 16)
            mask_d = d < 12
            k = tl.arange(0, BK)
            inside = tl.zeros((BF, 16), dtype=tl.float32)
            for start in range(tl.cdiv(L, BK)):
                pos = start * BK + k
                j_bit = pos[None, :] - base[:, None]
                word = tl.where(j_bit < 64, lo[:, None], hi[:, None]).to(tl.uint64, bitcast=True)
                member = (
                    (((word >> (j_bit & 63).to(tl.uint64)) & 1) != 0)
                    & (j_bit >= 0)
                    & (j_bit < 128)
                    & (pos[None, :] < L)
                    & valid[:, None]
                )
                if tl.sum(member.to(tl.int32)) > 0:
                    ix = (row * L + pos).to(tl.int64)
                    fg_tile = tl.load(
                        fg_ptr + ix[:, None] * 12 + d[None, :],
                        mask=(pos[:, None] < L) & mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    inside = tl.dot(member.to(tl.float32), fg_tile, inside, input_precision="ieee")
            m = tl.load(fm_ptr + f64, mask=valid, other=0).to(tl.int64)
            mol_s = tl.load(
                mol_fg_ptr + m[:, None] * 12 + d[None, :],
                mask=valid[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            is_real = valid & ((lo != 0) | (hi != 0))
            in_log = tl.where(is_real[:, None], tl.log(1.0 + tl.maximum(inside, 0.0)), 0.0)
            out_log = tl.where(is_real[:, None], tl.log(1.0 + tl.maximum(mol_s - inside, 0.0)), 0.0)
            store_m = valid[:, None] & mask_d[None, :]
            tl.store(out_ptr + f64[:, None] * 24 + d[None, :], in_log, mask=store_m)
            tl.store(out_ptr + f64[:, None] * 24 + 12 + d[None, :], out_log, mask=store_m)

        _LOCAL_FG_POOL_TRITON = _local_fg_in_out_kernel
    return _LOCAL_FG_POOL_TRITON


@triton_op("casmi::local_fg_in_out", mutates_args={})
def _local_fg_in_out_op(
    fg_atom: torch.Tensor,
    mol_fg: torch.Tensor,
    frag_lo: torch.Tensor,
    frag_hi: torch.Tensor,
    frag_base: torch.Tensor,
    chunk_row: torch.Tensor,
    frag_mol: torch.Tensor,
    row_len: int,
) -> torch.Tensor:
    SL = int(frag_lo.shape[0])
    C = int(chunk_row.shape[0])
    dev = fg_atom.device
    if SL == 0 or C == 0:
        return torch.zeros((SL, 2 * N_LOCAL_FG), device=dev, dtype=torch.float32)
    if not fg_atom.is_cuda:
        return _local_fg_in_out_cpu(fg_atom, mol_fg, frag_lo, frag_hi, frag_base, chunk_row, frag_mol, row_len)
    import triton

    chunk_len = SL // C
    out = torch.empty((SL, 2 * N_LOCAL_FG), device=dev, dtype=torch.float32)
    kern = _get_local_fg_pool_triton()
    bf = 32
    bk = 64
    wrap_triton(kern)[(C, triton.cdiv(chunk_len, bf))](
        fg_atom.contiguous(),
        mol_fg.contiguous(),
        frag_lo.contiguous(),
        frag_hi.contiguous(),
        frag_base.to(torch.int32).contiguous(),
        chunk_row.to(torch.int32).contiguous(),
        frag_mol.to(torch.int32).contiguous(),
        out,
        L=row_len,
        F_CHUNK=chunk_len,
        BF=bf,
        BK=bk,
        num_warps=4,
    )
    return out


@_local_fg_in_out_op.register_fake
def _local_fg_in_out_fake(
    fg_atom: torch.Tensor,
    mol_fg: torch.Tensor,
    frag_lo: torch.Tensor,
    frag_hi: torch.Tensor,
    frag_base: torch.Tensor,
    chunk_row: torch.Tensor,
    frag_mol: torch.Tensor,
    row_len: int,
) -> torch.Tensor:
    return fg_atom.new_empty((frag_lo.shape[0], 2 * N_LOCAL_FG), dtype=torch.float32)


@_local_fg_in_out_op.register_kernel("cpu")
def _local_fg_in_out_cpu(
    fg_atom: torch.Tensor,
    mol_fg: torch.Tensor,
    frag_lo: torch.Tensor,
    frag_hi: torch.Tensor,
    frag_base: torch.Tensor,
    chunk_row: torch.Tensor,
    frag_mol: torch.Tensor,
    row_len: int,
) -> torch.Tensor:
    SL = int(frag_lo.shape[0])
    C = int(chunk_row.shape[0])
    dev = fg_atom.device
    if SL == 0 or C == 0:
        return torch.zeros((SL, 2 * N_LOCAL_FG), device=dev, dtype=torch.float32)
    rows = int(fg_atom.shape[0]) // int(row_len)
    chunk_len = SL // C
    fg_rows = fg_atom.view(rows, row_len, N_LOCAL_FG)
    lo_c = frag_lo.view(C, chunk_len, 1)
    hi_c = frag_hi.view(C, chunk_len, 1)
    base_c = frag_base.long().view(C, chunk_len, 1)
    pos = torch.arange(row_len, device=dev, dtype=torch.int64)[None, None, :]
    j_bit = pos - base_c
    word = torch.where(j_bit < 64, lo_c, hi_c)
    member = (((word >> (j_bit & 63)) & 1) == 1) & (j_bit >= 0) & (j_bit < 128)
    fg_chunk = fg_rows[chunk_row.long()]  # (C, L, 12)
    inside = torch.bmm(member.float(), fg_chunk).view(SL, N_LOCAL_FG)
    outside = (mol_fg[frag_mol.long()] - inside).clamp(min=0.0)
    is_real = ((frag_lo != 0) | (frag_hi != 0))[:, None]
    in_log = torch.where(is_real, torch.log1p(inside.clamp(min=0.0)), torch.zeros_like(inside))
    out_log = torch.where(is_real, torch.log1p(outside), torch.zeros_like(outside))
    return torch.cat((in_log, out_log), dim=-1)


@torch.no_grad()
def pool_local_fg(batch: dict[str, torch.Tensor], n_mols: int) -> torch.Tensor:
    """Strictly local `(SL, 36)` log1p-scaled FG reactivity features: `[inside(12), outside(12), cut_adj(12)]`.

    ZERO molecule-level FG summary is emitted; `mol_fg` is used strictly as an internal complement
    accumulator to compute `outside = mol_fg - inside` (matching `fragment_pool`).
    """
    fg_atom = compute_atom_fg_tags(
        batch["tok_feat"], batch["tok_kind"], batch["bond_tok"], batch["bond_feat"]
    )
    dev = fg_atom.device
    lo = batch["frag_lo"]
    hi = batch["frag_hi"]
    SL = int(lo.shape[0])
    if SL == 0:
        return torch.zeros((0, N_LOCAL_FG_POOLED), device=dev, dtype=torch.float32)
    row_len = int(batch["pair_code"].shape[1])
    mol_fg = torch.zeros((n_mols, N_LOCAL_FG), device=dev, dtype=torch.float32)
    tok_mol = batch["tok_mol"].long().clamp(0, max(n_mols - 1, 0))
    mol_fg.index_add_(0, tok_mol, fg_atom)

    in_out_24 = _local_fg_in_out_op(
        fg_atom,
        mol_fg,
        lo,
        hi,
        batch["frag_base"],
        batch["chunk_row"],
        batch["frag_mol"],
        row_len,
    )

    # Cut-adjacent FG counts: unique atoms incident to the fragment's broken cut bonds (<= 2 * MAX_K = 6).
    cb = batch["frag_cut_bonds"].long()  # (SL, MAX_K)
    B = int(batch["bond_tok"].shape[0])
    T = int(fg_atom.shape[0])
    if B > 0 and T > 0:
        cb_valid = (cb >= 0) & (cb < B)
        cb_safe = cb.clamp(0, B - 1)
        ep = batch["bond_tok"].long()[cb_safe]  # (SL, MAX_K, 2)
        ep = torch.where(cb_valid.unsqueeze(-1), ep, torch.full_like(ep, -1)).reshape(SL, -1)  # (SL, 2*MAX_K)
        n_ep = int(ep.shape[1])
        tril = torch.tril(torch.ones((n_ep, n_ep), device=dev, dtype=torch.bool), diagonal=-1)
        dup = (ep[:, :, None] == ep[:, None, :]) & tril[None, :, :]
        keep_ep = (ep >= 0) & (ep < T) & (~dup.any(dim=-1))
        cut_adj = (fg_atom[ep.clamp(0, T - 1)] * keep_ep.unsqueeze(-1).float()).sum(dim=1)
    else:
        cut_adj = torch.zeros((SL, N_LOCAL_FG), device=dev, dtype=torch.float32)

    is_real = ((lo != 0) | (hi != 0))[:, None]
    cut_log = torch.where(is_real, torch.log1p(cut_adj.clamp(min=0.0)), torch.zeros_like(cut_adj))
    return torch.cat((in_out_24, cut_log), dim=-1)


class SteppedCEWeightMLP(nn.Module):
    """Domain-blind unconstrained K-way softmax weight MLP over `(ce_eff, log_pmz, adduct_emb)`.

    Zero-initialized final layer so step-0 matches exact uniform weights over live energy slots.
    """

    def __init__(self, n_energies: int, n_adducts: int, adduct_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.n_energies = int(n_energies)
        self.adduct_emb = nn.Embedding(int(n_adducts) + 1, adduct_dim)
        in_dim = 3 * self.n_energies + 1 + adduct_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.n_energies),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        ce_eff: torch.Tensor,
        live: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
    ) -> torch.Tensor:
        """Return `(S, K)` log mixture weights over `live` slots (exact `-inf` on inactive slots)."""
        e = torch.where(live, ce_eff.float(), torch.zeros_like(ce_eff, dtype=torch.float32))
        log_pmz = torch.log(precursor_mz.float().clamp(min=50.0) / 300.0).unsqueeze(-1)
        unk = self.adduct_emb.num_embeddings - 1
        ad = torch.where(
            (adduct_id >= 0) & (adduct_id < self.adduct_emb.num_embeddings),
            adduct_id.long(),
            torch.full_like(adduct_id.long(), unk),
        )
        ad_h = self.adduct_emb(ad)
        feats = torch.cat(
            (e / 100.0, torch.log1p(e.clamp(min=0.0)) / 5.0, live.float(), log_pmz, ad_h),
            dim=-1,
        )
        raw = self.net(feats)
        z = safe_row_lse(raw, live)
        z_safe = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
        return torch.where(live, raw - z_safe[:, None], torch.full_like(raw, -torch.inf))


class ForwardPhysicsV5(FragmentEncoding, nn.Module):
    """Domain-blind physics forward model with stepped-CE mixture and bilateral censored-spectrum likelihood."""

    def __init__(self, cfg: PhysicsV5Config):
        super().__init__()
        self.cfg = cfg
        self.n_items = items_for_mode(cfg.items_mode)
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
            use_isotope_envelope=cfg.use_isotope_envelope,
        )
        if cfg.use_isotope_envelope:
            from casmi.forward.kinetics import adduct_tables

            at = adduct_tables(cfg.adducts)
            self.register_buffer("isotopes", torch.as_tensor(ISOTOPES, dtype=torch.float32), persistent=False)
            self.register_buffer("isotopes64", torch.as_tensor(ISOTOPES, dtype=torch.float64), persistent=False)
            self.register_buffer("adduct_carrier", torch.as_tensor(at["carrier"], dtype=torch.float64), persistent=False)
            self.register_buffer(
                "adduct_has_carrier", torch.as_tensor(at["has_carrier"], dtype=torch.bool), persistent=False
            )
            self.register_buffer("adduct_delta", torch.as_tensor(at["delta"], dtype=torch.float64), persistent=False)
        if cfg.ce_noise_summary:
            d = cfg.d_model
            self.ce_noise_proj = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.ce_noise_proj[-1].weight)
            nn.init.zeros_(self.ce_noise_proj[-1].bias)
        else:
            self.ce_noise_proj = None
        self.latent_ce = ForwardLatentCEEstimator(n_energies=cfg.n_energies) if cfg.use_latent_ce else None
        self.stepped_weight_net = (
            SteppedCEWeightMLP(cfg.n_energies, cfg.n_adducts) if cfg.stepped_weight_mlp else None
        )
        if cfg.use_local_fg:
            d = cfg.d_model
            self.local_fg_frag_mlp = nn.Sequential(
                nn.Linear(N_LOCAL_FG_POOLED, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            self.local_fg_item_gate = nn.Sequential(
                nn.Linear(N_LOCAL_FG_POOLED, 64),
                nn.GELU(),
                nn.Linear(64, self.n_items),
            )
            nn.init.zeros_(self.local_fg_item_gate[-1].weight)
            nn.init.zeros_(self.local_fg_item_gate[-1].bias)
        else:
            self.local_fg_frag_mlp = None
            self.local_fg_item_gate = None

    def _build_pooling(self, cfg: PhysicsV5Config) -> None:
        super()._build_pooling(cfg)
        if cfg.use_nl_abs_sines:
            in_dim = len(ELEMENTS) * 2 * (1 + len(ABS_SINE_PERIODS))
            self.formula_lin = nn.Linear(in_dim, cfg.d_model)
            self.register_buffer(
                "abs_sine_freqs",
                torch.tensor([math.pi / p for p in ABS_SINE_PERIODS], dtype=torch.float32),
                persistent=False,
            )

    def _encode_formula_rows(self, batch: dict[str, torch.Tensor], n_mols: int) -> torch.Tensor:
        """Encode fragment & neutral-loss (`clamp(root - frag, min=0)`) formula counts via abs-sines + log1p."""
        fv = batch["formula_vec"].float()
        U, E = fv.shape
        ff = batch["frag_formula"].long()
        fm = batch["frag_mol"].long()
        is_real = (batch["frag_lo"] != 0) | (batch["frag_hi"] != 0)
        with torch.no_grad():
            ff_safe = torch.where(is_real, ff, torch.zeros_like(ff))
            fm_safe = torch.where(is_real, fm, torch.zeros_like(fm))
            has_real = torch.zeros(U, device=fv.device, dtype=torch.float32).scatter_reduce(
                0, ff_safe, is_real.float(), reduce="amax", include_self=True
            )
            form_valid = has_real > 0.5
            mol_of_form = torch.zeros(U, device=fv.device, dtype=torch.int64).scatter_reduce(
                0, ff_safe, fm_safe, reduce="amax", include_self=True
            )
            fv_valid = torch.where(form_valid[:, None], fv, torch.zeros_like(fv))
            root_form = torch.zeros((n_mols, E), device=fv.device, dtype=fv.dtype).scatter_reduce(
                0, mol_of_form[:, None].expand(U, E), fv_valid, reduce="amax", include_self=True
            )
            nl_fv = torch.where(
                form_valid[:, None],
                (root_form[mol_of_form] - fv).clamp(min=0.0),
                torch.zeros_like(fv),
            )
        frag_enc = encode_formula_abs_sines(fv, freqs=self.abs_sine_freqs)
        nl_enc = encode_formula_abs_sines(nl_fv, freqs=self.abs_sine_freqs)
        return self.formula_lin(torch.cat((frag_enc, nl_enc), dim=-1))

    def fragment_states_with_fg(
        self,
        batch: dict[str, torch.Tensor],
        tok_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute `(frag, glob, local_fg)` once per batch; `local_fg` is `None` unless `use_local_fg=True`."""
        if not self.cfg.use_local_fg:
            frag, glob = (
                self.fragment_states(batch)
                if tok_extra is None
                else self.fragment_states(batch, tok_extra=tok_extra)
            )
            return frag, glob, None
        frag, glob = self._fragment_states_base(batch, tok_extra=tok_extra)
        assert self.local_fg_frag_mlp is not None
        local_fg = pool_local_fg(batch, glob.shape[0])
        frag = frag + self.local_fg_frag_mlp(local_fg.to(frag.dtype))
        return frag, glob, local_fg

    def local_fg_item_bias(self, local_fg: torch.Tensor | None) -> torch.Tensor | None:
        """Zero-initialized bounded `(SL, n_items)` residual logit gate from local FG reactivity."""
        if local_fg is None or self.local_fg_item_gate is None:
            return None
        with torch.autocast(local_fg.device.type, enabled=False):
            raw = self.local_fg_item_gate(local_fg.float())
            return 10.0 * torch.tanh(raw / 10.0)

    def apply_stepped_weights(
        self,
        ce_eff: torch.Tensor,
        live: torch.Tensor,
        log_pi: torch.Tensor,
        has_ce: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
    ) -> torch.Tensor:
        """Apply unconstrained K-way softmax `SteppedCEWeightMLP` on known-CE scans when enabled."""
        if self.stepped_weight_net is None:
            return log_pi
        log_pi_mlp = self.stepped_weight_net(ce_eff, live, precursor_mz, adduct_id)
        return torch.where((has_ce > 0.5)[:, None], log_pi_mlp, log_pi)

    def fragment_states(
        self,
        batch: dict[str, torch.Tensor],
        tok_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """States of every fragment slot and molecule."""
        if not self.cfg.use_local_fg:
            return self._fragment_states_base(batch, tok_extra=tok_extra)
        frag, glob, _ = self.fragment_states_with_fg(batch, tok_extra=tok_extra)
        return frag, glob

    def _fragment_states_base(
        self,
        batch: dict[str, torch.Tensor],
        tok_extra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Base fragment states; delegates identically to `FragmentEncoding` unless `use_nl_abs_sines`."""
        if not self.cfg.use_nl_abs_sines:
            return super().fragment_states(batch, tok_extra=tok_extra)
        atom = batch["tok_kind"] == 2
        atom_h, glob = self.mol(
            batch["tok_feat"], batch["tok_kind"], batch["pair_code"], batch["mol_tok"], extra=tok_extra
        )
        atom_h = atom_h * atom[:, None].to(atom_h.dtype)
        T, d = atom_h.shape
        rows, L = batch["pair_code"].shape[:2]
        C = batch["chunk_row"].shape[0]
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        SL = lo.shape[0]
        fm = batch["frag_mol"]
        chunk_row = batch["chunk_row"]
        dev = atom_h.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else atom_h.dtype
        with torch.autocast(dev, enabled=False):
            h32 = atom_h.float()
            base = 10 * torch.tanh(self.pool_q(h32) / 10)
            P = base.shape[-1]
            value = self.pool_v(h32).view(T, P, d // P)
            if self.cfg.fragment_query_pooling:
                j = torch.arange(L, device=lo.device) - batch["frag_base"].view(C, -1, 1)
                word = torch.where(j < 64, lo.view(C, -1, 1), hi.view(C, -1, 1))
                member = (((word >> (j & 63)) & 1) == 1) & (j >= 0) & (j < 128)
                dense = member.float()
                cols = rows_to_chunks(h32.view(rows, -1), chunk_row).view(C, L, d)
                sum_in = torch.bmm(dense, cols).view(SL, d)
                n_in = dense.sum(-1).view(SL, 1)
                mol_sum = h32.new_zeros(glob.shape[0], d).index_add_(0, batch["tok_mol"], h32)
                n_out = batch["mol_atoms"][fm, None] - n_in
                mean_in = sum_in / n_in.clamp(min=1)
                mean_out = (mol_sum[fm] - sum_in) / n_out.clamp(min=1)
            else:
                w = torch.exp(base) * atom[:, None]
                wv = (w[..., None] * value).view(T, d)
                pooled = fragment_pool(
                    h32.view(rows, L, d),
                    w.view(rows, L, P),
                    wv.view(rows, L, d),
                    lo,
                    hi,
                    batch["frag_base"],
                    chunk_row,
                    fm,
                    batch["tok_mol"],
                    batch["mol_atoms"],
                    output_dtype=act,
                )
        first, second = self.cut_mlp[0], self.cut_mlp[2]
        w_in, w_out, w_bond = first.weight.split(d, 1)
        bond_tok = batch["bond_tok"]
        B = bond_tok.shape[0]
        a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()
        bond_table = torch.cat([e.weight for e in self.bond_feat_emb]) @ w_bond.T
        bond = multi_hot(batch["bond_feat"], [e.num_embeddings for e in self.bond_feat_emb]).to(act) @ bond_table.to(act)
        ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
        g = self.cut_mlp[1](ends + bond.repeat_interleave(2, 0) + first.bias.to(act))
        with torch.autocast(dev, enabled=False):
            cut_db = F.linear(g.float(), second.weight, second.bias)
        cb = batch["frag_cut_bonds"]
        if B == 0:
            directed = torch.zeros_like(cb)
        else:
            valid = cb >= 0
            cbs = cb.clamp(min=0)
            bu = batch["bond_u"][cbs]
            u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
            directed = torch.where(valid, 2 * cbs + (~u_in).long(), 2 * B)
        form_rows = self._encode_formula_rows(batch, glob.shape[0])
        if self.cfg.fragment_query_pooling:
            first_query = self.fragment_query[0]
            wi, wo, wc, wf, wn, wg = first_query.weight.split(d, 1)
            query_hidden = F.linear(mean_in.to(act), wi.to(act), first_query.bias.to(act))
            query_hidden = query_hidden + F.linear(mean_out.to(act), wo.to(act))
            cut = gather(torch.cat([cut_db, cut_db.new_zeros(1, d)]), directed)
            query_hidden = query_hidden + F.linear(cut.to(act), wc.to(act))
            query_hidden = query_hidden + F.linear(form_rows.to(act), wf.to(act))[batch["frag_formula"]]
            query_cuts = self.cuts_emb.weight.to(act) @ wn.to(act).T
            query_hidden = query_hidden + gather(query_cuts, batch["frag_cuts"])
            query_hidden = query_hidden + F.linear(glob.to(act), wg.to(act)).float()[fm].to(act)
            query = self.fragment_query[1:](query_hidden)
            key = self.fragment_key(atom_h.to(act))
            with torch.autocast(dev, enabled=False):
                packed = rows_to_chunks(torch.cat([key.float(), value.reshape(T, d), base], -1).view(rows, -1), chunk_row).view(C, L, -1)
            ck, cv, cb_q = packed.split([P * self.cfg.fragment_query_dim, d, P], -1)
            attn_in = fragment_attention(
                query.view(C, -1, P, self.cfg.fragment_query_dim),
                ck.to(act).view(C, L, P, self.cfg.fragment_query_dim),
                cv.to(act).view(C, L, P, d // P),
                cb_q,
                member & atom.view(rows, L)[batch["chunk_row"]][:, None],
            ).view(SL, d)
            pooled = torch.cat([v.to(act) for v in (mean_in, attn_in, mean_out)], -1)
        first, second, norm = self.frag_mlp[0], self.frag_mlp[2], self.frag_mlp[3]
        w_mean_in, w_attn_in, w_mean_out, w_cut, w_form, w_cuts, w_glob = first.weight.split(d, 1)
        per_form = F.linear(form_rows.to(act), w_form.to(act))
        with torch.autocast(dev, enabled=False):
            per_cut = torch.cat([F.linear(cut_db, w_cut), cut_db.new_zeros(1, 2 * d)])
            per_mol = F.linear(glob.float(), w_glob.float())
            cuts_table = self.cuts_emb.weight @ w_cuts.T
        if pooled.is_cuda and act in (torch.bfloat16, torch.float32):
            frag = fragment_mlp(
                pooled,
                first.weight,
                first.bias,
                per_cut,
                per_form,
                per_mol,
                cuts_table,
                second.weight,
                second.bias,
                norm.weight,
                norm.bias,
                directed,
                batch["frag_formula"],
                fm,
                batch["frag_cuts"],
                eps=norm.eps,
            )
            return frag, glob
        weight = torch.cat([w_mean_in, w_attn_in, w_mean_out], 1).to(act)
        bias = first.bias.to(act)
        tail = self.frag_mlp[1:]
        formula, cuts = batch["frag_formula"], batch["frag_cuts"]
        if pooled.is_cuda and act == torch.float16 and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            rows_per_tile = max(1, _FP16_FRAGMENT_HIDDEN_TILE_BYTES // (first.out_features * pooled.element_size()))
            frag = None
            for start in range(0, SL, rows_per_tile):
                rows_sl = slice(start, start + rows_per_tile)
                h = F.linear(pooled[rows_sl], weight, bias)
                with torch.autocast(dev, enabled=False):
                    summed = _bounded_fragment_sum(
                        h, per_cut, directed[rows_sl], per_form, formula[rows_sl], per_mol, fm[rows_sl], cuts_table, cuts[rows_sl]
                    )
                out = tail(summed.to(act))
                if frag is None:
                    frag = out.new_empty((SL, out.shape[-1]))
                frag[rows_sl] = out
                del h, summed, out
            assert frag is not None
            return frag, glob
        h = F.linear(pooled, weight, bias)
        with torch.autocast(dev, enabled=False):
            h = (
                h.float()
                + gather(per_cut, directed)
                + gather(per_form, formula).float()
                + gather(per_mol, fm)
                + gather(cuts_table, cuts)
            )
        frag = tail(h.to(act))
        return frag, glob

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
        self.item_out = nn.Linear(dp, self.n_items)
        self.peak_noise = PeakNoise(cfg)

    @property
    def per_peak_noise(self) -> bool:
        return True

    @property
    def output_layers(self):
        layers: list[nn.Module] = [self.item_out]
        if self.latent_ce is not None:
            layers.append(self.latent_ce.trunk[3])
        if self.local_fg_item_gate is not None:
            layers.append(self.local_fg_item_gate[-1])
        if self.stepped_weight_net is not None:
            layers.append(self.stepped_weight_net.net[-1])
        return tuple(layers)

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

    def _apply_item_hidden_pre(self, x: torch.Tensor, act: torch.dtype) -> torch.Tensor:
        """Apply `item_hidden_pre` keeping activations in `act` (BF16 under autocast) to avoid FP32 LayerNorm bloat."""
        seq = self.item_hidden_pre
        if (
            act == torch.bfloat16
            and x.dtype == torch.bfloat16
            and isinstance(seq, nn.Sequential)
            and len(seq) == 3
            and isinstance(seq[1], nn.Linear)
            and isinstance(seq[2], nn.LayerNorm)
        ):
            lin = seq[1]
            ln = seq[2]
            with torch.autocast(x.device.type, enabled=False):
                u = seq[0](x)
                y = F.linear(u, lin.weight.to(act), lin.bias.to(act) if lin.bias is not None else None)
                return F.layer_norm(
                    y,
                    ln.normalized_shape,
                    ln.weight.to(act) if ln.weight is not None else None,
                    ln.bias.to(act) if ln.bias is not None else None,
                    ln.eps,
                )
        return seq(x)

    def _film_gelu_act(
        self,
        h_in: torch.Tensor,
        gb_src: torch.Tensor,
        pair_spec: torch.Tensor,
        act: torch.dtype,
        scale_precomputed: bool,
        presorted: bool,
    ) -> torch.Tensor:
        gb = gather(gb_src.to(act), pair_spec, presorted=presorted)
        gk, bk = gb.chunk(2, dim=-1)
        scale = gk if scale_precomputed else (1.0 + torch.tanh(gk.float())).to(act)
        mod = h_in.to(act) * scale + bk
        with torch.autocast(h_in.device.type, enabled=False):
            return self.item_hidden_pre[0](mod)

    def _ln_gelu_out_cap(
        self,
        y: torch.Tensor,
        ln_w: torch.Tensor | None,
        ln_b: torch.Tensor | None,
        out_w: torch.Tensor,
        out_b: torch.Tensor | None,
        act: torch.dtype,
    ) -> torch.Tensor:
        ln = self.item_hidden_pre[2]
        use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and self.training and torch.is_grad_enabled()
        with torch.autocast(y.device.type, enabled=False):
            if act == torch.bfloat16 and y.dtype == torch.bfloat16:
                pre = F.layer_norm(
                    y,
                    ln.normalized_shape,
                    ln_w.to(act) if ln_w is not None else None,
                    ln_b.to(act) if ln_b is not None else None,
                    ln.eps,
                )
                hk = F.gelu(pre)
                if use_bf16_out:
                    raw = F.linear(hk, out_w.to(act), out_b.to(act) if out_b is not None else None).float()
                else:
                    raw = F.linear(hk.float(), out_w.float(), out_b.float() if out_b is not None else None)
            else:
                pre = F.layer_norm(
                    y.float(),
                    ln.normalized_shape,
                    ln_w.float() if ln_w is not None else None,
                    ln_b.float() if ln_b is not None else None,
                    ln.eps,
                )
                hk = F.gelu(pre)
                raw = F.linear(hk, out_w.float(), out_b.float() if out_b is not None else None)
            return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    def _energy_capped_chunk(
        self,
        h_in: torch.Tensor,
        gb_src: torch.Tensor,
        pair_spec: torch.Tensor,
        scale_precomputed: bool = False,
        presorted: bool = False,
        selective_ckpt: bool = False,
    ) -> torch.Tensor:
        dev = h_in.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else h_in.dtype
        seq = self.item_hidden_pre
        is_std_seq = (
            self.cfg.energy_before_hidden
            and isinstance(seq, nn.Sequential)
            and len(seq) == 3
            and isinstance(seq[1], nn.Linear)
            and isinstance(seq[2], nn.LayerNorm)
        )
        if is_std_seq:
            lin = seq[1]
            ln = seq[2]
            do_sac = bool(selective_ckpt and self.training and torch.is_grad_enabled())
            if do_sac:
                u = rematerialize(
                    lambda h_, g_, ps_: self._film_gelu_act(h_, g_, ps_, act, scale_precomputed, presorted),
                    h_in,
                    gb_src,
                    pair_spec,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                u = self._film_gelu_act(h_in, gb_src, pair_spec, act, scale_precomputed, presorted)
            with torch.autocast(dev, enabled=False):
                if act in (torch.bfloat16, torch.float16) and u.dtype == act:
                    y = F.linear(u, lin.weight.to(act), lin.bias.to(act) if lin.bias is not None else None)
                else:
                    y = lin(u)
            if do_sac:
                return rematerialize(
                    lambda y_, lw_, lb_, ow_, ob_: self._ln_gelu_out_cap(y_, lw_, lb_, ow_, ob_, act),
                    y,
                    ln.weight,
                    ln.bias,
                    self.item_out.weight,
                    self.item_out.bias,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            return self._ln_gelu_out_cap(y, ln.weight, ln.bias, self.item_out.weight, self.item_out.bias, act)

        gb = gather(gb_src.to(act), pair_spec, presorted=presorted)
        gk, bk = gb.chunk(2, dim=-1)
        scale = gk if scale_precomputed else (1.0 + torch.tanh(gk.float())).to(act)
        mod = h_in.to(act) * scale + bk
        if self.cfg.energy_before_hidden:
            pre = self._apply_item_hidden_pre(mod, act)
            with torch.autocast(dev, enabled=False):
                hk = F.gelu(pre)
                if act == torch.bfloat16 and hk.dtype == torch.bfloat16 and self.training and torch.is_grad_enabled():
                    raw = F.linear(
                        hk,
                        self.item_out.weight.to(act),
                        self.item_out.bias.to(act) if self.item_out.bias is not None else None,
                    ).float()
                else:
                    raw = self.item_out(hk.float())
                return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
        with torch.autocast(dev, enabled=False):
            hk = F.gelu(mod)
            if act == torch.bfloat16 and hk.dtype == torch.bfloat16 and self.training and torch.is_grad_enabled():
                raw = F.linear(
                    hk,
                    self.item_out.weight.to(act),
                    self.item_out.bias.to(act) if self.item_out.bias is not None else None,
                ).float()
            else:
                raw = self.item_out(hk.float())
            return LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)

    def _energy_capped(
        self,
        h_in: torch.Tensor,
        gamma_k: torch.Tensor,
        beta_k: torch.Tensor,
        pair_spec: torch.Tensor,
        *,
        scale_precomputed: bool = False,
        presorted: bool = False,
        chunk_size: int = 131072,
        ckpt_chunks: bool = False,
        selective_ckpt: bool = False,
    ) -> torch.Tensor:
        gb_src = torch.cat((gamma_k, beta_k), dim=-1)
        n = h_in.shape[0]
        if chunk_size <= 0 or n <= chunk_size:
            return self._energy_capped_chunk(
                h_in,
                gb_src,
                pair_spec,
                scale_precomputed=scale_precomputed,
                presorted=presorted,
                selective_ckpt=selective_ckpt,
            )
        chunks: list[torch.Tensor] = []
        do_ckpt = bool(ckpt_chunks and self.training and torch.is_grad_enabled())
        for lo in range(0, n, chunk_size):
            hi = min(lo + chunk_size, n)
            h_c = h_in[lo:hi]
            ps_c = pair_spec[lo:hi]
            if do_ckpt:
                c_out = rematerialize(
                    self._energy_capped_chunk,
                    h_c,
                    gb_src,
                    ps_c,
                    scale_precomputed,
                    presorted,
                    False,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                c_out = self._energy_capped_chunk(
                    h_c,
                    gb_src,
                    ps_c,
                    scale_precomputed=scale_precomputed,
                    presorted=presorted,
                    selective_ckpt=selective_ckpt,
                )
            chunks.append(c_out)
        return torch.cat(chunks, dim=0)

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
        if dp not in (64, 128, 256, 512) or not (1 <= self.n_items <= 64):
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
            and self.item_out.out_features == self.n_items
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
        n_items = self.n_items
        out_capped = torch.empty((N, n_ak * n_items), device=projected.device, dtype=torch.float32)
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
                ak_i * n_items,
                ln_eps,
                float(LOGIT_CAP),
                D=D,
                ITEMS_C=n_items,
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
        """Pure domain-blind chemistry: returns `(row_logits_k (K_E, R, n_items), glob, cond_base)`.

        Zero `domain_id` and zero `lib_id` enter this method.
        """
        n_items = self.n_items
        frag, glob, local_fg = self.fragment_states_with_fg(batch)
        fg_slot_bias = self.local_fg_item_bias(local_fg)
        dev = frag.device.type
        with torch.autocast(dev, enabled=False):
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
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else projected.dtype
        pair_x = gather(projected.to(act), batch["pair_frag"])
        if self.cfg.energy_before_hidden:
            # Fold base FiLM (gamma_base, beta_base) with energy FiLM (gamma_e, beta_e) at (S, K_E, dp)
            # to eliminate the (P, dp) h_pair materialization and contended base-FiLM scatter-adds.
            with torch.autocast(dev, enabled=False):
                base_scale = 1.0 + torch.tanh(gamma_base)  # (S, dp)
                scale_e = 1.0 + torch.tanh(gamma_e)  # (S, K_E, dp)
                eff_scale = base_scale[:, None, :] * scale_e  # (S, K_E, dp)
                eff_beta = beta_base[:, None, :] * scale_e + beta_e  # (S, K_E, dp)
            h_in = pair_x
            scale_pre = True
        else:
            base_gb = gather(torch.cat((gamma_base, beta_base), dim=-1).to(act), pair_spec, presorted=presorted)
            gb_g, gb_b = base_gb.chunk(2, dim=-1)
            h_pair = pair_x * (1.0 + torch.tanh(gb_g.float())).to(act) + gb_b
            h_in = self._apply_item_hidden_pre(h_pair, act)
            eff_scale = gamma_e
            eff_beta = beta_e
            scale_pre = False

        use_ckpt = self.cfg.checkpoint_energies and self.training and torch.is_grad_enabled()
        K = ce_eff.shape[1]
        seq = self.item_hidden_pre
        dp = int(h_in.shape[-1])
        train_grad = self.training and torch.is_grad_enabled()
        can_fused_train = (
            (not use_ckpt)
            and (train_grad or int(h_in.shape[0]) <= 65536)
            and self.cfg.energy_before_hidden
            and scale_pre
            and presorted
            and h_in.is_cuda
            and dp in (64, 128, 256, 512)
            and K in (1, 2, 3, 4)
            and isinstance(seq, nn.Sequential)
            and len(seq) == 3
            and isinstance(seq[0], nn.GELU)
            and getattr(seq[0], "approximate", "none") == "none"
            and isinstance(seq[1], nn.Linear)
            and isinstance(seq[2], nn.LayerNorm)
            and seq[2].weight is not None
            and seq[2].bias is not None
            and isinstance(self.item_out, nn.Linear)
            and self.item_out.bias is not None
        )
        if can_fused_train:
            fg_pair_bias = gather(fg_slot_bias, batch["pair_frag"]) if fg_slot_bias is not None else None
            lin = seq[1]
            ln = seq[2]
            P = int(h_in.shape[0])
            u = fused_film_gelu_multi_k(h_in.to(act), eff_scale, eff_beta, pair_spec, presorted=True)  # (K, P, dp)
            with torch.autocast(dev, enabled=False):
                if act in (torch.bfloat16, torch.float16) and u.dtype == act:
                    y = F.linear(
                        u.reshape(K * P, dp),
                        lin.weight.to(act),
                        lin.bias.to(act) if lin.bias is not None else None,
                    )
                else:
                    y = lin(u.reshape(K * P, dp))
                use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and train_grad
                capped = fused_ln_gelu_out_cap(
                    y,
                    ln.weight,
                    ln.bias,
                    self.item_out.weight,
                    self.item_out.bias,
                    ln.eps,
                    float(LOGIT_CAP),
                    use_bf16_out=use_bf16_out,
                ).view(K, P, n_items)
                if fg_pair_bias is not None:
                    capped = capped + fg_pair_bias.unsqueeze(0)
                row_logits_k = fused_segment_lse_nd(capped, pair_row, R, presorted=True)
            return row_logits_k, glob, cond_base

        if use_ckpt:
            # Pool each energy inside its own checkpoint so we never keep (P, K*n_items) FP32 alive
            # (saves ~4-5 GiB peak VRAM at P=1M, K=4, n_items=64). Use our fused Triton kernels
            # (fused_film_gelu_multi_k K=1 + F.linear + fused_ln_gelu_out_cap + fused_segment_lse_nd)
            # whenever eligible for ~1.5-2x faster energy forward+backward with bit-exact parity.
            pair_frag = batch["pair_frag"]
            can_fused_ckpt = (
                self.cfg.energy_before_hidden
                and scale_pre
                and presorted
                and h_in.is_cuda
                and dp in (64, 128, 256, 512)
                and isinstance(seq, nn.Sequential)
                and len(seq) == 3
                and isinstance(seq[0], nn.GELU)
                and getattr(seq[0], "approximate", "none") == "none"
                and isinstance(seq[1], nn.Linear)
                and isinstance(seq[2], nn.LayerNorm)
                and seq[2].weight is not None
                and seq[2].bias is not None
                and isinstance(self.item_out, nn.Linear)
                and self.item_out.bias is not None
            )
            per_k_rows = []
            for k in range(K):
                gk, bk = eff_scale[:, k], eff_beta[:, k]

                if can_fused_ckpt:
                    lin = seq[1]
                    ln = seq[2]

                    def _fused_energy_pool_no_fg(h_, g_, b_, ps_, pr_):
                        u = fused_film_gelu_multi_k(
                            h_.to(act), g_.unsqueeze(1), b_.unsqueeze(1), ps_, presorted=True
                        ).squeeze(0)  # (P, dp)
                        with torch.autocast(dev, enabled=False):
                            if act in (torch.bfloat16, torch.float16) and u.dtype == act:
                                y = F.linear(
                                    u,
                                    lin.weight.to(act),
                                    lin.bias.to(act) if lin.bias is not None else None,
                                )
                            else:
                                y = lin(u)
                            use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and train_grad
                            capped = fused_ln_gelu_out_cap(
                                y,
                                ln.weight,
                                ln.bias,
                                self.item_out.weight,
                                self.item_out.bias,
                                ln.eps,
                                float(LOGIT_CAP),
                                use_bf16_out=use_bf16_out,
                            )
                            return fused_segment_lse_nd(capped.unsqueeze(0), pr_, R, presorted=True).squeeze(0)

                    def _fused_energy_pool_with_fg(h_, g_, b_, ps_, pr_, fgs_, pf_):
                        u = fused_film_gelu_multi_k(
                            h_.to(act), g_.unsqueeze(1), b_.unsqueeze(1), ps_, presorted=True
                        ).squeeze(0)  # (P, dp)
                        with torch.autocast(dev, enabled=False):
                            if act in (torch.bfloat16, torch.float16) and u.dtype == act:
                                y = F.linear(
                                    u,
                                    lin.weight.to(act),
                                    lin.bias.to(act) if lin.bias is not None else None,
                                )
                            else:
                                y = lin(u)
                            use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and train_grad
                            capped = fused_ln_gelu_out_cap(
                                y,
                                ln.weight,
                                ln.bias,
                                self.item_out.weight,
                                self.item_out.bias,
                                ln.eps,
                                float(LOGIT_CAP),
                                use_bf16_out=use_bf16_out,
                            )
                            fg_b = gather(fgs_, pf_)
                            capped = capped + (fg_b.to(capped.dtype) if fg_b.dtype != capped.dtype else fg_b)
                            return fused_segment_lse_nd(capped.unsqueeze(0), pr_, R, presorted=True).squeeze(0)

                    if fg_slot_bias is not None:
                        rk = rematerialize(
                            _fused_energy_pool_with_fg,
                            h_in,
                            gk,
                            bk,
                            pair_spec,
                            pair_row,
                            fg_slot_bias,
                            pair_frag,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    else:
                        rk = rematerialize(
                            _fused_energy_pool_no_fg,
                            h_in,
                            gk,
                            bk,
                            pair_spec,
                            pair_row,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    per_k_rows.append(rk)
                    continue

                def _energy_pool_no_fg(h_, g_, b_, ps_, pr_):
                    ck = self._energy_capped(
                        h_,
                        g_,
                        b_,
                        ps_,
                        scale_precomputed=scale_pre,
                        presorted=presorted,
                        chunk_size=0,
                        selective_ckpt=False,
                    )
                    with torch.autocast(dev, enabled=False):
                        return segment_lse_2d(ck, pr_, R, presorted=presorted, all_finite=True)

                def _energy_pool_with_fg(h_, g_, b_, ps_, pr_, fgs_, pf_):
                    ck = self._energy_capped(
                        h_,
                        g_,
                        b_,
                        ps_,
                        scale_precomputed=scale_pre,
                        presorted=presorted,
                        chunk_size=0,
                        selective_ckpt=False,
                    )
                    ck = ck + gather(fgs_, pf_)
                    with torch.autocast(dev, enabled=False):
                        return segment_lse_2d(ck, pr_, R, presorted=presorted, all_finite=True)

                if fg_slot_bias is not None:
                    rk = rematerialize(
                        _energy_pool_with_fg,
                        h_in,
                        gk,
                        bk,
                        pair_spec,
                        pair_row,
                        fg_slot_bias,
                        pair_frag,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    rk = rematerialize(
                        _energy_pool_no_fg,
                        h_in,
                        gk,
                        bk,
                        pair_spec,
                        pair_row,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                per_k_rows.append(rk)
            return torch.stack(per_k_rows, dim=0), glob, cond_base

        fg_pair_bias = gather(fg_slot_bias, batch["pair_frag"]) if fg_slot_bias is not None else None
        per_k = []
        for k in range(K):
            gk, bk = eff_scale[:, k], eff_beta[:, k]
            chunk_sz = 0 if train_grad else 65536
            ck = self._energy_capped(
                h_in,
                gk,
                bk,
                pair_spec,
                scale_precomputed=scale_pre,
                presorted=presorted,
                chunk_size=chunk_sz,
                ckpt_chunks=False,
                selective_ckpt=train_grad,
            )
            if fg_pair_bias is not None:
                ck = ck + fg_pair_bias
            per_k.append(ck)
        with torch.autocast(dev, enabled=False):
            capped_all = per_k[0] if K == 1 else torch.cat(per_k, dim=-1)  # (P, K * n_items)
            pooled = segment_lse_2d(capped_all, pair_row, R, presorted=presorted, all_finite=True)
            row_logits_k = pooled.view(R, K, n_items).permute(1, 0, 2)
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
        is_count: torch.Tensor | None = None,
        spec_bpi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply smooth 4-DOF transmission, stepped-CE mixture, and censored detection floor.

        Returns `(log_P_det (R, ITEMS), item_valid_mask (R, ITEMS))` in float32.
        """
        dev = row_logits_k.device
        K, R, n_items = row_logits_k.shape
        S = domain_id.shape[0]
        rs = row_spec.long()
        j = torch.arange(n_items, device=dev, dtype=torch.int64)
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
            # Exact chunked inference along independent row axis R to avoid >20 GiB (K, R, n_items) intermediates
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
            log_p_raw = torch.empty((R, n_items), device=dev, dtype=row_logits_k.dtype)
            valid_out = torch.empty((R, n_items), device=dev, dtype=torch.bool)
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
            # Avoid materializing (K, R, ITEMS) `lk`, `term_k`, `vk`, `live_k` (~2.0 GiB on b0/b1):
            # trans[r] is constant across ITEMS so LSE_j(logits + trans) == LSE_j(logits) + trans.
            row_lse_base = safe_row_lse(row_logits_k, item_valid[None, :, :])  # (K, R)
            row_lse_k = torch.where(
                torch.isfinite(row_lse_base), row_lse_base + trans[None, :], -torch.inf
            )
            spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), rs, S, presorted=presorted, all_finite=False)  # (S, K)
            z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
            row_z = gather(z_safe, rs, presorted=presorted).transpose(0, 1)  # (K, R)
            row_live = live[rs].transpose(0, 1)  # (K, R)
            row_log_pi = gather(log_pi, rs, presorted=presorted).transpose(0, 1)  # (K, R)
            pi_k_2d = torch.where(row_live, row_log_pi, torch.zeros_like(row_log_pi))  # (K, R)
            bias_kr = trans[None, :] - row_z + pi_k_2d  # (K, R)
            if (not torch.is_grad_enabled()) and K == 1:
                term0 = row_logits_k[0] + bias_kr[0, :, None]
                live0 = row_live[0, :, None] & item_valid & torch.isfinite(row_logits_k[0])
                log_p_raw = torch.where(live0 & torch.isfinite(term0), term0, -torch.inf)
                valid_out = live0
            else:
                log_p_raw = _SafeDim0LSEWithRowBias.apply(row_logits_k, bias_kr, item_valid, row_live)  # (R, ITEMS)
                valid_out = (row_live[:, :, None] & torch.isfinite(row_logits_k)).any(dim=0) & item_valid

        use_cnt_floor = bool(self.cfg.use_count_noise and is_count is not None and spec_bpi is not None)
        if not (self.cfg.censored_floor or use_cnt_floor):
            return log_p_raw, valid_out

        log_f_eff, sigma_det = self.obs.floor_params(f_obs, domain_id)
        if use_cnt_floor:
            assert is_count is not None and spec_bpi is not None
            bpi_safe = torch.where(
                is_count,
                spec_bpi.double().clamp(min=COUNT_DETECT_FLOOR_COUNTS),
                torch.full((S,), COUNT_DETECT_FLOOR_COUNTS, device=dev, dtype=torch.float64),
            )
            log_f_cnt = torch.log((COUNT_DETECT_FLOOR_COUNTS / bpi_safe).clamp(min=1e-9, max=1.0)).float()
            log_f_eff = torch.where(is_count, log_f_cnt, log_f_eff)
        row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
        row_sig = gather(sigma_det[:, None], rs, presorted=presorted)
        safe_raw = torch.where(valid_out, log_p_raw, torch.zeros_like(log_p_raw))
        log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
        det_unnorm = torch.where(valid_out, safe_raw + log_d, -torch.inf)
        det_row_lse = safe_row_lse(det_unnorm, valid_out)
        det_z = segment_lse_1d(det_row_lse, rs, S, presorted=presorted)
        det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
        log_p_det = torch.where(valid_out, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)
        if use_cnt_floor and not self.cfg.censored_floor:
            assert is_count is not None
            row_is_cnt = gather(is_count.float()[:, None], rs, presorted=presorted) > 0.5
            log_p_det = torch.where(row_is_cnt, log_p_det, log_p_raw)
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
        is_count: torch.Tensor | None = None,
        spec_bpi: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused inference-only computation of BOTH `(log_p_all, log_p_det, item_valid)` in ONE pass.

        Exact 0.0 ULP match to calling `combine_energies_and_observe(..., all_bits)` followed by
        `combine_energies_and_observe(..., iv)`, sharing `transmission`, `lk`, `segment_lse_2d`,
        and skipping dead energy slots (`~live.any(dim=0)`).
        """
        dev = row_logits_k.device
        K, R, n_items = row_logits_k.shape
        if R == 0:
            empty_f = torch.empty((0, n_items), device=dev, dtype=torch.float32)
            empty_b = torch.empty((0, n_items), device=dev, dtype=torch.bool)
            return empty_f, empty_f.clone(), empty_b
        S = domain_id.shape[0]
        rs = row_spec.long()
        trans = self.obs.transmission(row_mass, spec_pmz, rs, domain_id, presorted=presorted)  # (R,)

        use_cnt_floor = bool(self.cfg.use_count_noise and is_count is not None and spec_bpi is not None)
        apply_censor = bool(self.cfg.censored_floor or use_cnt_floor)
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
            and (1 <= n_items <= 64)
            and K in (1, 2, 3, 4)
            and row_logits_k.dtype == torch.float32
        ):
            import triton

            p1_kern, p2_kern = _get_dual_observe_triton()
            items_pad = max(16, 1 << (n_items - 1).bit_length())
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
                K_C=K, ITEMS_C=n_items, ITEMS_PAD=items_pad, BLOCK_R=block_r,
            )

            spec_z_both = segment_lse_2d(row_lse_both, rs_c, S, presorted=presorted, all_finite=False)
            z_safe_both = torch.where(torch.isfinite(spec_z_both), spec_z_both, torch.zeros_like(spec_z_both)).contiguous()

            log_p_all = torch.empty((R, n_items), device=dev, dtype=torch.float32)
            log_p_iv = torch.empty((R, n_items), device=dev, dtype=torch.float32)
            valid_iv = torch.empty((R, n_items), device=dev, dtype=torch.bool)
            valid_all = torch.empty((R, n_items), device=dev, dtype=torch.bool) if apply_censor else valid_iv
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
                ITEMS_C=n_items,
                ITEMS_PAD=items_pad,
                WRITE_VALID_ALL=apply_censor,
                BLOCK_R=block_r,
            )
            if not apply_censor:
                return log_p_all, log_p_iv, valid_iv
        else:
            j = torch.arange(n_items, device=dev, dtype=torch.int64)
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
            log_p_all = torch.empty((R, n_items), device=dev, dtype=row_logits_k.dtype)
            log_p_iv = torch.empty((R, n_items), device=dev, dtype=row_logits_k.dtype)
            valid_iv = torch.empty((R, n_items), device=dev, dtype=torch.bool)
            valid_all = torch.empty((R, n_items), device=dev, dtype=torch.bool) if apply_censor else None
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

            if not apply_censor:
                return log_p_all, log_p_iv, valid_iv

        assert valid_all is not None
        log_f_eff, sigma_det = self.obs.floor_params(f_obs, domain_id)
        if use_cnt_floor:
            assert is_count is not None and spec_bpi is not None
            bpi_safe = torch.where(
                is_count,
                spec_bpi.double().clamp(min=COUNT_DETECT_FLOOR_COUNTS),
                torch.full((S,), COUNT_DETECT_FLOOR_COUNTS, device=dev, dtype=torch.float64),
            )
            log_f_cnt = torch.log((COUNT_DETECT_FLOOR_COUNTS / bpi_safe).clamp(min=1e-9, max=1.0)).float()
            log_f_eff = torch.where(is_count, log_f_cnt, log_f_eff)
        row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
        row_sig = gather(sigma_det[:, None], rs, presorted=presorted)
        row_is_cnt = (
            gather(is_count.float()[:, None], rs, presorted=presorted) > 0.5
            if (use_cnt_floor and not self.cfg.censored_floor and is_count is not None)
            else None
        )

        def _apply_floor(lp_raw: torch.Tensor, v_out: torch.Tensor) -> torch.Tensor:
            safe_raw = torch.where(v_out, lp_raw, torch.zeros_like(lp_raw))
            log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
            det_unnorm = torch.where(v_out, safe_raw + log_d, -torch.inf)
            det_row_lse = safe_row_lse(det_unnorm, v_out)
            det_z = segment_lse_1d(det_row_lse, rs, S, presorted=presorted)
            det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
            out = torch.where(v_out, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)
            if row_is_cnt is not None:
                out = torch.where(row_is_cnt, out, lp_raw)
            return out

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
        R, n_items = log_p_det.shape[0], log_p_det.shape[1]
        dev = log_p_det.device
        S = spec_valid.shape[0]
        rs = row_spec.long()
        ei_use = e_item
        if peak_keep is not None and e_peak is not None:
            q_max = peak_keep.shape[0] - 1
            ep_ok = peak_keep[e_peak.long().clamp(min=0, max=q_max)]
            ei_use = torch.where(ep_ok, e_item, torch.full_like(e_item, (R - 1) * n_items))
        present_bits = item_presence(ei_use, n_edges, R, n_items)
        j = torch.arange(n_items, device=dev, dtype=torch.int64)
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

    def isotope_shares(
        self,
        full: dict[str, torch.Tensor],
        lt1: torch.Tensor,
        lt2: torch.Tensor,
    ) -> torch.Tensor:
        """Exact conserved `(R, ITEMS, 3)` log shares of `(M+0, M+1, M+2)` isotope orders per fragment item."""
        from casmi.forward.kinetics import _sum_rows, composition

        rs = full["row_spec"].long()
        fidx = full["row_formula"].long()
        ad = full["adduct_id"].long()[rs]
        sign = torch.sign(full["spec_charge"][rs].float())
        carrier = self.adduct_carrier[ad].float()
        has = self.adduct_has_carrier[ad]
        carrier_h = carrier[:, I_H]
        noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
        tab = self.isotopes
        q = list(WEIGHT_SUMS)
        s_form = _sum_rows(tab, composition(full)[fidx].float())[:, q]
        s_h, s_o = tab[I_H, q], tab[I_O, q]
        s_car = (noh.to(tab.dtype) @ tab)[:, q]
        prec = _sum_rows(
            tab,
            full["formula_vec"][full["inst_mol_formula"].long()].float()
            + self.adduct_delta[full["adduct_id"].long()].float(),
        )[:, q][rs]
        shift, loss, k = (c.float() for c in columns(rs.device))
        dh = torch.where(k == 0, sign[:, None], carrier_h[:, None])
        n_h = shift + dh - 2 * loss
        on = k * has[:, None].float()
        ion = [s_form[:, i, None] + n_h * s_h[i] - loss * s_o[i] + on * s_car[:, i, None] for i in range(len(q))]
        lossum = [prec[:, i, None] - x for i, x in enumerate(ion)]
        return order_log_shares(pair_weights(*ion), pair_weights(*lossum), lt1[rs][:, None], lt2[rs][:, None])

    def expand_isotope_log_p(
        self,
        full: dict[str, torch.Tensor],
        log_p_det: torch.Tensor,
        iso: dict[str, torch.Tensor],
        iv_3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand monoisotopic `log_p_det (R, ITEMS)` into conserved `(3R, ITEMS)` sorted isotope sub-rows."""
        dev = log_p_det.device
        R = log_p_det.shape[0]
        S = full["spec_valid"].shape[0]
        lt1, lt2 = self.obs.isotope_log_transmission(full["domain_id"])
        iso_ls = self.isotope_shares(full, lt1, lt2)  # (R, ITEMS, 3)
        log_p_3 = (log_p_det[:, :, None] + iso_ls).permute(2, 0, 1).reshape(3 * R, ITEMS)[iso["iso_perm"]]
        j = torch.arange(ITEMS, device=dev)
        v_3 = (((iv_3[:, None] >> j[None, :]) & 1) != 0) & torch.isfinite(log_p_3)
        rs_3 = iso["row_spec"].long()
        z_3 = segment_lse_1d(safe_row_lse(log_p_3, v_3), rs_3, S, presorted=True)
        z_3_safe = torch.where(torch.isfinite(z_3), z_3, torch.zeros_like(z_3))
        log_p_3 = torch.where(v_3, log_p_3 - gather(z_3_safe[:, None], rs_3, presorted=True), -torch.inf)
        return log_p_3, v_3

    def forward_matched(
        self,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        *,
        edges: int,
        hits: int = 4,
        presorted: bool = True,
        ce_true: torch.Tensor | None = None,
        return_per_peak: bool = False,
        return_post_attr_state: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Full forward pass from expanded ragged batch `(batch, matching)` through exact matching & bilateral loss."""
        full = batch | matching
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        dev = indexed["row_spec"].device
        n_items = self.n_items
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
            if self.cfg.use_count_noise:
                spec_bpi = batch.get("spec_bpi", matching.get("spec_bpi", batch.get("bpi", None)))
                is_count, peak_cnt = detect_count_spectra(
                    batch["peak_w"],
                    batch["peak_spec"],
                    batch["spec_valid"],
                    spec_bpi,
                    presorted=presorted,
                    peak_keep=peak_keep if denoise_on else None,
                )
                w_safe = apply_count_noise_weights(
                    w_safe,
                    peak_cnt,
                    is_count,
                    batch["peak_spec"],
                    batch["spec_valid"],
                    presorted=presorted,
                )
            else:
                spec_bpi = None
                is_count = None
            ce_eff, live, log_pi, has_ce = self.obs.calibrate_ce(
                indexed["ce"], indexed["precursor_mz"], indexed["domain_id"]
            )
            log_pi = self.apply_stepped_weights(
                ce_eff, live, log_pi, has_ce, indexed["precursor_mz"], indexed["adduct_id"]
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
            use_iso = bool(self.cfg.use_isotope_envelope)
            R_base = full["row_spec"].shape[0]
            if use_iso:
                from casmi.forward.kinetics import isotope_rows

                iso = isotope_rows(full, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)
                m_mass, m_h, m_o, m_rs = iso["row_mass"], iso["row_h"], iso["row_o"], iso["row_spec"]
                m_shift, m_cols = iso["row_shift"], iso["row_cols"]
            else:
                iso = None
                m_mass, m_h, m_o, m_rs = full["row_mass"], full["row_h"], full["row_o"], full["row_spec"]
                m_shift, m_cols = None, None
            m_c = full.get("row_c") if n_items > ITEMS_V8 else None
            m_n = full.get("row_n") if n_items > ITEMS_V8 else None

            if dev.type == "cuda":
                iv_m, ep, ei, dm, emz, info = _compact_op(
                    m_mass,
                    m_h,
                    m_o,
                    m_rs,
                    full["spec_charge"],
                    full["spec_carrier_mass"],
                    full["spec_carrier_h"],
                    full["spec_pmz"],
                    full["spec_valid"],
                    full["peak_spec"],
                    full["peak_mz"],
                    edges,
                    hits,
                    m_shift,
                    m_cols,
                    n_items,
                    m_c,
                    m_n,
                )
                if use_iso:
                    assert iso is not None
                    iv_mono = iv_m[iso["iso_inv"][:R_base]]
                    iv_mono = torch.where(torch.arange(R_base, device=dev) == R_base - 1, iv_mono | 1, iv_mono)
                else:
                    iv_mono = iv_m
                log_p_det, item_valid = self.combine_energies_and_observe(
                    row_logits_k,
                    iv_mono,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=presorted,
                    is_count=is_count,
                    spec_bpi=spec_bpi,
                )
                if use_iso:
                    assert iso is not None
                    log_p_use, iv_use_mask = self.expand_isotope_log_p(full, log_p_det, iso, iv_m)
                    iv_edge = iv_m
                else:
                    log_p_use, iv_use_mask, iv_edge = log_p_det, item_valid, iv_m

                transpose = torch.is_grad_enabled() and any(
                    x.requires_grad
                    for x in (log_p_use, t, self.obs.offset_ppm, self.obs.log_sigma_ppm, self.obs.log_sigma_abs)
                )
                edge_out, _edge_z, peak_u, *_ = _edge_op(
                    log_p_use.contiguous(),
                    t.contiguous(),
                    iv_edge,
                    m_rs,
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
                    bool(return_per_peak),
                )
                spec_ll, explained = edge_out[:, 0], edge_out[:, 1]
                n_edges, edge_overflow, hit_overflow = info[0], info[1], info[2]
            else:
                match_in = (full | iso) if use_iso and iso is not None else full
                fields, info = match(match_in, edges, hits, n_items=n_items)
                fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
                iv_m = fields["item_valid"]
                if use_iso:
                    assert iso is not None
                    iv_mono = iv_m[iso["iso_inv"][:R_base]]
                    iv_mono = torch.where(torch.arange(R_base, device=dev) == R_base - 1, iv_mono | 1, iv_mono)
                else:
                    iv_mono = iv_m
                log_p_det, item_valid = self.combine_energies_and_observe(
                    row_logits_k,
                    iv_mono,
                    full["row_mass"],
                    full["spec_pmz"],
                    full["row_spec"],
                    full["domain_id"],
                    live,
                    log_pi,
                    f_obs,
                    presorted=presorted,
                    is_count=is_count,
                    spec_bpi=spec_bpi,
                )
                if use_iso:
                    assert iso is not None
                    log_p_use, iv_use_mask = self.expand_isotope_log_p(full, log_p_det, iso, iv_m)
                else:
                    log_p_use, iv_use_mask = log_p_det, item_valid
                lik = mixture_likelihood(
                    (match_in | fields) | {"peak_w": w_safe},
                    log_p_use,
                    t,
                    self.obs.offset_ppm,
                    self.obs.log_sigma_ppm,
                    self.obs.log_sigma_abs,
                    per_peak=True,
                    peak_signal=bool(return_per_peak or return_post_attr_state),
                )
                spec_ll, explained = lik["spec_ll"], lik["explained"]
                peak_u = lik.get("peak_signal", None)
                ep = fields["e_peak"]
                ei = fields["e_item"]
                dm = fields["e_dmz"]
                emz = fields["e_mz"]
                n_edges = info["edges"]
                edge_overflow = info["edge_overflow"]
                hit_overflow = info["hit_overflow"]

            smooth_log_m, unmatched_mass = self.censored_absence_score(
                log_p_use,
                iv_use_mask,
                ei,
                n_edges,
                m_rs,
                full["spec_valid"],
                presorted=True if use_iso else presorted,
                e_peak=ep if denoise_on else None,
                peak_keep=peak_keep if denoise_on else None,
            )
            bilateral_ll = spec_ll + self.cfg.absence_weight * smooth_log_m

        out = {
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
        if return_per_peak or return_post_attr_state:
            assert peak_u is not None
            with torch.autocast(dev.type, enabled=False):
                ps_long = full["peak_spec"].long()
                peak_signal = peak_u.float() + F.logsigmoid(-t.float())
                peak_noise = F.logsigmoid(t.float()) - full["log_range"].float()[ps_long]
                peak_ll = torch.logaddexp(peak_signal, peak_noise)
                peak_explained = torch.sigmoid(peak_signal - peak_noise)
                peak_matched = torch.isfinite(peak_u)
            out["peak_u"] = peak_u.float()
            out["peak_ll"] = peak_ll
            out["peak_explained"] = peak_explained
            out["peak_signal"] = peak_signal
            out["peak_noise"] = peak_noise
            out["peak_w_safe"] = w_safe.float()
            out["peak_matched"] = peak_matched
        if return_post_attr_state:
            out["post_log_p"] = log_p_use.detach()
            out["post_iv"] = iv_m
            out["post_ep"] = ep
            out["post_ei"] = ei
            out["post_dm"] = dm
            out["post_emz"] = emz
        return out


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
        if "s_bpi" in v:
            batch["spec_bpi"] = torch.where(
                batch["spec_valid"],
                v["s_bpi"][matching["inst_spec"]].double(),
                torch.zeros(self.shape.spectra, device=v["s_bpi"].device, dtype=torch.float64),
            )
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
