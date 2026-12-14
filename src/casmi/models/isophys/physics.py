from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS
from casmi.core.molgraph import N_BOND_CODES, SPD_MASKED, SPD_SELF
from casmi.models.e2s.gpumatch import COL_ALL, COL_CARRIER, COL_EITHER, COL_PLAIN, SCALE, columns, match
from casmi.models.forward.cascade import (
    ION_MODES,
    CascadeContext,
    FragmentCascadeBlock,
    IonModeCascadeHead,
    _build_byte_table,
    adduct_ion_modes,
)
from casmi.models.forward.data import (
    ITEMS_V8,
    ITEMS_V10,
    LANE64_CARRIER,
    LANE64_DC,
    LANE64_DH_LOSS,
    LANE64_DN,
    LANE64_DO,
    LANE64_NL_MASS_DELTA,
    M_H,
)
from casmi.models.forward.isotopes import C13_DELTA, ISOTOPES, WEIGHT_SUMS, centroids, order_log_shares, pair_weights, weights
from casmi.models.forward.kinetics import CENTROID_TOL, ISOTOPE_ORDERS, SATELLITE_MIN, _sum_rows, adduct_tables, composition
from casmi.models.forward.likelihood import mixture_likelihood
from casmi.models.forward.model import (
    INDEX_FIELDS,
    LOGIT_CAP,
    NOISE_GATE_BOUND,
    FragmentEncoding,
    MoleculeEncoder,
    PeakNoise,
    embed_sum,
    multi_hot,
)
from casmi.models.forward.physics_v5 import (
    ABS_SINE_PERIODS,
    N_LOCAL_FG_POOLED,
    BaseChemCondition,
    EnergyFiLM,
    _inv_softplus,
    _SafeDim0LSEWithRowBias,
    encode_formula_abs_sines,
    grass_safe_weights,
    pool_local_fg,
    safe_row_lse,
    segment_lse_1d,
    segment_lse_2d,
)
from casmi.models.isophys.config import IsoPhysConfig
from casmi.models.kernels.energy_head import fused_film_gelu_multi_k, fused_ln_gelu_out_cap, fused_segment_lse_nd
from casmi.models.kernels.frag_mlp import fragment_mlp
from casmi.models.kernels.frag_pool import fragment_pool
from casmi.models.kernels.gather import gather, segment_amax, segment_pool, segment_sum
from casmi.models.kernels.item_presence import item_presence
from casmi.models.kernels.match_lik import _compact_op, _edge_multi_op, _edge_op

_C_ELEM_IDX = int(ELEMENT_INDEX["C"])
_H_ELEM_IDX = int(ELEMENT_INDEX["H"])
N_BOND_CHEM_FEAT = 12
N_CUT_SET_FEAT = 10

I_C = ELEMENT_INDEX["C"]
I_H = ELEMENT_INDEX["H"]
I_N = ELEMENT_INDEX["N"]
I_O = ELEMENT_INDEX["O"]

N_TRANS_BASIS = 4
N_BAG_BREAKDOWN = 18
N_ISO_OBS_FEATURES = 6

_DENOISE_RINGING_MIN_DA: float = 0.05
_DENOISE_RINGING_MAX_DA: float = 0.55
_DENOISE_ABOVE_PMZ_DA: float = 0.45
_DENOISE_DEFECT_POS_SLOPE: float = 0.00112
_DENOISE_DEFECT_POS_INTERCEPT: float = 0.04
_DENOISE_DEFECT_NEG_SLOPE: float = 0.00105
_DENOISE_DEFECT_NEG_INTERCEPT: float = 0.04
_DENOISE_MIN_PEAKS_KEEP: int = 2


def isophys_denoise_keep_mask(
    peak_mz: torch.Tensor,
    peak_w: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_pmz: torch.Tensor,
    spec_charge: torch.Tensor,
    spec_valid: torch.Tensor,
    denoise_mode: str = "raw",
    *,
    presorted: bool = True,
) -> torch.Tensor | None:
    mode = denoise_mode.strip().lower()
    if mode in ("", "raw", "none", "off"):
        return None
    if mode not in ("abc_iso", "abc"):
        raise ValueError(f"Unsupported denoise_mode={denoise_mode!r}; expected 'raw', 'abc_iso', or 'abc'")
    with torch.no_grad():
        S = spec_valid.shape[0]
        w = peak_w.float()
        ps = peak_spec.long()
        valid_p = spec_valid[ps] & (w > 0.0)
        mz = peak_mz.double()
        pmz_p = spec_pmz.double()[ps]
        has_pmz = torch.isfinite(pmz_p) & (pmz_p > 0.0)

        delta = (mz - pmz_p).abs()
        is_ring = has_pmz & (delta > _DENOISE_RINGING_MIN_DA) & (delta < _DENOISE_RINGING_MAX_DA)
        keep = valid_p & (~is_ring)

        if mode == "abc_iso":
            in_m1 = (mz - (pmz_p + C13_DELTA)).abs() <= 0.035
            in_m2 = (mz - (pmz_p + 2.0 * C13_DELTA)).abs() <= 0.045
            ok_above = (~has_pmz) | (mz <= (pmz_p + _DENOISE_ABOVE_PMZ_DA)) | in_m1 | in_m2
        else:
            ok_above = (~has_pmz) | (mz <= (pmz_p + _DENOISE_ABOVE_PMZ_DA))
        keep = keep & ok_above

        is_z1 = spec_charge[ps].abs() == 1
        frac = mz - torch.floor(mz)
        max_pos = _DENOISE_DEFECT_POS_SLOPE * mz + _DENOISE_DEFECT_POS_INTERCEPT
        max_neg = _DENOISE_DEFECT_NEG_SLOPE * mz + _DENOISE_DEFECT_NEG_INTERCEPT
        ok_defect = (frac <= max_pos) | (frac >= (1.0 - max_neg))
        keep = keep & ((~is_z1) | ok_defect)

        agg = segment_sum(
            torch.stack((keep.float(), torch.where(keep, w, torch.zeros_like(w))), dim=-1),
            ps,
            S,
            presorted=presorted,
        )
        use_filtered = (agg[:, 0] >= float(_DENOISE_MIN_PEAKS_KEEP)) & (agg[:, 1] > 0.0)
        return torch.where(use_filtered[ps], keep, valid_p)


def compute_bag_breakdown_features(
    peak_mz: torch.Tensor,
    w_safe: torch.Tensor,
    peak_spec: torch.Tensor,
    spec_pmz: torch.Tensor,
    spec_charge: torch.Tensor,
    spec_valid: torch.Tensor,
    spec_bag: torch.Tensor,
    n_bags: int,
    ce_raw: torch.Tensor,
    *,
    presorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        S = spec_pmz.shape[0]
        dev = peak_mz.device
        ps = peak_spec.long()
        w = torch.where(spec_valid[ps] & (w_safe > 0.0), w_safe.float(), torch.zeros_like(w_safe, dtype=torch.float32))
        pv = w > 0.0
        z0 = torch.zeros_like(w)

        mz_d = peak_mz.double()
        pmz_d = spec_pmz.double()
        pmz_p = pmz_d[ps]
        mz_f = peak_mz.float()

        is_m0 = pv & ((mz_d - pmz_p).abs() <= 0.015)
        is_m1 = pv & (((mz_d - pmz_p) - C13_DELTA).abs() <= 0.020)
        is_m2 = pv & (((mz_d - pmz_p) - 2.0 * C13_DELTA).abs() <= 0.025)
        is_lo = pv & (mz_d < (0.5 * pmz_p))
        is_hi = pv & (mz_d >= (0.5 * pmz_p)) & (mz_d < (pmz_p - 0.5))
        is_frag = pv & (mz_d < (pmz_p - 0.5))

        agg = segment_sum(
            torch.stack(
                (
                    w,
                    torch.where(is_m0, w, z0),
                    torch.where(is_m1, w, z0),
                    torch.where(is_m2, w, z0),
                    torch.where(pv, w * mz_f, z0),
                    pv.float(),
                    torch.where(is_lo, w, z0),
                    torch.where(is_hi, w, z0),
                ),
                dim=-1,
            ),
            ps,
            S,
            presorted=presorted,
        )
        w_tot = agg[:, 0].clamp(min=1e-8)
        prec_surv = (agg[:, 1] / w_tot).clamp(0.0, 1.0)
        m1_ratio = (agg[:, 2] / agg[:, 1].clamp(min=1e-6)).clamp(0.0, 2.0) * (agg[:, 1] > 1e-5).float()
        m2_ratio = (agg[:, 3] / agg[:, 1].clamp(min=1e-6)).clamp(0.0, 2.0) * (agg[:, 1] > 1e-5).float()
        pmz_s = spec_pmz.float().clamp(min=50.0)
        w_mean_ratio = ((agg[:, 4] / w_tot) / pmz_s).clamp(0.0, 1.2)
        log_npk = torch.log1p(agg[:, 5]) / 5.0
        frac_lo = (agg[:, 6] / w_tot).clamp(0.0, 1.0)
        frac_hi = (agg[:, 7] / w_tot).clamp(0.0, 1.0)

        max_frag_mz = segment_amax(torch.where(is_frag, mz_f, torch.zeros_like(mz_f)), ps, S)
        max_frag_ratio = (max_frag_mz / pmz_s).clamp(0.0, 1.0)

        min_mz_p = torch.where(pv, mz_f, torch.full_like(mz_f, 1e6))
        spec_min_mz = torch.full((S,), 1e6, device=dev, dtype=torch.float32)
        spec_min_mz.scatter_reduce_(0, ps, min_mz_p, reduce="amin", include_self=True)
        spec_min_mz = torch.where(spec_valid & (spec_min_mz < 1e5), spec_min_mz, torch.full_like(spec_min_mz, 50.0))

        p_norm = (w / w_tot[ps]).clamp(min=1e-8)
        ent_terms = torch.where(pv, -p_norm * torch.log(p_norm), z0)
        spec_ent = segment_sum(ent_terms[:, None], ps, S, presorted=presorted)[:, 0].clamp(0.0, 10.0) / 5.0

        ce_known = torch.isfinite(ce_raw) & (ce_raw > 0.0)
        ce_cnt = ce_known.sum(dim=1)
        has_ce = (ce_cnt > 0).float()
        ce_vals = torch.where(ce_known, ce_raw.float(), torch.zeros_like(ce_raw, dtype=torch.float32))
        ce_mean = ce_vals.sum(dim=1) / ce_cnt.clamp(min=1).float()
        ce_min = torch.where(ce_known, ce_raw.float(), torch.full_like(ce_raw, 1e4, dtype=torch.float32)).amin(dim=1) * has_ce
        ce_max = torch.where(ce_known, ce_raw.float(), torch.full_like(ce_raw, -1e4, dtype=torch.float32)).amax(dim=1) * has_ce
        ce_spread = (ce_max - ce_min).clamp(min=0.0) * has_ce

        sb = spec_bag.long().clamp(0, max(n_bags - 1, 0))
        sb_pol = sb * 2 + (spec_charge < 0).long()
        n_bp = 2 * n_bags
        sv = spec_valid.float()
        bag_cnt = torch.zeros((n_bp,), device=dev, dtype=torch.float32).index_add_(0, sb_pol, sv).clamp(min=1.0)
        bag_prec_mean = torch.zeros((n_bp,), device=dev, dtype=torch.float32).index_add_(0, sb_pol, prec_surv * sv) / bag_cnt
        bag_wmean_mean = torch.zeros((n_bp,), device=dev, dtype=torch.float32).index_add_(0, sb_pol, w_mean_ratio * sv) / bag_cnt
        bag_ce_cnt = torch.zeros((n_bp,), device=dev, dtype=torch.float32).index_add_(0, sb_pol, has_ce * sv).clamp(min=1.0)
        bag_ce_mean = torch.zeros((n_bp,), device=dev, dtype=torch.float32).index_add_(0, sb_pol, ce_mean * has_ce * sv) / bag_ce_cnt

        bag_min_mz = torch.full((n_bp,), 1e6, device=dev, dtype=torch.float32)
        bag_min_mz.scatter_reduce_(0, sb_pol, torch.where(spec_valid, spec_min_mz, torch.full_like(spec_min_mz, 1e6)), reduce="amin", include_self=True)
        bag_min_mz = torch.where(bag_min_mz < 1e5, bag_min_mz, torch.full_like(bag_min_mz, 50.0)).clamp(min=20.0, max=150.0)
        spec_bag_min_mz = bag_min_mz[sb_pol]

        rel_prec = prec_surv - bag_prec_mean[sb_pol]
        rel_wmean = w_mean_ratio - bag_wmean_mean[sb_pol]
        rel_ce = (ce_mean - bag_ce_mean[sb_pol]) * has_ce / 50.0
        log_n_scans = torch.log1p(bag_cnt[sb_pol]) / 3.0

        bd = torch.stack(
            (
                prec_surv,
                w_mean_ratio,
                max_frag_ratio,
                log_npk,
                spec_ent,
                frac_lo,
                frac_hi,
                (pmz_s / 500.0).clamp(0.0, 4.0),
                spec_charge.float().clamp(-2.0, 2.0),
                has_ce,
                ce_mean / 100.0,
                ce_spread / 100.0,
                (ce_cnt.float() > 1.5).float(),
                rel_prec,
                rel_wmean,
                rel_ce,
                log_n_scans,
                spec_bag_min_mz / 150.0,
            ),
            dim=-1,
        )

        iso_obs = torch.stack(
            (
                m1_ratio,
                m2_ratio,
                (agg[:, 1] > 1e-5).float(),
                (agg[:, 2] > 1e-5).float(),
                (agg[:, 3] > 1e-5).float(),
                (pmz_s / 500.0).clamp(0.0, 4.0),
            ),
            dim=-1,
        )
        return bd, iso_obs, spec_bag_min_mz


class UniversalObservationHead(nn.Module):
    def __init__(
        self,
        n_energies: int = 4,
        f_obs_min: float = 1e-3,
        f_obs_max: float = 0.25,
        freeze_floor_shift: bool = False,
        latent_ppm_grid: tuple[float, ...] = (),
        latent_ppm_two_regime: bool = False,
        latent_ppm_prior_std: float = 3.5,
    ):
        super().__init__()
        self.n_energies = int(n_energies)
        self.f_obs_min = float(f_obs_min)
        self.f_obs_max = float(f_obs_max)
        self.freeze_floor_shift = bool(freeze_floor_shift)
        self.latent_ppm_two_regime = bool(latent_ppm_two_regime)
        self.latent_ppm_prior_std = float(latent_ppm_prior_std)
        if latent_ppm_grid:
            self.register_buffer("latent_ppm_deltas", torch.tensor(latent_ppm_grid, dtype=torch.float32), persistent=False)
            self.latent_ppm_beta = 3.0
            if self.latent_ppm_two_regime:
                self.log_sigma_ppm_tight: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(1.3), dtype=torch.float32))
                self.log_sigma_ppm_tight.scalar = True
                self.log_sigma_ppm_wide: nn.Parameter | None = nn.Parameter(torch.tensor(math.log(4.8), dtype=torch.float32))
                self.log_sigma_ppm_wide.scalar = True
                self.regime_logit: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
                self.regime_logit.scalar = True
            else:
                self.log_sigma_ppm_tight = None
                self.log_sigma_ppm_wide = None
                self.regime_logit = None
        else:
            self.latent_ppm_deltas = None
            self.latent_ppm_beta = 3.0
            self.log_sigma_ppm_tight = None
            self.log_sigma_ppm_wide = None
            self.regime_logit = None

        self.ce_scale_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0), dtype=torch.float32))
        self.ce_gamma_raw = nn.Parameter(torch.tensor(math.log(0.4 / 0.8), dtype=torch.float32))
        self.ce_shift_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        targets = tuple(15.0 + 55.0 * k / max(self.n_energies - 1, 1) for k in range(self.n_energies))
        gaps = [targets[0]] + [targets[k] - targets[k - 1] for k in range(1, self.n_energies)]
        raw_init = torch.tensor([_inv_softplus(max((g - 5.0) / 4.0, 0.25)) for g in gaps], dtype=torch.float32)
        self.ce_quad_raw = nn.Parameter(raw_init)
        self.quad_pi_logits = nn.Parameter(torch.zeros(self.n_energies, dtype=torch.float32))

        self.trans_net = nn.Sequential(
            nn.Linear(2, 32),
            nn.SiLU(),
            nn.Linear(32, N_TRANS_BASIS),
        )
        nn.init.zeros_(self.trans_net[-1].weight)
        nn.init.zeros_(self.trans_net[-1].bias)

        self.floor_shift = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.log_detect_slope = nn.Parameter(torch.tensor(math.log(0.5), dtype=torch.float32))

        self.offset_ppm = nn.Parameter(torch.zeros((1, 2), dtype=torch.float32))
        self.log_sigma_ppm = nn.Parameter(torch.tensor([math.log(4.0)], dtype=torch.float32))
        self.log_sigma_abs = nn.Parameter(torch.tensor([math.log(5e-4)], dtype=torch.float32))

        self.iso_net = nn.Sequential(
            nn.Linear(N_ISO_OBS_FEATURES, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.iso_net[-1].weight)
        nn.init.zeros_(self.iso_net[-1].bias)

    def quadrature_nodes(self) -> tuple[torch.Tensor, torch.Tensor]:
        inc = 5.0 + 4.0 * F.softplus(self.ce_quad_raw)
        ce_quad = torch.cumsum(inc, dim=-1).clamp(max=180.0)
        log_pi_quad = F.log_softmax(self.quad_pi_logits, dim=-1)
        return ce_quad, log_pi_quad

    def calibrate_ce(
        self,
        ce: torch.Tensor,
        precursor_mz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        K = self.n_energies
        dev = ce.device
        S = ce.shape[0]
        known = torch.isfinite(ce) & (ce > 0.0)
        n = known.sum(dim=1)
        srt = torch.sort(torch.where(known, ce.float(), torch.full_like(ce.float(), float("inf"))), dim=1).values
        k = torch.arange(K, device=dev)
        if K == 1:
            pick = torch.zeros((S, 1), dtype=torch.long, device=dev)
        else:
            spread = torch.round(k[None, :] * (n[:, None] - 1).clamp(min=0) / (K - 1)).long()
            pick = torch.where(n[:, None] > K, spread, k[None, :]).clamp(max=ce.shape[1] - 1)
        has_any = n > 0
        e_raw = torch.where(has_any[:, None] & (k[None, :] < n.clamp(max=K)[:, None]), torch.take_along_dim(srt, pick, 1), 0.0)

        scale = F.softplus(self.ce_scale_raw)
        gamma = 1.2 * torch.sigmoid(self.ce_gamma_raw)
        shift = 20.0 * torch.tanh(self.ce_shift_raw / 20.0)
        mass_fac = (precursor_mz.float().clamp(min=50.0) / 500.0).pow(-gamma)
        calibrated = ((scale * mass_fac)[:, None] * e_raw + shift).clamp(min=2.0, max=200.0)

        live_known = k[None, :] < n.clamp(max=K)[:, None]
        n_act = live_known.sum(dim=1).clamp(min=1).float()
        log_pi_known = torch.where(live_known, -torch.log(n_act)[:, None], torch.full_like(calibrated, -torch.inf))

        ce_quad, log_pi_quad = self.quadrature_nodes()
        ce_missing = ce_quad[None, :].expand(S, K)
        log_pi_missing = log_pi_quad[None, :].expand(S, K)
        live_missing = torch.ones_like(live_known)

        ce_eff = torch.where(has_any[:, None], calibrated, ce_missing)
        live = torch.where(has_any[:, None], live_known, live_missing)
        log_pi = torch.where(has_any[:, None], log_pi_known, log_pi_missing)
        return ce_eff, live, log_pi, has_any.float()

    def transmission(
        self,
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        row_spec: torch.Tensor,
        bag_min_mz: torch.Tensor,
        *,
        presorted: bool = True,
    ) -> torch.Tensor:
        rs = row_spec.long()
        pmz_s = spec_pmz.float().clamp(min=50.0)
        t_feat = torch.stack((bag_min_mz.float().clamp(20.0, 150.0) / 150.0, torch.log(pmz_s / 300.0)), dim=-1)
        spec_w = self.trans_net(t_feat)
        w = gather(spec_w, rs, presorted=presorted)
        pmz = gather(pmz_s[:, None], rs, presorted=presorted)[:, 0]
        rho = (row_mass.float() / pmz).clamp(min=0.0, max=1.0)
        u = 2.0 * rho - 1.0
        u2 = u * u
        basis = torch.stack((u, u2, u * (u2 - 0.5), u2 * (u2 - 1.0)), dim=-1)
        raw = (basis * w).sum(dim=-1)
        return 4.0 * torch.tanh(raw / 4.0)

    def floor_params(self, f_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = torch.log(f_obs.float().clamp(min=self.f_obs_min, max=self.f_obs_max))
        if self.freeze_floor_shift:
            log_f_eff = base
        else:
            shift = 1.5 * torch.tanh(self.floor_shift / 1.5)
            log_f_eff = base + shift
        sigma_det = torch.exp(self.log_detect_slope.clamp(min=-1.5, max=1.5)).expand_as(log_f_eff)
        return log_f_eff, sigma_det

    def isotope_log_transmission(self, iso_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.iso_net(iso_obs.float())
        t1 = (1.2 * torch.sigmoid(logits[:, 0])).clamp(min=1e-12)
        t2 = (t1 * torch.sigmoid(logits[:, 1])).clamp(min=1e-12)
        return torch.log(t1), torch.log(t2)

    def latent_ppm_hypotheses(self, delta_ppm: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        assert self.latent_ppm_deltas is not None
        deltas = self.latent_ppm_deltas
        G = deltas.shape[0]
        base_off = self.offset_ppm[0] if delta_ppm == 0.0 else (self.offset_ppm[0] + float(delta_ppm))
        off_g = base_off[None, :] + deltas[:, None]
        p_delta = -0.5 * (deltas / max(self.latent_ppm_prior_std, 0.5)).square()
        beta_cal = float(self.latent_ppm_beta)
        if self.latent_ppm_two_regime:
            assert self.log_sigma_ppm_tight is not None and self.log_sigma_ppm_wide is not None and self.regime_logit is not None
            lp_t = self.log_sigma_ppm_tight.clamp(min=math.log(0.5), max=math.log(3.0))
            lp_w = self.log_sigma_ppm_wide.clamp(min=math.log(2.5), max=math.log(12.0))
            offset_grid = torch.cat((off_g, off_g), dim=0).contiguous()
            lp_grid = torch.cat((lp_t.expand(G), lp_w.expand(G)), dim=0).contiguous()
            r_log = self.regime_logit.clamp(min=-4.0, max=4.0)
            log_prior = torch.cat((p_delta + F.logsigmoid(r_log), p_delta + F.logsigmoid(-r_log)), dim=0)
        else:
            offset_grid = off_g.contiguous()
            lp_grid = self.log_sigma_ppm[0].expand(G).contiguous()
            log_prior = p_delta
        return offset_grid, lp_grid, F.log_softmax(log_prior, dim=0), beta_cal


class BagLatentCEEstimator(nn.Module):
    def __init__(self, n_energies: int = 4, n_adducts: int = 64, hidden: int = 96):
        super().__init__()
        self.n_energies = int(n_energies)
        self.adduct_emb = nn.Embedding(n_adducts + 1, 16)
        self.trunk_known = nn.Sequential(
            nn.Linear(N_BAG_BREAKDOWN + 16, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.trunk_miss = nn.Sequential(
            nn.Linear(N_BAG_BREAKDOWN + 16, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.delta_ce_miss = nn.Linear(hidden, self.n_energies)
        self.delta_pi_miss = nn.Linear(hidden, self.n_energies)
        self.delta_ce_known = nn.Linear(hidden, self.n_energies)
        self.delta_pi_known = nn.Linear(hidden, self.n_energies)
        for head in (self.delta_ce_miss, self.delta_pi_miss, self.delta_ce_known, self.delta_pi_known):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        mask = torch.ones(N_BAG_BREAKDOWN, dtype=torch.float32)
        mask[9] = 0.0
        mask[10] = 0.0
        mask[11] = 0.0
        mask[12] = 0.0
        mask[15] = 0.0
        self.register_buffer("ce_meta_mask", mask, persistent=False)

    def forward(
        self,
        bd_feat: torch.Tensor,
        adduct_id: torch.Tensor,
        ce_eff: torch.Tensor,
        live: torch.Tensor,
        log_pi: torch.Tensor,
        has_ce: torch.Tensor,
        ce_quad: torch.Tensor,
        log_pi_quad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        unk = self.adduct_emb.num_embeddings - 1
        ad = torch.where((adduct_id >= 0) & (adduct_id < self.adduct_emb.num_embeddings), adduct_id.long(), unk)
        ad_e = self.adduct_emb(ad)
        bd_f = bd_feat.float()
        h_k = self.trunk_known(torch.cat((bd_f, ad_e), dim=-1))
        h_m = self.trunk_miss(torch.cat((bd_f * self.ce_meta_mask[None, :], ad_e), dim=-1))

        dce_m = 45.0 * torch.tanh(self.delta_ce_miss(h_m) / 45.0)
        dpi_m = 4.0 * torch.tanh(self.delta_pi_miss(h_m) / 4.0)
        ce_q = ce_quad[None, :].expand_as(ce_eff)
        lp_q = log_pi_quad[None, :].expand_as(log_pi)
        ce_m = (ce_q + dce_m).clamp(min=2.0, max=200.0)
        lp_m = F.log_softmax(lp_q + dpi_m, dim=-1)

        dce_k = 20.0 * torch.tanh(self.delta_ce_known(h_k) / 20.0)
        dpi_k = 3.0 * torch.tanh(self.delta_pi_known(h_k) / 3.0)
        ce_k = (ce_eff + dce_k).clamp(min=2.0, max=200.0)
        raw_pi_k = torch.where(live, log_pi + dpi_k, torch.full_like(log_pi, -torch.inf))
        z_k = safe_row_lse(raw_pi_k, live)
        z_k_safe = torch.where(torch.isfinite(z_k), z_k, torch.zeros_like(z_k))
        lp_k = torch.where(live, raw_pi_k - z_k_safe[:, None], torch.full_like(raw_pi_k, -torch.inf))

        known_flag = (has_ce > 0.5)[:, None]
        ce_out = torch.where(known_flag, ce_k, ce_m)
        lp_out = torch.where(known_flag, lp_k, lp_m)

        pi_post = torch.where(torch.isfinite(lp_out), torch.exp(lp_out.clamp(max=0.0)), torch.zeros_like(lp_out))
        ce_hat = (pi_post * ce_out).sum(dim=-1)

        pi_aux = F.softmax(lp_q.detach() + dpi_m, dim=-1)
        ce_aux = (ce_q.detach() + dce_m).clamp(min=2.0, max=200.0)
        ce_hat_aux = (pi_aux * ce_aux).sum(dim=-1)
        return ce_out, lp_out, ce_hat, ce_hat_aux


def _safe_adduct_index(adduct_id: torch.Tensor, n_known: int) -> torch.Tensor:
    al = adduct_id.long()
    return torch.where((al >= 0) & (al < n_known), al, torch.full_like(al, n_known))


def isotope_rows_64(
    full: dict[str, torch.Tensor],
    carrier: torch.Tensor,
    has_carrier: torch.Tensor,
    isotopes: torch.Tensor,
) -> dict[str, torch.Tensor]:
    rs = full["row_spec"].long()
    n_known = carrier.shape[0] - 1
    ad = _safe_adduct_index(full["adduct_id"][rs], n_known)
    sign = torch.sign(full["spec_charge"][rs].to(torch.float64))
    h_vec = (torch.arange(len(ELEMENTS), device=rs.device) == I_H).to(torch.float64)
    form = composition(full)[full["row_formula"].long()].to(torch.float64)
    has = has_carrier[ad]
    sums = _sum_rows(isotopes, form + sign[:, None] * h_vec)
    proton, material = torch.stack(centroids(sums)), torch.stack(weights(sums)) > SATELLITE_MIN
    with_carrier = torch.stack(centroids(_sum_rows(isotopes, form + carrier[ad])))
    sat = torch.where(has, with_carrier, proton)
    apart = has & material & ((with_carrier - proton).abs() > CENTROID_TOL)
    own = torch.full_like(has, COL_ALL, dtype=torch.int8)
    sat_cols = torch.where(apart, torch.full_like(own, COL_CARRIER), own)
    shift = torch.cat([torch.zeros_like(sat[:1]), sat]).reshape(-1)
    cols = torch.cat([own[None], sat_cols]).reshape(-1)

    mass = full["row_mass"].repeat(ISOTOPE_ORDERS) + shift
    spec = full["row_spec"].long().repeat(ISOTOPE_ORDERS)
    mass_q = torch.round(mass.clamp(min=0.0, max=65535.0) * 1.0e6).to(torch.int64)
    perm = torch.sort((spec << 36) | mass_q, stable=True).indices
    inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(perm.shape[0], device=perm.device))
    out = {
        "row_mass": mass[perm],
        "row_shift": shift[perm],
        "row_spec": full["row_spec"].repeat(ISOTOPE_ORDERS)[perm],
        "row_h": full["row_h"].repeat(ISOTOPE_ORDERS)[perm],
        "row_o": full["row_o"].repeat(ISOTOPE_ORDERS)[perm],
        "row_cols": cols[perm],
        "iso_perm": perm,
        "iso_inv": inv,
    }
    if "row_c" in full and "row_n" in full:
        out["row_c"] = full["row_c"].repeat(ISOTOPE_ORDERS)[perm]
        out["row_n"] = full["row_n"].repeat(ISOTOPE_ORDERS)[perm]
    return out


def bernoulli_missing_score(
    log_p_det: torch.Tensor,
    item_valid: torch.Tensor,
    e_item: torch.Tensor,
    n_edges: torch.Tensor,
    row_spec: torch.Tensor,
    spec_valid: torch.Tensor,
    log_f_eff: torch.Tensor,
    sigma_det: torch.Tensor,
    *,
    eps: float = 0.02,
    presorted: bool = True,
    observable_mask: torch.Tensor | None = None,
    unweighted: bool = False,
    spec_peak_cnt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    R, n_items = log_p_det.shape
    S = spec_valid.shape[0]
    dev = log_p_det.device
    rs = row_spec.long()

    present_bits = item_presence(e_item, n_edges, R, n_items)
    j = torch.arange(n_items, device=dev, dtype=torch.int64)
    matched = (((present_bits[:, None] >> j[None, :]) & 1) != 0) & item_valid

    unm_cand = item_valid & (~matched)
    if observable_mask is not None:
        unm_cand = unm_cand & observable_mask
    unmatched_lse = safe_row_lse(log_p_det, unm_cand)
    unmatched_row = torch.isfinite(unmatched_lse) & spec_valid[rs]

    row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)[:, 0]
    row_sig = gather(sigma_det[:, None], rs, presorted=presorted)[:, 0]
    safe_lp = torch.where(unmatched_row, unmatched_lse, torch.full_like(unmatched_lse, -40.0))
    det_prob = (1.0 - float(eps)) * torch.sigmoid((safe_lp - row_log_f) / row_sig)
    if unweighted:
        per_row_log = torch.log((1.0 - det_prob).clamp(min=1e-6)).clamp(min=-4.0)
        log_non_det = torch.where(unmatched_row, per_row_log, torch.zeros_like(safe_lp))
        ll_miss = segment_pool(log_non_det[:, None], rs, S, presorted=presorted)[:, 0]
        if spec_peak_cnt is not None:
            ll_miss = ll_miss / spec_peak_cnt.float().clamp(min=4.0)
        else:
            ll_miss = ll_miss / 8.0
    else:
        p_unm = torch.where(unmatched_row, torch.exp(safe_lp.clamp(max=0.0)), torch.zeros_like(safe_lp))
        log_non_det = torch.where(unmatched_row, p_unm * torch.log((1.0 - det_prob).clamp(min=1e-6)), torch.zeros_like(safe_lp))
        ll_miss = segment_pool(log_non_det[:, None], rs, S, presorted=presorted)[:, 0]
    ll_miss = torch.where(spec_valid, ll_miss, torch.zeros_like(ll_miss))

    row_unmatched_lp = torch.where(unmatched_row, unmatched_lse, torch.full_like(unmatched_lse, -torch.inf))
    return ll_miss, row_unmatched_lp, matched


class AdductEnergyFiLM(nn.Module):
    def __init__(self, d_pair: int, d_cond: int):
        super().__init__()
        self.d_pair = int(d_pair)
        self.register_buffer("freqs", torch.exp(torch.linspace(0.0, math.log(100.0), 8)), persistent=False)
        self.ce_proj = nn.Linear(3 + 16, self.d_pair)
        self.cond_proj = nn.Linear(int(d_cond), self.d_pair)
        self.mid = nn.Sequential(nn.LayerNorm(self.d_pair), nn.GELU(), nn.Linear(self.d_pair, self.d_pair), nn.LayerNorm(self.d_pair), nn.GELU())
        self.out = nn.Linear(self.d_pair, 2 * self.d_pair)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ce_eff: torch.Tensor, has_ce: torch.Tensor, cond_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        h = self.ce_proj(feats) + self.cond_proj(cond_base.float()).unsqueeze(1)
        gamma, beta = self.out(self.mid(h)).chunk(2, dim=-1)
        return gamma, beta


class ForwardPhysicsTrunk(FragmentEncoding, nn.Module):
    def __init__(self, cfg: IsoPhysConfig):
        super().__init__()
        self.isophys_cfg = cfg
        self.cfg = cfg.forward_base_config()
        self.n_items = cfg.n_items
        self.pair_lse_backend = "scatter"

        self.mol = MoleculeEncoder(self.cfg)
        if cfg.use_rich_bond_bias:
            self.rich_bond_bias: nn.Embedding | None = nn.Embedding(20, cfg.n_heads)
            nn.init.zeros_(self.rich_bond_bias.weight)
        else:
            self.rich_bond_bias = None
        self.base_cond = BaseChemCondition(self.cfg)
        self._build_pooling(self.cfg)
        if cfg.use_nl_abs_sines:
            in_dim = len(ELEMENTS) * 2 * (1 + len(ABS_SINE_PERIODS))
            self.formula_lin = nn.Linear(in_dim, cfg.d_model)
            self.register_buffer(
                "abs_sine_freqs",
                torch.tensor([math.pi / p for p in ABS_SINE_PERIODS], dtype=torch.float32),
                persistent=False,
            )

        d, dp = cfg.d_model, cfg.d_pair
        self.frag_proj = nn.Linear(d, dp)
        self.frag_set = nn.ModuleList(
            FragmentCascadeBlock(
                dp,
                cfg.frag_heads,
                cfg.ffn_mult,
                cfg.qk_norm,
                cfg.zero_init,
                cfg.relu2,
                ssmax=cfg.frag_ssmax,
                exact_dag=cfg.frag_cascade_dag,
            )
            for _ in range(cfg.frag_layers)
        )
        if cfg.frag_cascade_dag is not True:
            self.register_buffer("cascade_byte_table", _build_byte_table(), persistent=True)
        if cfg.frag_cascade_modes > 0:
            self.ion_mode_head: IonModeCascadeHead | None = IonModeCascadeHead(dp, n_modes=cfg.frag_cascade_modes, zero_init=True)
            self.register_buffer("adduct_ion_mode", torch.tensor(adduct_ion_modes(cfg.adducts), dtype=torch.long), persistent=False)
        else:
            self.ion_mode_head = None

        self.film = nn.Linear(d, 2 * dp)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.item_hidden_pre = nn.Sequential(nn.GELU(), nn.Linear(dp, dp), nn.LayerNorm(dp))
        self.energy_cond = EnergyFiLM(dp)
        if cfg.adduct_energy_film:
            self.adduct_energy_film: AdductEnergyFiLM | None = AdductEnergyFiLM(dp, d)
        else:
            self.adduct_energy_film = None
        self.item_out = nn.Linear(dp, self.n_items)
        self.peak_noise = PeakNoise(self.cfg)
        self.ce_noise_proj = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        nn.init.zeros_(self.ce_noise_proj[-1].weight)
        nn.init.zeros_(self.ce_noise_proj[-1].bias)

        self.obs = UniversalObservationHead(
            n_energies=cfg.n_energies,
            f_obs_min=cfg.f_obs_min,
            f_obs_max=cfg.f_obs_max,
            freeze_floor_shift=cfg.freeze_floor_shift,
            latent_ppm_grid=cfg.latent_ppm_grid,
            latent_ppm_two_regime=cfg.latent_ppm_two_regime,
            latent_ppm_prior_std=cfg.latent_ppm_prior_std,
        )
        self.latent_ce = BagLatentCEEstimator(n_energies=cfg.n_energies, n_adducts=cfg.n_adducts)

        if cfg.cut_chem_feats:
            self.bond_chem_proj: nn.Linear | None = nn.Linear(N_BOND_CHEM_FEAT, d, bias=False)
            nn.init.zeros_(self.bond_chem_proj.weight)
            self.cut_set_mlp: nn.Sequential | None = nn.Sequential(nn.Linear(N_CUT_SET_FEAT, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.cut_set_mlp[-1].weight)
            nn.init.zeros_(self.cut_set_mlp[-1].bias)
            self.max_cut_proj: nn.Linear | None = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.max_cut_proj.weight)
        else:
            self.bond_chem_proj = None
            self.cut_set_mlp = None
            self.max_cut_proj = None

        if cfg.use_local_fg:
            self.local_fg_frag_mlp = nn.Sequential(nn.Linear(N_LOCAL_FG_POOLED, d), nn.GELU(), nn.Linear(d, d))
            fg_out_dim = self.n_items * (cfg.frag_cascade_modes if cfg.frag_cascade_modes > 0 else 1)
            self.local_fg_item_gate = nn.Sequential(nn.Linear(N_LOCAL_FG_POOLED, 64), nn.GELU(), nn.Linear(64, fg_out_dim))
            nn.init.zeros_(self.local_fg_item_gate[-1].weight)
            nn.init.zeros_(self.local_fg_item_gate[-1].bias)
        else:
            self.local_fg_frag_mlp = None
            self.local_fg_item_gate = None

        if cfg.use_isotope_envelope:
            at = adduct_tables(cfg.adducts)
            car = torch.as_tensor(at["carrier"], dtype=torch.float64)
            has_c = torch.as_tensor(at["has_carrier"], dtype=torch.bool)
            dlt = torch.as_tensor(at["delta"], dtype=torch.float64)
            car = torch.cat((car, torch.zeros((1, car.shape[1]), dtype=torch.float64)), dim=0)
            has_c = torch.cat((has_c, torch.zeros((1,), dtype=torch.bool)), dim=0)
            dlt = torch.cat((dlt, torch.zeros((1, dlt.shape[1]), dtype=torch.float64)), dim=0)
            self.register_buffer("isotopes", torch.as_tensor(ISOTOPES, dtype=torch.float32), persistent=False)
            self.register_buffer("isotopes64", torch.as_tensor(ISOTOPES, dtype=torch.float64), persistent=False)
            self.register_buffer("adduct_carrier", car, persistent=False)
            self.register_buffer("adduct_has_carrier", has_c, persistent=False)
            self.register_buffer("adduct_delta", dlt, persistent=False)

        self.register_buffer("lane_dc", torch.as_tensor(LANE64_DC[: self.n_items], dtype=torch.float32), persistent=False)
        self.register_buffer("lane_dhl", torch.as_tensor(LANE64_DH_LOSS[: self.n_items], dtype=torch.float32), persistent=False)
        self.register_buffer("lane_dn", torch.as_tensor(LANE64_DN[: self.n_items], dtype=torch.float32), persistent=False)
        self.register_buffer("lane_do", torch.as_tensor(LANE64_DO[: self.n_items], dtype=torch.float32), persistent=False)
        self.register_buffer("lane_carrier", torch.as_tensor(LANE64_CARRIER[: self.n_items], dtype=torch.float32), persistent=False)
        from casmi.models.forward.data import M_C, M_N, M_O

        lane_neut = -(
            LANE64_DC[: self.n_items] * M_C
            + LANE64_DH_LOSS[: self.n_items] * M_H
            + LANE64_DN[: self.n_items] * M_N
            + LANE64_DO[: self.n_items] * M_O
        )
        self.register_buffer("lane_neutral_delta", torch.as_tensor(lane_neut, dtype=torch.float32), persistent=False)

    @property
    def output_layers(self) -> tuple[nn.Module, ...]:
        outs: list[nn.Module] = [self.item_out, self.latent_ce.delta_ce_miss, self.latent_ce.delta_pi_miss]
        if self.local_fg_item_gate is not None:
            outs.append(self.local_fg_item_gate[-1])
        if self.ion_mode_head is not None:
            outs.append(self.ion_mode_head.mlp_out)
        if self.adduct_energy_film is not None:
            outs.append(self.adduct_energy_film.out)
        if self.bond_chem_proj is not None:
            outs.append(self.bond_chem_proj)
        if self.cut_set_mlp is not None:
            outs.append(self.cut_set_mlp[-1])
        if self.max_cut_proj is not None:
            outs.append(self.max_cut_proj)
        return tuple(outs)

    def _compute_bond_chem(self, indexed: dict[str, torch.Tensor]) -> torch.Tensor:
        bond_tok = indexed["bond_tok"]
        B = bond_tok.shape[0]
        dev = bond_tok.device
        if B == 0:
            return torch.zeros((0, N_BOND_CHEM_FEAT), device=dev, dtype=torch.float32)
        tf = indexed["tok_feat"]
        T = tf.shape[0]
        elem = tf[:, 0]
        deg = tf[:, 1]
        nh = tf[:, 2].float()
        chg = (tf[:, 3] != 2).float()
        arom = tf[:, 4] > 0
        rcnt = tf[:, 5]
        rmin = tf[:, 6]
        hyb = tf[:, 7]
        is_c = elem == _C_ELEM_IDX
        is_het = (elem != _C_ELEM_IDX) & (elem != _H_ELEM_IDX)

        bf = indexed["bond_feat"]
        bt = bf[:, 0]
        conj = bf[:, 1] > 0
        in_ring = bf[:, 2] > 0
        u = bond_tok[:, 0].clamp(0, max(T - 1, 0))
        v = bond_tok[:, 1].clamp(0, max(T - 1, 0))

        adj_arom = torch.zeros((T,), device=dev, dtype=torch.float32)
        adj_arom.scatter_reduce_(0, u, arom[v].float(), reduce="amax", include_self=True)
        adj_arom.scatter_reduce_(0, v, arom[u].float(), reduce="amax", include_self=True)
        sp2_v = ((hyb[v] == 2) | (bt >= 2)).float()
        sp2_u = ((hyb[u] == 2) | (bt >= 2)).float()
        adj_sp2 = torch.zeros((T,), device=dev, dtype=torch.float32)
        adj_sp2.scatter_reduce_(0, u, sp2_v, reduce="amax", include_self=True)
        adj_sp2.scatter_reduce_(0, v, sp2_u, reduce="amax", include_self=True)
        adj_het = torch.zeros((T,), device=dev, dtype=torch.float32)
        adj_het.scatter_reduce_(0, u, is_het[v].float(), reduce="amax", include_self=True)
        adj_het.scatter_reduce_(0, v, is_het[u].float(), reduce="amax", include_self=True)

        is_rot = (bt == 1) & (~in_ring) & (~conj) & (deg[u] >= 2) & (deg[v] >= 2)
        is_chet = (is_c[u] & is_het[v]) | (is_het[u] & is_c[v])
        is_hhet = is_het[u] & is_het[v]
        is_cc_unact = is_c[u] & is_c[v] & (bt == 1) & (~conj) & (~arom[u]) & (~arom[v])
        is_arom_b = bt == 4
        is_benz = (bt == 1) & ((arom[u] & ~arom[v]) | (arom[v] & ~arom[u]) | ((adj_arom[u] > 0.5) & ~arom[u]) | ((adj_arom[v] > 0.5) & ~arom[v]))
        is_allyl = (bt == 1) & ((adj_sp2[u] > 0.5) | (adj_sp2[v] > 0.5))
        is_ahet = (bt == 1) & ((adj_het[u] > 0.5) | (adj_het[v] > 0.5))
        is_smring = in_ring & (((rmin[u] >= 3) & (rmin[u] <= 4)) | ((rmin[v] >= 3) & (rmin[v] <= 4)))
        is_fused = in_ring & ((rcnt[u] >= 2) | (rcnt[v] >= 2))
        end_h = (nh[u] + nh[v]) * 0.25
        end_chg = ((chg[u] > 0.5) | (chg[v] > 0.5)).float()
        return torch.stack(
            (
                is_rot.float(),
                is_chet.float(),
                is_hhet.float(),
                is_cc_unact.float(),
                is_arom_b.float(),
                is_benz.float(),
                is_allyl.float(),
                is_ahet.float(),
                is_smring.float(),
                is_fused.float(),
                end_h,
                end_chg,
            ),
            dim=-1,
        )

    def _compute_cut_set_features(
        self,
        indexed: dict[str, torch.Tensor],
        bond_chem: torch.Tensor,
        cb: torch.Tensor,
    ) -> torch.Tensor:
        SL = cb.shape[0]
        dev = cb.device
        B = bond_chem.shape[0]
        if B == 0 or SL == 0:
            return torch.zeros((SL, N_CUT_SET_FEAT), device=dev, dtype=torch.float32)
        valid = cb >= 0
        cbs = cb.clamp(min=0, max=max(B - 1, 0))
        bf_ring = (indexed["bond_feat"][:, 2] > 0).float()
        v_f = valid.float()
        n_ring = (bf_ring[cbs] * v_f).sum(dim=1)
        n_arom = (bond_chem[:, 4][cbs] * v_f).sum(dim=1)
        n_rot = (bond_chem[:, 0][cbs] * v_f).sum(dim=1)
        n_chet = (bond_chem[:, 1][cbs] * v_f).sum(dim=1)
        n_unact = (bond_chem[:, 3][cbs] * v_f).sum(dim=1)
        n_smring = (bond_chem[:, 8][cbs] * v_f).sum(dim=1)

        pc = indexed["pair_code"]
        rows, L, _ = pc.shape
        pc_flat = pc.view(rows * L, L)
        btok = indexed["bond_tok"]
        T_max = max(rows * L - 1, 0)
        bu_all = btok[:, 0].clamp(0, T_max)
        bv_all = btok[:, 1].clamp(0, T_max)
        min_spd = torch.full((SL,), 16.0, device=dev, dtype=torch.float32)
        has_pair = torch.zeros((SL,), device=dev, dtype=torch.bool)
        if cb.shape[1] >= 2:
            for i in range(cb.shape[1]):
                for j in range(i + 1, cb.shape[1]):
                    ok = valid[:, i] & valid[:, j]
                    ui, vi = bu_all[cbs[:, i]], bv_all[cbs[:, i]]
                    uj, vj = bu_all[cbs[:, j]], bv_all[cbs[:, j]]
                    luj = torch.remainder(uj, L)
                    lvj = torch.remainder(vj, L)
                    s1 = (pc_flat[ui, luj] // N_BOND_CODES).float()
                    s2 = (pc_flat[ui, lvj] // N_BOND_CODES).float()
                    s3 = (pc_flat[vi, luj] // N_BOND_CODES).float()
                    s4 = (pc_flat[vi, lvj] // N_BOND_CODES).float()
                    sp_ij = torch.minimum(torch.minimum(s1, s2), torch.minimum(s3, s4)).clamp(0.0, 15.0)
                    min_spd = torch.where(ok, torch.minimum(min_spd, sp_ij), min_spd)
                    has_pair = has_pair | ok
        min_spd_f = torch.where(has_pair, min_spd / 10.0, torch.zeros_like(min_spd))
        fc = indexed["frag_cuts"]
        is_rda = ((fc == 2) & (n_ring >= 1.5) & has_pair & (min_spd <= 3.5)).float()
        is_multi_ring = ((fc == 2) & (n_ring >= 1.5) & has_pair & (min_spd >= 4.0)).float()
        is_ring_exo = ((fc >= 2) & (n_ring >= 0.5) & (n_rot >= 0.5)).float()
        return torch.stack(
            (
                n_ring / 3.0,
                n_arom / 3.0,
                n_rot / 3.0,
                n_chet / 3.0,
                n_unact / 3.0,
                n_smring / 3.0,
                min_spd_f,
                is_rda,
                is_multi_ring,
                is_ring_exo,
            ),
            dim=-1,
        )

    def _encode_formula_rows(self, batch: dict[str, torch.Tensor], n_mols: int) -> torch.Tensor:
        f_sub = batch["formula_vec"].float()
        f_mol = torch.zeros((n_mols, f_sub.shape[-1]), device=f_sub.device, dtype=torch.float32)
        f_mol.index_reduce_(0, batch["frag_mol"].long(), f_sub[batch["frag_formula"].long()], reduce="amax", include_self=True)
        u_mol = torch.zeros((f_sub.shape[0],), device=f_sub.device, dtype=torch.long)
        u_mol.scatter_(0, batch["frag_formula"].long(), batch["frag_mol"].long())
        f_nl = (f_mol[u_mol] - f_sub).clamp(min=0.0)
        if self.isophys_cfg.use_nl_abs_sines:
            feat = torch.cat(
                (
                    encode_formula_abs_sines(f_sub, freqs=self.abs_sine_freqs),
                    encode_formula_abs_sines(f_nl, freqs=self.abs_sine_freqs),
                ),
                dim=-1,
            )
            return self.formula_lin(feat.to(self.formula_lin.weight.dtype))
        return self.formula_lin(torch.cat((torch.log1p(f_sub), (f_sub > 0).float()), dim=-1).to(self.formula_lin.weight.dtype))

    def _fast_attention_bias(self, pair_code: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        zero = self.mol.virtual_bias.new_zeros(1, self.mol.heads)
        spd_tbl = torch.cat([self.mol.spd_bias.weight, self.mol.virtual_bias, zero], dim=0).to(dtype)
        bond_tbl = torch.cat([self.mol.bond_bias.weight, zero], dim=0).to(dtype)
        spd = pair_code // N_BOND_CODES
        bond = pair_code % N_BOND_CODES
        masked = spd == SPD_MASKED
        spd_s = torch.where(masked, SPD_SELF, spd)
        bias = (spd_tbl[spd_s] + bond_tbl[bond]).permute(0, 3, 1, 2)
        return bias.masked_fill(masked[:, None], -torch.inf)

    def _encode_mol_graph(self, indexed: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        pair_code = indexed["pair_code"]
        rows, L, _ = pair_code.shape
        dev = pair_code.device.type
        x = embed_sum(indexed["tok_feat"], self.mol.atom_emb)
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        x = x.to(act)
        g = self.mol.global_tok.view(1, -1).to(act)
        x = torch.where((indexed["tok_kind"] == 1)[:, None], g, x).view(rows, L, -1)
        bias = self._fast_attention_bias(pair_code, act)

        if self.rich_bond_bias is not None:
            bt = indexed["bond_tok"]
            if bt.shape[0] > 0:
                bf = indexed["bond_feat"]
                u, v = bt[:, 0], bt[:, 1]
                tk = indexed["tok_kind"]
                valid_b = (u != v) & (tk[u] == 2) & (tk[v] == 2)
                b_code = bf[:, 0].clamp(0, 4) * 4 + bf[:, 1].clamp(0, 1) * 2 + bf[:, 2].clamp(0, 1)
                b_val = self.rich_bond_bias(b_code).to(bias.dtype) * valid_b[:, None].to(bias.dtype)
                row_i = torch.div(u, L, rounding_mode="floor")
                lu = torch.remainder(u, L)
                lv = torch.remainder(v, L)
                ll = L * L
                idx_uv = row_i * ll + lu * L + lv
                idx_vu = row_i * ll + lv * L + lu
                add_flat = torch.zeros((rows * ll, self.mol.heads), device=bias.device, dtype=bias.dtype)
                add_flat.index_add_(0, idx_uv, b_val)
                add_flat.index_add_(0, idx_vu, b_val)
                bias = bias + add_flat.view(rows, L, L, self.mol.heads).permute(0, 3, 1, 2)

        bias = bias.contiguous()
        use_v_res = bool(self.isophys_cfg.mol_v_res)
        v0 = None
        for i, layer in enumerate(self.mol.layers):
            if use_v_res and i == 0:
                x, v0 = layer(x, bias, return_v=True)
            elif use_v_res:
                x = layer(x, bias, v0=v0)
            else:
                x = layer(x, bias)
        x = self.mol.ln(x).view(rows * L, -1)
        return x, x[indexed["mol_tok"]]

    def encode_mol_graph_only(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        atom = indexed["tok_kind"] == 2
        atom_h, glob = self._encode_mol_graph(indexed)
        atom_h = atom_h * atom[:, None].to(atom_h.dtype)
        return atom_h, glob

    def encode_fragments_from_atoms(
        self,
        batch: dict[str, torch.Tensor],
        atom_h: torch.Tensor,
        glob: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        atom = indexed["tok_kind"] == 2
        T, d = atom_h.shape
        rows, L = indexed["pair_code"].shape[:2]
        lo, hi = batch["frag_lo"], batch["frag_hi"]
        fm = indexed["frag_mol"]
        chunk_row = indexed["chunk_row"]
        dev = atom_h.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else atom_h.dtype

        with torch.autocast(dev, enabled=False):
            h32 = atom_h.float()
            base = 10.0 * torch.tanh(self.pool_q(h32) / 10.0)
            P = base.shape[-1]
            value = self.pool_v(h32).view(T, P, d // P)
            w = torch.exp(base) * atom[:, None]
            wv = (w[..., None] * value).view(T, d)
            pooled = fragment_pool(
                h32.view(rows, L, d),
                w.view(rows, L, P),
                wv.view(rows, L, d),
                lo,
                hi,
                indexed["frag_base"],
                chunk_row,
                fm,
                indexed["tok_mol"],
                indexed["mol_atoms"],
                output_dtype=act,
            )

        first, second = self.cut_mlp[0], self.cut_mlp[2]
        w_in, w_out, w_bond = first.weight.split(d, 1)
        bond_tok = indexed["bond_tok"]
        B = bond_tok.shape[0]
        a_in, a_out = bond_tok.flatten(), bond_tok.flip(1).flatten()
        bond_table = torch.cat([e.weight for e in self.bond_feat_emb]) @ w_bond.T
        bond = multi_hot(indexed["bond_feat"], [e.num_embeddings for e in self.bond_feat_emb]).to(act) @ bond_table.to(act)
        bond_chem: torch.Tensor | None = None
        if self.bond_chem_proj is not None:
            with torch.no_grad():
                bond_chem = self._compute_bond_chem(indexed)
            bond = bond + self.bond_chem_proj(bond_chem.to(act))
        ends = F.linear(gather(atom_h.to(act), a_in), w_in.to(act)) + F.linear(gather(atom_h.to(act), a_out), w_out.to(act))
        g = self.cut_mlp[1](ends + bond.repeat_interleave(2, 0) + first.bias.to(act))
        with torch.autocast(dev, enabled=False):
            cut_db = F.linear(g.float(), second.weight, second.bias)

        cb = indexed["frag_cut_bonds"]
        if B == 0:
            directed = torch.zeros_like(cb)
        else:
            valid = cb >= 0
            cbs = cb.clamp(min=0)
            bu = indexed["bond_u"][cbs]
            u_in = ((torch.where(bu < 64, lo[:, None], hi[:, None]) >> (bu & 63)) & 1) == 1
            directed = torch.where(valid, 2 * cbs + (~u_in).long(), 2 * B)

        form_rows = self._encode_formula_rows(indexed, glob.shape[0])
        first_m, second_m, norm_m = self.frag_mlp[0], self.frag_mlp[2], self.frag_mlp[3]
        _, _, _, w_cut, w_form, w_cuts, w_glob = first_m.weight.split(d, 1)
        per_form = F.linear(form_rows.to(act), w_form.to(act))
        with torch.autocast(dev, enabled=False):
            per_cut = torch.cat([F.linear(cut_db, w_cut), cut_db.new_zeros(1, 2 * d)])
            per_mol = F.linear(glob.float(), w_glob.float())
            cuts_table = self.cuts_emb.weight @ w_cuts.T

        if pooled.is_cuda and act in (torch.bfloat16, torch.float32):
            frag = fragment_mlp(
                pooled,
                first_m.weight,
                first_m.bias,
                per_cut,
                per_form,
                per_mol,
                cuts_table,
                second_m.weight,
                second_m.bias,
                norm_m.weight,
                norm_m.bias,
                directed,
                indexed["frag_formula"],
                fm,
                indexed["frag_cuts"],
                eps=norm_m.eps,
            )
        else:
            w_pool = torch.cat(first_m.weight.split(d, 1)[:3], 1).to(act)
            n_sl = pooled.shape[0]
            if pooled.is_cuda and n_sl > 8192:
                frag = torch.empty((n_sl, d), device=pooled.device, dtype=act)
                ff_all = indexed["frag_formula"]
                fc_all = indexed["frag_cuts"]
                n_cut_cols = directed.shape[1]
                for s0 in range(0, n_sl, 8192):
                    s1 = min(s0 + 8192, n_sl)
                    hc = F.linear(pooled[s0:s1], w_pool, first_m.bias.to(act)).float()
                    with torch.autocast(dev, enabled=False):
                        d_sl = directed[s0:s1]
                        for c_i in range(n_cut_cols):
                            hc.add_(per_cut[d_sl[:, c_i]])
                        hc.add_(per_form[ff_all[s0:s1]].float())
                        hc.add_(per_mol[fm[s0:s1]])
                        hc.add_(cuts_table[fc_all[s0:s1]])
                    frag[s0:s1] = self.frag_mlp[1:](hc.to(act))
            else:
                h = F.linear(pooled, w_pool, first_m.bias.to(act))
                with torch.autocast(dev, enabled=False):
                    h = (
                        h.float()
                        + gather(per_cut, directed)
                        + gather(per_form, indexed["frag_formula"]).float()
                        + gather(per_mol, fm)
                        + gather(cuts_table, indexed["frag_cuts"])
                    )
                frag = self.frag_mlp[1:](h.to(act))

        if self.cut_set_mlp is not None and bond_chem is not None:
            with torch.no_grad():
                cs_feat = self._compute_cut_set_features(indexed, bond_chem, cb)
            frag = frag + self.cut_set_mlp(cs_feat.to(frag.dtype))
            if self.max_cut_proj is not None and B > 0:
                cut_pad = torch.cat((cut_db, cut_db.new_full((1, d), -1e4)), dim=0)
                c_max = cut_pad[directed].amax(dim=1)
                has_cut = (cb >= 0).any(dim=1)
                c_max = torch.where(has_cut[:, None], c_max, torch.zeros_like(c_max))
                frag = frag + self.max_cut_proj(c_max.to(frag.dtype))

        fg_slot_bias = None
        if self.local_fg_frag_mlp is not None:
            local_fg = pool_local_fg(indexed, glob.shape[0])
            frag = frag + self.local_fg_frag_mlp(local_fg.to(frag.dtype))
            with torch.autocast(dev, enabled=False):
                raw_fg = self.local_fg_item_gate(local_fg.float())
                fg_slot_bias = 10.0 * torch.tanh(raw_fg / 10.0)
                if self.isophys_cfg.frag_cascade_modes > 0:
                    fg_slot_bias = fg_slot_bias.view(-1, self.isophys_cfg.frag_cascade_modes, self.n_items)

        projected = self.frag_proj(frag)
        if self.isophys_cfg.frag_layers > 0 or self.ion_mode_head is not None:
            chunk_len = lo.shape[0] // chunk_row.shape[0]
            px = projected.to(act)
            ctx = CascadeContext.build(
                fm,
                lo,
                hi,
                indexed["mol_atoms"],
                indexed["frag_formula"],
                indexed["frag_cuts"],
                chunk_len,
                glob.shape[0],
                batch["formula_vec"].shape[0],
                None if self.isophys_cfg.frag_cascade_dag is True else self.cascade_byte_table,
                scale_invariant=self.isophys_cfg.frag_scale_invariant,
                asymmetric=False,
                exact_dag=self.isophys_cfg.frag_cascade_dag,
                head_dim=self.isophys_cfg.d_pair // self.isophys_cfg.frag_heads,
            )
            use_ckpt = self.isophys_cfg.checkpoint_cascade and self.training and torch.is_grad_enabled()
            for block in self.frag_set:
                if use_ckpt:
                    px = rematerialize(lambda t, _b=block: _b(t, ctx), px, use_reentrant=False, preserve_rng_state=False)
                else:
                    px = block(px, ctx)
            if self.ion_mode_head is not None:
                px = self.ion_mode_head(px, ctx)
            projected = px
        return {
            "projected": projected,
            "fg_slot_bias": fg_slot_bias,
            "glob": glob,
            "atom_h": atom_h,
        }

    def encode_molecules_full(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        atom_h, glob = self.encode_mol_graph_only(batch)
        return self.encode_fragments_from_atoms(batch, atom_h, glob)

    def encode_molecules(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        enc = self.encode_molecules_full(batch)
        return enc["projected"], enc["fg_slot_bias"], enc["glob"]

    def isotope_shares_64(
        self,
        full: dict[str, torch.Tensor],
        lt1: torch.Tensor,
        lt2: torch.Tensor,
    ) -> torch.Tensor:
        rs = full["row_spec"].long()
        fidx = full["row_formula"].long()
        n_known = self.adduct_carrier.shape[0] - 1
        spec_ad = _safe_adduct_index(full["adduct_id"], n_known)
        ad = spec_ad[rs]
        sign = torch.sign(full["spec_charge"][rs].float())
        carrier = self.adduct_carrier[ad].float()
        has = self.adduct_has_carrier[ad]
        carrier_h = carrier[:, I_H]
        noh = carrier * (torch.arange(carrier.shape[1], device=rs.device) != I_H)
        tab = self.isotopes
        q = list(WEIGHT_SUMS)
        s_form = _sum_rows(tab, composition(full)[fidx].float())[:, q]
        s_c, s_h, s_n, s_o = tab[I_C, q], tab[I_H, q], tab[I_N, q], tab[I_O, q]
        s_car = (noh.to(tab.dtype) @ tab)[:, q]
        prec = _sum_rows(
            tab,
            full["formula_vec"][full["inst_mol_formula"].long()].float()
            + self.adduct_delta[spec_ad].float(),
        )[:, q][rs]

        k = self.lane_carrier[None, :]
        if self.isophys_cfg.aprotic_carrier_nl and self.n_items > ITEMS_V8:
            car_m = full["spec_carrier_mass"][rs]
            is_ap = (full["spec_charge"][rs] > 0) & torch.isfinite(car_m) & (car_m > 5.0) & (full["spec_carrier_h"][rs] == 0)
            is_nl = torch.arange(self.n_items, device=rs.device)[None, :] >= ITEMS_V8
            k = torch.where(is_ap[:, None] & is_nl, torch.ones_like(k), k)
        dh_ad = torch.where(k == 0.0, sign[:, None], carrier_h[:, None])
        n_h = dh_ad - self.lane_dhl[None, :]
        on = k * has[:, None].float()
        ion = [
            s_form[:, i, None]
            - self.lane_dc[None, :] * s_c[i]
            + n_h * s_h[i]
            - self.lane_dn[None, :] * s_n[i]
            - self.lane_do[None, :] * s_o[i]
            + on * s_car[:, i, None]
            for i in range(len(q))
        ]
        lossum = [prec[:, i, None] - x for i, x in enumerate(ion)]
        return order_log_shares(pair_weights(*ion), pair_weights(*lossum), lt1[rs][:, None], lt2[rs][:, None])

    def expand_isotope_log_p_64(
        self,
        full: dict[str, torch.Tensor],
        log_p_det: torch.Tensor,
        iso: dict[str, torch.Tensor],
        iv_3: torch.Tensor,
        iso_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = log_p_det.device
        R = log_p_det.shape[0]
        S = full["spec_valid"].shape[0]
        lt1, lt2 = self.obs.isotope_log_transmission(iso_obs)
        iso_ls = self.isotope_shares_64(full, lt1, lt2)
        log_p_3 = (log_p_det[:, :, None] + iso_ls).permute(2, 0, 1).reshape(ISOTOPE_ORDERS * R, self.n_items)[iso["iso_perm"]]
        j = torch.arange(self.n_items, device=dev, dtype=torch.int64)
        v_3 = (((iv_3[:, None] >> j[None, :]) & 1) != 0) & torch.isfinite(log_p_3)
        rs_3 = iso["row_spec"].long()
        z_3 = segment_lse_1d(safe_row_lse(log_p_3, v_3), rs_3, S, presorted=True)
        z_3_safe = torch.where(torch.isfinite(z_3), z_3, torch.zeros_like(z_3))
        log_p_3 = torch.where(v_3, log_p_3 - gather(z_3_safe[:, None], rs_3, presorted=True), -torch.inf)
        return log_p_3, v_3

    def _row_logits_for_energies(
        self,
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
        ce_eff: torch.Tensor,
        has_ce: torch.Tensor,
        *,
        presorted: bool = True,
        return_pair_scores: bool = False,
        live_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        dev = projected.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else projected.dtype
        with torch.autocast(dev, enabled=False):
            cond_base = self.base_cond(batch["adduct_id"].long(), batch["mode"].long(), batch["precursor_mz"])
            gamma_base, beta_base = self.film(cond_base).chunk(2, dim=-1)
            gamma_e, beta_e = self.energy_cond(ce_eff, has_ce)
            if self.adduct_energy_film is not None:
                gamma_ae, beta_ae = self.adduct_energy_film(ce_eff, has_ce, cond_base)
                gamma_e = gamma_e + gamma_ae
                beta_e = beta_e + beta_ae
            base_scale = 1.0 + torch.tanh(gamma_base)
            scale_e = 1.0 + torch.tanh(gamma_e)
            eff_scale = base_scale[:, None, :] * scale_e
            eff_beta = beta_base[:, None, :] * scale_e + beta_e

        row_spec = batch["row_spec"].long()
        pair_row = batch["pair_row"].long()
        pair_frag = batch["pair_frag"].long()
        pair_spec = row_spec[pair_row]
        R = row_spec.shape[0]
        K = ce_eff.shape[1]
        dp = projected.shape[-1]
        lin = self.item_hidden_pre[1]
        ln = self.item_hidden_pre[2]
        train_grad = self.training and torch.is_grad_enabled()
        if self.isophys_cfg.frag_cascade_modes > 0:
            n_m = self.isophys_cfg.frag_cascade_modes
            aid_p = batch["adduct_id"].long()[pair_spec]
            n_add_m = self.adduct_ion_mode.shape[0]
            fb_m = torch.where(batch["mode"].long()[pair_spec] > 0, 0, n_m - 1)
            pair_mode = torch.where((aid_p >= 0) & (aid_p < n_add_m), self.adduct_ion_mode[aid_p.clamp(0, n_add_m - 1)], fb_m)
            pf_idx = pair_frag * n_m + pair_mode
            h_in = gather(projected.reshape(-1, dp).to(act), pf_idx)
            fgs_flat = fg_slot_bias.reshape(-1, self.n_items) if fg_slot_bias is not None else None
        else:
            pf_idx = pair_frag
            h_in = gather(projected.to(act), pair_frag)
            fgs_flat = fg_slot_bias

        def _eval_k(h_, g_, b_, ps_, pr_, fgs_, pf_):
            if h_.is_cuda and presorted:
                u = fused_film_gelu_multi_k(h_.to(act), g_.unsqueeze(1), b_.unsqueeze(1), ps_, presorted=True).squeeze(0)
                with torch.autocast(dev, enabled=False):
                    y = F.linear(u, lin.weight.to(act), lin.bias.to(act)) if act in (torch.bfloat16, torch.float16) and u.dtype == act else lin(u)
                    use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and train_grad
                    capped = fused_ln_gelu_out_cap(
                        y, ln.weight, ln.bias, self.item_out.weight, self.item_out.bias, ln.eps, float(LOGIT_CAP), use_bf16_out=use_bf16_out
                    )
                    if fgs_ is not None:
                        fg_b = gather(fgs_, pf_)
                        if train_grad:
                            capped = capped + fg_b.to(capped.dtype)
                        else:
                            capped.add_(fg_b.to(capped.dtype))
                    ps_out = capped.detach().float().amax(dim=-1) if return_pair_scores else None
                    return fused_segment_lse_nd(capped.unsqueeze(0), pr_, R, presorted=True).squeeze(0), ps_out
            mod = h_.to(act) * gather(g_.to(act), ps_, presorted=presorted) + gather(b_.to(act), ps_, presorted=presorted)
            pre = self.item_hidden_pre(mod)
            with torch.autocast(dev, enabled=False):
                raw = self.item_out(F.gelu(pre.float()))
                capped = LOGIT_CAP * torch.tanh(raw / LOGIT_CAP)
                if fgs_ is not None:
                    if train_grad:
                        capped = capped + gather(fgs_, pf_)
                    else:
                        capped.add_(gather(fgs_, pf_))
                ps_out = capped.detach().float().amax(dim=-1) if return_pair_scores else None
                return segment_lse_2d(capped, pr_, R, presorted=presorted, all_finite=True), ps_out

        use_ckpt = self.isophys_cfg.checkpoint_energies and train_grad
        if (not use_ckpt) and train_grad and h_in.is_cuda and presorted:
            P = h_in.shape[0]
            u = fused_film_gelu_multi_k(h_in.to(act), eff_scale, eff_beta, pair_spec, presorted=True)
            with torch.autocast(dev, enabled=False):
                y = F.linear(u.reshape(K * P, dp), lin.weight.to(act), lin.bias.to(act)) if act in (torch.bfloat16, torch.float16) and u.dtype == act else lin(u.reshape(K * P, dp))
                use_bf16_out = act == torch.bfloat16 and y.dtype == torch.bfloat16 and train_grad
                capped = fused_ln_gelu_out_cap(
                    y, ln.weight, ln.bias, self.item_out.weight, self.item_out.bias, ln.eps, float(LOGIT_CAP), use_bf16_out=use_bf16_out
                ).view(K, P, self.n_items)
                if fgs_flat is not None:
                    capped = capped + gather(fgs_flat, pf_idx).unsqueeze(0)
                if return_pair_scores:
                    ps_k_all = capped.detach().float().amax(dim=-1)
                    if live_mask is not None:
                        lm_p = live_mask.transpose(0, 1)[:, pair_spec]
                        ps_k_all = torch.where(lm_p, ps_k_all, torch.full_like(ps_k_all, -1e9))
                    pair_scores = ps_k_all.amax(dim=0)
                else:
                    pair_scores = None
                row_logits_k = fused_segment_lse_nd(capped, pair_row, R, presorted=True)
            return row_logits_k, cond_base, pair_scores

        per_k = []
        pair_scores_acc: torch.Tensor | None = None
        for k in range(K):
            gk, bk = eff_scale[:, k], eff_beta[:, k]
            if use_ckpt:
                if fgs_flat is not None:
                    rk, ps_k = rematerialize(_eval_k, h_in, gk, bk, pair_spec, pair_row, fgs_flat, pf_idx, use_reentrant=False, preserve_rng_state=False)
                else:
                    rk, ps_k = rematerialize(lambda a, b, c, d, e: _eval_k(a, b, c, d, e, None, None), h_in, gk, bk, pair_spec, pair_row, use_reentrant=False, preserve_rng_state=False)
            else:
                rk, ps_k = _eval_k(h_in, gk, bk, pair_spec, pair_row, fgs_flat, pf_idx)
            per_k.append(rk)
            if return_pair_scores and ps_k is not None:
                if live_mask is not None:
                    ps_k = torch.where(live_mask[pair_spec, k], ps_k, torch.full_like(ps_k, -1e9))
                pair_scores_acc = ps_k if pair_scores_acc is None else torch.maximum(pair_scores_acc, ps_k)
        return torch.stack(per_k, dim=0), cond_base, pair_scores_acc

    def apply_censored_floor(
        self,
        log_p: torch.Tensor,
        valid_mask: torch.Tensor,
        row_spec: torch.Tensor,
        log_f_eff: torch.Tensor,
        sigma_det: torch.Tensor,
        n_specs: int,
        *,
        presorted: bool = True,
    ) -> torch.Tensor:
        rs = row_spec.long()
        row_log_f = gather(log_f_eff[:, None], rs, presorted=presorted)
        row_sig = gather(sigma_det[:, None], rs, presorted=presorted)
        safe_raw = torch.where(valid_mask, log_p, torch.zeros_like(log_p))
        log_d = F.logsigmoid((safe_raw - row_log_f) / row_sig)
        det_unnorm = torch.where(valid_mask, safe_raw + log_d, -torch.inf)
        det_row_lse = safe_row_lse(det_unnorm, valid_mask)
        det_z = segment_lse_1d(det_row_lse, rs, n_specs, presorted=presorted)
        det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
        return torch.where(valid_mask, det_unnorm - gather(det_z_safe[:, None], rs, presorted=presorted), -torch.inf)

    def combine_energies_and_observe(
        self,
        row_logits_k: torch.Tensor,
        iv: torch.Tensor,
        row_mass: torch.Tensor,
        spec_pmz: torch.Tensor,
        row_spec: torch.Tensor,
        bag_min_mz: torch.Tensor,
        live: torch.Tensor,
        log_pi: torch.Tensor,
        f_obs: torch.Tensor,
        *,
        presorted: bool = True,
        apply_censor: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = row_logits_k.device
        K, R, n_items = row_logits_k.shape
        S = spec_pmz.shape[0]
        rs = row_spec.long()
        j = torch.arange(n_items, device=dev, dtype=torch.int64)
        item_valid = ((iv[:, None] >> j[None, :]) & 1) != 0
        trans = self.obs.transmission(row_mass, spec_pmz, rs, bag_min_mz, presorted=presorted)

        row_lse_base = safe_row_lse(row_logits_k, item_valid[None, :, :])
        row_lse_k = torch.where(torch.isfinite(row_lse_base), row_lse_base + trans[None, :], -torch.inf)
        spec_z = segment_lse_2d(row_lse_k.transpose(0, 1), rs, S, presorted=presorted, all_finite=False)
        z_safe = torch.where(torch.isfinite(spec_z), spec_z, torch.zeros_like(spec_z))
        row_z = gather(z_safe, rs, presorted=presorted).transpose(0, 1)
        row_live = live[rs].transpose(0, 1)
        row_log_pi = gather(log_pi, rs, presorted=presorted).transpose(0, 1)
        pi_k_2d = torch.where(row_live, row_log_pi, torch.zeros_like(row_log_pi))
        bias_kr = trans[None, :] - row_z + pi_k_2d

        log_p_raw = _SafeDim0LSEWithRowBias.apply(row_logits_k, bias_kr, item_valid, row_live)
        valid_out = (row_live[:, :, None] & torch.isfinite(row_logits_k)).any(dim=0) & item_valid

        log_f_eff, sigma_det = self.obs.floor_params(f_obs)
        do_censor = self.isophys_cfg.censored_floor if apply_censor is None else bool(apply_censor)
        if not do_censor:
            return log_p_raw, valid_out, log_f_eff, sigma_det, (trans[None, :] - row_z)
        log_p_det = self.apply_censored_floor(log_p_raw, valid_out, rs, log_f_eff, sigma_det, S, presorted=presorted)
        return log_p_det, valid_out, log_f_eff, sigma_det, (trans[None, :] - row_z)

    def score_from_projected(
        self,
        projected: torch.Tensor,
        fg_slot_bias: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
        matching: dict[str, torch.Tensor],
        spec_bag: torch.Tensor,
        n_bags: int,
        *,
        edges: int,
        hits: int = 16,
        presorted: bool = True,
        ce_true: torch.Tensor | None = None,
        return_bilateral_inputs: bool = False,
        return_frag_cal: bool = False,
        delta_ppm: float = 0.0,
        ce_shift: float = 0.0,
        spec_pair: torch.Tensor | None = None,
        spec_weight: torch.Tensor | None = None,
        n_pairs: int = 0,
    ) -> dict[str, torch.Tensor]:
        full = batch | matching
        dev = batch["row_spec"].device
        S = batch["spec_valid"].shape[0]
        n_items = self.n_items
        dom_zero = torch.zeros((S,), device=dev, dtype=torch.int32)

        with torch.autocast(dev.type, enabled=False):
            if self.isophys_cfg.pre_denoise_abc_iso:
                peak_keep = None
            else:
                peak_keep = isophys_denoise_keep_mask(
                    full["peak_mz"],
                    batch["peak_w"],
                    batch["peak_spec"],
                    full["spec_pmz"],
                    full["spec_charge"],
                    batch["spec_valid"],
                    self.isophys_cfg.denoise_mode,
                    presorted=presorted,
                )
            w_safe, f_obs_raw = grass_safe_weights(
                batch["peak_w"],
                batch["peak_spec"],
                batch["spec_valid"],
                self.isophys_cfg.grass_tau,
                presorted=presorted,
                peak_keep=peak_keep,
            )
            f_obs = f_obs_raw.clamp(min=self.isophys_cfg.f_obs_min, max=self.isophys_cfg.f_obs_max)
            bd_feat, iso_obs, bag_min_mz = compute_bag_breakdown_features(
                full["peak_mz"],
                w_safe,
                batch["peak_spec"],
                full["spec_pmz"],
                full["spec_charge"],
                batch["spec_valid"],
                spec_bag,
                n_bags,
                batch["ce"],
                presorted=presorted,
            )
            ce_cal, live, log_pi_cal, has_ce = self.obs.calibrate_ce(batch["ce"], batch["precursor_mz"])
            ce_quad, log_pi_quad = self.obs.quadrature_nodes()
            ce_eff, log_pi, ce_hat, ce_hat_aux = self.latent_ce(
                bd_feat, batch["adduct_id"], ce_cal, live, log_pi_cal, has_ce, ce_quad, log_pi_quad
            )
            if ce_shift != 0.0:
                ce_eff = (ce_eff + float(ce_shift)).clamp(min=2.0, max=200.0)
                ce_hat = (ce_hat + float(ce_shift)).clamp(min=2.0, max=200.0)

            if ce_true is not None and self.isophys_cfg.ce_aux_weight > 0.0:
                with torch.no_grad():
                    ce_t, _, lp_t, has_t = self.obs.calibrate_ce(ce_true, batch["precursor_mz"])
                    pi_t = torch.where(torch.isfinite(lp_t), torch.exp(lp_t.clamp(max=0.0)), torch.zeros_like(lp_t))
                    ce_target = (pi_t * ce_t).sum(dim=-1)
                    ce_valid = (has_t > 0.5) & batch["spec_valid"].bool()
                ce_aux = torch.where(ce_valid, F.smooth_l1_loss(ce_hat_aux / 50.0, ce_target / 50.0, beta=0.2, reduction="none"), torch.zeros_like(ce_hat_aux))
            else:
                ce_aux = torch.zeros((S,), device=dev, dtype=torch.float32)

        need_prob_attr = bool(
            return_bilateral_inputs
            and self.isophys_cfg.prob_subgraph_attr
            and (self.isophys_cfg.bilat_peak_atom or self.isophys_cfg.bilat_v3_pair_bias or self.isophys_cfg.bilat_analog)
        )
        row_logits_k, cond_base, pair_scores = self._row_logits_for_energies(
            projected,
            fg_slot_bias,
            batch,
            ce_eff,
            has_ce,
            presorted=presorted,
            return_pair_scores=need_prob_attr,
            live_mask=live if need_prob_attr else None,
        )

        with torch.autocast(dev.type, enabled=False):
            e_f = ce_eff.float()
            e_min = torch.where(live, e_f, torch.full_like(e_f, 1e9)).amin(dim=1)
            e_max = torch.where(live, e_f, torch.full_like(e_f, -1e9)).amax(dim=1)
            e_mean = torch.where(live, e_f, torch.zeros_like(e_f)).sum(dim=1) / live.sum(dim=1).clamp(min=1).float()
            ce_noise_f = torch.stack((has_ce, e_min / 100.0, e_max / 100.0, (e_max - e_min).clamp(min=0.0) / 100.0, torch.log1p(e_mean.clamp(min=0.0)) / 5.0), dim=-1)
            cond_noise = cond_base.float() + self.ce_noise_proj(ce_noise_f)
            t = NOISE_GATE_BOUND * torch.tanh(self.peak_noise(batch["peak_feat"], batch["peak_spec"].long(), cond_noise, presorted=presorted) / NOISE_GATE_BOUND)

            use_iso = self.isophys_cfg.use_isotope_envelope
            R_base = full["row_spec"].shape[0]
            if use_iso:
                iso = isotope_rows_64(full, self.adduct_carrier, self.adduct_has_carrier, self.isotopes64)
                m_mass, m_h, m_o, m_rs = iso["row_mass"], iso["row_h"], iso["row_o"], iso["row_spec"]
                m_shift, m_cols = iso["row_shift"], iso["row_cols"]
                m_c = iso.get("row_c") if n_items > ITEMS_V8 else None
                m_n = iso.get("row_n") if n_items > ITEMS_V8 else None
            else:
                iso = None
                m_mass, m_h, m_o, m_rs = full["row_mass"], full["row_h"], full["row_o"], full["row_spec"]
                m_shift, m_cols = None, None
                m_c = full.get("row_c") if n_items > ITEMS_V8 else None
                m_n = full.get("row_n") if n_items > ITEMS_V8 else None

            post_iso_censor = bool(use_iso and self.isophys_cfg.censored_floor and self.isophys_cfg.post_isotope_censor)
            need_peak_u = bool(return_bilateral_inputs or (self.isophys_cfg.cos_loss_weight > 0.0))
            use_latent_ppm = bool(self.obs.latent_ppm_deltas is not None)
            spec_delta_ppm_hat: torch.Tensor | None = None

            if dev.type == "cuda":
                iv_m, ep, ei, dm, emz, info = _compact_op(
                    m_mass, m_h, m_o, m_rs, full["spec_charge"], full["spec_carrier_mass"], full["spec_carrier_h"],
                    full["spec_pmz"], full["spec_valid"], full["peak_spec"], full["peak_mz"],
                    edges, hits, m_shift, m_cols, n_items, m_c, m_n, bool(self.isophys_cfg.aprotic_carrier_nl),
                )
                if use_iso:
                    iv_mono = iv_m[iso["iso_inv"][:R_base]]
                    iv_mono = torch.where(torch.arange(R_base, device=dev) == R_base - 1, iv_mono | 1, iv_mono)
                else:
                    iv_mono = iv_m
                log_p_det, item_valid, log_f_eff, sigma_det, norm_k_bias = self.combine_energies_and_observe(
                    row_logits_k, iv_mono, full["row_mass"], full["spec_pmz"], full["row_spec"], bag_min_mz, live, log_pi, f_obs,
                    presorted=presorted, apply_censor=self.isophys_cfg.censored_floor and (not post_iso_censor),
                )
                if use_iso:
                    log_p_use, iv_use_mask = self.expand_isotope_log_p_64(full, log_p_det, iso, iv_m, iso_obs)
                    if post_iso_censor:
                        log_p_use = self.apply_censored_floor(log_p_use, iv_use_mask, m_rs, log_f_eff, sigma_det, S, presorted=True)
                    iv_edge = iv_m
                else:
                    log_p_use, iv_use_mask, iv_edge = log_p_det, item_valid, iv_m

                if use_latent_ppm:
                    off_g, lp_g, log_prior, beta_cal = self.obs.latent_ppm_hypotheses(delta_ppm)
                    transpose = torch.is_grad_enabled() and any(
                        x.requires_grad for x in (log_p_use, t, off_g, lp_g, self.obs.log_sigma_abs)
                    )
                    edge_out_m, _edge_z, u_m, *_ = _edge_multi_op(
                        log_p_use.contiguous(), t.contiguous(), iv_edge, m_rs, full["peak_spec"], w_safe.contiguous(),
                        full["mode"], full["log_range"], ep, ei, dm, emz,
                        off_g, lp_g, self.obs.log_sigma_abs.reshape(-1)[:1].contiguous(),
                        full["spec_valid"], True, transpose, need_peak_u,
                    )
                    ll_m, expl_m = edge_out_m[:, :, 0], edge_out_m[:, :, 1]
                else:
                    transpose = torch.is_grad_enabled() and any(
                        x.requires_grad for x in (log_p_use, t, self.obs.offset_ppm, self.obs.log_sigma_ppm, self.obs.log_sigma_abs)
                    )
                    offset_use = self.obs.offset_ppm if delta_ppm == 0.0 else (self.obs.offset_ppm + float(delta_ppm))
                    edge_out, _edge_z, peak_u, *_ = _edge_op(
                        log_p_use.contiguous(), t.contiguous(), iv_edge, m_rs, full["peak_spec"], w_safe.contiguous(),
                        dom_zero, full["mode"], full["log_range"], ep, ei, dm, emz,
                        offset_use, self.obs.log_sigma_ppm, self.obs.log_sigma_abs,
                        full["spec_valid"], None, True, transpose, need_peak_u,
                    )
                    spec_ll, explained = edge_out[:, 0], edge_out[:, 1]
                n_edges, edge_overflow, hit_overflow = info[0], info[1], info[2]
            else:
                match_in = (full | iso) if use_iso and iso is not None else full
                fields, info = match(
                    match_in, edges, hits, n_items=n_items, aprotic_carrier_nl=bool(self.isophys_cfg.aprotic_carrier_nl)
                )
                fields |= {"e_dmz": fields["e_dmz"].float(), "e_mz": fields["e_mz"].float()}
                iv_m = fields["item_valid"]
                if use_iso:
                    iv_mono = iv_m[iso["iso_inv"][:R_base]]
                    iv_mono = torch.where(torch.arange(R_base, device=dev) == R_base - 1, iv_mono | 1, iv_mono)
                else:
                    iv_mono = iv_m
                log_p_det, item_valid, log_f_eff, sigma_det, norm_k_bias = self.combine_energies_and_observe(
                    row_logits_k, iv_mono, full["row_mass"], full["spec_pmz"], full["row_spec"], bag_min_mz, live, log_pi, f_obs,
                    presorted=presorted, apply_censor=self.isophys_cfg.censored_floor and (not post_iso_censor),
                )
                if use_iso:
                    log_p_use, iv_use_mask = self.expand_isotope_log_p_64(full, log_p_det, iso, iv_m, iso_obs)
                    if post_iso_censor:
                        log_p_use = self.apply_censored_floor(log_p_use, iv_use_mask, m_rs, log_f_eff, sigma_det, S, presorted=True)
                else:
                    log_p_use, iv_use_mask = log_p_det, item_valid
                if use_latent_ppm:
                    off_g, lp_g, log_prior, beta_cal = self.obs.latent_ppm_hypotheses(delta_ppm)
                    ll_list, ex_list, u_list = [], [], []
                    lik_in = (match_in | fields) | {"peak_w": w_safe, "domain_id": dom_zero}
                    for m_i in range(int(lp_g.shape[0])):
                        lik_m = mixture_likelihood(
                            lik_in, log_p_use, t, off_g[m_i : m_i + 1], lp_g[m_i : m_i + 1], self.obs.log_sigma_abs,
                            per_peak=True, peak_signal=need_peak_u,
                        )
                        ll_list.append(lik_m["spec_ll"])
                        ex_list.append(lik_m["explained"])
                        if need_peak_u:
                            u_list.append(lik_m["peak_signal"])
                    ll_m = torch.stack(ll_list, dim=-1)
                    expl_m = torch.stack(ex_list, dim=-1)
                    u_m = torch.stack(u_list, dim=-1) if need_peak_u else None
                else:
                    offset_use = self.obs.offset_ppm if delta_ppm == 0.0 else (self.obs.offset_ppm + float(delta_ppm))
                    lik = mixture_likelihood(
                        (match_in | fields) | {"peak_w": w_safe, "domain_id": dom_zero},
                        log_p_use, t, offset_use, self.obs.log_sigma_ppm, self.obs.log_sigma_abs,
                        per_peak=True, peak_signal=need_peak_u,
                    )
                    spec_ll, explained = lik["spec_ll"], lik["explained"]
                    peak_u = lik.get("peak_signal", None)
                ep, ei, dm, emz = fields["e_peak"], fields["e_item"], fields["e_dmz"], fields["e_mz"]
                n_edges, edge_overflow, hit_overflow = info["edges"], info["edge_overflow"], info["hit_overflow"]

            if use_latent_ppm:
                M_cal = int(lp_g.shape[0])
                sv_f = full["spec_valid"].float()
                sw_cal = (spec_weight.float().clamp(min=0.0) if spec_weight is not None else torch.ones((S,), device=dev, dtype=torch.float32)) * sv_f
                mode_idx = full["mode"].long().clamp(0, 1)
                if spec_pair is not None and n_pairs > 0:
                    g_id = (spec_pair.long().clamp(0, n_pairs - 1) * 2 + mode_idx)
                    n_grp = n_pairs * 2
                else:
                    g_id = torch.arange(S, device=dev, dtype=torch.long)
                    n_grp = S
                grp_ll = torch.zeros((n_grp, M_cal), device=dev, dtype=torch.float32)
                grp_ll.index_add_(0, g_id, sw_cal[:, None] * ll_m)
                grp_w = torch.zeros((n_grp,), device=dev, dtype=torch.float32)
                grp_w.index_add_(0, g_id, sw_cal)
                grp_ll_avg = grp_ll / grp_w.clamp(min=1e-6)[:, None]
                log_post = log_prior[None, :] + beta_cal * grp_ll_avg
                q_grp = F.softmax(log_post, dim=-1)
                log_q_grp = F.log_softmax(log_post, dim=-1)
                kl_grp = (q_grp * (log_q_grp - log_prior[None, :])).sum(dim=-1) / beta_cal
                q_s = q_grp[g_id]
                spec_ll = torch.where(full["spec_valid"], (q_s * ll_m).sum(dim=-1) - kl_grp[g_id], torch.zeros((S,), device=dev, dtype=torch.float32))
                explained = torch.where(full["spec_valid"], (q_s * expl_m).sum(dim=-1), torch.zeros((S,), device=dev, dtype=torch.float32))
                off_per_s = off_g[:, mode_idx].transpose(0, 1)
                spec_delta_ppm_hat = (q_s * off_per_s).sum(dim=-1)
                if need_peak_u and u_m is not None:
                    u_fin = torch.isfinite(u_m)
                    u_any = u_fin.any(dim=-1)
                    log_q_pk = log_q_grp[g_id][full["peak_spec"].long()]
                    lse_in = torch.where(u_fin, log_q_pk + u_m, torch.full_like(u_m, -torch.inf))
                    u_mx = lse_in.amax(dim=-1)
                    u_mx_safe = torch.where(u_any, u_mx, torch.zeros_like(u_mx))
                    u_sum = torch.where(u_fin, torch.exp((lse_in - u_mx_safe[:, None]).clamp(max=0.0)), torch.zeros_like(u_m)).sum(dim=-1)
                    u_eff = u_mx_safe + torch.log(u_sum.clamp(min=1e-30))
                    peak_u = torch.where(u_any, u_eff, torch.full_like(u_eff, -torch.inf))
                else:
                    peak_u = None

            obs_mask_miss = None
            if self.isophys_cfg.miss_low_mz_cutoff:
                with torch.no_grad():
                    rs_m = m_rs.long()
                    cut_s = torch.minimum(bag_min_mz.float() - 2.0, torch.clamp(0.30 * full["spec_pmz"].float(), min=55.0))
                    sign_s = torch.sign(full["spec_charge"].float())
                    car_s = torch.where(torch.isfinite(full["spec_carrier_mass"]), full["spec_carrier_mass"].float(), torch.zeros_like(sign_s))
                    k_f = self.lane_carrier[None, :]
                    if self.isophys_cfg.aprotic_carrier_nl and n_items > ITEMS_V8:
                        car_m_r = full["spec_carrier_mass"][rs_m]
                        is_ap_r = (full["spec_charge"][rs_m] > 0) & torch.isfinite(car_m_r) & (car_m_r > 5.0) & (full["spec_carrier_h"][rs_m] == 0)
                        is_nl_r = torch.arange(n_items, device=dev)[None, :] >= ITEMS_V8
                        k_f = torch.where(is_ap_r[:, None] & is_nl_r, torch.ones_like(k_f), k_f)
                    ad_delta = torch.where(k_f < 0.5, sign_s[rs_m, None] * float(M_H), car_s[rs_m, None])
                    ion_mz_est = m_mass.float()[:, None] + self.lane_neutral_delta[None, :] + ad_delta
                    obs_mask_miss = ion_mz_est >= cut_s[rs_m, None]

            spec_pk_cnt = None
            if self.isophys_cfg.unweighted_bernoulli_miss:
                ps_cnt = full["peak_spec"].long()
                pv_cnt = full["spec_valid"][ps_cnt] & (w_safe > 0.0)
                spec_pk_cnt = segment_pool(pv_cnt.float()[:, None], ps_cnt, S, presorted=presorted)[:, 0]

            ll_miss, row_unmatched_lp, matched_mask = bernoulli_missing_score(
                log_p_use, iv_use_mask, ei, n_edges, m_rs, full["spec_valid"], log_f_eff, sigma_det,
                eps=self.isophys_cfg.bernoulli_miss_eps, presorted=True if use_iso else presorted,
                observable_mask=obs_mask_miss,
                unweighted=bool(self.isophys_cfg.unweighted_bernoulli_miss),
                spec_peak_cnt=spec_pk_cnt,
            )

            need_cos = bool(self.isophys_cfg.cos_loss_weight > 0.0 and self.training and (not return_bilateral_inputs) and peak_u is not None)
            need_fkl = bool((self.isophys_cfg.frag_kl_weight > 0.0 and self.training) or return_frag_cal)
            if need_cos or need_fkl:
                ps_c = full["peak_spec"].long()
                Q_c = full["peak_mz"].shape[0]
                E_c = ep.shape[0]
                valid_ec = torch.arange(E_c, device=dev, dtype=torch.int64) < n_edges.long()
                q_tail = max(Q_c - 1, 0)
                ep_c = torch.where(valid_ec, ep.long().clamp(0, q_tail), torch.full_like(ep, q_tail, dtype=torch.int64))
                ei_c = torch.where(valid_ec, ei.long().clamp(0, max(log_p_use.numel() - 1, 0)), torch.zeros_like(ei, dtype=torch.int64))
                e_lp = log_p_use.reshape(-1)[ei_c]
                e_lp_m = torch.where(valid_ec & torch.isfinite(e_lp), e_lp, torch.full_like(e_lp, -torch.inf))
                pk_max = segment_amax(e_lp_m, ep_c, Q_c)
                pk_safe = torch.where(torch.isfinite(pk_max), pk_max, torch.zeros_like(pk_max))
                e_sh = torch.where(valid_ec & torch.isfinite(e_lp_m), e_lp_m - pk_safe[ep_c], torch.full_like(e_lp_m, -100.0))
                e_w = torch.where(valid_ec & torch.isfinite(e_lp_m), torch.exp(e_sh.clamp(max=0.0)), torch.zeros_like(e_lp_m))
                e_sum_raw = segment_pool(e_w[:, None], ep_c, Q_c, presorted=(dev.type == "cuda"))[:, 0]
                pk_has = e_sum_raw > 0.5
                e_sum = e_sum_raw.clamp(min=1e-12)
                pk_lp = torch.where(pk_has, (torch.log(e_sum) + pk_safe).clamp(min=-20.0, max=0.0), torch.full_like(pk_safe, -20.0))
            else:
                pk_has = None
                pk_lp = None
                ps_c = full["peak_spec"].long()

            if need_cos:
                assert peak_u is not None and pk_has is not None and pk_lp is not None
                frag_p = full["spec_valid"][ps_c] & (w_safe > 0.0) & (full["peak_mz"] < (full["spec_pmz"][ps_c] - 0.5))
                p_sig_c = peak_u.float() + F.logsigmoid(-t.float())
                p_noi_c = F.logsigmoid(t.float()) - full["log_range"].float()[ps_c]
                p_exp_c = torch.sigmoid(p_sig_c - p_noi_c).detach()
                obs_amp = torch.where(
                    frag_p,
                    torch.sqrt(w_safe.float().clamp(min=1e-12)) * p_exp_c,
                    torch.zeros_like(w_safe, dtype=torch.float32),
                )
                pred_amp = torch.where(
                    frag_p & pk_has,
                    torch.exp(0.5 * pk_lp) * p_exp_c,
                    torch.zeros_like(obs_amp),
                )
                c_agg = segment_pool(
                    torch.stack((obs_amp * pred_amp, obs_amp * obs_amp, pred_amp * pred_amp), dim=-1),
                    ps_c,
                    S,
                    presorted=presorted,
                )
                c_den = torch.sqrt(c_agg[:, 1].clamp(min=1e-12) * c_agg[:, 2].clamp(min=1e-12))
                c_has = full["spec_valid"] & (c_agg[:, 1] > 1e-8) & (c_agg[:, 2] > 1e-12)
                cos_sim = torch.where(c_has, (c_agg[:, 0] / c_den).clamp(0.0, 1.0), torch.ones((S,), device=dev, dtype=torch.float32))
                cos_loss = torch.where(c_has, 1.0 - cos_sim, torch.zeros_like(cos_sim))
            else:
                cos_loss = torch.zeros((S,), device=dev, dtype=torch.float32)

            if need_fkl:
                assert pk_has is not None and pk_lp is not None
                frag_m = full["spec_valid"][ps_c] & pk_has & (w_safe > 0.0) & (full["peak_mz"] < (full["spec_pmz"][ps_c] - 1.5))
                w_m = torch.where(frag_m, w_safe.float(), torch.zeros_like(w_safe, dtype=torch.float32))
                f_agg = segment_pool(torch.stack((w_m, frag_m.float()), dim=-1), ps_c, S, presorted=presorted)
                w_sum_f = f_agg[:, 0]
                n_f = f_agg[:, 1]
                frag_kl_valid = full["spec_valid"] & (w_sum_f >= 0.15) & (n_f >= 2.0)
                w_rel = torch.where(frag_m, w_m / w_sum_f[ps_c].clamp(min=1e-6), torch.zeros_like(w_m))
                lp_m = torch.where(frag_m, pk_lp, torch.full_like(pk_lp, -torch.inf))
                lp_z = segment_lse_1d(lp_m, ps_c, S, presorted=presorted)
                lp_z_safe = torch.where(torch.isfinite(lp_z), lp_z, torch.zeros_like(lp_z))
                log_p_rel = torch.where(frag_m, pk_lp - lp_z_safe[ps_c], torch.zeros_like(pk_lp))
                kl_pk = torch.where(frag_m, w_rel * (torch.log(w_rel.clamp(min=1e-8)) - log_p_rel), torch.zeros_like(w_rel))
                frag_kl = segment_pool(kl_pk[:, None], ps_c, S, presorted=presorted)[:, 0].clamp(min=0.0, max=10.0)
                frag_kl = torch.where(frag_kl_valid, frag_kl, torch.zeros_like(frag_kl))
            else:
                frag_kl = torch.zeros((S,), device=dev, dtype=torch.float32)
                frag_kl_valid = torch.zeros((S,), device=dev, dtype=torch.bool)

            row_match_lse = safe_row_lse(log_p_use, matched_mask)
            raw_log_m = segment_lse_1d(row_match_lse, m_rs.long(), S, presorted=True if use_iso else presorted)
            has_match = torch.isfinite(raw_log_m) & full["spec_valid"]
            fv = self.isophys_cfg.absence_floor_nats
            shift = math.log1p(math.exp(fv))
            raw_safe = torch.where(has_match, raw_log_m.clamp(max=0.0), torch.full_like(raw_log_m, -100.0))
            smooth_log_m = torch.where(full["spec_valid"], torch.logaddexp(raw_safe, torch.full_like(raw_log_m, fv)) - shift, torch.zeros_like(raw_log_m))
            matched_prob = torch.where(has_match, torch.exp(raw_log_m.clamp(max=0.0)), torch.zeros_like(raw_log_m))
            unmatched_mass = torch.where(full["spec_valid"], (1.0 - matched_prob).clamp(0.0, 1.0), torch.zeros_like(raw_log_m))

            ll_gen = spec_ll + self.isophys_cfg.absence_weight * smooth_log_m + self.isophys_cfg.bernoulli_miss_weight * ll_miss

        out: dict[str, torch.Tensor] = {
            "spec_ll": spec_ll,
            "smooth_log_m": smooth_log_m,
            "ll_miss": ll_miss,
            "ll_gen": ll_gen,
            "ce_aux_loss": ce_aux,
            "cos_loss": cos_loss,
            "frag_kl": frag_kl,
            "frag_kl_valid": frag_kl_valid,
            "unmatched_mass": unmatched_mass,
            "explained": explained,
            "edges": n_edges,
            "edge_overflow": edge_overflow,
            "hit_overflow": hit_overflow,
            "ce_hat": ce_hat,
            "ce_hat_aux": ce_hat_aux,
            "log_f_eff": log_f_eff,
        }

        if return_bilateral_inputs:
            assert peak_u is not None
            if spec_delta_ppm_hat is not None:
                out["spec_delta_ppm_hat"] = spec_delta_ppm_hat
            with torch.autocast(dev.type, enabled=False):
                ps_l = full["peak_spec"].long()
                peak_sig = peak_u.float() + F.logsigmoid(-t.float())
                peak_noi = F.logsigmoid(t.float()) - full["log_range"].float()[ps_l]
                peak_log_odds = (peak_sig - peak_noi).clamp(-15.0, 30.0)
                peak_expl = torch.sigmoid(peak_sig - peak_noi)
                peak_matched = torch.isfinite(peak_u)
                out["peak_u"] = peak_u.float()
                out["peak_log_odds"] = peak_log_odds
                out["peak_explained"] = peak_expl
                out["peak_matched"] = peak_matched
                out["peak_w_safe"] = w_safe.float()
                out["log_p_use"] = log_p_use
                out["row_logits_k"] = row_logits_k
                out["norm_k_bias"] = norm_k_bias
                out["iso_perm"] = iso["iso_perm"] if iso is not None else None
                out["iso_inv"] = iso["iso_inv"] if iso is not None else None
                out["row_unmatched_lp"] = row_unmatched_lp
                out["m_rs"] = m_rs
                out["ep"] = ep
                out["ei"] = ei
                out["dm"] = dm
                out["emz"] = emz
                u_cnt = batch["formula_vec"].shape[0]
                ff_l = batch["frag_formula"].long().clamp(0, max(u_cnt - 1, 0))
                f_valid = (batch["frag_lo"] != 0) | (batch["frag_hi"] != 0)
                f_cuts_safe = torch.where(f_valid, batch["frag_cuts"].float(), torch.full_like(batch["frag_cuts"], 3.0, dtype=torch.float32))
                form_min_cut = torch.full((u_cnt,), 3.0, device=dev, dtype=torch.float32)
                form_min_cut.index_reduce_(0, ff_l, f_cuts_safe, reduce="amin", include_self=True)
                out["row_min_cut"] = form_min_cut[full["row_formula"].long()]
                if self.isophys_cfg.bilat_peak_atom or self.isophys_cfg.bilat_v3_pair_bias or self.isophys_cfg.bilat_analog:
                    SL = batch["frag_lo"].shape[0]
                    if need_prob_attr and pair_scores is not None:
                        p_row = batch["pair_row"].long()
                        p_frag = batch["pair_frag"].long().clamp(0, max(SL - 1, 0))
                        pf_valid = f_valid[p_frag]
                        sc_q = ((pair_scores.clamp(-20.0, 20.0) + 20.0) * 1000.0).long().clamp(0, 65535)
                        p_key = torch.where(
                            pf_valid,
                            (sc_q << 32) | p_frag,
                            torch.full_like(p_frag, -1),
                        )
                        r_best1 = torch.full((R_base,), -1, device=dev, dtype=torch.int64)
                        r_best1.scatter_reduce_(0, p_row, p_key, reduce="amax", include_self=True)
                        r_has1 = r_best1 >= 0
                        r_f1 = (r_best1 & ((1 << 32) - 1)).clamp(0, max(SL - 1, 0))
                        p_key2 = torch.where(
                            pf_valid & (p_frag != r_f1[p_row]),
                            (sc_q << 32) | p_frag,
                            torch.full_like(p_frag, -1),
                        )
                        r_best2 = torch.full((R_base,), -1, device=dev, dtype=torch.int64)
                        r_best2.scatter_reduce_(0, p_row, p_key2, reduce="amax", include_self=True)
                        r_has2 = r_best2 >= 0
                        r_f2 = (r_best2 & ((1 << 32) - 1)).clamp(0, max(SL - 1, 0))
                        z_r = torch.zeros((R_base,), device=dev, dtype=torch.int64)
                        out["row_lo_1"] = torch.where(r_has1, batch["frag_lo"][r_f1], z_r)
                        out["row_hi_1"] = torch.where(r_has1, batch["frag_hi"][r_f1], z_r)
                        out["row_lo_2"] = torch.where(r_has2, batch["frag_lo"][r_f2], out["row_lo_1"])
                        out["row_hi_2"] = torch.where(r_has2, batch["frag_hi"][r_f2], out["row_hi_1"])
                    else:
                        f_cuts_l = batch["frag_cuts"].long().clamp(0, 4)
                        f_prio = 4 - f_cuts_l
                        p_norm_src = projected.detach().float()
                        if p_norm_src.ndim == 3:
                            p_norm_src = p_norm_src.mean(dim=1)
                        f_norm_q = (p_norm_src.norm(dim=-1).clamp(0.0, 100.0) * 10.0).long().clamp(0, 4095)
                        f_idx_arr = torch.arange(SL, device=dev, dtype=torch.int64)
                        hi_key = torch.where(
                            f_valid,
                            (((f_prio << 12) + f_norm_q) << 32) | f_idx_arr,
                            torch.full((SL,), -1, device=dev, dtype=torch.int64),
                        )
                        u_best = torch.full((u_cnt,), -1, device=dev, dtype=torch.int64)
                        u_best.scatter_reduce_(0, ff_l, hi_key, reduce="amax", include_self=True)
                        u_has = u_best >= 0
                        u_f1 = (u_best & ((1 << 32) - 1)).clamp(0, max(SL - 1, 0))
                        lo_key = torch.where(
                            f_valid,
                            (((f_cuts_l << 12) + f_norm_q) << 32) | f_idx_arr,
                            torch.full((SL,), (1 << 60), device=dev, dtype=torch.int64),
                        )
                        u_alt = torch.full((u_cnt,), (1 << 60), device=dev, dtype=torch.int64)
                        u_alt.scatter_reduce_(0, ff_l, lo_key, reduce="amin", include_self=True)
                        u_has_alt = u_alt < (1 << 60)
                        u_f2 = (u_alt & ((1 << 32) - 1)).clamp(0, max(SL - 1, 0))
                        z_u = torch.zeros((u_cnt,), device=dev, dtype=torch.int64)
                        out["form_lo_1"] = torch.where(u_has, batch["frag_lo"][u_f1], z_u)
                        out["form_hi_1"] = torch.where(u_has, batch["frag_hi"][u_f1], z_u)
                        out["form_lo_2"] = torch.where(u_has_alt, batch["frag_lo"][u_f2], out["form_lo_1"])
                        out["form_hi_2"] = torch.where(u_has_alt, batch["frag_hi"][u_f2], out["form_hi_1"])
        return out
