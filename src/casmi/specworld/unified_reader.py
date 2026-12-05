"""SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter v2.

One ~8.6M-parameter neural-physical complex (`d=192`, 6L bond-conditioned graph trunk) that
replaces separate Forward/E2E/TreeCross/SpecUni engines, the Top-8 IsoDiff boundary, and
post-hoc s2/CommonKey ordering:

  1. Shared Trunks (encoded ONCE per unique candidate graph & query scan bag):
     - 6 bond-conditioned graph blocks over unique candidate graphs:
       * One-hot matmul decomposed SPD + bond pair biases (zero atomic backward).
       * Edge-gated bond message passing over `(u, v, bond_feat)` before and mid-trunk.
       * Exact directed cut-bond endpoint encoding (`cut_mlp(h_in, h_out, bond_emb)`) summed
         over cleaved bonds + `fragment_pool` `[retained | attn | complement]`.
       * Per-molecule neutral-formula competition context (`mean/max/h_mol`).
     - 4 ragged multi-scan peak blocks with neutral-loss MassRoPE + pairwise scan relation bias.
     - 2 zero-sync sparse peak-to-ion attention blocks over exact matched edges (`kv_proj`
       computed ONCE per unique neutral formula `U_tot`, zero `torch.unique` / `torch.nonzero`).

  2. Head A — Domain-Blind Whole-Scan Latent-CE Physics & Log-Space Bilateral Absence:
     - Domain-blind chemical conditioning `BaseChemCondition(adduct, charge, mol_mass, carrier)`
       with nonlinear 2-layer FiLM + per-energy FiLM emission over `G=5` regimes
       (`15, 30, 45, 70 eV, stepped`), evaluated ONCE per unique `(mol, chem_group)`.
     - Low-DOF per-domain observation head (`trans_w`, `floor_shift`, `log_detect_slope`,
       `offset_ppm`, `log_sigma_ppm`, `log_sigma_abs`, `iso_log_t1/t2`).
     - Forward-v5-style censored detection floor renormalization (`log_p_det_g`) and exact
       log-space bilateral matched detectable mass (`absence_weight * smooth_log_m_g`,
       `absence_floor_nats=-6.0`) evaluated across all `G=5` energy regimes simultaneously from
       ONE `compact_match_exact` call.
     - Whole-scan latent CE marginalization:
         `ll_scan[i] = logsumexp_g [log pi_g + ll_obs[i, g] + absence_weight * smooth_log_m[i, g]]`
       eliminating v1's per-ion CE smearing.
     - Exact midpoint Riemann competing rearrangement channel normalized over `[0, pmz + 2.0]`
       (identical support to shared scan-level background `scan_log_range`).

  3. Head B — Anchored Exact-Key Comparative Arbiter + Antisymmetric Atom/Bond-Diff Finalists:
     - Permutation-equivariant attention across all `K` canonical `metric_key` candidates plus
       strictly CE-presence-invariant `[OUT_DB]` and `[OUT_ABSENT]` states.
     - Anchored `alpha_lik = 1.0 + softplus(raw) >= 1.0` so Head B strictly sharpens Head A.
     - Exact antisymmetric pairwise finalist head (`f(a, b) = -f(b, a)`, `f(a, a) = 0`) over
       the top `K_fin=16` finalists combining exact peak-by-peak signed duels, spectrum-attended
       atom differences, and atom/bond graph differences, aggregated via `K`-invariant competition
       weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.chem import ELEMENT_MASSES, ELEMENTS
from casmi.data.domains import DOMAIN_INDEX, DOMAINS
from casmi.forward.data import (
    I_H,
    I_O,
    ITEMS,
    MATCH_ABS,
    MATCH_PPM,
    N_BOND_CODES,
    N_CARRIER,
    N_LOSS,
    N_PEAK_FEATURES,
    N_SPD_CODES,
)
from casmi.forward.isotopes import (
    ISOTOPES as ISO_TABLE_NP,
)
from casmi.forward.isotopes import (
    centroids as iso_centroids,
)
from casmi.forward.isotopes import (
    isotope_sums,
    order_log_shares,
)
from casmi.forward.isotopes import (
    weights as iso_weights,
)
from casmi.forward.model import ATOM_VOCAB, LOGIT_CAP, NOISE_GATE_BOUND, PEAK_NOISE_INIT
from casmi.forward.physics_v5 import segment_lse_2d
from casmi.isoformer.model import MassRoPE
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather as safe_gather
from casmi.kernels.gather import injective_gather, segment_amax, segment_pool
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import compact_match_exact
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.judge import _rival_max, _swap_rank_covariance

N_ELEMENTS = len(ELEMENTS)
N_PAIR_CODES = N_SPD_CODES * N_BOND_CODES
N_BREAKDOWN = 9
FRAG_CHUNK = 64
BOND_VOCAB = (5, 2, 2)
CE_GRID_EV: tuple[float, ...] = (15.0, 30.0, 45.0, 70.0)
REARR_SCORE_CAP = 8.0


@dataclass(frozen=True)
class UnifiedReaderConfig:
    d_model: int = 192
    n_heads: int = 6
    graph_layers: int = 6
    peak_layers: int = 4
    sparse_layers: int = 2
    arbiter_layers: int = 3
    ffn_mult: int = 3
    n_ce_grid: int = 5  # 4 single-CE nodes (15, 30, 45, 70 eV) + 1 stepped/broad node
    n_rearr_quad: int = 32
    rearr_dim: int = 96
    n_adducts: int = 32
    n_domains: int = len(DOMAINS)
    use_isotopes: bool = True
    iso_min_weight: float = 0.05
    rearrangement_branch: bool = True
    absence_weight: float = 0.50
    absence_floor_nats: float = -6.0
    censored_floor: bool = True
    det_slope: float = 0.5
    finalist_k: int = 16
    pair_dim: int = 64
    domain_dropout: float = 0.15
    ce_dropout: float = 0.50
    fourier_freqs: int = 12
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model // self.n_heads > 64:
            raise ValueError("head_dim must be <= 64 for fragment_pool")
        if self.rearr_dim % 2 != 0:
            raise ValueError("rearr_dim must be even for MassRoPE")
        if self.n_ce_grid < 2:
            raise ValueError("n_ce_grid must be >= 2")
        if self.absence_floor_nats >= 0.0:
            raise ValueError("absence_floor_nats must be strictly negative")


@dataclass
class UnifiedBatch:
    """Ragged multi-scan, multi-candidate batch consumed by SpecWorldUnifiedReaderArbiter v2."""

    # Unique candidate graphs (M molecules, atom width A_max)
    atom_feat: torch.Tensor          # (M, A_max, 9) int64
    atom_mask: torch.Tensor          # (M, A_max) bool
    pair_code: torch.Tensor          # (M, A_max, A_max) int64

    # Bond arrays for bond-conditioned message passing & directed cut-bond endpoints
    bond_u: torch.Tensor             # (B_tot,) int64 local atom index in [0, A_max)
    bond_v: torch.Tensor             # (B_tot,) int64 local atom index in [0, A_max)
    bond_mol: torch.Tensor           # (B_tot,) int64 in [0, M)
    bond_feat: torch.Tensor          # (B_tot, 3) int64 (order 0..4, conj 0..1, ring 0..1)

    # Chunked fragments (multiple of FRAG_CHUNK per molecule -> slots = n_chunks * FRAG_CHUNK)
    frag_lo: torch.Tensor            # (F_slots,) int64
    frag_hi: torch.Tensor            # (F_slots,) int64
    frag_valid: torch.Tensor         # (F_slots,) bool
    frag_mol: torch.Tensor           # (F_slots,) int64 in [0, M)
    frag_formula: torch.Tensor       # (F_slots,) int64 in [0, U_tot)
    frag_cuts: torch.Tensor          # (F_slots,) int64 in [0, 3]
    frag_cut_feat: torch.Tensor      # (F_slots, 4) float32
    frag_cut_bonds: torch.Tensor     # (F_slots, 3) int64 global bond idx in [0, B_tot) or -1
    chunk_row: torch.Tensor          # (n_chunks,) int64 in [0, M)

    # Unique neutral formulas per molecule (mass-sorted within each molecule!)
    formula_mol: torch.Tensor        # (U_tot,) int64 in [0, M)
    formula_counts: torch.Tensor     # (U_tot, E) int16
    formula_mass: torch.Tensor       # (U_tot,) float64
    formula_off: torch.Tensor        # (M + 1,) int64 CSR offsets

    # Query bags & unique scans/peaks (B bags, U_scans scans, P_bag peak width)
    bag_peak_mz: torch.Tensor        # (B, P_bag) float64
    bag_peak_w: torch.Tensor         # (B, P_bag) float32 (normalized & grass-safe per scan)
    bag_peak_valid: torch.Tensor     # (B, P_bag) bool
    bag_peak_scan: torch.Tensor      # (B, P_bag) int64 in [0, U_scans)
    bag_peak_local_scan: torch.Tensor  # (B, P_bag) int64
    bag_peak_feat: torch.Tensor      # (B, P_bag, N_PEAK_FEATURES) float32

    scan_bag: torch.Tensor           # (U_scans,) int64 in [0, B) (contiguous nondecreasing)
    scan_pmz: torch.Tensor           # (U_scans,) float64
    scan_charge: torch.Tensor        # (U_scans,) int32
    scan_carrier_mass: torch.Tensor  # (U_scans,) float64 (NaN when proton-only)
    scan_carrier_h: torch.Tensor     # (U_scans,) int32
    scan_adduct_id: torch.Tensor     # (U_scans,) int64
    scan_domain_id: torch.Tensor     # (U_scans,) int64
    scan_ce: torch.Tensor            # (U_scans, MAX_CE_VALUES) float32 (NaN when missing)
    scan_log_range: torch.Tensor     # (U_scans,) float32
    scan_valid: torch.Tensor         # (U_scans,) bool
    scan_breakdown: torch.Tensor     # (U_scans, N_BREAKDOWN) float32
    bag_scan_off: torch.Tensor       # (B + 1,) int64 CSR offsets of scans per bag

    # Bag-to-candidate mapping (B bags x K canonical metric_key slots)
    cand_mol: torch.Tensor           # (B, K) int64 in [0, M)
    cand_valid: torch.Tensor         # (B, K) bool
    cand_formula_id: torch.Tensor    # (B, K) int64 (-1 where invalid)

    # Precomputed CPU scalar capacities & training control metadata (zero GPU->CPU sync!)
    s_max: int = 0
    swap_bag_perm: torch.Tensor | None = None  # mass-matched (B,) int64 swap permutation
    recip_pairs: torch.Tensor | None = None    # (N_rp, 4) int64 [bag_a, bag_b, slot_a, slot_b] sharing identical slates

    def to(self, device: torch.device | str, non_blocking: bool = False) -> UnifiedBatch:
        return UnifiedBatch(
            **{
                k: v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v
                for k, v in self.__dict__.items()
            }
        )

    def pin_memory(self) -> UnifiedBatch:
        return UnifiedBatch(
            **{
                k: v.pin_memory() if (isinstance(v, torch.Tensor) and v.device.type == "cpu") else v
                for k, v in self.__dict__.items()
            }
        )


@dataclass
class UnifiedOutput:
    """Outputs of SpecWorldUnifiedReaderArbiter v2."""

    likelihood_score: torch.Tensor     # (B, K) float32 (Head A whole-scan CE-marg bilateral LL, -inf where invalid)
    arbiter_logit: torch.Tensor        # (B, K) float32 (Head B comparative logit, -inf where invalid)
    outside_db_logit: torch.Tensor     # (B,) float32
    outside_absent_logit: torch.Tensor # (B,) float32
    p_outside_db: torch.Tensor         # (B,) float32
    p_outside_absent: torch.Tensor     # (B,) float32
    observed_support: torch.Tensor     # (B, K) float32 (TIC-weighted explained posterior)
    ll_cut_only: torch.Tensor          # (B, K) float32 (exact bond-cleavage + isotope score, rearr=0)
    rearr_delta: torch.Tensor          # (B, K) float32 (likelihood_score - ll_cut_only)
    rearr_share: torch.Tensor          # (B, K) float32 (mean rearrangement mixture share)
    missing_mass: torch.Tensor         # (B, K) float32 (posterior-expected unmatched detectable mass)
    smooth_log_m: torch.Tensor         # (B, K) float32 (posterior-expected log matched detectable mass)
    pi_ce_logits: torch.Tensor         # (U_scans, G) float32 (candidate-invariant CE prior logits)
    match_stats: dict[str, int]        # overflow audit counters (always 0 remaining)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class Relu2FFN(nn.Module):
    """Pre-norm ReLU^2 FFN with zero-initialized output projection."""

    def __init__(self, d: int, mult: int = 3):
        super().__init__()
        hidden = d * mult
        self.norm = RMSNorm(d)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.up(self.norm(x)))
        return self.down(h * h)


class PairBiasTransformerBlock(nn.Module):
    """Pre-norm QK-norm multi-head attention with optional MassRoPE and additive attention bias."""

    def __init__(self, d: int, n_heads: int, ffn_mult: int = 3):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ffn = Relu2FFN(d, ffn_mult)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        rope_args: tuple[MassRoPE, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        if rope_args is not None:
            rope, cos, sin = rope_args
            q = rope.apply(q, cos, sin)
            k = rope.apply(k, cos, sin)
        bias = attn_bias.to(q.dtype) if attn_bias.dtype != torch.bool else attn_bias
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(ctx.transpose(1, 2).reshape(b, n, d))
        return x + self.ffn(x)


class BondMessageBlock(nn.Module):
    """Deterministic, atomic-free edge-gated bond message-passing layer over molecular graphs."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.msg_in = nn.Linear(3 * d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(
        self,
        x: torch.Tensor,          # (M, A, d)
        atom_mask: torch.Tensor,  # (M, A) bool
        tok_u: torch.Tensor,      # (B_tot,) int64 in [0, M*A)
        tok_v: torch.Tensor,      # (B_tot,) int64 in [0, M*A)
        bond_emb: torch.Tensor,   # (B_tot, d)
    ) -> torch.Tensor:
        if tok_u.numel() == 0:
            return x
        m, a_max, d = x.shape
        xn = self.norm(x).reshape(m * a_max, d)
        src = torch.cat((tok_u, tok_v), dim=0)
        dst = torch.cat((tok_v, tok_u), dim=0)
        be = torch.cat((bond_emb, bond_emb), dim=0).to(xn.dtype)
        h_src = safe_gather(xn, src)
        h_dst = safe_gather(xn, dst)
        val, gate = self.msg_in(torch.cat((h_src, h_dst, be), dim=-1)).chunk(2, dim=-1)
        msg = F.silu(val) * torch.sigmoid(gate)
        with torch.amp.autocast(x.device.type, enabled=False):
            agg = segment_pool(msg.float(), dst, m * a_max)
            deg = segment_pool(torch.ones((dst.shape[0], 1), device=x.device, dtype=torch.float32), dst, m * a_max).clamp_min(1.0)
            mean_msg = (agg / deg).to(x.dtype).view(m, a_max, d)
        upd = self.out(mean_msg).masked_fill(~atom_mask.unsqueeze(-1), 0.0)
        return x + upd


def _fourier_encode(x: torch.Tensor, n_freqs: int, lo: float = 0.02, hi: float = 2000.0) -> torch.Tensor:
    freqs = (2.0 * math.pi) / torch.logspace(
        math.log10(lo), math.log10(hi), n_freqs, device=x.device, dtype=torch.float32
    )
    ang = x.float().unsqueeze(-1) * freqs
    return torch.cat((ang.sin(), ang.cos()), dim=-1)


def _sanitized_ce_features(scan_ce: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract canonical CE features guaranteeing bit-exact parity: CE <= 0 == NaN."""
    ce = scan_ce.float()
    known = torch.isfinite(ce) & (ce > 0.0)
    ce_clean = torch.where(known, ce, 0.0)
    count = known.sum(dim=-1)
    has_ce = count > 0
    denom = count.clamp_min(1).float()
    ce_mean = ce_clean.sum(dim=-1) / denom
    ce_sq = (ce_clean * ce_clean).sum(dim=-1) / denom
    ce_std = (ce_sq - ce_mean * ce_mean).clamp_min(0.0).sqrt()
    ce_min = torch.where(known, ce_clean, 1e9).amin(dim=-1)
    ce_min = torch.where(has_ce, ce_min, 0.0)
    ce_max = torch.where(known, ce_clean, 0.0).amax(dim=-1)
    is_stepped = (count > 1).float()
    feats = torch.stack(
        (
            ce_mean / 100.0,
            ce_std / 50.0,
            ce_min / 100.0,
            ce_max / 100.0,
            count.float() / float(MAX_CE_VALUES),
            has_ce.float(),
            is_stepped,
        ),
        dim=-1,
    )
    return feats, has_ce


def _obs_stage1_row_lse(
    rg: torch.Tensor,
    tw: torch.Tensor,
    rho_c: torch.Tensor,
    iv_w: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_r = 2.0 * rho_c - 1.0
    u2 = u_r * u_r
    tr = (
        tw[:, 0] * u_r
        + tw[:, 1] * u2
        + tw[:, 2] * (u_r * (u2 - 0.5))
        + tw[:, 3] * (u2 * (u2 - 1.0))
    )
    tr = 4.0 * torch.tanh(tr / 4.0)
    lk = rg + tr[:, None, None]
    vm = (((iv_w[:, None] >> bits[None, :]) & 1) != 0).unsqueeze(1)
    lk_m = torch.where(vm, lk, -1e30)
    mx = lk_m.amax(dim=-1, keepdim=True)
    any_v = vm.any(dim=-1)
    s = torch.where(vm, torch.exp(lk_m - mx), 0.0).sum(dim=-1)
    row_lse = torch.where(any_v & (s > 0.0), mx.squeeze(-1) + torch.log(s.clamp_min(1e-30)), -torch.inf)
    return lk, vm, row_lse


def _obs_stage2_det_lse(
    lk: torch.Tensor,
    z_row: torch.Tensor,
    vm: torch.Tensor,
    df_m: torch.Tensor,
    ds_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.where(vm, lk - z_row.unsqueeze(-1), 0.0)
    det_un = torch.where(vm, raw + F.logsigmoid((raw - df_m.unsqueeze(-1)) / ds_m.unsqueeze(-1)), -1e30)
    mx = det_un.amax(dim=-1, keepdim=True)
    any_v = vm.any(dim=-1)
    s = torch.where(vm, torch.exp(det_un - mx), 0.0).sum(dim=-1)
    det_row_lse = torch.where(any_v & (s > 0.0), mx.squeeze(-1) + torch.log(s.clamp_min(1e-30)), -torch.inf)
    return det_un, det_row_lse


def _obs_stage3_final_and_match(
    det_un: torch.Tensor,
    det_z_row: torch.Tensor,
    vm: torch.Tensor,
    pres_w: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lpd_safe = det_un - det_z_row.unsqueeze(-1)
    log_p_det = torch.where(vm, lpd_safe, -torch.inf)
    pm = (((pres_w[:, None] >> bits[None, :]) & 1) != 0).unsqueeze(1) & vm
    pm_l = torch.where(pm, lpd_safe, -1e30)
    mx = pm_l.amax(dim=-1, keepdim=True)
    any_p = pm.any(dim=-1)
    s = torch.where(pm, torch.exp(pm_l - mx), 0.0).sum(dim=-1)
    row_match_lse = torch.where(any_p & (s > 0.0), mx.squeeze(-1) + torch.log(s.clamp_min(1e-30)), -torch.inf)
    return log_p_det, row_match_lse


def _obs_stage3_raw_match(
    lk: torch.Tensor,
    z_row: torch.Tensor,
    vm: torch.Tensor,
    pres_w: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    lpd_safe = lk - z_row.unsqueeze(-1)
    log_p_det = torch.where(vm, lpd_safe, -torch.inf)
    pm = (((pres_w[:, None] >> bits[None, :]) & 1) != 0).unsqueeze(1) & vm
    pm_l = torch.where(pm, lpd_safe, -1e30)
    mx = pm_l.amax(dim=-1, keepdim=True)
    any_p = pm.any(dim=-1)
    s = torch.where(pm, torch.exp(pm_l - mx), 0.0).sum(dim=-1)
    row_match_lse = torch.where(any_p & (s > 0.0), mx.squeeze(-1) + torch.log(s.clamp_min(1e-30)), -torch.inf)
    return log_p_det, row_match_lse


class SharedGraphTrunk(nn.Module):
    """6-block width-192 bond-conditioned graph trunk with directed cut-bond endpoints & formula context."""

    def __init__(self, cfg: UnifiedReaderConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.atom_embs = nn.ModuleList(nn.Embedding(n, d) for n in ATOM_VOCAB)
        self.bond_embs = nn.ModuleList(nn.Embedding(n, d) for n in BOND_VOCAB)
        # Decomposed SPD + bond pair biases via one-hot matmul (zero atomic backward!)
        self.spd_bias = nn.Parameter(torch.randn(N_SPD_CODES, cfg.n_heads) * 0.02)
        self.bond_pair_bias = nn.Parameter(torch.randn(N_BOND_CODES, cfg.n_heads) * 0.02)

        self.bond_mp_pre = BondMessageBlock(d)
        self.bond_mp_mid = BondMessageBlock(d)
        self.blocks = nn.ModuleList(
            PairBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.graph_layers)
        )
        self.norm = RMSNorm(d)
        self.mol_gate = nn.Linear(d, 1)

        # Directed cut-bond endpoint encoder: (h_in, h_out, bond_emb) -> d (exact Forward-v5 physics!)
        self.cut_mlp = nn.Sequential(
            nn.Linear(3 * d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Fragment bitmask attention-pooling projections (`fragment_pool`)
        self.pool_q = nn.Linear(d, cfg.n_heads, bias=False)
        self.pool_v = nn.Linear(d, d, bias=False)
        self.cuts_emb = nn.Embedding(4, d)
        self.frag_proj = nn.Sequential(
            nn.Linear(4 * d + 4, 2 * d),
            RMSNorm(2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
        )
        # Per-fragment cleavage-pathway energy logits (exact Forward-v5 multi-pathway logsumexp!)
        self.frag_ce_logit = nn.Linear(d, cfg.n_ce_grid)
        self.formula_comp = nn.Sequential(
            nn.Linear(2 * N_ELEMENTS + 2 + cfg.n_ce_grid, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.formula_norm = RMSNorm(d)
        # Per-molecule formula-set competition context (`h_u, mol_mean, mol_max, h_mol`)
        self.formula_ctx = nn.Sequential(
            nn.Linear(4 * d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.formula_ctx[-1].weight)
        nn.init.zeros_(self.formula_ctx[-1].bias)
        # Compact atom/bond structure descriptor for the antisymmetric finalist comparator
        self.struct_proj = nn.Sequential(
            nn.Linear(2 * d, cfg.pair_dim),
            RMSNorm(cfg.pair_dim),
            nn.SiLU(),
            nn.Linear(cfg.pair_dim, cfg.pair_dim),
        )

    def _pair_attention_bias(
        self, pair_code: torch.Tensor, live_pairs: torch.Tensor, safe_mask: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compact decomposed (SPD + bond) pair bias via fused pair-table embedding (zero [M, codes, A, A] one-hot!)."""
        pc = pair_code.long().clamp(0, N_PAIR_CODES - 1).masked_fill(~live_pairs, 0)
        pair_table = (self.spd_bias[:, None, :] + self.bond_pair_bias[None, :, :]).reshape(
            N_PAIR_CODES, self.cfg.n_heads
        ).to(dtype)
        bias = F.embedding(pc, pair_table).permute(0, 3, 1, 2).contiguous()
        return bias.masked_fill(~safe_mask[:, None, None, :], -1e4)

    def forward(
        self, batch: UnifiedBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_atom (M,A,d), h_mol (M,d), h_formula (U_tot,d), formula_lse_g (U_tot,G), atom_mz_coord (M,A), g_struct (M,pair_dim))`."""
        m, a_max = batch.atom_mask.shape
        d = self.cfg.d_model
        dev = batch.atom_mask.device
        atom_mask = batch.atom_mask

        idx = torch.stack(
            [batch.atom_feat[..., i].long().clamp(0, sz - 1) for i, sz in enumerate(ATOM_VOCAB)],
            dim=-1,
        )
        # Atomic-free one-hot matmul (eliminates 32,000x atomic contention on 2-row Embedding backward!)
        a_oh = torch.cat(
            [F.one_hot(idx[..., i], sz) for i, sz in enumerate(ATOM_VOCAB)],
            dim=-1,
        ).to(self.atom_embs[0].weight.dtype)
        a_w = torch.cat([emb.weight for emb in self.atom_embs], dim=0)
        x = (a_oh @ a_w).masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        # Prepare bond embeddings and flat atom endpoints ONCE per batch
        n_bonds = int(batch.bond_u.shape[0])
        if n_bonds > 0:
            bu_loc = batch.bond_u.long().clamp(0, a_max - 1)
            bv_loc = batch.bond_v.long().clamp(0, a_max - 1)
            bmol = batch.bond_mol.long().clamp(0, max(0, m - 1))
            tok_u = bmol * a_max + bu_loc
            tok_v = bmol * a_max + bv_loc
            bf_idx = torch.stack(
                [batch.bond_feat[..., i].long().clamp(0, sz - 1) for i, sz in enumerate(BOND_VOCAB)],
                dim=-1,
            )
            b_oh = torch.cat(
                [F.one_hot(bf_idx[..., i], sz) for i, sz in enumerate(BOND_VOCAB)],
                dim=-1,
            ).to(x.dtype)
            b_w = torch.cat([emb.weight for emb in self.bond_embs], dim=0).to(x.dtype)
            bond_emb = b_oh @ b_w  # (B_tot, d), zero atomics!
        else:
            tok_u = batch.bond_u.long()
            tok_v = batch.bond_v.long()
            bmol = batch.bond_mol.long()
            bond_emb = x.new_zeros((0, d))

        any_atom = atom_mask.any(dim=-1, keepdim=True)
        safe_mask = atom_mask | (~any_atom & (torch.arange(a_max, device=dev)[None, :] == 0))
        live_pairs = atom_mask[:, :, None] & atom_mask[:, None, :]

        # Pre-trunk bond-conditioned message passing (linear O(B_tot), fast at any a_max)
        x = self.bond_mp_pre(x, atom_mask, tok_u, tok_v, bond_emb)
        mid_idx = len(self.blocks) // 2

        if a_max <= 64:
            bias = self._pair_attention_bias(batch.pair_code, live_pairs, safe_mask, x.dtype)
            for bi, blk in enumerate(self.blocks):
                x = blk(x, bias)
                x = x.masked_fill(~atom_mask.unsqueeze(-1), 0.0)
                if bi + 1 == mid_idx:
                    x = self.bond_mp_mid(x, atom_mask, tok_u, tok_v, bond_emb)
        else:
            # Exact small (<=64 atoms, ~98% of M) vs large (>64 atoms, ~2% of M) split:
            # eliminates 4x quadratic attention FLOPs and +10 GiB VRAM spike on batches with 1 heavy NP!
            is_big = atom_mask[:, 64:].any(dim=-1)
            sm_idx = torch.nonzero(~is_big, as_tuple=False).squeeze(-1)
            big_idx = torch.nonzero(is_big, as_tuple=False).squeeze(-1)
            n_sm = int(sm_idx.shape[0])
            n_big = int(big_idx.shape[0])
            if n_big == 0:
                x_sm = x[:, :64]
                am_sm = atom_mask[:, :64]
                bias_sm = self._pair_attention_bias(
                    batch.pair_code[:, :64, :64], live_pairs[:, :64, :64], safe_mask[:, :64], x.dtype
                )
                for bi, blk in enumerate(self.blocks):
                    x_sm = blk(x_sm, bias_sm).masked_fill(~am_sm.unsqueeze(-1), 0.0)
                    if bi + 1 == mid_idx:
                        x_full = F.pad(x_sm, (0, 0, 0, a_max - 64))
                        x_sm = self.bond_mp_mid(x_full, atom_mask, tok_u, tok_v, bond_emb)[:, :64]
                x = F.pad(x_sm, (0, 0, 0, a_max - 64))
            elif n_sm == 0:
                bias = self._pair_attention_bias(batch.pair_code, live_pairs, safe_mask, x.dtype)
                for bi, blk in enumerate(self.blocks):
                    x = blk(x, bias).masked_fill(~atom_mask.unsqueeze(-1), 0.0)
                    if bi + 1 == mid_idx:
                        x = self.bond_mp_mid(x, atom_mask, tok_u, tok_v, bond_emb)
            else:
                order = torch.cat((sm_idx, big_idx), dim=0)
                inv = torch.empty_like(order)
                inv[order] = torch.arange(m, device=dev, dtype=order.dtype)
                am_sm = atom_mask[sm_idx, :64]
                am_big = atom_mask[big_idx]
                bias_sm = self._pair_attention_bias(
                    batch.pair_code[sm_idx, :64, :64], live_pairs[sm_idx, :64, :64], safe_mask[sm_idx, :64], x.dtype
                )
                bias_big = self._pair_attention_bias(
                    batch.pair_code[big_idx], live_pairs[big_idx], safe_mask[big_idx], x.dtype
                )
                x_ord = injective_gather(x, order, inv)
                x_sm = x_ord[:n_sm, :64]
                x_big = x_ord[n_sm:]
                for bi in range(mid_idx):
                    x_sm = self.blocks[bi](x_sm, bias_sm).masked_fill(~am_sm.unsqueeze(-1), 0.0)
                    x_big = self.blocks[bi](x_big, bias_big).masked_fill(~am_big.unsqueeze(-1), 0.0)
                x = injective_gather(
                    torch.cat((F.pad(x_sm, (0, 0, 0, a_max - 64)), x_big), dim=0), inv, order
                )
                x = self.bond_mp_mid(x, atom_mask, tok_u, tok_v, bond_emb)
                x_ord = injective_gather(x, order, inv)
                x_sm = x_ord[:n_sm, :64]
                x_big = x_ord[n_sm:]
                for bi in range(mid_idx, len(self.blocks)):
                    x_sm = self.blocks[bi](x_sm, bias_sm).masked_fill(~am_sm.unsqueeze(-1), 0.0)
                    x_big = self.blocks[bi](x_big, bias_big).masked_fill(~am_big.unsqueeze(-1), 0.0)
                x = injective_gather(
                    torch.cat((F.pad(x_sm, (0, 0, 0, a_max - 64)), x_big), dim=0), inv, order
                )

        h_atom = self.norm(x).masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        # Attention-pooled molecule representation
        g_logits = self.mol_gate(h_atom).squeeze(-1).float().masked_fill(~safe_mask, -1e9)
        g_w = g_logits.softmax(dim=-1) * any_atom.float()
        h_mol = (g_w.unsqueeze(-1) * h_atom.float()).sum(dim=1).to(h_atom.dtype)

        # Directed cut-bond endpoint representations computed ONCE per directed bond (2*B_tot, d)!
        f_slots = batch.frag_lo.shape[0]
        if n_bonds > 0:
            flat_h = h_atom.reshape(m * a_max, d)
            a_in = torch.cat((tok_u, tok_v), dim=0)
            a_out = torch.cat((tok_v, tok_u), dim=0)
            b_rep = torch.cat((bond_emb, bond_emb), dim=0).to(h_atom.dtype)
            cut_db = self.cut_mlp(
                torch.cat((safe_gather(flat_h, a_in), safe_gather(flat_h, a_out), b_rep), dim=-1)
            )  # (2*B_tot, d)
            # Pool bond representations per molecule for g_struct
            with torch.amp.autocast(dev.type, enabled=False):
                b_pair_m = 0.5 * (cut_db[:n_bonds].float() + cut_db[n_bonds:].float())
                b_sum = segment_pool(b_pair_m, bmol, m)
                b_cnt = torch.bincount(bmol, minlength=m).float().clamp_min(1.0).unsqueeze(-1)
                h_bond_mol = (b_sum / b_cnt).to(h_atom.dtype)
        else:
            cut_db = h_atom.new_zeros((0, d))
            h_bond_mol = h_atom.new_zeros((m, d))

        g_struct = self.struct_proj(torch.cat((h_mol, h_bond_mol), dim=-1))

        # Fragment-to-formula reduction wrapped in rematerialize:
        # Exact Forward-v5 multi-pathway `segment_lse_2d` (formula_lse_g) + dominant-pathway attention pooling!
        def _frag_to_formula(
            h_a: torch.Tensor, h_m: torch.Tensor, c_db: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if n_bonds > 0:
                cut_db_pad = torch.cat((c_db, c_db.new_zeros((1, d))), dim=0)
                cb = batch.frag_cut_bonds.long()
                valid_cb = (cb >= 0) & (cb < n_bonds) & batch.frag_valid[:, None]
                cbs = cb.clamp(0, n_bonds - 1)
                bu_cb = batch.bond_u.long()[cbs]
                word = torch.where(bu_cb < 64, batch.frag_lo[:, None], batch.frag_hi[:, None])
                u_in = (((word >> (bu_cb & 63)) & 1) == 1) & (bu_cb < 128)
                dir_idx = torch.where(valid_cb, cbs + (~u_in).long() * n_bonds, 2 * n_bonds)
                cut_sum = safe_gather(cut_db_pad, dir_idx.reshape(-1)).view(f_slots, 3, d).sum(dim=1)
            else:
                cut_sum = h_a.new_zeros((f_slots, d))

            with torch.amp.autocast(dev.type, enabled=False):
                h32 = h_a.float().contiguous()
                w_log = self.pool_q(h32).clamp(-10.0, 10.0)
                w_att = w_log.exp().masked_fill(~atom_mask.unsqueeze(-1), 0.0).contiguous()
                v32 = self.pool_v(h32).masked_fill(~atom_mask.unsqueeze(-1), 0.0)
                wv32 = (
                    v32.view(m, a_max, self.cfg.n_heads, d // self.cfg.n_heads) * w_att.unsqueeze(-1)
                ).reshape(m, a_max, d).contiguous()
                frag_base = torch.zeros_like(batch.frag_lo, dtype=torch.int32)
                tok_mol = torch.arange(m, device=dev, dtype=torch.int32)[:, None].expand(m, a_max).reshape(-1).contiguous()
                mol_atoms = atom_mask.sum(dim=-1).to(torch.int32).clamp_min(1).contiguous()
                pooled = fragment_pool(
                    h32,
                    w_att,
                    wv32,
                    batch.frag_lo.to(torch.int64).contiguous(),
                    batch.frag_hi.to(torch.int64).contiguous(),
                    frag_base,
                    batch.chunk_row.to(torch.int32).contiguous(),
                    batch.frag_mol.to(torch.int32).contiguous(),
                    tok_mol,
                    mol_atoms,
                    output_dtype=h_a.dtype,
                )

            u_tot = batch.formula_mass.shape[0]
            g_cnt = self.cfg.n_ce_grid
            valid_f = batch.frag_valid
            safe_ff = batch.frag_formula.long().clamp(0, max(0, u_tot - 1))
            f_mol = batch.formula_mol.long().clamp(0, max(0, m - 1))
            f_chunk = 262_144
            if (not torch.is_grad_enabled()) and f_slots > f_chunk:
                # Bounded-VRAM inference chunking with exact online logsumexp & dominant-pathway attention!
                e_max_u = torch.full((u_tot, g_cnt), -torch.inf, device=dev, dtype=torch.float32)
                sal_max_u = torch.full((u_tot,), -torch.inf, device=dev, dtype=torch.float32)
                for f0 in range(0, f_slots, f_chunk):
                    f1 = min(f_slots, f0 + f_chunk)
                    co_c = F.one_hot(batch.frag_cuts[f0:f1].long().clamp(0, 3), 4).to(pooled.dtype)
                    ce_c = co_c @ self.cuts_emb.weight.to(pooled.dtype)
                    fi_c = torch.cat(
                        (
                            pooled[f0:f1],
                            cut_sum[f0:f1].to(pooled.dtype) + ce_c,
                            batch.frag_cut_feat[f0:f1].to(pooled.dtype),
                        ),
                        dim=-1,
                    )
                    vf_c = valid_f[f0:f1]
                    hf_c = self.frag_proj(fi_c).masked_fill(~vf_c.unsqueeze(-1), 0.0)
                    ef_raw_c = self.frag_ce_logit(hf_c)
                    with torch.amp.autocast(dev.type, enabled=False):
                        ef_c = LOGIT_CAP * torch.tanh(ef_raw_c.float() / LOGIT_CAP)
                        ef_c = ef_c.masked_fill(~vf_c.unsqueeze(-1), -torch.inf)
                        sf_c = ef_c.mean(dim=-1).masked_fill(~vf_c, -torch.inf)
                        idx_c = safe_ff[f0:f1]
                        e_max_u = torch.maximum(e_max_u, segment_amax(ef_c, idx_c, u_tot).masked_fill(
                            segment_pool(vf_c.float().unsqueeze(-1), idx_c, u_tot) <= 0.0, -torch.inf
                        ))
                        sal_max_u = torch.maximum(sal_max_u, segment_amax(sf_c, idx_c, u_tot).masked_fill(
                            segment_pool(vf_c.float().unsqueeze(-1), idx_c, u_tot).squeeze(-1) <= 0.0, -torch.inf
                        ))
                e_max_safe = torch.where(torch.isfinite(e_max_u), e_max_u, torch.zeros_like(e_max_u))
                sal_max_safe = torch.where(torch.isfinite(sal_max_u), sal_max_u, torch.zeros_like(sal_max_u))
                e_exp_sum = torch.zeros((u_tot, g_cnt), device=dev, dtype=torch.float32)
                f_wsum = torch.zeros((u_tot, d), device=dev, dtype=torch.float32)
                w_den = torch.zeros((u_tot, 1), device=dev, dtype=torch.float32)
                for f0 in range(0, f_slots, f_chunk):
                    f1 = min(f_slots, f0 + f_chunk)
                    co_c = F.one_hot(batch.frag_cuts[f0:f1].long().clamp(0, 3), 4).to(pooled.dtype)
                    ce_c = co_c @ self.cuts_emb.weight.to(pooled.dtype)
                    fi_c = torch.cat(
                        (
                            pooled[f0:f1],
                            cut_sum[f0:f1].to(pooled.dtype) + ce_c,
                            batch.frag_cut_feat[f0:f1].to(pooled.dtype),
                        ),
                        dim=-1,
                    )
                    vf_c = valid_f[f0:f1]
                    hf_c = self.frag_proj(fi_c).masked_fill(~vf_c.unsqueeze(-1), 0.0)
                    ef_raw_c = self.frag_ce_logit(hf_c)
                    with torch.amp.autocast(dev.type, enabled=False):
                        ef_c = LOGIT_CAP * torch.tanh(ef_raw_c.float() / LOGIT_CAP)
                        idx_c = safe_ff[f0:f1]
                        idx_m = idx_c.masked_fill(~vf_c, u_tot)
                        e_exp_c = torch.where(vf_c.unsqueeze(-1), torch.exp((ef_c - e_max_safe[idx_c]).clamp(-30.0, 0.0)), 0.0)
                        e_exp_sum = e_exp_sum + segment_pool(e_exp_c, idx_m, u_tot)
                        sf_c = ef_c.mean(dim=-1)
                        wf_c = torch.where(vf_c, torch.exp((sf_c - sal_max_safe[idx_c]).clamp(-20.0, 0.0)), 0.0)
                        f_wsum = f_wsum + segment_pool(hf_c.float() * wf_c.unsqueeze(-1), idx_m, u_tot)
                        w_den = w_den + segment_pool(wf_c.unsqueeze(-1), idx_m, u_tot)
                with torch.amp.autocast(dev.type, enabled=False):
                    has_u = e_exp_sum > 0.0
                    formula_lse_g = torch.where(
                        has_u, e_max_safe + torch.log(e_exp_sum.clamp_min(1e-30)), torch.zeros_like(e_max_safe)
                    )
                    f_dom = f_wsum / w_den.clamp_min(1e-8)
                    f_cnt = torch.bincount(
                        safe_ff.masked_fill(~valid_f, u_tot), minlength=u_tot + 1
                    )[:u_tot].float().clamp_min(1.0).unsqueeze(-1)
                    fc = batch.formula_counts.float()
                    fm = batch.formula_mass.float().clamp_min(0.0)
                    comp_in = torch.cat(
                        (
                            fc / 10.0,
                            torch.log1p(fc),
                            torch.log1p(fm).unsqueeze(-1) / 7.0,
                            torch.log1p(f_cnt) / 3.0,
                            formula_lse_g / float(LOGIT_CAP),
                        ),
                        dim=-1,
                    )
            else:
                cuts_oh = F.one_hot(batch.frag_cuts.long().clamp(0, 3), 4).to(pooled.dtype)
                cuts_e = cuts_oh @ self.cuts_emb.weight.to(pooled.dtype)
                frag_in = torch.cat((pooled, cut_sum.to(pooled.dtype) + cuts_e, batch.frag_cut_feat.to(pooled.dtype)), dim=-1)
                h_frag = self.frag_proj(frag_in).masked_fill(~valid_f.unsqueeze(-1), 0.0)
                ef_raw = self.frag_ce_logit(h_frag)
                with torch.amp.autocast(dev.type, enabled=False):
                    ef = LOGIT_CAP * torch.tanh(ef_raw.float() / LOGIT_CAP)
                    ef_m = ef.masked_fill(~valid_f.unsqueeze(-1), -torch.inf)
                    idx_m = safe_ff.masked_fill(~valid_f, u_tot)
                    raw_lse_g = segment_lse_2d(ef_m, idx_m, u_tot + 1, presorted=False, all_finite=False)[:u_tot]
                    formula_lse_g = torch.where(torch.isfinite(raw_lse_g), raw_lse_g, torch.zeros_like(raw_lse_g))

                    # Dominant-pathway attention pooling (labile 1-bond cleavage dominates over hard 3-bond cuts!)
                    sal = ef.mean(dim=-1).masked_fill(~valid_f, -torch.inf)
                    sal_max = segment_amax(sal, safe_ff, u_tot)
                    sal_shift = (sal - safe_gather(sal_max.unsqueeze(-1), safe_ff).squeeze(-1)).clamp(-20.0, 0.0)
                    wf = torch.where(valid_f, torch.exp(sal_shift), torch.zeros_like(sal))
                    f_wsum = segment_pool(h_frag.float() * wf.unsqueeze(-1), idx_m, u_tot)
                    w_den = segment_pool(wf.unsqueeze(-1), idx_m, u_tot).clamp_min(1e-8)
                    f_dom = f_wsum / w_den

                    f_cnt = torch.bincount(
                        idx_m, minlength=u_tot + 1
                    )[:u_tot].float().clamp_min(1.0).unsqueeze(-1)
                    fc = batch.formula_counts.float()
                    fm = batch.formula_mass.float().clamp_min(0.0)
                    comp_in = torch.cat(
                        (
                            fc / 10.0,
                            torch.log1p(fc),
                            torch.log1p(fm).unsqueeze(-1) / 7.0,
                            torch.log1p(f_cnt) / 3.0,
                            formula_lse_g / float(LOGIT_CAP),
                        ),
                        dim=-1,
                    )

            h_u0 = self.formula_norm(f_dom.to(h_a.dtype) + self.formula_comp(comp_in.to(h_a.dtype)))
            with torch.amp.autocast(dev.type, enabled=False):
                u_f = h_u0.float()
                u_sum = segment_pool(u_f, f_mol, m, presorted=True)
                u_cnt = (batch.formula_off[1:] - batch.formula_off[:-1]).float().clamp_min(1.0).unsqueeze(-1)
                u_mean_m = (u_sum / u_cnt).to(h_u0.dtype)
                u_max_m = segment_amax(u_f, f_mol, m).to(h_u0.dtype)
            h_f_out = h_u0 + self.formula_ctx(
                torch.cat(
                    (
                        h_u0,
                        safe_gather(u_mean_m, f_mol, presorted=True),
                        safe_gather(u_max_m, f_mol, presorted=True),
                        safe_gather(h_m, f_mol, presorted=True),
                    ),
                    dim=-1,
                )
            )
            return h_f_out, formula_lse_g

        if torch.is_grad_enabled() and f_slots > 0:
            h_formula, formula_lse_g = rematerialize(_frag_to_formula, h_atom, h_mol, cut_db, use_reentrant=False)
        else:
            h_formula, formula_lse_g = _frag_to_formula(h_atom, h_mol, cut_db)

        # Per-atom expected fragment mass coordinate (pure FP32, strictly zero FP16 overflow!)
        with torch.amp.autocast(dev.type, enabled=False):
            el_idx = batch.atom_feat[..., 0].long().clamp(0, N_ELEMENTS - 1)
            el_mass = torch.tensor(ELEMENT_MASSES, device=dev, dtype=torch.float32)
            atom_self_mass = el_mass[el_idx].masked_fill(~atom_mask, 0.0)
            spd = batch.pair_code.long() // N_BOND_CODES
            near2 = ((spd <= 2) & live_pairs).float()
            atom_mz_coord = (near2 @ atom_self_mass.unsqueeze(-1)).squeeze(-1).masked_fill(~atom_mask, 0.0)

        return h_atom, h_mol, h_formula, formula_lse_g, atom_mz_coord, g_struct


class SharedPeakTrunk(nn.Module):
    """4-block width-192 ragged multi-scan peak transformer with neutral-loss MassRoPE."""

    def __init__(self, cfg: UnifiedReaderConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.adduct_emb = nn.Embedding(cfg.n_adducts, d)
        self.domain_emb = nn.Embedding(cfg.n_domains, d)
        self.scan_meta_mlp = nn.Sequential(
            nn.Linear(7 + 5 + N_BREAKDOWN, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        peak_in_dim = N_PEAK_FEATURES + 4 * cfg.fourier_freqs + 3
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.scan_rel_bias = nn.Embedding(4, cfg.n_heads)
        self.rope = MassRoPE(cfg.n_heads, d // cfg.n_heads)
        self.register_buffer(
            "loss_heads",
            (torch.arange(cfg.n_heads)[None, :, None, None] % 2 == 1),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            PairBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.peak_layers)
        )
        self.norm = RMSNorm(d)
        self.bag_gate = nn.Linear(d, 1)

    def forward(
        self,
        batch: UnifiedBatch,
        *,
        domain_ids: torch.Tensor,
        ce_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, p_bag = batch.bag_peak_valid.shape
        u_scans = batch.scan_pmz.shape[0]
        dev = batch.bag_peak_valid.device

        ce_feats, _ = _sanitized_ce_features(ce_tensor)
        pmz = batch.scan_pmz.float().clamp_min(1.0)
        chg = batch.scan_charge.float()
        has_carrier = torch.isfinite(batch.scan_carrier_mass).float()
        cmass = torch.where(
            torch.isfinite(batch.scan_carrier_mass),
            batch.scan_carrier_mass.float() / 100.0,
            0.0,
        )
        scan_scalars = torch.stack(
            (
                chg / 2.0,
                pmz / 500.0,
                torch.log(pmz.clamp_min(50.0) / 300.0),
                has_carrier,
                cmass,
            ),
            dim=-1,
        )
        s_meta = (
            self.scan_meta_mlp(torch.cat((ce_feats, scan_scalars, batch.scan_breakdown.float()), dim=-1))
            + self.adduct_emb(batch.scan_adduct_id.long().clamp(0, self.cfg.n_adducts - 1))
            + self.domain_emb(domain_ids.long().clamp(0, self.cfg.n_domains - 1))
        )
        s_meta = s_meta.masked_fill(~batch.scan_valid.unsqueeze(-1), 0.0)

        p_valid = batch.bag_peak_valid
        p_scan = batch.bag_peak_scan.long().clamp(0, max(0, u_scans - 1))
        p_mz = batch.bag_peak_mz.float().masked_fill(~p_valid, 0.0)
        p_pmz = batch.scan_pmz[p_scan].float().clamp_min(1.0)
        p_nl = (p_pmz - p_mz).clamp_min(0.0).masked_fill(~p_valid, 0.0)
        p_defect = (p_mz - p_mz.round()).masked_fill(~p_valid, 0.0)
        p_w = batch.bag_peak_w.float().masked_fill(~p_valid, 0.0)
        p_feat = batch.bag_peak_feat.float().masked_fill(~p_valid.unsqueeze(-1), 0.0)

        raw_peak = torch.cat(
            (
                p_feat,
                _fourier_encode(p_mz, self.cfg.fourier_freqs),
                _fourier_encode(p_nl, self.cfg.fourier_freqs),
                p_defect.unsqueeze(-1),
                p_w.unsqueeze(-1),
                (p_mz / p_pmz).masked_fill(~p_valid, 0.0).unsqueeze(-1),
            ),
            dim=-1,
        )
        s_meta_p = safe_gather(s_meta, p_scan.reshape(-1)).view(b, p_bag, -1)
        x = self.peak_in(raw_peak) + s_meta_p
        x = x.masked_fill(~p_valid.unsqueeze(-1), 0.0)

        any_peak = p_valid.any(dim=-1, keepdim=True)
        safe_mask = p_valid | (~any_peak & (torch.arange(p_bag, device=dev)[None, :] == 0))
        lscan = batch.bag_peak_local_scan.long()
        p_chg = batch.scan_charge[p_scan]
        same_scan = lscan[:, :, None] == lscan[:, None, :]
        same_pol = p_chg[:, :, None] == p_chg[:, None, :]
        live_pair = p_valid[:, :, None] & p_valid[:, None, :]
        rel_code = torch.where(
            ~live_pair,
            3,
            torch.where(same_scan, 0, torch.where(same_pol, 1, 2)),
        )
        bias = self.scan_rel_bias(rel_code).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~safe_mask[:, None, None, :], -1e4)

        mz_cos, mz_sin = self.rope.angles(p_mz)
        nl_cos, nl_sin = self.rope.angles(p_nl)
        cos = torch.where(self.loss_heads, nl_cos, mz_cos)
        sin = torch.where(self.loss_heads, nl_sin, mz_sin)

        for blk in self.blocks:
            x = blk(x, bias, (self.rope, cos, sin))
            x = x.masked_fill(~p_valid.unsqueeze(-1), 0.0)

        h_peak_bag = self.norm(x).masked_fill(~p_valid.unsqueeze(-1), 0.0)

        with torch.amp.autocast(dev.type, enabled=False):
            flat_h = h_peak_bag.float().reshape(b * p_bag, -1)
            flat_w = p_w.reshape(b * p_bag)
            flat_s = p_scan.reshape(b * p_bag).masked_fill(~p_valid.reshape(b * p_bag), u_scans)
            s_sum = segment_pool(flat_h * flat_w.unsqueeze(-1), flat_s, u_scans)
            s_den = segment_pool(flat_w.unsqueeze(-1), flat_s, u_scans).clamp_min(1e-6)
            h_scan = (s_sum / s_den).masked_fill(~batch.scan_valid.unsqueeze(-1), 0.0)

            bag_idx = batch.scan_bag.long().masked_fill(~batch.scan_valid, b)
            s_gate = self.bag_gate(h_scan.to(self.bag_gate.weight.dtype)).squeeze(-1).float()
            s_gate = s_gate.clamp(-8.0, 8.0).exp().masked_fill(~batch.scan_valid, 0.0)
            b_sum = segment_pool(h_scan * s_gate.unsqueeze(-1), bag_idx, b)
            b_den = segment_pool(s_gate.unsqueeze(-1), bag_idx, b).clamp_min(1e-6)
            h_bag = b_sum / b_den

        return (
            h_peak_bag,
            h_scan.to(h_peak_bag.dtype),
            h_bag.to(h_peak_bag.dtype),
            s_meta.to(h_peak_bag.dtype),
            ce_feats,
        )


class ScanPhysicsPrior(nn.Module):
    """Strictly candidate-invariant CE prior, low-DOF per-domain observation head, and shared background."""

    def __init__(self, cfg: UnifiedReaderConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.ce_prior = nn.Sequential(
            nn.Linear(d + N_BREAKDOWN + 7, d),
            nn.SiLU(),
            nn.Linear(d, cfg.n_ce_grid),
        )
        self.bag_effect = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.scan_effect = nn.Sequential(
            nn.Linear(3 * d, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Shared scan-level background channel (strictly candidate-invariant!)
        self.bg_head = nn.Sequential(
            nn.Linear(2 * d + N_PEAK_FEATURES, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        nn.init.zeros_(self.bg_head[-1].weight)
        init_raw = NOISE_GATE_BOUND * math.atanh(PEAK_NOISE_INIT / NOISE_GATE_BOUND)
        nn.init.constant_(self.bg_head[-1].bias, init_raw)

        # Low-DOF per-domain physical calibration parameters (exact Forward-v5 parametrization)
        nd = cfg.n_domains
        self.offset_ppm = nn.Parameter(torch.zeros(nd, 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((nd,), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.full((nd,), math.log(5e-4)))
        self.trans_w = nn.Parameter(torch.zeros(nd, 4))
        self.floor_shift = nn.Parameter(torch.zeros(nd))
        self.log_detect_slope = nn.Parameter(torch.full((nd,), math.log(cfg.det_slope)))
        self.iso_log_t1 = nn.Parameter(torch.full((nd,), -0.5))
        self.iso_log_t2 = nn.Parameter(torch.full((nd,), -1.2))

    def forward(
        self,
        batch: UnifiedBatch,
        h_peak_bag: torch.Tensor,
        h_scan: torch.Tensor,
        h_bag: torch.Tensor,
        s_meta: torch.Tensor,
        ce_feats: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, p_bag, d = h_peak_bag.shape
        u_scans = h_scan.shape[0]
        dom = domain_ids.long().clamp(0, self.cfg.n_domains - 1)

        with torch.amp.autocast(h_scan.device.type, enabled=False):
            ce_in = torch.cat((h_scan.float(), batch.scan_breakdown.float(), ce_feats.float()), dim=-1)
            pi_ce_logits = self.ce_prior(ce_in.to(self.ce_prior[0].weight.dtype)).float()
            log_pi_ce = F.log_softmax(pi_ce_logits, dim=-1)
            pi_ce = log_pi_ce.exp()

        bag_eff = self.bag_effect(h_bag)
        scan_eff = self.scan_effect(torch.cat((h_scan, s_meta, bag_eff[batch.scan_bag.long()]), dim=-1))
        scan_eff = scan_eff.masked_fill(~batch.scan_valid.unsqueeze(-1), 0.0)

        p_scan = batch.bag_peak_scan.long().clamp(0, max(0, u_scans - 1))
        h_scan_p = safe_gather(h_scan, p_scan.reshape(-1)).view(b, p_bag, d)
        bg_in = torch.cat((h_peak_bag, h_scan_p, batch.bag_peak_feat.to(h_peak_bag.dtype)), dim=-1)
        bg_raw = self.bg_head(bg_in).squeeze(-1).float()
        t_bg_bag = NOISE_GATE_BOUND * torch.tanh(bg_raw / NOISE_GATE_BOUND)
        t_bg_bag = t_bg_bag.masked_fill(~batch.bag_peak_valid, 0.0)

        # Scan-level detection floor anchored to observed intensity floor (breakdown col 8)
        obs_floor = batch.scan_breakdown[:, 8].float().clamp(-10.0, -1.0)
        shift_d = 1.5 * torch.tanh(self.floor_shift[dom].float() / 1.5)
        det_floor = (obs_floor + shift_d).clamp(-11.0, -1.0)
        # Keep detection floor physically sharp (prevents runaway to det_slope=4.5 flattening censoring!)
        det_slope = torch.exp(self.log_detect_slope[dom].float().clamp(-1.5, 0.5))

        return {
            "pi_ce_logits": pi_ce_logits,
            "log_pi_ce": log_pi_ce,
            "pi_ce": pi_ce,
            "bag_eff": bag_eff,
            "scan_eff": scan_eff,
            "t_bg_bag": t_bg_bag,
            "trans_w": self.trans_w[dom].float(),
            "det_floor": det_floor,
            "det_slope": det_slope,
            "offset_ppm": self.offset_ppm.float().clamp(-25.0, 25.0),
            "log_sigma_ppm": self.log_sigma_ppm.float().clamp(math.log(0.25), math.log(40.0)),
            "log_sigma_abs": self.log_sigma_abs.float().clamp(math.log(5e-5), math.log(0.01)),
            "iso_log_t1": self.iso_log_t1[dom].float().clamp(-6.0, 0.5),
            "iso_log_t2": self.iso_log_t2[dom].float().clamp(-8.0, 0.5),
        }


class DomainBlindChemEmission(nn.Module):
    """Domain-blind adduct/charge/carrier-conditioned nonlinear CE-grid emission head.

    Evaluated ONCE per unique `(mol, chem_group)` (typically ~1.05x `U_tot`, 3x–12x faster than
    per-scan emission) with full nonlinear FiLM conditioning over `(adduct_id, charge, mol_mass,
    has_carrier)` and dedicated per-energy FiLM slices across `G=5` regimes.
    """

    def __init__(self, cfg: UnifiedReaderConfig):
        super().__init__()
        d = cfg.d_model
        g = cfg.n_ce_grid
        self.cfg = cfg
        self.adduct_emb = nn.Embedding(cfg.n_adducts, d)
        self.mode_emb = nn.Embedding(2, d)
        self.carrier_emb = nn.Embedding(2, d)
        self.mass_mlp = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.cond_out = nn.Sequential(RMSNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2 * d))
        nn.init.zeros_(self.cond_out[-1].weight)
        nn.init.zeros_(self.cond_out[-1].bias)

        self.pre_norm = RMSNorm(d)
        self.hidden_lin = nn.Linear(d, d)
        self.hidden_norm = RMSNorm(d)
        # Per-energy nonlinear FiLM parameters (G, d)
        self.ce_gamma = nn.Parameter(torch.zeros(g, d))
        self.ce_beta = nn.Parameter(torch.zeros(g, d))
        self.item_out = nn.Linear(d, ITEMS)

    def forward(
        self,
        h_formula: torch.Tensor,     # (U_tot, d)
        formula_lse_g: torch.Tensor, # (U_tot, G) float32 exact multi-pathway logsumexp baseline!
        u_src: torch.Tensor,         # (U_chem,) int64 into [0, U_tot)
        c_src: torch.Tensor,         # (U_chem,) int64 into [0, C_chem) (presorted!)
        chem_adduct: torch.Tensor,   # (C_chem,) int64
        chem_mode: torch.Tensor,     # (C_chem,) int64 (0=neg, 1=pos)
        chem_carrier: torch.Tensor,  # (C_chem,) int64 (0=proton, 1=carrier)
        chem_mass: torch.Tensor,     # (C_chem,) float32
    ) -> torch.Tensor:
        """Return raw capped logits `(U_chem, G, ITEMS)` in float32."""
        m_f = chem_mass.float().clamp_min(50.0)
        m_feat = torch.stack((m_f / 1000.0, torch.log(m_f / 300.0)), dim=-1)
        cond = (
            self.adduct_emb(chem_adduct.long().clamp(0, self.cfg.n_adducts - 1))
            + self.mode_emb(chem_mode.long().clamp(0, 1))
            + self.carrier_emb(chem_carrier.long().clamp(0, 1))
            + self.mass_mlp(m_feat.to(self.adduct_emb.weight.dtype))
        )
        gamma_c, beta_c = self.cond_out(cond).chunk(2, dim=-1)  # (C_chem, d)
        scale_c = 1.0 + torch.tanh(gamma_c)

        h_u = safe_gather(self.pre_norm(h_formula), u_src)
        h_mod = h_u * safe_gather(scale_c, c_src, presorted=True) + safe_gather(beta_c, c_src, presorted=True)
        h_mid = F.silu(self.hidden_norm(self.hidden_lin(h_mod)))  # (U_chem, d)

        ce_sc = (1.0 + torch.tanh(self.ce_gamma)).to(h_mid.dtype)
        ce_bi = self.ce_beta.to(h_mid.dtype)
        h_g = F.silu(h_mid[:, None, :] * ce_sc[None, :, :] + ce_bi[None, :, :])  # (U_chem, G, d)
        raw = self.item_out(h_g)
        with torch.amp.autocast(h_formula.device.type, enabled=False):
            path_lse = safe_gather(formula_lse_g.float(), u_src).unsqueeze(-1)  # (U_chem, G, 1)
            return LOGIT_CAP * torch.tanh((raw.float() + path_lse) / LOGIT_CAP)


class SparsePeakIonAtomBlock(nn.Module):
    """Zero-sync sparse peak-to-ion attention block over exact matched edges.

    Computes `kv_proj(h_formula)` ONCE per unique neutral formula `U_tot` (ZERO `torch.unique`
    and ZERO `torch.nonzero` syncs!) and performs deterministic zero-atomic presorted pooling
    onto peaks followed by per-instance scan-level context mixing.
    """

    def __init__(self, d: int, n_heads: int, edge_dim: int = 8, ffn_mult: int = 3):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.edge_dim = edge_dim
        self.peak_norm = RMSNorm(d)
        self.ion_norm = RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2 * d, bias=False)
        self.edge_k = nn.Parameter(torch.randn(n_heads, self.head_dim, edge_dim) * (1.0 / math.sqrt(self.head_dim)))
        self.edge_v = nn.Parameter(torch.randn(n_heads, self.head_dim, edge_dim) * (1.0 / math.sqrt(edge_dim)))
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.ctx_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.ctx_proj.weight)
        self.ffn = Relu2FFN(d, ffn_mult)

    def project_formula_kv(self, h_formula: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_u = h_formula.shape[0]
        k_u, v_u = self.kv_proj(self.ion_norm(h_formula)).chunk(2, dim=-1)
        k_u = F.rms_norm(k_u.view(n_u, self.n_heads, self.head_dim), (self.head_dim,), eps=1e-6)
        v_u = v_u.view(n_u, self.n_heads, self.head_dim)
        return k_u, v_u

    def forward(
        self,
        z_peak: torch.Tensor,          # (Q_real, d)
        h_peak_ctx: torch.Tensor,      # (Q_real, d)
        k_formula: torch.Tensor,       # (U_tot, H, hd)
        v_formula: torch.Tensor,       # (U_tot, H, hd)
        ep_v: torch.Tensor,            # (E_v,) int64 presorted in [0, Q_real)
        eu_v: torch.Tensor,            # (E_v,) int64 in [0, U_tot)
        edge_attr: torch.Tensor,       # (E_v, edge_dim) float32
        peak_spec: torch.Tensor,       # (Q_real,) int64 in [0, N_inst) presorted!
        peak_w: torch.Tensor,          # (Q_real,) float32
        n_inst: int,
        has_edge_peak: torch.Tensor,   # (Q_real,) bool
    ) -> torch.Tensor:
        q_real = z_peak.shape[0]
        if ep_v.numel() == 0 or q_real == 0:
            return z_peak

        h_n, hd = self.n_heads, self.head_dim
        q_in = self.peak_norm(z_peak + h_peak_ctx)
        q_h = F.rms_norm(self.q_proj(q_in).view(q_real, h_n, hd), (hd,), eps=1e-6)
        eq = torch.einsum("qhd,hde->qhe", q_h, self.edge_k.to(q_h.dtype))

        # Bounded-VRAM peak-slice chunking during eval when a heavy-NP bag exceeds 512k matched edges!
        if (not torch.is_grad_enabled()) and ep_v.numel() > 524_288:
            agg = torch.zeros((q_real, self.d), device=z_peak.device, dtype=torch.float32)
            q_chunk = 32_768
            q_bounds = list(range(0, q_real, q_chunk)) + [q_real]
            e_bounds = torch.searchsorted(
                ep_v, torch.tensor(q_bounds, device=ep_v.device, dtype=ep_v.dtype), side="left"
            ).tolist()
            for ci in range(len(q_bounds) - 1):
                q0, q1 = q_bounds[ci], q_bounds[ci + 1]
                e0, e1 = e_bounds[ci], e_bounds[ci + 1]
                if e1 <= e0:
                    continue
                ep_c = ep_v[e0:e1] - q0
                eu_c = eu_v[e0:e1]
                ea_c = edge_attr[e0:e1]
                nq = q1 - q0
                q_e = safe_gather(q_h[q0:q1], ep_c, presorted=True)
                k_e = safe_gather(k_formula, eu_c)
                eq_e = safe_gather(eq[q0:q1], ep_c, presorted=True)
                node_dot = (q_e * k_e).sum(dim=-1, dtype=torch.float32)
                edge_dot = (eq_e * ea_c.to(q_h.dtype).unsqueeze(1)).sum(dim=-1, dtype=torch.float32)
                with torch.amp.autocast(z_peak.device.type, enabled=False):
                    logits = (node_dot + edge_dot) / math.sqrt(hd)
                    top = segment_amax(logits.detach(), ep_c, nq)
                    w_un = torch.exp((logits - safe_gather(top, ep_c, presorted=True)).clamp(-30.0, 0.0))
                    den = segment_pool(w_un, ep_c, nq, presorted=True).clamp_min(1e-12)
                    att = (w_un / safe_gather(den, ep_c, presorted=True)).unsqueeze(-1)
                    v_e = safe_gather(v_formula, eu_c)
                    agg_v = segment_pool(
                        (v_e * att.to(v_e.dtype)).float().reshape(-1, h_n * hd), ep_c, nq, presorted=True
                    ).view(nq, h_n, hd)
                    agg_e = segment_pool(
                        (ea_c.float().unsqueeze(1) * att).reshape(-1, h_n * self.edge_dim), ep_c, nq, presorted=True
                    ).view(nq, h_n, self.edge_dim)
                    agg[q0:q1] = (agg_v + torch.einsum("qhe,hde->qhd", agg_e, self.edge_v.float())).reshape(nq, self.d)
        else:
            q_e = safe_gather(q_h, ep_v, presorted=True)
            k_e = safe_gather(k_formula, eu_v)
            eq_e = safe_gather(eq, ep_v, presorted=True)
            ea_q = edge_attr.to(q_h.dtype)
            node_dot = (q_e * k_e).sum(dim=-1, dtype=torch.float32)
            edge_dot = (eq_e * ea_q.unsqueeze(1)).sum(dim=-1, dtype=torch.float32)

            with torch.amp.autocast(z_peak.device.type, enabled=False):
                logits = (node_dot + edge_dot) / math.sqrt(hd)  # (E_v, H)
                top = segment_amax(logits.detach(), ep_v, q_real)  # (Q_real, H), zero atomics!
                w_un = torch.exp((logits - safe_gather(top, ep_v, presorted=True)).clamp(-30.0, 0.0))
                den = segment_pool(w_un, ep_v, q_real, presorted=True).clamp_min(1e-12)
                att = (w_un / safe_gather(den, ep_v, presorted=True)).unsqueeze(-1)  # (E_v, H, 1)

                v_e = safe_gather(v_formula, eu_v)
                agg_v = segment_pool(
                    (v_e * att.to(v_e.dtype)).float().reshape(-1, h_n * hd), ep_v, q_real, presorted=True
                ).view(q_real, h_n, hd)
                agg_e = segment_pool(
                    (edge_attr.float().unsqueeze(1) * att).reshape(-1, h_n * self.edge_dim), ep_v, q_real, presorted=True
                ).view(q_real, h_n, self.edge_dim)
                agg = (agg_v + torch.einsum("qhe,hde->qhd", agg_e, self.edge_v.float())).reshape(q_real, self.d)

        # Mask unmatched peaks strictly to zero before residual + per-instance context broadcast
        z_upd = (z_peak + self.out(agg.to(z_peak.dtype))).masked_fill(~has_edge_peak.unsqueeze(-1), 0.0)
        with torch.amp.autocast(z_peak.device.type, enabled=False):
            inst_ctx = segment_pool(z_upd.float() * peak_w.float().unsqueeze(-1), peak_spec, n_inst, presorted=True)
            p_ctx = safe_gather(inst_ctx.to(z_peak.dtype), peak_spec, presorted=True)
        z_next = z_upd + self.ctx_proj(p_ctx).masked_fill(~has_edge_peak.unsqueeze(-1), 0.0)
        z_next = (z_next + self.ffn(z_next)).masked_fill(~has_edge_peak.unsqueeze(-1), 0.0)
        return z_next


class BidirectionalSpecMolCrossAttention(nn.Module):
    """Chunked FlashAttention all-peak <-> all-atom cross-reader (reads ALL peaks, incl. unmatched rearrangements!)."""

    def __init__(self, d: int, pair_dim: int = 64, d_cross: int = 128, n_heads: int = 4):
        super().__init__()
        assert d_cross % n_heads == 0
        self.d = d
        self.pair_dim = pair_dim
        self.d_cross = d_cross
        self.n_heads = n_heads
        self.head_dim = d_cross // n_heads

        self.p_norm = RMSNorm(d)
        self.a_norm = RMSNorm(d)
        self.p_qkv = nn.Linear(d, 3 * d_cross, bias=False)
        self.a_qkv = nn.Linear(d, 3 * d_cross, bias=False)
        self.out_cross = nn.Sequential(
            nn.Linear(2 * d_cross, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Strictly spectrum-valued atom-to-peak descriptor for AntisymmetricFinalistComparator
        self.a2p_pair = nn.Linear(d_cross, pair_dim, bias=False)
        self.register_buffer(
            "mz_freqs",
            torch.logspace(-2.7, -0.6, self.head_dim // 2, dtype=torch.float32),
            persistent=False,
        )

    def _apply_rope(self, x: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
        phase = coord.float().unsqueeze(1).unsqueeze(-1) * self.mz_freqs
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        l_x, r_x = x.chunk(2, dim=-1)
        return torch.cat((l_x * cos - r_x * sin, r_x * cos + l_x * sin), dim=-1)

    def forward(
        self,
        h_peak_bag: torch.Tensor,     # (B, P, d)
        bag_peak_valid: torch.Tensor, # (B, P) bool
        bag_peak_w: torch.Tensor,     # (B, P) float32
        bag_peak_nl: torch.Tensor,    # (B, P) float32 neutral loss coordinate
        h_atom: torch.Tensor,         # (M, A, d)
        atom_mask: torch.Tensor,      # (M, A) bool
        atom_mz_coord: torch.Tensor,  # (M, A) float32
        cand_mol: torch.Tensor,       # (B, K) int64
        cand_valid: torch.Tensor,     # (B, K) bool
        src_bag: torch.Tensor,        # (B,) int64 (supports swap_bag_perm!)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k = cand_valid.shape
        p_len = h_peak_bag.shape[1]
        m, a_len, _ = h_atom.shape
        h_n, hd = self.n_heads, self.head_dim
        dev = h_atom.device

        p_q, p_k, p_v = self.p_qkv(self.p_norm(h_peak_bag)).chunk(3, dim=-1)
        p_q = F.rms_norm(p_q.view(b, p_len, h_n, hd).transpose(1, 2), (hd,), eps=1e-6)
        p_k = F.rms_norm(p_k.view(b, p_len, h_n, hd).transpose(1, 2), (hd,), eps=1e-6)
        p_v = p_v.view(b, p_len, h_n, hd).transpose(1, 2)
        pv_m = bag_peak_valid.float()[:, None, :, None]
        p_v = p_v * pv_m.to(p_v.dtype)
        pv_mean = (p_v.float().sum(dim=2, keepdim=True) / pv_m.sum(dim=2, keepdim=True).clamp_min(1.0)).to(p_v.dtype)
        p_v = (p_v - pv_mean) * pv_m.to(p_v.dtype)
        p_q = self._apply_rope(p_q, bag_peak_nl)
        p_k = self._apply_rope(p_k, bag_peak_nl)

        a_q, a_k, a_v = self.a_qkv(self.a_norm(h_atom)).chunk(3, dim=-1)
        a_q = F.rms_norm(a_q.view(m, a_len, h_n, hd).transpose(1, 2), (hd,), eps=1e-6)
        a_k = F.rms_norm(a_k.view(m, a_len, h_n, hd).transpose(1, 2), (hd,), eps=1e-6)
        a_v = a_v.view(m, a_len, h_n, hd).transpose(1, 2)
        av_m = atom_mask.float()[:, None, :, None]
        a_v = a_v * av_m.to(a_v.dtype)
        av_mean = (a_v.float().sum(dim=2, keepdim=True) / av_m.sum(dim=2, keepdim=True).clamp_min(1.0)).to(a_v.dtype)
        a_v = (a_v - av_mean) * av_m.to(a_v.dtype)
        a_q = self._apply_rope(a_q, -atom_mz_coord)
        a_k = self._apply_rope(a_k, -atom_mz_coord)

        sp_q = p_q[src_bag]
        sp_k = p_k[src_bag]
        sp_v = p_v[src_bag]
        sp_val = bag_peak_valid[src_bag]
        sp_any = sp_val.any(dim=-1, keepdim=True)
        sp_safe = sp_val | (~sp_any & (torch.arange(p_len, device=dev)[None, :] == 0))
        sp_w = bag_peak_w[src_bag].float().masked_fill(~sp_val, 0.0)
        sp_w = sp_w / sp_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        am_any = atom_mask.any(dim=-1, keepdim=True)
        am_safe = atom_mask | (~am_any & (torch.arange(a_len, device=dev)[None, :] == 0))

        flat_b = torch.arange(b, device=dev, dtype=torch.int64)[:, None].expand(b, k).reshape(-1)
        flat_m = cand_mol.reshape(-1).long()
        flat_v = cand_valid.reshape(-1)
        n_bk = b * k
        bk_chunk = 256

        def _cross_chunk(
            pq_s: torch.Tensor,
            pk_s: torch.Tensor,
            pv_s: torch.Tensor,
            aq_s: torch.Tensor,
            ak_s: torch.Tensor,
            av_s: torch.Tensor,
            c0: int,
            c1: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bi_c = flat_b[c0:c1]
            mi_c = flat_m[c0:c1]
            vc_c = flat_v[c0:c1]
            q_pc = pq_s[bi_c]
            k_pc = pk_s[bi_c]
            v_pc = pv_s[bi_c]
            q_ac = aq_s[mi_c]
            k_ac = ak_s[mi_c]
            v_ac = av_s[mi_c]
            p_m_c = sp_safe[bi_c]
            a_m_c = am_safe[mi_c]
            a_raw_c = atom_mask[mi_c]
            p_has_c = sp_any[bi_c].squeeze(-1)

            a2p = F.scaled_dot_product_attention(q_ac, k_pc, v_pc, attn_mask=p_m_c[:, None, None, :])
            a2p = a2p.transpose(1, 2).reshape(-1, a_len, self.d_cross)
            a_den = a_raw_c.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            z_a2p = ((a2p.float() * a_raw_c.float().unsqueeze(-1)).sum(dim=1) / a_den).to(a2p.dtype)
            z_a2p = z_a2p.masked_fill(~(vc_c & p_has_c).unsqueeze(-1), 0.0)

            p2a = F.scaled_dot_product_attention(q_pc, k_ac, v_ac, attn_mask=a_m_c[:, None, None, :])
            p2a = p2a.transpose(1, 2).reshape(-1, p_len, self.d_cross)
            z_p2a = (p2a.float() * sp_w[bi_c].unsqueeze(-1)).sum(dim=1).to(p2a.dtype)
            z_p2a = z_p2a.masked_fill(~(vc_c & p_has_c).unsqueeze(-1), 0.0)

            return z_p2a, z_a2p

        p2a_chunks: list[torch.Tensor] = []
        a2p_chunks: list[torch.Tensor] = []
        for c0 in range(0, n_bk, bk_chunk):
            c1 = min(n_bk, c0 + bk_chunk)
            if torch.is_grad_enabled():
                zp, za = rematerialize(
                    _cross_chunk, sp_q, sp_k, sp_v, a_q, a_k, a_v, c0, c1, use_reentrant=False
                )
            else:
                zp, za = _cross_chunk(sp_q, sp_k, sp_v, a_q, a_k, a_v, c0, c1)
            p2a_chunks.append(zp)
            a2p_chunks.append(za)

        z_p2a_all = torch.cat(p2a_chunks, dim=0).view(b, k, self.d_cross)
        z_a2p_all = torch.cat(a2p_chunks, dim=0).view(b, k, self.d_cross)
        z_cross = self.out_cross(torch.cat((z_p2a_all, z_a2p_all), dim=-1)).masked_fill(~cand_valid.unsqueeze(-1), 0.0)
        a_spec_cross = self.a2p_pair(z_a2p_all).masked_fill(~cand_valid.unsqueeze(-1), 0.0)
        return z_cross, a_spec_cross


class AntisymmetricFinalistComparator(nn.Module):
    """Exact antisymmetric atom/bond-difference finalist comparator (`f(a, b) == -f(b, a)`).

    Operates over the top `K_fin` finalists per query bag using:
      - Peak-by-peak signed duels (`du_ll`, `du_win`, `du_decisive`, `du_lik`, `du_abs`),
      - Spectrum-attended atom representation differences (`a_spec_a - a_spec_b`),
      - Atom/bond graph structure differences (`g_struct_a - g_struct_b`, gated by observed support),
      - Candidate evidence differences & symmetric context (`v_a - v_b`, `0.5 * (v_a + v_b)`).
    Enforces exact algebraic antisymmetry `f(a, b) = 0.5 * (raw(a, b) - raw(b, a))` and
    `K`-invariant probability-weighted aggregation over competing finalists.
    """

    def __init__(self, d: int, pair_dim: int = 64, duel_scalar_dim: int = 6):
        super().__init__()
        self.pair_dim = pair_dim
        self.cand_proj = nn.Linear(d, pair_dim, bias=False)
        # Ordered-pair MLP: [v_a - v_b, 0.5*(v_a + v_b), a_spec_a - a_spec_b, g_a - g_b, duel_scalars]
        in_dim = 4 * pair_dim + duel_scalar_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(in_dim, 2 * pair_dim),
            RMSNorm(2 * pair_dim),
            nn.SiLU(),
            nn.Linear(2 * pair_dim, pair_dim),
            nn.SiLU(),
            nn.Linear(pair_dim, 1),
        )
        nn.init.zeros_(self.pair_mlp[-1].weight)
        nn.init.zeros_(self.pair_mlp[-1].bias)
        self.log_tau_comp = nn.Parameter(torch.tensor(math.log(2.0)))

    def pairwise_matrix(
        self,
        v_fin: torch.Tensor,          # (B, Kf, pd)
        a_spec_fin: torch.Tensor,     # (B, Kf, pd)
        g_fin: torch.Tensor,          # (B, Kf, pd)
        duel_scalars: torch.Tensor,   # (B, Kf, Kf, D_s) (exact antisymmetric + symmetric flags)
    ) -> torch.Tensor:
        """Compute exact antisymmetric pairwise preference matrix `F (B, Kf, Kf)` with `F[a,b] = -F[b,a]`."""
        b, kf, pd = v_fin.shape
        dv = v_fin[:, :, None, :] - v_fin[:, None, :, :]
        sv = 0.5 * (v_fin[:, :, None, :] + v_fin[:, None, :, :])
        da = a_spec_fin[:, :, None, :] - a_spec_fin[:, None, :, :]
        dg = g_fin[:, :, None, :] - g_fin[:, None, :, :]
        x_ab = torch.cat((dv, sv, da, dg, duel_scalars.to(v_fin.dtype)), dim=-1)
        raw = self.pair_mlp(x_ab).squeeze(-1).float()  # (B, Kf, Kf)
        # Exact mathematical antisymmetry: f(a, b) = 0.5 * (raw(a, b) - raw(b, a)) -> f(a, a) == 0
        # Unbounded (no artificial +-4 cap!) so decisive isomer differences are never choked.
        return 0.5 * (raw - raw.transpose(1, 2))

    def pairwise_vectors(
        self,
        v_a: torch.Tensor,            # (B, K, pd)
        v_b: torch.Tensor,            # (B, K, pd)
        a_spec_a: torch.Tensor,       # (B, K, pd)
        a_spec_b: torch.Tensor,       # (B, K, pd)
        g_a: torch.Tensor,            # (B, K, pd)
        g_b: torch.Tensor,            # (B, K, pd)
        duel_ab: torch.Tensor,        # (B, K, D_s) where first 5 cols are antisymmetric, last col is symmetric
    ) -> torch.Tensor:
        """Exact antisymmetric 1-vs-1 preference `f(a, b) == -f(b, a)` in `O(B * K)` for ALL keys."""
        dv = v_a - v_b
        sv = 0.5 * (v_a + v_b)
        da = a_spec_a - a_spec_b
        dg = g_a - g_b
        x_ab = torch.cat((dv, sv, da, dg, duel_ab.to(v_a.dtype)), dim=-1)
        duel_ba = torch.cat((-duel_ab[..., :-1], duel_ab[..., -1:]), dim=-1)
        x_ba = torch.cat((-dv, sv, -da, -dg, duel_ba.to(v_a.dtype)), dim=-1)
        raw_ab = self.pair_mlp(x_ab).squeeze(-1).float()
        raw_ba = self.pair_mlp(x_ba).squeeze(-1).float()
        return 0.5 * (raw_ab - raw_ba)

    def forward(
        self,
        c_tokens: torch.Tensor,        # (B, K, d)
        a_spec_cross: torch.Tensor,    # (B, K, pair_dim) strictly spectrum-valued Atom->Peak states!
        g_struct: torch.Tensor,        # (M, pair_dim)
        cand_mol: torch.Tensor,        # (B, K) int64
        cand_valid: torch.Tensor,      # (B, K) bool
        cand_formula_id: torch.Tensor, # (B, K) int64
        s_prelim: torch.Tensor,        # (B, K) float32 Head-B preliminary learned score (-inf where invalid)
        likelihood_score: torch.Tensor,  # (B, K) float32 (-inf where invalid)
        observed_support: torch.Tensor,  # (B, K) float32
        smooth_log_m: torch.Tensor,      # (B, K) float32
        ll_grid: torch.Tensor,           # (B, K, P_bag) float32
        resp_grid: torch.Tensor,         # (B, K, P_bag) float32
        w_norm: torch.Tensor,            # (B, K, P_bag) float32
        finalist_k: int,
    ) -> torch.Tensor:
        """Return `(B, K)` float32 antisymmetric preference delta across ALL valid keys."""
        b, k, _ = c_tokens.shape
        dev = c_tokens.device
        if k < 2:
            return torch.zeros((b, k), device=dev, dtype=torch.float32)

        safe_s = s_prelim.detach().float().masked_fill(~cand_valid, -1e9)
        safe_lik = likelihood_score.detach().float().masked_fill(~cand_valid, -1e9)
        supp_all = observed_support.detach().float()
        slm_all = smooth_log_m.detach().float()

        # 1. Per-candidate descriptors: strictly spectrum-valued a_spec_cross + support^2-gated g_struct!
        v_all = self.cand_proj(c_tokens)  # (B, K, pd)
        flat_mol_all = cand_mol.reshape(b * k).long()
        a_spec_all = a_spec_cross.to(v_all.dtype)
        g_gate = supp_all.square().to(v_all.dtype).unsqueeze(-1)
        g_all = safe_gather(g_struct, flat_mol_all).view(b, k, self.pair_dim) * g_gate

        # 2. Universal O(B * K) 1-vs-Best-Same-Formula-Rival comparison for EVERY key in the slate!
        with torch.amp.autocast(dev.type, enabled=False):
            eye_k = torch.eye(k, device=dev, dtype=torch.bool)[None, :, :]
            valid_pair_k = cand_valid[:, :, None] & cand_valid[:, None, :] & (~eye_k)
            same_f_k = (cand_formula_id[:, :, None] == cand_formula_id[:, None, :]) & (cand_formula_id[:, :, None] >= 0)
            # Prioritize same-formula rivals (+1e4 bonus), falling back to overall best rival
            rival_score = safe_s[:, None, :] + torch.where(same_f_k, 1e4, 0.0)
            rival_score = rival_score.masked_fill(~valid_pair_k, -1e9)
            best_r_idx = rival_score.argmax(dim=-1)  # (B, K)
            has_any_rival = valid_pair_k.any(dim=-1)  # (B, K)

            idx_pd = best_r_idx.unsqueeze(-1).expand(-1, -1, self.pair_dim)
            idx_p_all = best_r_idx.unsqueeze(-1).expand(-1, -1, ll_grid.shape[-1])
            w_bag = w_norm[:, 0, :]  # (B, P)
            ll_r = ll_grid.gather(1, idx_p_all)
            resp_r = resp_grid.gather(1, idx_p_all)
            diff_ll_1 = ll_grid - ll_r  # (B, K, P)
            du_ll_1 = (torch.tanh(diff_ll_1 / 2.0) * w_bag[:, None, :]).sum(dim=-1)
            du_win_1 = ((resp_grid * (1.0 - resp_r) - resp_r * (1.0 - resp_grid)) * w_bag[:, None, :]).sum(dim=-1)
            du_dec_1 = (
                (torch.sigmoid(2.0 * (diff_ll_1 - 0.5)) - torch.sigmoid(2.0 * (-diff_ll_1 - 0.5))) * w_bag[:, None, :]
            ).sum(dim=-1)
            du_lik_1 = ((safe_lik - safe_lik.gather(1, best_r_idx)) / 5.0).clamp(-4.0, 4.0)
            du_abs_1 = (slm_all - slm_all.gather(1, best_r_idx)).clamp(-4.0, 4.0)
            same_f_1 = (
                (cand_formula_id == cand_formula_id.gather(1, best_r_idx)) & (cand_formula_id >= 0)
            ).float()
            duel_1 = torch.stack((du_ll_1, du_win_1, du_dec_1, du_lik_1, du_abs_1, same_f_1), dim=-1)

        univ_delta = self.pairwise_vectors(
            v_all,
            v_all.gather(1, idx_pd),
            a_spec_all,
            a_spec_all.gather(1, idx_pd),
            g_all,
            g_all.gather(1, idx_pd),
            duel_1,
        ) * (cand_valid & has_any_rival).float()

        # 3. Full K_fin x K_fin all-pairs antisymmetric matrix over Head-B top finalists (selected by s_prelim!)
        kf = min(k, max(2, int(finalist_k)))
        if k <= kf:
            fin_idx = torch.arange(k, device=dev, dtype=torch.long)[None, :].expand(b, k)
        else:
            fin_idx = torch.topk(safe_s, k=kf, dim=1, largest=True, sorted=False).indices

        fin_valid = cand_valid.gather(1, fin_idx)
        fin_fid = cand_formula_id.gather(1, fin_idx)
        fin_s = safe_s.gather(1, fin_idx)
        fin_lik = safe_lik.gather(1, fin_idx)
        fin_slm = slm_all.gather(1, fin_idx)

        idx_f_pd = fin_idx.unsqueeze(-1).expand(-1, -1, self.pair_dim)
        v_fin = v_all.gather(1, idx_f_pd)
        a_spec_fin = a_spec_all.gather(1, idx_f_pd)
        g_fin = g_all.gather(1, idx_f_pd)

        with torch.amp.autocast(dev.type, enabled=False):
            idx_p = fin_idx.unsqueeze(-1).expand(-1, -1, ll_grid.shape[-1])
            ll_f = ll_grid.gather(1, idx_p)
            resp_f = resp_grid.gather(1, idx_p)
            diff_ll = ll_f[:, :, None, :] - ll_f[:, None, :, :]
            du_ll = (torch.tanh(diff_ll / 2.0) * w_bag[:, None, None, :]).sum(dim=-1)
            du_win = (
                (resp_f[:, :, None, :] * (1.0 - resp_f[:, None, :, :])
                 - resp_f[:, None, :, :] * (1.0 - resp_f[:, :, None, :]))
                * w_bag[:, None, None, :]
            ).sum(dim=-1)
            du_dec = (
                (torch.sigmoid(2.0 * (diff_ll - 0.5)) - torch.sigmoid(2.0 * (-diff_ll - 0.5)))
                * w_bag[:, None, None, :]
            ).sum(dim=-1)
            du_lik = ((fin_lik[:, :, None] - fin_lik[:, None, :]) / 5.0).clamp(-4.0, 4.0)
            du_abs = (fin_slm[:, :, None] - fin_slm[:, None, :]).clamp(-4.0, 4.0)
            same_f = ((fin_fid[:, :, None] == fin_fid[:, None, :]) & (fin_fid[:, :, None] >= 0)).float()
            duel_scalars = torch.stack((du_ll, du_win, du_dec, du_lik, du_abs, same_f), dim=-1)

        f_ab = self.pairwise_matrix(v_fin, a_spec_fin, g_fin, duel_scalars)

        with torch.amp.autocast(dev.type, enabled=False):
            eye = torch.eye(kf, device=dev, dtype=torch.bool)[None, :, :]
            pair_ok = fin_valid[:, :, None] & fin_valid[:, None, :] & (~eye)
            tau = torch.exp(self.log_tau_comp.float().clamp(math.log(0.5), math.log(10.0)))
            comp_logits = (fin_s[:, None, :] / tau).masked_fill(~pair_ok, -1e9)
            has_comp = pair_ok.any(dim=-1, keepdim=True)
            comp_w = torch.where(has_comp, comp_logits.softmax(dim=-1), torch.zeros_like(comp_logits))
            comp_w = comp_w * pair_ok.float()
            fin_delta = (comp_w * f_ab).sum(dim=-1) * fin_valid.float()

            # Replace universal 1-rival score with full all-pairs score on finalists; keep universal score elsewhere!
            out_delta = univ_delta.clone()
            out_delta.scatter_(1, fin_idx, fin_delta)
        return out_delta


class ExactKeyComparativeArbiter(nn.Module):
    """Permutation-equivariant comparative arbiter across all K canonical metric_key candidates + 2 outside states."""

    def __init__(self, cfg: UnifiedReaderConfig, scalar_dim: int = 13):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.cand_in = nn.Sequential(
            nn.Linear(3 * d + scalar_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.out_db_tok = nn.Parameter(torch.randn(d) * 0.02)
        self.out_abs_tok = nn.Parameter(torch.randn(d) * 0.02)
        self.bag_ctx_proj = nn.Sequential(
            nn.Linear(d + 8, d),
            nn.SiLU(),
            nn.Linear(d, 2 * d),
        )
        self.rel_bias = nn.Embedding(5, cfg.n_heads)
        self.blocks = nn.ModuleList(
            PairBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.arbiter_layers)
        )
        self.norm = RMSNorm(d)
        self.arbiter_delta = nn.Linear(d, 1)
        nn.init.zeros_(self.arbiter_delta.weight)
        nn.init.zeros_(self.arbiter_delta.bias)
        # Learnable unconstrained Head-A weight (starts ~1.0, CAN go to 0 — zero Head-A chokehold!)
        self.alpha_lik_raw = nn.Parameter(torch.tensor(0.5413))  # softplus(0.5413) == 1.0
        self.finalist_cmp = AntisymmetricFinalistComparator(d, pair_dim=cfg.pair_dim, duel_scalar_dim=6)
        self.out_db_head = nn.Linear(d, 1)
        self.out_abs_head = nn.Linear(d, 1)

    @property
    def effective_alpha_lik(self) -> torch.Tensor:
        return F.softplus(self.alpha_lik_raw.float())

    def forward(
        self,
        z_cand_all: torch.Tensor,        # (B, K, d)
        z_cand_diag: torch.Tensor,       # (B, K, d)
        z_cross: torch.Tensor,           # (B, K, d)
        a_spec_cross: torch.Tensor,      # (B, K, pair_dim)
        scalars: torch.Tensor,           # (B, K, scalar_dim) float32
        likelihood_score: torch.Tensor,  # (B, K) float32 (-inf where invalid)
        observed_support: torch.Tensor,  # (B, K) float32
        smooth_log_m: torch.Tensor,      # (B, K) float32
        bag_summary: torch.Tensor,       # (B, 8) float32
        cand_mol: torch.Tensor,          # (B, K) int64
        cand_valid: torch.Tensor,        # (B, K) bool
        cand_formula_id: torch.Tensor,   # (B, K) int64
        g_struct: torch.Tensor,          # (M, pair_dim)
        ll_grid: torch.Tensor,           # (B, K, P_bag) float32
        resp_grid: torch.Tensor,         # (B, K, P_bag) float32
        w_norm: torch.Tensor,            # (B, K, P_bag) float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, _ = z_cand_all.shape
        dev = z_cand_all.device

        cand_tok = self.cand_in(
            torch.cat((z_cand_all, z_cand_diag, z_cross.to(z_cand_all.dtype), scalars.to(z_cand_all.dtype)), dim=-1)
        ).masked_fill(~cand_valid.unsqueeze(-1), 0.0)

        # Strictly CE-presence-invariant bag summary for [OUT_DB] and [OUT_ABSENT]
        n_v = cand_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cand_pool = (cand_tok.float().sum(dim=1) / n_v).to(cand_tok.dtype)
        ctx_db, ctx_abs = self.bag_ctx_proj(
            torch.cat((cand_pool, bag_summary.to(cand_tok.dtype)), dim=-1)
        ).chunk(2, dim=-1)
        t_db = (self.out_db_tok.to(cand_tok.dtype) + ctx_db).unsqueeze(1)
        t_abs = (self.out_abs_tok.to(cand_tok.dtype) + ctx_abs).unsqueeze(1)

        tokens = torch.cat((cand_tok, t_db, t_abs), dim=1)  # (B, K + 2, d)
        tok_valid = torch.cat((cand_valid, cand_valid.new_ones((b, 2))), dim=1)

        n = k + 2
        is_out = torch.arange(n, device=dev) >= k
        both_cand = (~is_out)[:, None] & (~is_out)[None, :]
        both_out = is_out[:, None] & is_out[None, :]
        fid_ext = F.pad(cand_formula_id, (0, 2), value=-2)
        same_f = (fid_ext[:, :, None] == fid_ext[:, None, :]) & (fid_ext[:, :, None] >= 0)
        live = tok_valid[:, :, None] & tok_valid[:, None, :]

        rel = torch.full((b, n, n), 2, dtype=torch.long, device=dev)
        rel = torch.where(both_cand[None, :, :], torch.where(same_f, 0, 1), rel)
        rel = torch.where(both_out[None, :, :], 3, rel)
        rel = rel.masked_fill(~live, 4)

        bias = self.rel_bias(rel).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~tok_valid[:, None, None, :], -1e4)

        x = tokens
        for blk in self.blocks:
            x = blk(x, bias)
            x = x.masked_fill(~tok_valid.unsqueeze(-1), 0.0)
        x = self.norm(x)

        c_out = x[:, :k]
        db_out = x[:, k]
        abs_out = x[:, k + 1]

        # Detach likelihood_score so Head B discriminative loss NEVER corrupts Head A physics calibration!
        safe_lik = likelihood_score.detach().float().masked_fill(~cand_valid, 0.0)
        alpha = self.effective_alpha_lik
        base_delta = self.arbiter_delta(c_out).squeeze(-1).float()
        s_prelim = (alpha * safe_lik + base_delta).masked_fill(~cand_valid, -torch.inf)

        # Antisymmetric atom/bond-difference comparison over ALL keys + Head-B-selected top finalists!
        pair_delta = self.finalist_cmp(
            c_out,
            a_spec_cross,
            g_struct,
            cand_mol,
            cand_valid,
            cand_formula_id,
            s_prelim,
            likelihood_score,
            observed_support,
            smooth_log_m,
            ll_grid,
            resp_grid,
            w_norm,
            finalist_k=self.cfg.finalist_k,
        )

        # Unbounded discriminative logit (no +-6 chokehold so Head B can recover ANY Head-A error!)
        arbiter_logit = (alpha * safe_lik + base_delta + pair_delta).masked_fill(~cand_valid, -torch.inf)
        out_db_logit = self.out_db_head(db_out).squeeze(-1).float()
        out_abs_logit = self.out_abs_head(abs_out).squeeze(-1).float()

        sorted_c = arbiter_logit.sort(dim=-1).values
        joint = torch.cat((sorted_c, out_db_logit.unsqueeze(-1), out_abs_logit.unsqueeze(-1)), dim=-1)
        lse = joint.logsumexp(dim=-1)
        p_outside_db = (out_db_logit - lse).exp()
        p_outside_absent = (out_abs_logit - lse).exp()

        return arbiter_logit, out_db_logit, out_abs_logit, p_outside_db, p_outside_absent


class SpecWorldUnifiedReaderArbiter(nn.Module):
    """Unified Shared Spectrum Reader & Exact-Key Arbiter v2."""

    def __init__(self, cfg: UnifiedReaderConfig | None = None):
        super().__init__()
        self.cfg = cfg or UnifiedReaderConfig()
        d = self.cfg.d_model

        self.graph_trunk = SharedGraphTrunk(self.cfg)
        self.peak_trunk = SharedPeakTrunk(self.cfg)
        self.scan_prior = ScanPhysicsPrior(self.cfg)
        self.chem_emission = DomainBlindChemEmission(self.cfg)

        # Competing normalized atom-conditioned rearrangement channel over EXACT [0, pmz + 2.0]
        rd = self.cfg.rearr_dim
        self.rearr_share = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.rearr_share[-1].weight)
        nn.init.constant_(self.rearr_share[-1].bias, -3.0)  # starts ~4.7% share
        self.rearr_atom_k = nn.Linear(d, rd, bias=False)
        self.rearr_atom_v = nn.Linear(d, rd, bias=False)
        self.rearr_query = nn.Sequential(
            nn.Linear(d + 4, rd),
            nn.SiLU(),
            nn.Linear(rd, rd),
        )
        self.rearr_score = nn.Linear(rd, 1)
        self.register_buffer(
            "rearr_freqs",
            torch.logspace(-2.7, -0.6, rd // 2, dtype=torch.float32),
            persistent=False,
        )
        # Exact midpoint Riemann quadrature on (0, 1) -> scaled by (pmz + 2.0) to match scan_log_range!
        quad_u = (torch.arange(self.cfg.n_rearr_quad, dtype=torch.float32) + 0.5) / float(self.cfg.n_rearr_quad)
        self.register_buffer("rearr_quad_u", quad_u, persistent=False)
        self.register_buffer("iso_table", torch.tensor(ISO_TABLE_NP, dtype=torch.float64), persistent=False)

        # 2 Zero-Sync Sparse Peak-to-Ion attention blocks
        self.sparse_blocks = nn.ModuleList(
            SparsePeakIonAtomBlock(d, self.cfg.n_heads, edge_dim=8, ffn_mult=self.cfg.ffn_mult)
            for _ in range(self.cfg.sparse_layers)
        )

        # Bidirectional All-Peak <-> All-Atom Cross-Reader (reads unmatched rearrangements & neutral-loss patterns!)
        self.cross_reader = BidirectionalSpecMolCrossAttention(d, pair_dim=self.cfg.pair_dim, d_cross=128, n_heads=4)

        # Head B: Exact-Key Comparative Arbiter + Antisymmetric Finalist Comparator
        self.arbiter = ExactKeyComparativeArbiter(self.cfg, scalar_dim=13)

        # Inductor-fusable per-row observation helpers (compiled once with `dynamic=True` on CUDA)
        self._obs_s1_fn = _obs_stage1_row_lse
        self._obs_s2_fn = _obs_stage2_det_lse
        self._obs_s3_fn = _obs_stage3_final_and_match
        self._obs_s3_raw_fn = _obs_stage3_raw_match

    def _rearr_rope(self, x: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        phase = mass.float().unsqueeze(-1) * self.rearr_freqs
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)

    def _expand_molecule_isotopes(self, batch: UnifiedBatch) -> dict[str, torch.Tensor]:
        """Build mass-sorted M+0/M+1/M+2 sub-rows ONCE per unique molecule in fp64."""
        u_tot = batch.formula_mass.shape[0]
        m_tot = batch.atom_mask.shape[0]
        dev = batch.formula_mass.device

        with torch.amp.autocast(dev.type, enabled=False):
            counts = batch.formula_counts.to(torch.float64)
            mono_mass = batch.formula_mass.to(torch.float64)
            f_mol = batch.formula_mol.long()
            f_h = batch.formula_counts[:, I_H].to(torch.int32)
            f_o = batch.formula_counts[:, I_O].to(torch.int32)
            sums = isotope_sums(counts, self.iso_table)
            w1, w2 = iso_weights(sums)
            c1, c2 = iso_centroids(sums)

            mol_last_u = (batch.formula_off[1:] - 1).clamp_min(0).long()
            mol_prec_mass = mono_mass[mol_last_u].float()
            prec_sums = sums[mol_last_u]
            loss_sums = (prec_sums[f_mol] - sums).clamp_min(0.0)
            lw1, lw2 = iso_weights(loss_sums)

            base_u = torch.arange(u_tot, device=dev, dtype=torch.int64)
            if not self.cfg.use_isotopes:
                return {
                    "sub_off": batch.formula_off.long(),
                    "sub_base_u": base_u,
                    "sub_mass": mono_mass,
                    "sub_shift": torch.zeros_like(mono_mass),
                    "sub_order": torch.zeros(u_tot, device=dev, dtype=torch.int8),
                    "sub_h": f_h,
                    "sub_o": f_o,
                    "u_w1": w1.float(),
                    "u_w2": w2.float(),
                    "u_lw1": lw1.float(),
                    "u_lw2": lw2.float(),
                    "mol_prec_mass": mol_prec_mass,
                }

            thr = float(self.cfg.iso_min_weight)
            idx1 = torch.nonzero(w1 >= thr, as_tuple=False).squeeze(-1)
            idx2 = torch.nonzero(w2 >= thr, as_tuple=False).squeeze(-1)

            all_mol = torch.cat((f_mol, f_mol[idx1], f_mol[idx2]), dim=0)
            all_u = torch.cat((base_u, idx1, idx2), dim=0)
            all_shift = torch.cat((torch.zeros_like(mono_mass), c1[idx1], c2[idx2]), dim=0)
            all_mass = torch.cat((mono_mass, mono_mass[idx1] + c1[idx1], mono_mass[idx2] + c2[idx2]), dim=0)
            all_order = torch.cat(
                (
                    torch.zeros(u_tot, device=dev, dtype=torch.int8),
                    torch.ones(idx1.numel(), device=dev, dtype=torch.int8),
                    torch.full((idx2.numel(),), 2, device=dev, dtype=torch.int8),
                ),
                dim=0,
            )

            ord_mass = torch.argsort(all_mass, stable=True)
            ord_final = ord_mass[torch.argsort(all_mol[ord_mass], stable=True)]

            sorted_mol = all_mol[ord_final]
            sub_counts = torch.bincount(sorted_mol, minlength=m_tot)
            sub_off = torch.zeros(m_tot + 1, device=dev, dtype=torch.int64)
            sub_off[1:] = sub_counts.cumsum(0)
            sorted_u = all_u[ord_final]

            return {
                "sub_off": sub_off,
                "sub_base_u": sorted_u,
                "sub_mass": all_mass[ord_final].contiguous(),
                "sub_shift": all_shift[ord_final].contiguous(),
                "sub_order": all_order[ord_final].contiguous(),
                "sub_h": f_h[sorted_u].contiguous(),
                "sub_o": f_o[sorted_u].contiguous(),
                "u_w1": w1.float(),
                "u_w2": w2.float(),
                "u_lw1": lw1.float(),
                "u_lw2": lw2.float(),
                "mol_prec_mass": mol_prec_mass,
            }

    def _compute_rearrangement(
        self,
        batch: UnifiedBatch,
        h_atom: torch.Tensor,
        h_mol: torch.Tensor,
        atom_mz_coord: torch.Tensor,
        scan_eff: torch.Tensor,
        src_bag: torch.Tensor,
        inst_b: torch.Tensor,
        inst_k: torch.Tensor,
        inst_mol: torch.Tensor,
        inst_scan: torch.Tensor,
        local_s: torch.Tensor,
        peak_inst: torch.Tensor,
        peak_bag_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact midpoint-quadrature atom-conditioned competing rearrangement density over `[0, pmz + 2.0]`.

        Returns `(log_p_rearr (Q_real,), r_share (N_inst,), log_p_quad_grid (B, K, S_max, M_quad))` where
        the quadrature grid satisfies `sum_q exp(log_p_quad) * ((pmz + 2.0) / M_quad) == 1.0` exactly!
        """
        b, k = batch.cand_valid.shape
        p_bag = batch.bag_peak_valid.shape[1]
        n_inst = inst_mol.shape[0]
        q_real = peak_inst.shape[0]
        dev = h_atom.device
        a_max = h_atom.shape[1]
        rd = self.cfg.rearr_dim
        m_quad = self.cfg.n_rearr_quad

        h_atom_f = h_atom.float()
        h_mol_f = h_mol.float()
        scan_eff_f = scan_eff.float()
        r_logit = self.rearr_share(
            torch.cat((safe_gather(h_mol_f, inst_mol), safe_gather(scan_eff_f, inst_scan)), dim=-1)
        ).squeeze(-1).float()
        r_share = torch.sigmoid(r_logit).clamp(1e-5, 0.85)

        s_lo = batch.bag_scan_off[src_bag]
        s_hi = batch.bag_scan_off[src_bag + 1]
        n_s_bag = (s_hi - s_lo).clamp_min(0)
        s_max = batch.s_max if batch.s_max > 0 else max(1, int(n_s_bag.max().item()))

        if q_real == 0 or n_inst == 0:
            return (
                h_atom.new_zeros((q_real,), dtype=torch.float32),
                r_share,
                h_atom.new_zeros((b, k, s_max, m_quad), dtype=torch.float32),
            )

        atom_mask = batch.atom_mask
        any_atom = atom_mask.any(dim=-1, keepdim=True)
        safe_atom = atom_mask | (~any_atom & (torch.arange(a_max, device=dev)[None, :] == 0))
        k_atom = self._rearr_rope(self.rearr_atom_k(h_atom_f), -atom_mz_coord)
        v_atom = self.rearr_atom_v(h_atom_f).masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        # Observed peak queries (B, P_bag, rd)
        src_p_valid = batch.bag_peak_valid[src_bag]
        src_p_scan = batch.bag_peak_scan[src_bag].long().clamp(0, max(0, scan_eff_f.shape[0] - 1))
        src_p_mz = batch.bag_peak_mz[src_bag].float().masked_fill(~src_p_valid, 0.0)
        src_p_pmz = batch.scan_pmz[src_p_scan].float().clamp_min(1.0)
        src_p_range = (src_p_pmz + 2.0).clamp_min(3.0)
        src_p_nl = (src_p_pmz - src_p_mz).clamp_min(0.0).masked_fill(~src_p_valid, 0.0)
        obs_feat = torch.stack(
            (
                (src_p_mz / src_p_range).masked_fill(~src_p_valid, 0.0),
                src_p_nl / 100.0,
                torch.log1p(src_p_mz) / 7.0,
                torch.log1p(src_p_nl) / 7.0,
            ),
            dim=-1,
        )
        q_obs_bag = self.rearr_query(torch.cat((scan_eff_f[src_p_scan], obs_feat), dim=-1))
        q_obs_bag = self._rearr_rope(q_obs_bag, src_p_nl)

        # Exact midpoint quadrature queries spanning [0, pmz + 2.0] (matching scan_log_range!)
        s_offs = torch.arange(s_max, device=dev, dtype=torch.int64)[None, :]
        s_ids_grid = (s_lo[:, None] + s_offs).clamp(0, max(0, scan_eff_f.shape[0] - 1))  # (B, S_max)
        pmz_g = batch.scan_pmz[s_ids_grid].float().clamp_min(1.0)  # (B, S_max)
        range_g = pmz_g + 2.0  # exact match to scan_log_range = log(pmz + 2.0)!
        mz_q = range_g[:, :, None] * self.rearr_quad_u[None, None, :]  # (B, S_max, M_quad)
        nl_q = (pmz_g[:, :, None] - mz_q).clamp_min(0.0)
        q_feat = torch.stack(
            (
                mz_q / range_g[:, :, None],
                nl_q / 100.0,
                torch.log1p(mz_q) / 7.0,
                torch.log1p(nl_q) / 7.0,
            ),
            dim=-1,
        )
        s_eff_g = scan_eff_f[s_ids_grid].unsqueeze(2).expand(-1, -1, m_quad, -1)
        q_quad_bag = self.rearr_query(torch.cat((s_eff_g, q_feat), dim=-1))
        q_quad_bag = self._rearr_rope(q_quad_bag, nl_q).reshape(b, s_max * m_quad, rd)

        q_all_bag = torch.cat((q_obs_bag, q_quad_bag), dim=1)  # (B, P_bag + S_max*M_quad, rd)
        q_all = q_all_bag[:, None, :, :].expand(b, k, -1, -1).reshape(b * k, -1, rd)
        flat_mol = batch.cand_mol.reshape(b * k).long()
        k_bk = safe_gather(k_atom, flat_mol)
        v_bk = safe_gather(v_atom, flat_mol)
        m_bk = safe_atom[flat_mol]

        sdpa_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        att = F.scaled_dot_product_attention(
            q_all.to(sdpa_dtype).unsqueeze(1),
            k_bk.to(sdpa_dtype).unsqueeze(1),
            v_bk.to(sdpa_dtype).unsqueeze(1),
            attn_mask=m_bk[:, None, None, :],
        ).squeeze(1).float()

        sc_all = self.rearr_score(att).squeeze(-1).float()
        sc_all = REARR_SCORE_CAP * torch.tanh(sc_all / REARR_SCORE_CAP)
        sc_all = sc_all.view(b, k, p_bag + s_max * m_quad)

        sc_obs_grid = sc_all[:, :, :p_bag]
        sc_quad_grid = sc_all[:, :, p_bag:].view(b, k, s_max, m_quad)
        log_range_g = batch.scan_log_range[s_ids_grid].float()  # (B, S_max) = log(pmz + 2.0)
        # Exact Riemann normalizer: log Z = logsumexp_q(s(mz_q)) - log(M_quad) + log(pmz + 2.0)
        log_z_grid = torch.logsumexp(sc_quad_grid, dim=-1) - math.log(m_quad) + log_range_g[:, None, :]
        log_p_quad_grid = sc_quad_grid - log_z_grid[:, :, :, None]

        p_b = inst_b[peak_inst]
        p_k = inst_k[peak_inst]
        p_ls = local_s[peak_inst]
        p_local = peak_bag_flat % p_bag
        log_p_rearr = sc_obs_grid[p_b, p_k, p_local] - log_z_grid[p_b, p_k, p_ls]
        return log_p_rearr, r_share, log_p_quad_grid

    def _run_core(
        self,
        batch: UnifiedBatch,
        h_atom: torch.Tensor,
        h_mol: torch.Tensor,
        h_formula: torch.Tensor,
        formula_lse_g: torch.Tensor,
        atom_mz_coord: torch.Tensor,
        g_struct: torch.Tensor,
        iso_info: dict[str, torch.Tensor],
        h_peak_bag: torch.Tensor,
        h_scan: torch.Tensor,
        h_bag: torch.Tensor,
        prior: dict[str, torch.Tensor],
        domain_ids: torch.Tensor,
        formula_kv: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        use_rearr: bool,
        bag_spec_map: torch.Tensor | None = None,
    ) -> UnifiedOutput:
        b, k = batch.cand_valid.shape
        p_bag = batch.bag_peak_valid.shape[1]
        d = self.cfg.d_model
        g_cnt = self.cfg.n_ce_grid
        dev = h_atom.device

        src_bag = torch.arange(b, device=dev, dtype=torch.int64) if bag_spec_map is None else bag_spec_map.long()

        s_lo = batch.bag_scan_off[src_bag]
        s_hi = batch.bag_scan_off[src_bag + 1]
        n_scans_bag = (s_hi - s_lo).clamp_min(0)

        valid_bk = torch.nonzero(batch.cand_valid, as_tuple=False)
        if valid_bk.numel() == 0:
            neg_inf = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            zeros_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            zeros_b = torch.zeros((b,), device=dev, dtype=torch.float32)
            return UnifiedOutput(
                likelihood_score=neg_inf,
                arbiter_logit=neg_inf,
                outside_db_logit=zeros_b,
                outside_absent_logit=zeros_b,
                p_outside_db=torch.full((b,), 0.5, device=dev, dtype=torch.float32),
                p_outside_absent=torch.full((b,), 0.5, device=dev, dtype=torch.float32),
                observed_support=zeros_bk,
                ll_cut_only=neg_inf,
                rearr_delta=zeros_bk,
                rearr_share=zeros_bk,
                missing_mass=zeros_bk,
                smooth_log_m=zeros_bk,
                pi_ce_logits=prior["pi_ce_logits"],
                match_stats={"edge_overflow_remaining": 0, "hit_overflow_remaining": 0},
            )

        bk_b = valid_bk[:, 0]
        bk_k = valid_bk[:, 1]
        bk_mol = batch.cand_mol[bk_b, bk_k].long()
        bk_ns = n_scans_bag[bk_b]
        n_inst = int(bk_ns.sum().item())
        if n_inst == 0:
            neg_inf = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            zeros_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            zeros_b = torch.zeros((b,), device=dev, dtype=torch.float32)
            return UnifiedOutput(
                likelihood_score=neg_inf,
                arbiter_logit=neg_inf,
                outside_db_logit=zeros_b,
                outside_absent_logit=zeros_b,
                p_outside_db=torch.full((b,), 0.5, device=dev, dtype=torch.float32),
                p_outside_absent=torch.full((b,), 0.5, device=dev, dtype=torch.float32),
                observed_support=zeros_bk,
                ll_cut_only=neg_inf,
                rearr_delta=zeros_bk,
                rearr_share=zeros_bk,
                missing_mass=zeros_bk,
                smooth_log_m=zeros_bk,
                pi_ce_logits=prior["pi_ce_logits"],
                match_stats={"edge_overflow_remaining": 0, "hit_overflow_remaining": 0},
            )

        inst_bk = torch.repeat_interleave(torch.arange(bk_b.numel(), device=dev, dtype=torch.int64), bk_ns)
        bk_off = torch.zeros(bk_b.numel() + 1, device=dev, dtype=torch.int64)
        bk_off[1:] = bk_ns.cumsum(0)
        local_s = torch.arange(n_inst, device=dev, dtype=torch.int64) - bk_off[inst_bk]
        inst_b = bk_b[inst_bk]
        inst_k = bk_k[inst_bk]
        inst_mol = bk_mol[inst_bk]
        inst_scan = s_lo[inst_b] + local_s

        # Expand isotope sub-rows per instance (contiguous by row_spec & nondecreasing row_mass!)
        sub_off = iso_info["sub_off"]
        inst_n_rows = sub_off[inst_mol + 1] - sub_off[inst_mol]
        r_real = int(inst_n_rows.sum().item())
        row_spec_real = torch.repeat_interleave(torch.arange(n_inst, device=dev, dtype=torch.int32), inst_n_rows)
        row_off = torch.zeros(n_inst + 1, device=dev, dtype=torch.int64)
        row_off[1:] = inst_n_rows.cumsum(0)
        row_sub = sub_off[inst_mol[row_spec_real.long()]] + (
            torch.arange(r_real, device=dev, dtype=torch.int64) - row_off[row_spec_real.long()]
        )

        # Expand peaks per instance from bag_peak_* of src_bag
        u_scans = batch.scan_pmz.shape[0]
        p_valid_flat = batch.bag_peak_valid.reshape(-1)
        p_idx_valid = torch.nonzero(p_valid_flat, as_tuple=False).squeeze(-1)
        p_scan_valid = batch.bag_peak_scan.reshape(-1)[p_idx_valid].long()
        p_ord = torch.argsort(p_scan_valid, stable=True)
        u_peak_flat = p_idx_valid[p_ord]
        u_peak_scan = p_scan_valid[p_ord]
        scan_p_counts = torch.bincount(u_peak_scan, minlength=u_scans)
        scan_p_off = torch.zeros(u_scans + 1, device=dev, dtype=torch.int64)
        scan_p_off[1:] = scan_p_counts.cumsum(0)

        inst_n_peaks = scan_p_counts[inst_scan]
        q_real = int(inst_n_peaks.sum().item())
        peak_spec_real = torch.repeat_interleave(torch.arange(n_inst, device=dev, dtype=torch.int32), inst_n_peaks)
        peak_off = torch.zeros(n_inst + 1, device=dev, dtype=torch.int64)
        peak_off[1:] = inst_n_peaks.cumsum(0)
        peak_u_idx = scan_p_off[inst_scan[peak_spec_real.long()]] + (
            torch.arange(q_real, device=dev, dtype=torch.int64) - peak_off[peak_spec_real.long()]
        )
        peak_bag_flat = u_peak_flat[peak_u_idx]

        # Power-of-2 Triton constexpr bucketing on CUDA (zero host RAM leak!)
        if dev.type == "cuda":
            s_cap = max(64, 1 << int(n_inst).bit_length())
            r_cap = max(1024, 1 << int(r_real).bit_length())
            q_cap = max(1024, 1 << int(q_real).bit_length())
        else:
            s_cap = n_inst + 1
            r_cap = r_real + 1
            q_cap = q_real + 1
        pad_s = s_cap - n_inst
        pad_r = r_cap - r_real
        pad_q = q_cap - q_real
        dummy_s = s_cap - 1

        row_mass = torch.cat((iso_info["sub_mass"][row_sub], torch.ones(pad_r, device=dev, dtype=torch.float64)))
        row_shift = torch.cat((iso_info["sub_shift"][row_sub], torch.zeros(pad_r, device=dev, dtype=torch.float64)))
        row_cols = torch.full((r_cap,), 2, device=dev, dtype=torch.int8)
        row_h = torch.cat((iso_info["sub_h"][row_sub], torch.zeros(pad_r, device=dev, dtype=torch.int32)))
        row_o = torch.cat((iso_info["sub_o"][row_sub], torch.zeros(pad_r, device=dev, dtype=torch.int32)))
        row_spec = torch.cat((row_spec_real, torch.full((pad_r,), dummy_s, device=dev, dtype=torch.int32)))

        spec_charge = torch.cat((batch.scan_charge[inst_scan].to(torch.int32), torch.ones(pad_s, device=dev, dtype=torch.int32)))
        spec_cmass = torch.cat((batch.scan_carrier_mass[inst_scan].to(torch.float64), torch.full((pad_s,), float("nan"), device=dev, dtype=torch.float64)))
        spec_ch = torch.cat((batch.scan_carrier_h[inst_scan].to(torch.int32), torch.zeros(pad_s, device=dev, dtype=torch.int32)))
        spec_pmz = torch.cat((batch.scan_pmz[inst_scan].to(torch.float64), torch.full((pad_s,), 100.0, device=dev, dtype=torch.float64)))
        spec_valid = torch.cat((batch.scan_valid[inst_scan] & (inst_n_peaks > 0), torch.zeros(pad_s, device=dev, dtype=torch.bool)))
        spec_dom = torch.cat((domain_ids[inst_scan].to(torch.int32), torch.zeros(pad_s, device=dev, dtype=torch.int32)))
        spec_mode = (spec_charge > 0).to(torch.int32)
        spec_lr = torch.cat((batch.scan_log_range[inst_scan].float(), torch.full((pad_s,), math.log(102.0), device=dev, dtype=torch.float32)))

        peak_spec = torch.cat((peak_spec_real, torch.full((pad_q,), dummy_s, device=dev, dtype=torch.int32)))
        peak_mz_real = batch.bag_peak_mz.reshape(-1)[peak_bag_flat].to(torch.float64).clamp_min(1.0)
        peak_w_real = batch.bag_peak_w.reshape(-1)[peak_bag_flat].float()
        peak_mz = torch.cat((peak_mz_real, torch.full((pad_q,), 100.0, device=dev, dtype=torch.float64)))
        peak_w = torch.cat((peak_w_real, torch.zeros(pad_q, device=dev, dtype=torch.float32)))

        match_batch = {
            "row_mass": row_mass.contiguous(),
            "row_shift": row_shift.contiguous(),
            "row_cols": row_cols.contiguous(),
            "row_h": row_h.contiguous(),
            "row_o": row_o.contiguous(),
            "row_spec": row_spec.contiguous(),
            "spec_charge": spec_charge.contiguous(),
            "spec_carrier_mass": spec_cmass.contiguous(),
            "spec_carrier_h": spec_ch.contiguous(),
            "spec_pmz": spec_pmz.contiguous(),
            "spec_valid": spec_valid.contiguous(),
            "peak_spec": peak_spec.contiguous(),
            "peak_mz": peak_mz.contiguous(),
            "peak_w": peak_w.contiguous(),
            "domain_id": spec_dom.contiguous(),
            "mode": spec_mode.contiguous(),
            "log_range": spec_lr.contiguous(),
        }

        est_edges = max(32768, min(1 << 22, 1 << (max(1, q_real * 8) - 1).bit_length()))
        precomputed_match, _eff_edges, _eff_hits, match_stats = compact_match_exact(
            match_batch, edges=est_edges, hits=16, max_hits=32, min_edges_bucket=32768
        )
        if match_stats["edge_overflow_remaining"] > 0 or match_stats["hit_overflow_remaining"] > 0:
            raise RuntimeError(f"Unresolved compact_match_exact overflow: {match_stats}")

        if len(precomputed_match) == 2:
            fields, info_d = precomputed_match
            iv_all = fields["item_valid"]
            ep_raw = fields["e_peak"].long()
            ei_raw = fields["e_item"].long()
            dm_raw = fields["e_dmz"].float()
            emz_raw = fields["e_mz"].float()
            n_edges_t = info_d["edges"]
            n_e = int(n_edges_t.item())
        else:
            iv_all, ep_t, ei_t, dm_t, emz_t, info_t = precomputed_match
            ep_raw = ep_t.long()
            ei_raw = ei_t.long()
            dm_raw = dm_t.float()
            emz_raw = emz_t.float()
            n_edges_t = info_t[0]
            n_e = int(n_edges_t.item())

        # Exact valid matched edges (zero padded edges, presorted by peak!)
        ep_v = ep_raw[:n_e]
        ei_v = ei_raw[:n_e]
        dm_v = dm_raw[:n_e]
        emz_v = emz_raw[:n_e]
        if dev.type != "cuda" and n_e > 1:
            ep_ord = torch.argsort(ep_v, stable=True)
            ep_v = ep_v[ep_ord]
            ei_v = ei_v[ep_ord]
            dm_v = dm_v[ep_ord]
            emz_v = emz_v[ep_ord]

        # --- Head A: Domain-Blind Unique `(mol, chem_group)` Nonlinear CE-Grid Emission ---
        # Deduplicate `(inst_mol, adduct_id, mode, has_carrier)` once -> 3x-12x less work than per-scan!
        inst_add = batch.scan_adduct_id[inst_scan].long().clamp(0, self.cfg.n_adducts - 1)
        inst_mode = (batch.scan_charge[inst_scan] > 0).long()
        inst_car = torch.isfinite(batch.scan_carrier_mass[inst_scan]).long()
        chem_key = (inst_mol * 256 + inst_add * 4 + inst_mode * 2 + inst_car)
        uniq_ck, inst_to_chem = torch.unique(chem_key, sorted=True, return_inverse=True)
        c_mol = uniq_ck // 256
        rem_ck = uniq_ck % 256
        c_add = rem_ck // 4
        c_mode = (rem_ck // 2) % 2
        c_car = rem_ck % 2
        c_mass = iso_info["mol_prec_mass"][c_mol]

        mol_u_len = batch.formula_off[1:] - batch.formula_off[:-1]
        c_u_len = mol_u_len[c_mol]
        c_u_off = torch.zeros(c_mol.shape[0] + 1, device=dev, dtype=torch.int64)
        c_u_off[1:] = c_u_len.cumsum(0)
        u_chem_tot = int(c_u_off[-1].item())
        c_src = torch.repeat_interleave(torch.arange(c_mol.shape[0], device=dev, dtype=torch.int64), c_u_len)
        u_src = batch.formula_off[c_mol[c_src]] + (
            torch.arange(u_chem_tot, device=dev, dtype=torch.int64) - c_u_off[c_src]
        )

        # Evaluate DomainBlindChemEmission directly (compiled with dynamic=True; only ~0.26 GiB retained!)
        chem_raw_g = self.chem_emission(h_formula, formula_lse_g, u_src, c_src, c_add, c_mode, c_car, c_mass)

        # Map each monoisotopic (instance, formula) row -> chem_raw_g row
        sub_base_u = iso_info["sub_base_u"][row_sub]
        sub_order = iso_info["sub_order"][row_sub].long()
        mono_mask = sub_order == 0
        mono_idx = torch.nonzero(mono_mask, as_tuple=False).squeeze(-1)

        inst_u_len = mol_u_len[inst_mol]
        mono_inst_off = torch.zeros(n_inst + 1, device=dev, dtype=torch.int64)
        mono_inst_off[1:] = inst_u_len.cumsum(0)
        r_mono = int(mono_inst_off[-1].item())
        mono_spec = torch.repeat_interleave(torch.arange(n_inst, device=dev, dtype=torch.int64), inst_u_len)
        mono_local_u = torch.arange(r_mono, device=dev, dtype=torch.int64) - mono_inst_off[mono_spec]
        mono_u = batch.formula_off[inst_mol[mono_spec]] + mono_local_u
        mono_chem_row = c_u_off[inst_to_chem[mono_spec]] + mono_local_u
        sub_to_mono = mono_inst_off[row_spec_real.long()] + (sub_base_u - batch.formula_off[inst_mol[row_spec_real.long()]])

        iv_mono = torch.zeros(r_mono, device=dev, dtype=torch.int64)
        iv_mono[sub_to_mono[mono_idx]] = iv_all[:r_real][mono_idx]
        bits = torch.arange(ITEMS, device=dev, dtype=torch.int64)
        m_scan = inst_scan[mono_spec]
        rho_mono = (batch.formula_mass[mono_u].float() / batch.scan_pmz[m_scan].float().clamp_min(1.0)).clamp(0.0, 1.0)

        # Compact int64 bitwise-OR across M+0/M+1/M+2 sub-rows per mono row (~12 MiB vs ~760 MiB float!)
        pres_words = item_presence(ei_raw, n_edges_t, r_cap, ITEMS)[:r_real]
        pres_mono_words = torch.zeros(r_mono, device=dev, dtype=torch.int64)
        if r_real > 0:
            for iso_o in (0, 1, 2):
                m_o = sub_order == iso_o
                pres_mono_words[sub_to_mono[m_o]] |= pres_words[m_o]
            pres_mono_words = pres_mono_words & iv_mono

        # Precompute matched edge row/item/instance indices (sorted by instance!)
        er_v = (ei_v // ITEMS).clamp(0, max(0, r_real - 1)) if n_e > 0 else ei_v
        ev_v = (ei_v % ITEMS) if n_e > 0 else ei_v
        e_spec = peak_spec_real[ep_v].long() if (n_e > 0 and q_real > 0) else torch.zeros((0,), device=dev, dtype=torch.int64)
        e_mono_row = sub_to_mono[er_v] if (n_e > 0 and q_real > 0) else torch.zeros((0,), device=dev, dtype=torch.int64)

        # --- Memory-Optimal Instance-Chunked Per-CE Observation + Absence Extraction ---
        # Uses Inductor-fusable per-row helpers (compiled once with `dynamic=True`) + 1024-inst chunks!
        inst_chunk = 1024
        bounds_inst = list(range(0, n_inst, inst_chunk)) + [n_inst]
        bounds_t = torch.tensor(bounds_inst, device=dev, dtype=torch.int64)
        r_bounds = mono_inst_off[bounds_t].tolist()
        if n_e > 0 and q_real > 0:
            e_bounds = torch.searchsorted(e_spec, bounds_t, side="left").tolist()
        else:
            e_bounds = [0] * len(bounds_inst)

        c_raw_flat = chem_raw_g.view(u_chem_tot, g_cnt * ITEMS)
        # Pre-gather per-instance observation params ONCE (n_inst, 6) -> presorted zero-sort gather inside chunks!
        inst_obs_params = torch.cat(
            (
                prior["trans_w"][inst_scan],
                prior["det_floor"][inst_scan].unsqueeze(-1),
                prior["det_slope"][inst_scan].unsqueeze(-1),
            ),
            dim=-1,
        )  # (n_inst, 6)
        fn_s1 = self._obs_s1_fn
        fn_s2 = self._obs_s2_fn
        fn_s3 = self._obs_s3_fn
        fn_s3_raw = self._obs_s3_raw_fn

        def _observe_chunk(
            c_raw_f: torch.Tensor,
            obs_p_chunk: torch.Tensor,
            i0: int,
            i1: int,
            r0: int,
            r1: int,
            e0: int,
            e1: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            n_i = i1 - i0
            n_r = r1 - r0
            if n_r <= 0:
                return (
                    torch.full((n_i, g_cnt), -torch.inf, device=dev, dtype=torch.float32),
                    torch.zeros((max(0, e1 - e0), g_cnt), device=dev, dtype=torch.float32),
                )
            with torch.amp.autocast(dev.type, enabled=False):
                ms_c = mono_spec[r0:r1] - i0
                rho_c = rho_mono[r0:r1]
                # Single presorted zero-atomic, zero-sort gather for (trans_w, det_floor, det_slope)!
                obs_r = safe_gather(obs_p_chunk, ms_c, presorted=True)  # (n_r, 6)
                tw = obs_r[:, :4]
                rg = safe_gather(c_raw_f, mono_chem_row[r0:r1]).float().view(n_r, g_cnt, ITEMS)
                lk, vm, row_lse_g = fn_s1(rg, tw, rho_c, iv_mono[r0:r1], bits)
                spec_z_g = segment_lse_2d(row_lse_g, ms_c, n_i, presorted=True, all_finite=False)
                z_safe = torch.where(torch.isfinite(spec_z_g), spec_z_g, torch.zeros_like(spec_z_g))
                z_row = safe_gather(z_safe, ms_c, presorted=True)

                if self.cfg.censored_floor:
                    df_m = obs_r[:, 4:5]
                    ds_m = obs_r[:, 5:6]
                    det_un, det_row_lse = fn_s2(lk, z_row, vm, df_m, ds_m)
                    det_z = segment_lse_2d(det_row_lse, ms_c, n_i, presorted=True, all_finite=False)
                    det_z_safe = torch.where(torch.isfinite(det_z), det_z, torch.zeros_like(det_z))
                    det_z_row = safe_gather(det_z_safe, ms_c, presorted=True)
                    log_p_det_c, row_match_c = fn_s3(det_un, det_z_row, vm, pres_mono_words[r0:r1], bits)
                else:
                    log_p_det_c, row_match_c = fn_s3_raw(lk, z_row, vm, pres_mono_words[r0:r1], bits)

                raw_log_m_c = segment_lse_2d(row_match_c, ms_c, n_i, presorted=True, all_finite=False)

                if e1 > e0:
                    lpd_flat_c = log_p_det_c.permute(0, 2, 1).contiguous().view(n_r * ITEMS, g_cnt)
                    local_ei_c = (e_mono_row[e0:e1] - r0) * ITEMS + ev_v[e0:e1]
                    e_logp_c = safe_gather(lpd_flat_c, local_ei_c)
                else:
                    e_logp_c = torch.zeros((0, g_cnt), device=dev, dtype=torch.float32)
                return raw_log_m_c, e_logp_c

        raw_log_m_chunks: list[torch.Tensor] = []
        e_logp_chunks: list[torch.Tensor] = []
        for ci in range(len(bounds_inst) - 1):
            i0, i1 = bounds_inst[ci], bounds_inst[ci + 1]
            r0, r1 = r_bounds[ci], r_bounds[ci + 1]
            e0, e1 = e_bounds[ci], e_bounds[ci + 1]
            obs_c = inst_obs_params[i0:i1]
            if torch.is_grad_enabled() and r1 > r0:
                rm_c, el_c = rematerialize(
                    _observe_chunk,
                    c_raw_flat,
                    obs_c,
                    i0,
                    i1,
                    r0,
                    r1,
                    e0,
                    e1,
                    use_reentrant=False,
                )
            else:
                rm_c, el_c = _observe_chunk(
                    c_raw_flat,
                    obs_c,
                    i0,
                    i1,
                    r0,
                    r1,
                    e0,
                    e1,
                )
            raw_log_m_chunks.append(rm_c)
            if e1 > e0:
                e_logp_chunks.append(el_c)

        with torch.amp.autocast(dev.type, enabled=False):
            raw_log_m_g = (
                torch.cat(raw_log_m_chunks, dim=0)
                if raw_log_m_chunks
                else torch.full((n_inst, g_cnt), -torch.inf, device=dev, dtype=torch.float32)
            )
            # Exact isotope log-shares for each sub-row via presorted per-instance gather (zero sorts, zero atomics!)
            if self.cfg.use_isotopes and r_real > 0:
                inst_iso_t = torch.stack(
                    (prior["iso_log_t1"][inst_scan], prior["iso_log_t2"][inst_scan]), dim=-1
                )  # (n_inst, 2)
                r_iso_t = safe_gather(inst_iso_t, row_spec_real.long(), presorted=True)
                iso_shares = order_log_shares(
                    (iso_info["u_w1"][sub_base_u], iso_info["u_w2"][sub_base_u]),
                    (iso_info["u_lw1"][sub_base_u], iso_info["u_lw2"][sub_base_u]),
                    r_iso_t[:, 0],
                    r_iso_t[:, 1],
                )
                sub_iso_log = iso_shares.gather(-1, sub_order.unsqueeze(-1)).squeeze(-1)  # (r_real,)
            else:
                sub_iso_log = torch.zeros((r_real,), device=dev, dtype=torch.float32)

            # Vectorized multi-CE peak signal (Q_real, G) with ZERO-ATOMIC presorted measurement_log_density!
            if n_e > 0 and q_real > 0:
                inst_dom_l = spec_dom[:n_inst].long()
                inst_mode_l = spec_mode[:n_inst].long()
                inst_meas = torch.stack(
                    (
                        prior["offset_ppm"][inst_dom_l, inst_mode_l],
                        prior["log_sigma_ppm"][inst_dom_l],
                        prior["log_sigma_abs"][inst_dom_l],
                    ),
                    dim=-1,
                )  # (n_inst, 3)
                e_meas = safe_gather(inst_meas, e_spec, presorted=True)  # (n_e, 3) — ZERO atomics, ZERO sort!
                e_err = dm_v - e_meas[:, 0] * emz_v * 1e-6
                e_sabs = torch.exp(e_meas[:, 2])
                e_var = (torch.exp(e_meas[:, 1]) * emz_v * 1e-6).square() + e_sabs.square()
                log_gauss = -0.5 * e_err.square() / e_var - 0.5 * torch.log(2.0 * math.pi * e_var)

                e_iso = safe_gather(sub_iso_log.unsqueeze(-1), er_v)  # (n_e, 1) — ZERO atomics!
                e_logp_g = torch.cat(e_logp_chunks, dim=0) + e_iso  # (n_e, G)
                edge_lp_g = e_logp_g + log_gauss[:, None]
                peak_sig_cut_raw_g = segment_lse_2d(edge_lp_g, ep_v, q_real, presorted=True, all_finite=False)
                peak_sig_cut_g = torch.where(torch.isfinite(peak_sig_cut_raw_g), peak_sig_cut_raw_g, -100.0)
            else:
                e_logp_g = torch.zeros((0, g_cnt), device=dev, dtype=torch.float32)
                peak_sig_cut_g = torch.full((q_real, g_cnt), -100.0, device=dev, dtype=torch.float32)

            # --- Forward-v5 Log-Space Bilateral Absence across ALL G energy regimes! ---
            inst_valid = spec_valid[:n_inst]
            has_match_g = torch.isfinite(raw_log_m_g) & inst_valid[:, None]
            floor_v = float(self.cfg.absence_floor_nats)
            shift_f = math.log1p(math.exp(floor_v))
            raw_safe_g = torch.where(has_match_g, raw_log_m_g.clamp(max=0.0), torch.full_like(raw_log_m_g, -100.0))
            smooth_log_m_g = torch.where(
                inst_valid[:, None],
                torch.logaddexp(raw_safe_g, torch.full_like(raw_safe_g, floor_v)) - shift_f,
                torch.zeros_like(raw_log_m_g),
            )  # (n_inst, G) in [floor_v, 0]
            matched_prob_g = torch.where(has_match_g, torch.exp(raw_log_m_g.clamp(max=0.0)), torch.zeros_like(raw_log_m_g))
            unmatched_mass_g = torch.where(inst_valid[:, None], (1.0 - matched_prob_g).clamp(0.0, 1.0), torch.zeros_like(raw_log_m_g))

            # --- Competing Normalized Rearrangement Channel over exact [0, pmz + 2.0] ---
            if use_rearr:
                log_p_rearr, r_share_inst, _ = self._compute_rearrangement(
                    batch,
                    h_atom,
                    h_mol,
                    atom_mz_coord,
                    prior["scan_eff"],
                    src_bag,
                    inst_b,
                    inst_k,
                    inst_mol,
                    inst_scan,
                    local_s,
                    peak_spec_real.long(),
                    peak_bag_flat,
                )
                r_p = r_share_inst[peak_spec_real.long()]
                log_cut_part_g = torch.log((1.0 - r_p).clamp_min(1e-6))[:, None] + peak_sig_cut_g
                log_rearr_part = (torch.log(r_p.clamp_min(1e-6)) + log_p_rearr)[:, None]
                peak_sig_tot_g = torch.logaddexp(log_cut_part_g, log_rearr_part)
            else:
                r_share_inst = torch.zeros((n_inst,), device=dev, dtype=torch.float32)
                peak_sig_tot_g = peak_sig_cut_g

            # Combine signal density with strictly shared scan-level background across all G energies
            t_bg_real = safe_gather(prior["t_bg_bag"].reshape(-1, 1), peak_bag_flat).squeeze(-1).float()
            lr_p = batch.scan_log_range[inst_scan[peak_spec_real.long()]].float()
            bg_term = (F.logsigmoid(t_bg_real) - lr_p)[:, None]  # (Q_real, 1)
            log_sig_gate = F.logsigmoid(-t_bg_real)[:, None]
            sig_term_cut_g = peak_sig_cut_g + log_sig_gate
            sig_term_tot_g = peak_sig_tot_g + log_sig_gate

            ll_peak_cut_g = torch.logaddexp(sig_term_cut_g, bg_term)  # (Q_real, G)
            ll_peak_tot_g = torch.logaddexp(sig_term_tot_g, bg_term)  # (Q_real, G)
            resp_tot_g = torch.sigmoid((sig_term_tot_g - bg_term).clamp(-30.0, 30.0))  # (Q_real, G)

            # Aggregate observed peak likelihoods per (instance, g)
            ps_l = peak_spec_real.long()
            pw_col = peak_w_real[:, None]
            ll_obs_cut_g = segment_pool(pw_col * ll_peak_cut_g, ps_l, n_inst, presorted=True)  # (n_inst, G)
            ll_obs_tot_g = segment_pool(pw_col * ll_peak_tot_g, ps_l, n_inst, presorted=True)  # (n_inst, G)
            expl_g = segment_pool(pw_col * resp_tot_g, ps_l, n_inst, presorted=True)  # (n_inst, G)

            # Bilateral score per (instance, g): exact log-space absence!
            ll_bilat_cut_g = ll_obs_cut_g + self.cfg.absence_weight * smooth_log_m_g
            ll_bilat_tot_g = ll_obs_tot_g + self.cfg.absence_weight * smooth_log_m_g

            # --- WHOLE-SCAN LATENT CE MARGINALIZATION (Fix #1!) ---
            log_pi_inst = safe_gather(prior["log_pi_ce"], inst_scan)  # (n_inst, G)
            ll_bilat_cut_inst = torch.logsumexp(log_pi_inst + ll_bilat_cut_g, dim=-1)
            ll_bilat_tot_inst = torch.logsumexp(log_pi_inst + ll_bilat_tot_g, dim=-1)
            ll_obs_tot_inst = torch.logsumexp(log_pi_inst + ll_obs_tot_g, dim=-1)

            # Exact posterior over latent CE g per instance (for expected support, absence, & peak competition)
            post_g = F.softmax((log_pi_inst + ll_bilat_tot_g).detach(), dim=-1)  # (n_inst, G)
            expl_inst = (post_g * expl_g).sum(dim=-1)
            missing_inst = (post_g * unmatched_mass_g).sum(dim=-1)
            smooth_log_m_inst = (post_g * smooth_log_m_g).sum(dim=-1)

            post_p = safe_gather(post_g, ps_l, presorted=True)  # (Q_real, G)
            resp_tot = (post_p * resp_tot_g).sum(dim=-1)  # (Q_real,)
            ll_peak_tot = (post_p * ll_peak_tot_g).sum(dim=-1)  # (Q_real,)

            # Aggregate instances -> (B, K) cell means over active scans in each bag
            inst_active = inst_valid.float()
            bk_cnt = segment_pool(inst_active.unsqueeze(-1), inst_bk, bk_b.numel(), presorted=True).squeeze(-1).clamp_min(1.0)
            bk_agg = segment_pool(
                torch.stack(
                    (
                        ll_bilat_tot_inst,
                        ll_bilat_cut_inst,
                        ll_obs_tot_inst,
                        expl_inst,
                        missing_inst,
                        smooth_log_m_inst,
                        r_share_inst,
                    ),
                    dim=-1,
                )
                * inst_active.unsqueeze(-1),
                inst_bk,
                bk_b.numel(),
                presorted=True,
            ) / bk_cnt.unsqueeze(-1)
            bk_ll_tot, bk_ll_cut, bk_ll_obs, bk_expl, bk_miss, bk_slm, bk_rshare = bk_agg.unbind(-1)

            likelihood_score = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            ll_cut_only = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            ll_obs_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            observed_support = torch.zeros((b, k), device=dev, dtype=torch.float32)
            missing_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            smooth_log_m_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            rearr_share_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)

            likelihood_score[bk_b, bk_k] = bk_ll_tot
            ll_cut_only[bk_b, bk_k] = bk_ll_cut
            ll_obs_bk[bk_b, bk_k] = bk_ll_obs
            observed_support[bk_b, bk_k] = bk_expl
            missing_bk[bk_b, bk_k] = bk_miss
            smooth_log_m_bk[bk_b, bk_k] = bk_slm
            rearr_share_bk[bk_b, bk_k] = bk_rshare
            rearr_delta = torch.zeros((b, k), device=dev, dtype=torch.float32)
            rearr_delta[bk_b, bk_k] = bk_ll_tot - bk_ll_cut

        # --- 2 Zero-Sync Sparse Peak-to-Ion Attention Blocks (using pre-projected formula_kv!) ---
        h_peak_ctx = safe_gather(h_peak_bag.reshape(b * p_bag, d), peak_bag_flat)
        z_peak = torch.zeros((q_real, d), device=dev, dtype=h_peak_ctx.dtype)
        if n_e > 0 and q_real > 0:
            eu_v = sub_base_u[er_v]
            has_edge_peak = torch.zeros((q_real,), device=dev, dtype=torch.bool)
            has_edge_peak.index_fill_(0, ep_v, True)

            h_sh = ((ev_v // (N_LOSS * N_CARRIER)) - 3).float() / 3.0
            w_loss = ((ev_v // N_CARRIER) % N_LOSS).float() / float(max(1, N_LOSS - 1))
            car_b = (ev_v % N_CARRIER).float()
            iso_o = sub_order[er_v].float() / 2.0
            tol_e = (emz_v * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
            dmz_norm = (dm_v / tol_e).clamp(-2.0, 2.0)
            # Posterior-expected edge log-probability under whole-scan CE posterior!
            post_e = safe_gather(post_p, ep_v, presorted=True)
            logp_e = (post_e * e_logp_g.detach()).sum(dim=-1).clamp(-12.0, 0.0) / 12.0
            edge_attr = torch.stack(
                (h_sh, w_loss, car_b, iso_o, dmz_norm, logp_e, peak_w_real[ep_v], resp_tot[ep_v].detach()),
                dim=-1,
            )
            for sblk, (k_f, v_f) in zip(self.sparse_blocks, formula_kv, strict=True):
                if torch.is_grad_enabled():
                    z_peak = rematerialize(
                        sblk,
                        z_peak,
                        h_peak_ctx,
                        k_f,
                        v_f,
                        ep_v,
                        eu_v,
                        edge_attr,
                        ps_l,
                        peak_w_real,
                        n_inst,
                        has_edge_peak,
                        use_reentrant=False,
                    )
                else:
                    z_peak = sblk(
                        z_peak,
                        h_peak_ctx,
                        k_f,
                        v_f,
                        ep_v,
                        eu_v,
                        edge_attr,
                        ps_l,
                        peak_w_real,
                        n_inst,
                        has_edge_peak,
                    )

        # --- Head B: Same-Bag Peak Competition + Exact-Key Arbiter + Antisymmetric Finalist Diff ---
        p_local_in_bag = peak_bag_flat % p_bag
        p_b = inst_b[ps_l]
        p_k = inst_k[ps_l]

        with torch.amp.autocast(dev.type, enabled=False):
            ll_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            resp_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            w_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            ll_grid[p_b, p_k, p_local_in_bag] = ll_peak_tot.detach()
            resp_grid[p_b, p_k, p_local_in_bag] = resp_tot.detach()
            w_grid[p_b, p_k, p_local_in_bag] = peak_w_real

            n_scans_f = n_scans_bag.clamp_min(1).float()[:, None, None]
            w_norm = w_grid / n_scans_f

            f_group = torch.searchsorted(batch.cand_formula_id.sort(dim=1).values, batch.cand_formula_id.contiguous())
            ev_cat = torch.cat((resp_grid, ll_grid), dim=-1)
            other_cat, other_exists = _rival_max(ev_cat, f_group, batch.cand_valid & (batch.cand_formula_id >= 0))
            other_resp, other_ll = other_cat.chunk(2, dim=-1)
            has_rival = other_exists[..., :p_bag]

            reach = (resp_grid * w_norm).sum(dim=-1)
            sg_hit = (resp_grid * (1.0 - other_resp) * w_norm * has_rival).sum(dim=-1)
            sg_miss = ((1.0 - resp_grid) * other_resp * w_norm * has_rival).sum(dim=-1)
            ll_adv_grid = (ll_grid - other_ll).clamp(-10.0, 10.0) * has_rival
            ll_peak_adv = (ll_adv_grid * w_norm).sum(dim=-1)

            safe_lik = likelihood_score.detach().masked_fill(~batch.cand_valid, -1e9)
            all_grp = torch.zeros_like(f_group)
            other_lik, lik_ex = _rival_max(safe_lik.unsqueeze(-1), all_grp, batch.cand_valid)
            ll_margin = ((safe_lik - other_lik.squeeze(-1)) * lik_ex.squeeze(-1)).clamp(-20.0, 20.0)
            other_slm, slm_ex = _rival_max(smooth_log_m_bk.detach().unsqueeze(-1), all_grp, batch.cand_valid)
            slm_margin = ((smooth_log_m_bk.detach() - other_slm.squeeze(-1)) * slm_ex.squeeze(-1)).clamp(-6.0, 6.0)

            diag_w_peak = peak_w_real * torch.sigmoid(ll_adv_grid[p_b, p_k, p_local_in_bag])
            p_bk = inst_bk[ps_l]
            z_all_bk = segment_pool(z_peak.float() * peak_w_real.unsqueeze(-1), p_bk, bk_b.numel(), presorted=True) / bk_cnt.unsqueeze(-1)
            z_diag_bk = segment_pool(z_peak.float() * diag_w_peak.unsqueeze(-1), p_bk, bk_b.numel(), presorted=True) / bk_cnt.unsqueeze(-1)

            z_cand_all = torch.zeros((b, k, d), device=dev, dtype=h_bag.dtype)
            z_cand_diag = torch.zeros((b, k, d), device=dev, dtype=h_bag.dtype)
            z_cand_all[bk_b, bk_k] = z_all_bk.to(h_bag.dtype)
            z_cand_diag[bk_b, bk_k] = z_diag_bk.to(h_bag.dtype)

            valid_f = batch.cand_valid.float()
            n_val = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            lik_clean = likelihood_score.detach().masked_fill(~batch.cand_valid, 0.0)
            lik_mean = lik_clean.sum(dim=-1, keepdim=True) / n_val
            lik_centered = (lik_clean - lik_mean).clamp(-20.0, 20.0) * valid_f

            cand_scalars = torch.stack(
                (
                    lik_centered / 5.0,
                    ll_margin / 5.0,
                    ll_obs_bk.detach().clamp(-20.0, 20.0) / 10.0,
                    observed_support.detach(),
                    smooth_log_m_bk.detach() / 6.0,
                    slm_margin / 3.0,
                    missing_bk.detach(),
                    reach,
                    sg_hit,
                    sg_miss,
                    ll_peak_adv / 5.0,
                    rearr_delta.detach().clamp(-10.0, 10.0) / 5.0,
                    rearr_share_bk.detach(),
                ),
                dim=-1,
            ).masked_fill(~batch.cand_valid.unsqueeze(-1), 0.0)

            sorted_lik = safe_lik.sort(dim=-1, descending=True).values
            top1_lik = torch.where(batch.cand_valid.any(dim=-1), sorted_lik[:, 0], 0.0).clamp(-20.0, 20.0)
            top2_lik = (
                torch.where(batch.cand_valid.sum(dim=-1) >= 2, sorted_lik[:, 1], top1_lik).clamp(-20.0, 20.0)
                if k >= 2
                else top1_lik
            )
            max_expl = observed_support.detach().masked_fill(~batch.cand_valid, 0.0).amax(dim=-1)
            mean_expl = (observed_support.detach() * valid_f).sum(dim=-1) / n_val.squeeze(-1)
            max_slm = smooth_log_m_bk.detach().masked_fill(~batch.cand_valid, floor_v).amax(dim=-1) / 6.0
            max_rshare = rearr_share_bk.detach().masked_fill(~batch.cand_valid, 0.0).amax(dim=-1)
            bag_summary = torch.stack(
                (
                    top1_lik / 10.0,
                    (top1_lik - top2_lik).clamp(0.0, 15.0) / 5.0,
                    max_expl,
                    mean_expl,
                    max_slm,
                    torch.log1p(n_val.squeeze(-1)) / 5.0,
                    torch.log1p(n_scans_bag.float()) / 3.0,
                    max_rshare,
                ),
                dim=-1,
            )

        bag_p_scan = batch.bag_peak_scan.long().clamp(0, max(0, batch.scan_pmz.shape[0] - 1))
        bag_peak_nl = (batch.scan_pmz[bag_p_scan].float() - batch.bag_peak_mz.float()).clamp_min(0.0)
        bag_peak_nl = bag_peak_nl.masked_fill(~batch.bag_peak_valid, 0.0)
        z_cross, a_spec_cross = self.cross_reader(
            h_peak_bag,
            batch.bag_peak_valid,
            batch.bag_peak_w,
            bag_peak_nl,
            h_atom,
            batch.atom_mask,
            atom_mz_coord,
            batch.cand_mol,
            batch.cand_valid,
            src_bag,
        )

        arbiter_logit, out_db_logit, out_abs_logit, p_out_db, p_out_abs = self.arbiter(
            z_cand_all,
            z_cand_diag,
            z_cross,
            a_spec_cross,
            cand_scalars,
            likelihood_score,
            observed_support,
            smooth_log_m_bk,
            bag_summary,
            batch.cand_mol,
            batch.cand_valid,
            batch.cand_formula_id,
            g_struct,
            ll_grid,
            resp_grid,
            w_norm,
        )

        return UnifiedOutput(
            likelihood_score=likelihood_score,
            arbiter_logit=arbiter_logit,
            outside_db_logit=out_db_logit,
            outside_absent_logit=out_abs_logit,
            p_outside_db=p_out_db,
            p_outside_absent=p_out_abs,
            observed_support=observed_support,
            ll_cut_only=ll_cut_only,
            rearr_delta=rearr_delta,
            rearr_share=rearr_share_bk,
            missing_mass=missing_bk,
            smooth_log_m=smooth_log_m_bk,
            pi_ce_logits=prior["pi_ce_logits"],
            match_stats=match_stats,
        )

    def forward(
        self,
        batch: UnifiedBatch,
        *,
        rearrangement_branch: bool | None = None,
        swap_bag_perm: torch.Tensor | None = None,
        apply_training_dropout: bool | None = None,
    ) -> UnifiedOutput | tuple[UnifiedOutput, UnifiedOutput]:
        use_rearr = self.cfg.rearrangement_branch if rearrangement_branch is None else bool(rearrangement_branch)
        do_drop = self.training if apply_training_dropout is None else bool(apply_training_dropout)

        domain_ids = batch.scan_domain_id.long()
        ce_tensor = batch.scan_ce.float()
        if do_drop and self.cfg.domain_dropout > 0.0:
            drop_d = torch.rand(domain_ids.shape, device=domain_ids.device) < self.cfg.domain_dropout
            domain_ids = torch.where(drop_d, DOMAIN_INDEX["unknown"], domain_ids)
        if do_drop and self.cfg.ce_dropout > 0.0:
            drop_ce = torch.rand((ce_tensor.shape[0], 1), device=ce_tensor.device) < self.cfg.ce_dropout
            ce_tensor = torch.where(drop_ce, float("nan"), ce_tensor)

        # 1. Encode each unique candidate graph ONCE + pre-project sparse K/V ONCE!
        h_atom, h_mol, h_formula, formula_lse_g, atom_mz_coord, g_struct = self.graph_trunk(batch)
        iso_info = self._expand_molecule_isotopes(batch)
        formula_kv = [sblk.project_formula_kv(h_formula) for sblk in self.sparse_blocks]

        # 2. Encode each query bag's peaks ONCE
        h_peak_bag, h_scan, h_bag, s_meta, ce_feats = self.peak_trunk(
            batch, domain_ids=domain_ids, ce_tensor=ce_tensor
        )
        prior = self.scan_prior(batch, h_peak_bag, h_scan, h_bag, s_meta, ce_feats, domain_ids)

        # 3. Real forward pass
        real_out = self._run_core(
            batch,
            h_atom,
            h_mol,
            h_formula,
            formula_lse_g,
            atom_mz_coord,
            g_struct,
            iso_info,
            h_peak_bag,
            h_scan,
            h_bag,
            prior,
            domain_ids,
            formula_kv,
            use_rearr=use_rearr,
            bag_spec_map=None,
        )

        if swap_bag_perm is None:
            return real_out

        # 4. Zero-trunk-overhead mass-matched swapped-spectrum pass for SwapGuard regularization!
        swap_out = self._run_core(
            batch,
            h_atom,
            h_mol,
            h_formula,
            formula_lse_g,
            atom_mz_coord,
            g_struct,
            iso_info,
            h_peak_bag,
            h_scan,
            h_bag,
            prior,
            domain_ids,
            formula_kv,
            use_rearr=use_rearr,
            bag_spec_map=swap_bag_perm,
        )
        return real_out, swap_out


def unified_reader_loss(
    real: UnifiedOutput,
    batch: UnifiedBatch,
    target_state: torch.Tensor,          # (B,) int64: 0..K-1 truth slot, K=OUT_DB, K+1=OUT_ABSENT
    *,
    swapped: UnifiedOutput | None = None,
    gen_weight: float = 1.0,
    arbiter_weight: float = 1.0,
    recip_weight: float = 0.85,
    ce_aux_weight: float = 0.10,
    swap_weight: float = 0.50,
    rearr_swap_weight: float = 0.50,
) -> dict[str, torch.Tensor]:
    """Dual-head loss: pure bilateral NLL (Head A) + exact-key CE (Head B) + reciprocal isomer pairs + SwapGuard."""
    b, k = real.arbiter_logit.shape
    dev = real.arbiter_logit.device
    g_cnt = real.pi_ce_logits.shape[-1]

    # 1. Head A: Pure measured-spectrum bilateral generative NLL on present truth candidates ONLY
    is_present = (target_state >= 0) & (target_state < k)
    safe_tgt = target_state.clamp(0, k - 1)
    truth_lik = real.likelihood_score.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
    present_ok = is_present & torch.isfinite(truth_lik)
    l_gen = -(truth_lik.masked_fill(~present_ok, 0.0)).sum() / present_ok.sum().clamp_min(1)

    # 2. Candidate-invariant CE auxiliary supervision (handles single-CE AND stepped-CE slot `G-1`!)
    ce_raw = batch.scan_ce.float()
    ce_known = torch.isfinite(ce_raw) & (ce_raw > 0.0)
    ce_cnt = ce_known.sum(dim=-1)
    has_ce = (ce_cnt > 0) & batch.scan_valid
    # Always compute without Python `if has_ce.any():` sync!
    n_grid_ev = min(len(CE_GRID_EV), g_cnt)
    grid = torch.tensor(CE_GRID_EV[:n_grid_ev], device=dev, dtype=torch.float32)
    ce_clean = torch.where(ce_known, ce_raw, 0.0)
    diff = (ce_clean.unsqueeze(-1) - grid[None, None, :]) / 12.0
    kern = torch.exp(-0.5 * diff * diff) * ce_known.unsqueeze(-1).float()
    soft_single = kern.sum(dim=1)  # (U_scans, n_grid_ev)
    soft_single = soft_single / soft_single.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    if g_cnt > n_grid_ev:
        # Stepped-CE scans (count > 1 with spread >= 15 eV) put 0.70 mass on the stepped slot `G-1`
        ce_min = torch.where(ce_known, ce_clean, 1e9).amin(dim=-1)
        ce_max = torch.where(ce_known, ce_clean, 0.0).amax(dim=-1)
        is_stepped = ((ce_cnt > 1) & ((ce_max - ce_min) >= 15.0)).float().unsqueeze(-1)
        step_w = 0.70 * is_stepped
        soft_tgt = torch.cat((soft_single * (1.0 - step_w), step_w), dim=-1)
    else:
        soft_tgt = soft_single
    log_pi = F.log_softmax(real.pi_ce_logits, dim=-1)
    ce_nll = -(soft_tgt * log_pi).sum(dim=-1)
    l_ce = (ce_nll * has_ce.float()).sum() / has_ce.sum().clamp_min(1)

    # 3. Head B: Exact-key (K + 2)-way categorical cross-entropy over candidates + [OUT_DB, OUT_ABSENT]
    joint_logits = torch.cat(
        (real.arbiter_logit, real.outside_db_logit.unsqueeze(-1), real.outside_absent_logit.unsqueeze(-1)),
        dim=-1,
    )
    tgt_ok = (target_state >= 0) & (target_state < k + 2)
    tgt_safe = target_state.clamp(0, k + 1)
    tgt_logit = joint_logits.gather(1, tgt_safe.unsqueeze(1)).squeeze(1)
    row_ok = tgt_ok & torch.isfinite(tgt_logit)
    lse = joint_logits.masked_fill(~row_ok.unsqueeze(-1), 0.0).logsumexp(dim=-1)
    arb_nll = (lse - tgt_logit.masked_fill(~row_ok, 0.0)).masked_fill(~row_ok, 0.0)
    l_arb = arb_nll.sum() / row_ok.sum().clamp_min(1)

    # 3b. Reciprocal Measured Isomer Comparison Loss (exact algebraic prior cancellation on same-formula pairs!)
    # For each pair `(bag_a, bag_b, slot_a, slot_b)` sharing the IDENTICAL slate `{A, B, R_1..R_{K-2}}`:
    #   - Under S_A: A must beat B (`m_a = s(A|S_A) - s(B|S_A) > 0`)
    #   - Under S_B: B must beat A (`m_b = s(B|S_B) - s(A|S_B) > 0`)
    #   - Any pure-structure prior `p(A) - p(B)` cancels identically in `m_a + m_b`!
    #   - Shared false-rival rank covariance kills `med_rho` on real same-formula spectra!
    l_recip = l_gen.new_zeros(())
    rp = batch.recip_pairs
    if rp is not None and rp.numel() > 0:
        ba = rp[:, 0].long()
        bb = rp[:, 1].long()
        sa = rp[:, 2].long()
        sb = rp[:, 3].long()
        arb_a = real.arbiter_logit[ba].float()  # (P, K)
        arb_b = real.arbiter_logit[bb].float()  # (P, K)
        s_aa = arb_a.gather(1, sa.unsqueeze(1)).squeeze(1)
        s_ab = arb_a.gather(1, sb.unsqueeze(1)).squeeze(1)
        s_bb = arb_b.gather(1, sb.unsqueeze(1)).squeeze(1)
        s_ba = arb_b.gather(1, sa.unsqueeze(1)).squeeze(1)
        rp_ok = torch.isfinite(s_aa) & torch.isfinite(s_ab) & torch.isfinite(s_bb) & torch.isfinite(s_ba)
        m_a = torch.where(rp_ok, s_aa - s_ab, torch.zeros_like(s_aa))
        m_b = torch.where(rp_ok, s_bb - s_ba, torch.zeros_like(s_bb))
        l_rp_margin = (0.5 * (F.softplus(-m_a) + F.softplus(-m_b)) * rp_ok.float()).sum() / rp_ok.sum().clamp_min(1.0)
        # Shared false-rival rank covariance between S_A and S_B on their common decoys R_1..R_{K-2}
        slots_k = torch.arange(k, device=dev)[None, :]
        is_rival = batch.cand_valid[ba] & batch.cand_valid[bb] & (slots_k != sa[:, None]) & (slots_k != sb[:, None])
        riv_a = arb_a.masked_fill(~is_rival, -torch.inf)
        riv_b = arb_b.masked_fill(~is_rival, -torch.inf)
        l_rp_cov = _swap_rank_covariance(riv_a, riv_b)
        l_recip = l_rp_margin + 0.50 * l_rp_cov

    # 4. Mass-matched SwapGuard regularization (NO cyclic roll, NO OUT_ABSENT distortion!)
    l_swap = l_gen.new_zeros(())
    l_rearr_swap = l_gen.new_zeros(())
    if swapped is not None:
        valid = batch.cand_valid
        active = valid.sum(dim=-1) >= 2
        act_f = active.float()
        act_den = act_f.sum().clamp_min(1.0)

        sw_scores = swapped.arbiter_logit.float().masked_fill(~active.unsqueeze(-1), 0.0)
        n_v = valid.sum(dim=-1).float().clamp_min(1.0)
        mean_v = sw_scores.masked_fill(~valid, 0.0).sum(dim=-1) / n_v
        sw_lse = sw_scores.masked_fill(~valid, -torch.inf)
        sw_lse = torch.where(active.unsqueeze(-1), sw_lse, 0.0).logsumexp(dim=-1)
        l_unif = ((sw_lse - mean_v - n_v.log()).clamp_min(0.0) * act_f).sum() / act_den

        sw_centered = (sw_scores - mean_v.unsqueeze(-1)).masked_fill(~valid, 0.0)
        sw_var = (sw_centered.square().sum(dim=-1) / n_v).clamp_min(0.05 * 0.05)
        sw_sd = sw_var.sqrt()
        sw_truth = sw_centered.gather(1, safe_tgt.unsqueeze(1)).squeeze(1) / sw_sd
        pres_act = (present_ok & active).float()
        l_z_true = (sw_truth.square() * pres_act).sum() / pres_act.sum().clamp_min(1.0)

        l_cov = _swap_rank_covariance(real.arbiter_logit, swapped.arbiter_logit)
        l_swap = l_unif + l_cov + 0.75 * l_z_true

        rd_sw = swapped.rearr_delta.masked_fill(~valid, 0.0)
        rd_mean = rd_sw.sum(dim=-1, keepdim=True) / n_v.unsqueeze(-1)
        rd_var = ((rd_sw - rd_mean).square() * valid.float()).sum(dim=-1) / n_v
        rd_pos = F.relu(rd_sw).square().sum(dim=-1) / n_v
        l_rearr_swap = ((rd_var + rd_pos) * act_f).sum() / act_den

    total = (
        gen_weight * l_gen
        + arbiter_weight * l_arb
        + recip_weight * l_recip
        + ce_aux_weight * l_ce
        + swap_weight * l_swap
        + rearr_swap_weight * l_rearr_swap
    )
    return {
        "loss": total,
        "l_gen": l_gen.detach(),
        "l_arb": l_arb.detach(),
        "l_recip": l_recip.detach(),
        "l_ce": l_ce.detach(),
        "l_swap": l_swap.detach(),
        "l_rearr_swap": l_rearr_swap.detach(),
    }
