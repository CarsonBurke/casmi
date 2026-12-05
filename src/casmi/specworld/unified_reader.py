"""SpecWorld Unified Shared Spectrum Reader & Exact-Key Arbiter.

One width-128 neural-physical complex that replaces separate Forward/E2E/TreeCross/SpecUni
scoring, the Top-8 IsoDiff boundary, and post-hoc s2/CommonKey ordering:

  1. Shared Trunks (encoded ONCE per unique candidate graph & query scan bag):
     - 4 graph blocks over resident/packed candidate graphs (atom + SPD/bond pair bias +
       bitmask fragment pooling `[retained | attn | complement]` + cut-bond features).
     - 4 ragged peak blocks over all retained centroids in the query bag (multi-scan,
       multi-adduct, multi-CE with neutral-loss MassRoPE + scan relation bias).
     - 2 sparse peak-to-ion/atom attention blocks aligned by native exact charged-ion
       matches + M+0/M+1/M+2 isotope envelopes (`compact_match_exact`, zero silent overflow).

  2. Physics + Competing Rearrangement + Shared Background Model:
     - Relative ion intensities & scan-level mass-transmission/detection curves with
       candidate-invariant bag-level and scan-level effects.
     - Strictly candidate-invariant CE marginalization over a 4-point effective-CE grid
       (supporting 45% CE-dropout during training and exact 0%-CE parity: CE <= 0 == NaN).
     - Strictly shared scan-level background channel (no candidate can write off nuisance peaks).
     - Normalized, atom-conditioned competing rearrangement channel whose mass competes
       directly with bond-cleavage & background channels, gated by `rearrangement_branch=True/False`.

  3. Dual-Head Objective:
     - Head A (Measured-Spectrum Likelihood): bilateral observed + absent-peak likelihood
       (`likelihood_score`, `observed_support`), independently anchored by generative NLL.
     - Head B (Exact-Key Comparative Arbiter): permutation-equivariant attention across ALL
       `K` distinct canonical `metric_key` candidates on ONE unified score scale (zero s2 /
       source / popularity features, no Top-8 cutoff) plus two explicit outside states:
       `p_outside_db` (catalogue truth omitted by shortlist) and `p_outside_absent`
       (catalogue-absent truth unreached by writer set).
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
    centroids as iso_centroids,
    isotope_sums,
    order_log_shares,
    weights as iso_weights,
)
from casmi.forward.model import ATOM_VOCAB, LOGIT_CAP, NOISE_GATE_BOUND, PEAK_NOISE_INIT, embed_sum
from casmi.isoformer.model import MassRoPE
from casmi.kernels.frag_pool import fragment_pool
from casmi.kernels.gather import gather as safe_gather, segment_pool
from casmi.kernels.item_presence import item_presence
from casmi.kernels.match_lik import compact_match_exact, match_likelihood
from casmi.spectra import MAX_CE_VALUES
from casmi.specworld.judge import _rival_max, _swap_rank_covariance

N_ELEMENTS = len(ELEMENTS)
N_PAIR_CODES = N_SPD_CODES * N_BOND_CODES
N_BREAKDOWN = 9
FRAG_CHUNK = 64
CE_GRID_EV: tuple[float, ...] = (15.0, 30.0, 50.0, 75.0)
REARR_SCORE_CAP = 8.0


@dataclass(frozen=True)
class UnifiedReaderConfig:
    d_model: int = 128
    n_heads: int = 4
    graph_layers: int = 4
    peak_layers: int = 4
    sparse_layers: int = 2
    arbiter_layers: int = 2
    ffn_mult: int = 3
    n_ce_grid: int = 4
    n_rearr_quad: int = 24
    rearr_dim: int = 64
    n_adducts: int = 32
    n_domains: int = len(DOMAINS)
    use_isotopes: bool = True
    iso_min_weight: float = 0.05
    rearrangement_branch: bool = True
    absence_weight: float = 0.25
    det_slope: float = 0.5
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


@dataclass
class UnifiedBatch:
    """Ragged multi-scan, multi-candidate batch consumed by SpecWorldUnifiedReaderArbiter."""

    # Unique candidate graphs (M molecules, atom width A_max)
    atom_feat: torch.Tensor          # (M, A_max, 9) int64
    atom_mask: torch.Tensor          # (M, A_max) bool
    pair_code: torch.Tensor          # (M, A_max, A_max) int64

    # Chunked fragments (multiple of FRAG_CHUNK per molecule -> slots = n_chunks * FRAG_CHUNK)
    frag_lo: torch.Tensor            # (F_slots,) int64
    frag_hi: torch.Tensor            # (F_slots,) int64
    frag_valid: torch.Tensor         # (F_slots,) bool
    frag_mol: torch.Tensor           # (F_slots,) int64 in [0, M)
    frag_formula: torch.Tensor       # (F_slots,) int64 in [0, U_tot)
    frag_cuts: torch.Tensor          # (F_slots,) int64 in [0, 3]
    frag_cut_feat: torch.Tensor      # (F_slots, 4) float32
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

    def to(self, device: torch.device | str, non_blocking: bool = False) -> UnifiedBatch:
        return UnifiedBatch(
            **{
                k: v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v
                for k, v in self.__dict__.items()
            }
        )


@dataclass
class UnifiedOutput:
    """Outputs of SpecWorldUnifiedReaderArbiter."""

    likelihood_score: torch.Tensor     # (B, K) float32 (Head A bilateral likelihood, -inf where invalid)
    arbiter_logit: torch.Tensor        # (B, K) float32 (Head B comparative logit, -inf where invalid)
    outside_db_logit: torch.Tensor     # (B,) float32
    outside_absent_logit: torch.Tensor # (B,) float32
    p_outside_db: torch.Tensor         # (B,) float32
    p_outside_absent: torch.Tensor     # (B,) float32
    observed_support: torch.Tensor     # (B, K) float32 (TIC-weighted explained posterior)
    ll_cut_only: torch.Tensor          # (B, K) float32 (exact bond-cleavage + isotope score, rearr=0)
    rearr_delta: torch.Tensor          # (B, K) float32 (likelihood_score - ll_cut_only)
    rearr_share: torch.Tensor          # (B, K) float32 (mean rearrangement mixture share)
    missing_mass: torch.Tensor         # (B, K) float32 (bilateral absent detectable mass)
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


class SharedGraphTrunk(nn.Module):
    """4-block width-128 graph encoder over unique resident/packed candidate graphs."""

    def __init__(self, cfg: UnifiedReaderConfig):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.atom_embs = nn.ModuleList(nn.Embedding(n, d) for n in ATOM_VOCAB)
        self.pair_bias = nn.Embedding(N_PAIR_CODES, cfg.n_heads)
        self.blocks = nn.ModuleList(
            PairBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.graph_layers)
        )
        self.norm = RMSNorm(d)
        self.mol_gate = nn.Linear(d, 1)

        # Fragment bitmask attention-pooling projections (reusing `fragment_pool`)
        self.pool_q = nn.Linear(d, cfg.n_heads, bias=False)
        self.pool_v = nn.Linear(d, d, bias=False)
        self.frag_proj = nn.Sequential(
            nn.Linear(3 * d + 8, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.formula_comp = nn.Sequential(
            nn.Linear(2 * N_ELEMENTS + 2, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.formula_norm = RMSNorm(d)

    def forward(self, batch: UnifiedBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(h_atom (M, A, d), h_mol (M, d), h_formula (U_tot, d), atom_mz_coord (M, A))`."""
        m, a_max = batch.atom_mask.shape
        d = self.cfg.d_model
        atom_mask = batch.atom_mask
        # Clamp indices defensively against any out-of-range padding values
        idx = torch.stack(
            [batch.atom_feat[..., i].long().clamp(0, sz - 1) for i, sz in enumerate(ATOM_VOCAB)],
            dim=-1,
        )
        x = embed_sum(idx, self.atom_embs)
        x = x.masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        any_atom = atom_mask.any(dim=-1, keepdim=True)
        safe_mask = atom_mask | (~any_atom & (torch.arange(a_max, device=atom_mask.device)[None, :] == 0))
        live_pairs = atom_mask[:, :, None] & atom_mask[:, None, :]
        pair_code = batch.pair_code.long().clamp(0, N_PAIR_CODES - 1).masked_fill(~live_pairs, 0)
        bias = self.pair_bias(pair_code).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~safe_mask[:, None, None, :], -1e4)

        for blk in self.blocks:
            x = blk(x, bias)
            x = x.masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        h_atom = self.norm(x).masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        # Attention-pooled molecule representation
        g_logits = self.mol_gate(h_atom).squeeze(-1).float().masked_fill(~safe_mask, -1e9)
        g_w = g_logits.softmax(dim=-1) * any_atom.float()
        h_mol = (g_w.unsqueeze(-1) * h_atom.float()).sum(dim=1).to(h_atom.dtype)

        # Fragment pooling via exact `fragment_pool` kernel (FP32 accumulation, zero FP16 overflow!)
        with torch.amp.autocast(h_atom.device.type, enabled=False):
            h32 = h_atom.float().contiguous()
            w_log = self.pool_q(h32).clamp(-10.0, 10.0)
            w_att = w_log.exp().masked_fill(~atom_mask.unsqueeze(-1), 0.0).contiguous()
            v32 = self.pool_v(h32).masked_fill(~atom_mask.unsqueeze(-1), 0.0)
            wv32 = (
                v32.view(m, a_max, self.cfg.n_heads, d // self.cfg.n_heads) * w_att.unsqueeze(-1)
            ).reshape(m, a_max, d).contiguous()
            frag_base = torch.zeros_like(batch.frag_lo, dtype=torch.int32)
            tok_mol = torch.arange(m, device=h_atom.device, dtype=torch.int32)[:, None].expand(m, a_max).reshape(-1).contiguous()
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
                output_dtype=h_atom.dtype,
            )

        cuts_oh = F.one_hot(batch.frag_cuts.long().clamp(0, 3), num_classes=4).to(pooled.dtype)
        frag_in = torch.cat((pooled, cuts_oh, batch.frag_cut_feat.to(pooled.dtype)), dim=-1)
        h_frag = self.frag_proj(frag_in).masked_fill(~batch.frag_valid.unsqueeze(-1), 0.0)

        # Group fragment states into neutral formula states (U_tot, d)
        u_tot = batch.formula_mass.shape[0]
        valid_f = batch.frag_valid
        safe_ff = batch.frag_formula.long().clamp(0, max(0, u_tot - 1))
        with torch.amp.autocast(h_atom.device.type, enabled=False):
            f_sum = segment_pool(
                h_frag.float().masked_fill(~valid_f.unsqueeze(-1), 0.0),
                safe_ff.masked_fill(~valid_f, u_tot),
                u_tot,
            )
            f_cnt = segment_pool(
                valid_f.float().unsqueeze(-1),
                safe_ff.masked_fill(~valid_f, u_tot),
                u_tot,
            ).clamp_min(1.0)
            f_mean = f_sum / f_cnt

            # Neutral formula composition + mass embedding
            fc = batch.formula_counts.float()
            fm = batch.formula_mass.float().clamp_min(0.0)
            comp_in = torch.cat(
                (fc / 10.0, torch.log1p(fc), torch.log1p(fm).unsqueeze(-1) / 7.0, torch.log1p(f_cnt) / 3.0),
                dim=-1,
            )

        h_formula = self.formula_norm(f_mean.to(h_atom.dtype) + self.formula_comp(comp_in.to(h_atom.dtype)))

        # Per-atom expected fragment mass coordinate (pure FP32, strictly zero FP16 overflow!)
        with torch.amp.autocast(h_atom.device.type, enabled=False):
            el_idx = batch.atom_feat[..., 0].long().clamp(0, N_ELEMENTS - 1)
            el_mass = torch.tensor(ELEMENT_MASSES, device=h_atom.device, dtype=torch.float32)
            atom_self_mass = el_mass[el_idx].masked_fill(~atom_mask, 0.0)
            # Neighborhood mass within 2 bonds from pair_code (spd = pair_code // N_BOND_CODES)
            spd = batch.pair_code.long() // N_BOND_CODES
            near2 = ((spd <= 2) & live_pairs).float()
            atom_mz_coord = (near2 @ atom_self_mass.unsqueeze(-1)).squeeze(-1).masked_fill(~atom_mask, 0.0)

        return h_atom, h_mol, h_formula, atom_mz_coord


class SharedPeakTrunk(nn.Module):
    """4-block width-128 ragged multi-scan peak transformer with neutral-loss MassRoPE."""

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
        # Pairwise scan relation codes: 0=same_scan, 1=diff_scan_same_pol, 2=diff_pol, 3=pad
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
        """Return `(h_peak_bag (B,P,d), h_scan (U_scans,d), h_bag (B,d), s_meta (U_scans,d), ce_feats (U_scans,7))`."""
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

        # Pairwise scan relation bias (strictly zero-leak across padded peaks!)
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

        # MassRoPE: even heads rotate by peak m/z, odd heads rotate by neutral loss (pmz - mz)
        mz_cos, mz_sin = self.rope.angles(p_mz)
        nl_cos, nl_sin = self.rope.angles(p_nl)
        cos = torch.where(self.loss_heads, nl_cos, mz_cos)
        sin = torch.where(self.loss_heads, nl_sin, mz_sin)

        for blk in self.blocks:
            x = blk(x, bias, (self.rope, cos, sin))
            x = x.masked_fill(~p_valid.unsqueeze(-1), 0.0)

        h_peak_bag = self.norm(x).masked_fill(~p_valid.unsqueeze(-1), 0.0)

        # Pool per-scan and per-bag summaries (strictly candidate-blind!)
        with torch.amp.autocast(dev.type, enabled=False):
            flat_h = h_peak_bag.float().reshape(b * p_bag, -1)
            flat_w = p_w.reshape(b * p_bag)
            flat_s = p_scan.reshape(b * p_bag).masked_fill(~p_valid.reshape(b * p_bag), u_scans)
            s_sum = segment_pool(flat_h * flat_w.unsqueeze(-1), flat_s, u_scans)
            s_den = segment_pool(flat_w.unsqueeze(-1), flat_s, u_scans).clamp_min(1e-6)
            h_scan = (s_sum / s_den).masked_fill(~batch.scan_valid.unsqueeze(-1), 0.0)

            # Pool scans -> bag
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
    """Strictly candidate-invariant CE prior, bag/scan effects, detection curve, and shared background."""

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

        # Low-DOF per-domain physical calibration parameters
        nd = cfg.n_domains
        self.offset_ppm = nn.Parameter(torch.zeros(nd, 2))
        self.log_sigma_ppm = nn.Parameter(torch.full((nd,), math.log(4.0)))
        self.log_sigma_abs = nn.Parameter(torch.full((nd,), math.log(5e-4)))
        self.trans_w = nn.Parameter(torch.zeros(nd, 4))
        self.floor_shift = nn.Parameter(torch.zeros(nd))
        # Precursor isotope transmission relative to M+0 (log scale)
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
            pi_ce = pi_ce_logits.softmax(dim=-1)

        bag_eff = self.bag_effect(h_bag)
        scan_eff = self.scan_effect(torch.cat((h_scan, s_meta, bag_eff[batch.scan_bag.long()]), dim=-1))
        scan_eff = scan_eff.masked_fill(~batch.scan_valid.unsqueeze(-1), 0.0)

        # Shared scan-level background logit per bag peak
        p_scan = batch.bag_peak_scan.long().clamp(0, max(0, u_scans - 1))
        h_scan_p = safe_gather(h_scan, p_scan.reshape(-1)).view(b, p_bag, d)
        bg_in = torch.cat((h_peak_bag, h_scan_p, batch.bag_peak_feat.to(h_peak_bag.dtype)), dim=-1)
        bg_raw = self.bg_head(bg_in).squeeze(-1).float()
        t_bg_bag = NOISE_GATE_BOUND * torch.tanh(bg_raw / NOISE_GATE_BOUND)
        t_bg_bag = t_bg_bag.masked_fill(~batch.bag_peak_valid, 0.0)

        # Scan-level detection floor anchored to observed intensity floor (breakdown col 8)
        obs_floor = batch.scan_breakdown[:, 8].float().clamp(-10.0, -1.0)
        det_floor = (obs_floor + self.floor_shift[dom].float().clamp(-3.0, 3.0)).clamp(-11.0, -1.0)

        return {
            "pi_ce_logits": pi_ce_logits,
            "pi_ce": pi_ce,
            "bag_eff": bag_eff,
            "scan_eff": scan_eff,
            "t_bg_bag": t_bg_bag,
            "trans_w": self.trans_w[dom].float(),
            "det_floor": det_floor,
            "offset_ppm": self.offset_ppm.float().clamp(-25.0, 25.0),
            "log_sigma_ppm": self.log_sigma_ppm.float().clamp(math.log(0.25), math.log(40.0)),
            "log_sigma_abs": self.log_sigma_abs.float().clamp(math.log(5e-5), math.log(0.01)),
            "iso_log_t1": self.iso_log_t1[dom].float().clamp(-6.0, 0.5),
            "iso_log_t2": self.iso_log_t2[dom].float().clamp(-8.0, 0.5),
        }


class SparsePeakIonAtomBlock(nn.Module):
    """One sparse peak-to-ion/atom attention block on native exact matched edges.

    Uses factorized edge K/V projections (evaluating `q^T W_ek e` in 8-dim edge space and
    applying `W_ev` AFTER peak pooling) and only runs FFN/feedback on active matched peaks
    and active matched rows — cutting memory ~8x and removing all wasted unmatched work.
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
        self.ffn = Relu2FFN(d, ffn_mult)
        self.ion_fb = nn.Sequential(
            nn.Linear(d, d, bias=False),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d, bias=False),
        )
        nn.init.zeros_(self.ion_fb[-1].weight)

    def forward(
        self,
        z_peak: torch.Tensor,          # (Q, d)
        h_peak_ctx: torch.Tensor,      # (Q, d)
        h_node: torch.Tensor,          # (N_nodes, d) — ONLY unique active nodes!
        ep: torch.Tensor,              # (E_v,) int64 in [0, Q)
        enode: torch.Tensor,           # (E_v,) int64 in [0, N_nodes)
        edge_attr: torch.Tensor,       # (E_v, edge_dim) float32
        peak_w: torch.Tensor,          # (Q,) float32
        active_peaks: torch.Tensor,    # (Q_act,) int64 indices of peaks with >=1 edge
        ep_local: torch.Tensor,        # (E_v,) int64 in [0, Q_act)
        update_nodes: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_act = active_peaks.numel()
        n_nodes = h_node.shape[0]
        if ep.numel() == 0 or q_act == 0:
            return z_peak, h_node

        h_n, hd = self.n_heads, self.head_dim
        # Project ONLY active peaks (skips all unmatched peaks!)
        q_in = self.peak_norm(z_peak[active_peaks] + h_peak_ctx[active_peaks])
        q_act_h = self.q_proj(q_in).view(q_act, h_n, hd)
        q_act_h = F.rms_norm(q_act_h, (hd,), eps=1e-6)

        # Project ONLY active unique nodes!
        k_node, v_node = self.kv_proj(self.ion_norm(h_node)).chunk(2, dim=-1)
        k_node = F.rms_norm(k_node.view(n_nodes, h_n, hd), (hd,), eps=1e-6)
        v_node = v_node.view(n_nodes, h_n, hd)

        # Factorized edge key query in 8-dim edge space (Q_act, H, edge_dim)
        eq_act = torch.einsum("qhd,hde->qhe", q_act_h, self.edge_k.to(q_act_h.dtype))

        with torch.amp.autocast(z_peak.device.type, enabled=False):
            q_e = safe_gather(q_act_h, ep_local, presorted=True).float()
            k_e = safe_gather(k_node, enode).float()
            ea = edge_attr.float()
            node_dot = (q_e * k_e).sum(dim=-1)
            eq_e = safe_gather(eq_act, ep_local, presorted=True).float()
            edge_dot = (eq_e * ea.unsqueeze(1)).sum(dim=-1)
            logits = (node_dot + edge_dot) / math.sqrt(hd)  # (E_v, H)

            top = logits.new_full((q_act, h_n), -1e9).scatter_reduce(
                0, ep_local.unsqueeze(-1).expand(-1, h_n), logits.detach(), reduce="amax", include_self=True
            )
            w_un = torch.exp((logits - top[ep_local]).clamp(-30.0, 0.0))
            den = segment_pool(w_un, ep_local, q_act, presorted=True).clamp_min(1e-12)
            att = (w_un / safe_gather(den, ep_local, presorted=True)).unsqueeze(-1)  # (E_v, H, 1)

            v_e = safe_gather(v_node, enode).float()
            agg_v = segment_pool((v_e * att).reshape(-1, h_n * hd), ep_local, q_act, presorted=True).view(q_act, h_n, hd)
            agg_e = segment_pool(
                (ea.unsqueeze(1) * att).reshape(-1, h_n * self.edge_dim), ep_local, q_act, presorted=True
            ).view(q_act, h_n, self.edge_dim)
            agg = (agg_v + torch.einsum("qhe,hde->qhd", agg_e, self.edge_v.float())).reshape(q_act, self.d)

        z_act = z_peak[active_peaks] + self.out(agg.to(z_peak.dtype))
        z_act = z_act + self.ffn(z_act)
        z_next = z_peak.clone()
        z_next[active_peaks] = z_act

        h_node_next = h_node
        if update_nodes:
            with torch.amp.autocast(z_peak.device.type, enabled=False):
                w_e = peak_w[ep].float()
                z_e = safe_gather(z_act, ep_local, presorted=True).float()
                n_sum = segment_pool(z_e * w_e.unsqueeze(-1), enode, n_nodes)
                n_den = segment_pool(w_e.unsqueeze(-1), enode, n_nodes).clamp_min(1e-6)
                n_msg = (n_sum / n_den).to(h_node.dtype)
            h_node_next = h_node + self.ion_fb(n_msg)
        return z_next, h_node_next


class ExactKeyComparativeArbiter(nn.Module):
    """Permutation-equivariant comparative arbiter across all K canonical metric_key candidates + 2 outside states."""

    def __init__(self, cfg: UnifiedReaderConfig, scalar_dim: int = 12):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.cand_in = nn.Sequential(
            nn.Linear(2 * d + scalar_dim, d),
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
        # Pairwise relation bias among (K + 2) tokens:
        # 0=same_formula_cand, 1=diff_formula_cand, 2=cand_to_outside, 3=outside_self, 4=pad
        self.rel_bias = nn.Embedding(5, cfg.n_heads)
        self.blocks = nn.ModuleList(
            PairBiasTransformerBlock(d, cfg.n_heads, cfg.ffn_mult) for _ in range(cfg.arbiter_layers)
        )
        self.norm = RMSNorm(d)
        self.arbiter_delta = nn.Linear(d, 1)
        nn.init.zeros_(self.arbiter_delta.weight)
        nn.init.zeros_(self.arbiter_delta.bias)
        self.alpha_lik = nn.Parameter(torch.tensor(1.0))
        self.out_db_head = nn.Linear(d, 1)
        self.out_abs_head = nn.Linear(d, 1)

    def forward(
        self,
        z_cand_all: torch.Tensor,      # (B, K, d)
        z_cand_diag: torch.Tensor,     # (B, K, d)
        scalars: torch.Tensor,         # (B, K, scalar_dim) float32
        likelihood_score: torch.Tensor, # (B, K) float32 (-inf where invalid)
        h_bag: torch.Tensor,           # (B, d)
        bag_summary: torch.Tensor,     # (B, 8) float32
        cand_valid: torch.Tensor,      # (B, K) bool
        cand_formula_id: torch.Tensor, # (B, K) int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, k, d = z_cand_all.shape
        dev = z_cand_all.device

        cand_tok = self.cand_in(
            torch.cat((z_cand_all, z_cand_diag, scalars.to(z_cand_all.dtype)), dim=-1)
        ).masked_fill(~cand_valid.unsqueeze(-1), 0.0)

        # Strictly CE-presence-invariant bag summary for [OUT_DB] and [OUT_ABSENT]:
        # pool matched candidate states (NEVER raw `h_bag` which carries scan CE-presence metadata!)
        n_v = cand_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        cand_pool = (cand_tok.float().sum(dim=1) / n_v).to(cand_tok.dtype)
        ctx_db, ctx_abs = self.bag_ctx_proj(
            torch.cat((cand_pool, bag_summary.to(cand_tok.dtype)), dim=-1)
        ).chunk(2, dim=-1)
        t_db = (self.out_db_tok.to(cand_tok.dtype) + ctx_db).unsqueeze(1)
        t_abs = (self.out_abs_tok.to(cand_tok.dtype) + ctx_abs).unsqueeze(1)

        tokens = torch.cat((cand_tok, t_db, t_abs), dim=1)  # (B, K + 2, d)
        tok_valid = torch.cat((cand_valid, cand_valid.new_ones((b, 2))), dim=1)  # (B, K + 2)

        # Build strictly permutation-equivariant relation codes for (K + 2) x (K + 2)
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

        delta = self.arbiter_delta(c_out).squeeze(-1).float()
        # Detach likelihood_score here so Head B's discriminative loss never corrupts Head A calibration!
        safe_lik = likelihood_score.detach().float().masked_fill(~cand_valid, 0.0)
        alpha = F.softplus(self.alpha_lik.float())
        arbiter_logit = (alpha * safe_lik + delta).masked_fill(~cand_valid, -torch.inf)
        out_db_logit = self.out_db_head(db_out).squeeze(-1).float()
        out_abs_logit = self.out_abs_head(abs_out).squeeze(-1).float()

        # Joint (K + 2)-way softmax over all distinct canonical metric_key candidates + 2 outside states
        # Sort candidate logits before logsumexp for exact order-invariant floating-point summation!
        sorted_c = arbiter_logit.sort(dim=-1).values
        joint = torch.cat((sorted_c, out_db_logit.unsqueeze(-1), out_abs_logit.unsqueeze(-1)), dim=-1)
        lse = joint.logsumexp(dim=-1)
        p_outside_db = (out_db_logit - lse).exp()
        p_outside_absent = (out_abs_logit - lse).exp()

        return arbiter_logit, out_db_logit, out_abs_logit, p_outside_db, p_outside_absent


class SpecWorldUnifiedReaderArbiter(nn.Module):
    """Unified Shared Spectrum Reader & Exact-Key Arbiter."""

    def __init__(self, cfg: UnifiedReaderConfig | None = None):
        super().__init__()
        self.cfg = cfg or UnifiedReaderConfig()
        d = self.cfg.d_model

        self.graph_trunk = SharedGraphTrunk(self.cfg)
        self.peak_trunk = SharedPeakTrunk(self.cfg)
        self.scan_prior = ScanPhysicsPrior(self.cfg)

        # Head A: Factorized molecule-once CE-grid emission + rank-16 scan/carrier/bag interaction!
        # Encodes intrinsic bond-cleavage propensities ONCE per unique neutral formula `U_tot`
        # (3x faster in training, ~10x faster at 16-scan serving!) + scan-level modulation.
        self.item_mlp = nn.Sequential(
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            RMSNorm(d),
            nn.SiLU(),
        )
        self.item_out = nn.Linear(d, self.cfg.n_ce_grid * ITEMS)
        self.mol_scan_key = nn.Linear(d, 16, bias=False)
        self.scan_item_bias = nn.Linear(d, self.cfg.n_ce_grid * ITEMS)
        self.scan_mol_query = nn.Linear(d, 16 * self.cfg.n_ce_grid, bias=False)
        nn.init.zeros_(self.scan_item_bias.weight)
        nn.init.zeros_(self.scan_item_bias.bias)

        # Competing normalized atom-conditioned rearrangement channel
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
        self.register_buffer(
            "rearr_quad_frac",
            torch.linspace(0.08, 0.98, self.cfg.n_rearr_quad, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("iso_table", torch.tensor(ISO_TABLE_NP, dtype=torch.float64), persistent=False)

        # 2 Sparse Peak-to-Ion/Atom attention blocks
        self.sparse_blocks = nn.ModuleList(
            SparsePeakIonAtomBlock(d, self.cfg.n_heads, edge_dim=8, ffn_mult=self.cfg.ffn_mult)
            for _ in range(self.cfg.sparse_layers)
        )

        # Head B: Exact-Key Comparative Arbiter
        self.arbiter = ExactKeyComparativeArbiter(self.cfg, scalar_dim=12)

    def _rearr_rope(self, x: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
        phase = mass.float().unsqueeze(-1) * self.rearr_freqs
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)

    def _expand_molecule_isotopes(
        self, batch: UnifiedBatch
    ) -> dict[str, torch.Tensor]:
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
            sums = isotope_sums(counts, self.iso_table)  # (U_tot, 6)
            w1, w2 = iso_weights(sums)
            c1, c2 = iso_centroids(sums)

            # Molecule precursor counts = max-mass neutral formula per molecule (approximate parent)
            # In MolStore, neutral formula with max mass is the intact precursor formula!
            mol_last_u = (batch.formula_off[1:] - 1).clamp_min(0).long()
            prec_sums = sums[mol_last_u]  # (M, 6)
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
                }

            thr = float(self.cfg.iso_min_weight)
            keep1 = w1 >= thr
            keep2 = w2 >= thr
            idx1 = torch.nonzero(keep1, as_tuple=False).squeeze(-1)
            idx2 = torch.nonzero(keep2, as_tuple=False).squeeze(-1)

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

            # Sort strictly by (mol ASC, sub_mass ASC) so every instance has nondecreasing row_mass!
            # Use lex-key on (mol, mass) via stable two-pass argsort.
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
            }

    def _compute_rearrangement(
        self,
        batch: UnifiedBatch,
        h_atom: torch.Tensor,          # (M, A, d)
        h_mol: torch.Tensor,           # (M, d)
        atom_mz_coord: torch.Tensor,   # (M, A) float32
        scan_eff: torch.Tensor,        # (U_scans, d)
        src_bag: torch.Tensor,         # (B,) int64
        inst_b: torch.Tensor,          # (N_inst,)
        inst_k: torch.Tensor,          # (N_inst,)
        inst_mol: torch.Tensor,        # (N_inst,)
        inst_scan: torch.Tensor,       # (N_inst,)
        local_s: torch.Tensor,         # (N_inst,) local scan index within bag
        peak_inst: torch.Tensor,       # (Q_real,)
        peak_bag_flat: torch.Tensor,   # (Q_real,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast single-SDPA normalized, atom-conditioned competing rearrangement density and share.

        Computes observed peak scores AND `M_quad` quadrature scores for all `(B, K)` candidates
        in ONE batched SDPA call (zero per-peak atom gathers!). Guaranteed `integral p_rearr(m) dm = 1`.
        """
        b, k = batch.cand_valid.shape
        p_bag = batch.bag_peak_valid.shape[1]
        n_inst = inst_mol.shape[0]
        q_real = peak_inst.shape[0]
        dev = h_atom.device
        a_max = h_atom.shape[1]
        rd = self.cfg.rearr_dim
        m_quad = self.cfg.n_rearr_quad

        # Per-instance share competing directly against bond-cleavage mass (1 - r_share)
        h_atom_f = h_atom.float()
        h_mol_f = h_mol.float()
        scan_eff_f = scan_eff.float()
        r_logit = self.rearr_share(
            torch.cat((safe_gather(h_mol_f, inst_mol), safe_gather(scan_eff_f, inst_scan)), dim=-1)
        ).squeeze(-1).float()
        r_share = torch.sigmoid(r_logit).clamp(1e-5, 0.85)  # (N_inst,)

        if q_real == 0 or n_inst == 0:
            return h_atom.new_zeros((q_real,), dtype=torch.float32), r_share

        # Precompute atom keys/values ONCE per unique molecule (M, A, rd)
        atom_mask = batch.atom_mask
        any_atom = atom_mask.any(dim=-1, keepdim=True)
        safe_atom = atom_mask | (~any_atom & (torch.arange(a_max, device=dev)[None, :] == 0))
        k_atom = self._rearr_rope(self.rearr_atom_k(h_atom_f), -atom_mz_coord)  # (M, A, rd)
        v_atom = self.rearr_atom_v(h_atom_f).masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        # Build observed-peak queries ONCE per source bag (B, P_bag, rd)
        src_p_valid = batch.bag_peak_valid[src_bag]
        src_p_scan = batch.bag_peak_scan[src_bag].long().clamp(0, max(0, scan_eff_f.shape[0] - 1))
        src_p_mz = batch.bag_peak_mz[src_bag].float().masked_fill(~src_p_valid, 0.0)
        src_p_pmz = batch.scan_pmz[src_p_scan].float().clamp_min(1.0)
        src_p_nl = (src_p_pmz - src_p_mz).clamp_min(0.0).masked_fill(~src_p_valid, 0.0)
        obs_feat = torch.stack(
            (
                (src_p_mz / src_p_pmz).masked_fill(~src_p_valid, 0.0),
                src_p_nl / 100.0,
                torch.log1p(src_p_mz) / 7.0,
                torch.log1p(src_p_nl) / 7.0,
            ),
            dim=-1,
        )
        q_obs_bag = self.rearr_query(torch.cat((scan_eff_f[src_p_scan], obs_feat), dim=-1))
        q_obs_bag = self._rearr_rope(q_obs_bag, src_p_nl)  # (B, P_bag, rd)

        # Build quadrature queries ONCE per source bag (B, S_max * M_quad, rd)
        s_lo = batch.bag_scan_off[src_bag]
        s_hi = batch.bag_scan_off[src_bag + 1]
        n_s_bag = (s_hi - s_lo).clamp_min(0)
        s_max = max(1, int(n_s_bag.max().item()))
        s_offs = torch.arange(s_max, device=dev, dtype=torch.int64)[None, :]  # (1, S_max)
        s_valid_grid = s_offs < n_s_bag[:, None]
        s_ids_grid = (s_lo[:, None] + s_offs).clamp(0, max(0, scan_eff_f.shape[0] - 1))  # (B, S_max)

        pmz_g = batch.scan_pmz[s_ids_grid].float().clamp_min(1.0)  # (B, S_max)
        mz_q = pmz_g[:, :, None] * self.rearr_quad_frac[None, None, :]  # (B, S_max, M_quad)
        nl_q = (pmz_g[:, :, None] - mz_q).clamp_min(0.0)
        q_feat = torch.stack(
            (
                mz_q / pmz_g[:, :, None],
                nl_q / 100.0,
                torch.log1p(mz_q) / 7.0,
                torch.log1p(nl_q) / 7.0,
            ),
            dim=-1,
        )
        s_eff_g = scan_eff_f[s_ids_grid].unsqueeze(2).expand(-1, -1, m_quad, -1)
        q_quad_bag = self.rearr_query(torch.cat((s_eff_g, q_feat), dim=-1))
        q_quad_bag = self._rearr_rope(q_quad_bag, nl_q).reshape(b, s_max * m_quad, rd)

        # Concatenate observed + quadrature queries -> ONE fast batched SDPA over all (B, K) candidates!
        q_all_bag = torch.cat((q_obs_bag, q_quad_bag), dim=1)  # (B, P_bag + S_max*M_quad, rd)
        q_all = q_all_bag[:, None, :, :].expand(b, k, -1, -1).reshape(b * k, -1, rd)
        flat_mol = batch.cand_mol.reshape(b * k).long()
        k_bk = safe_gather(k_atom, flat_mol)      # (B*K, A, rd)
        v_bk = safe_gather(v_atom, flat_mol)      # (B*K, A, rd)
        m_bk = safe_atom[flat_mol]   # (B*K, A)

        # Cast to bf16 on CUDA for Tensor Core Flash/SDPA (keeping score + logsumexp in fp32!)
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

        sc_obs_grid = sc_all[:, :, :p_bag]                                      # (B, K, P_bag)
        sc_quad_grid = sc_all[:, :, p_bag:].view(b, k, s_max, m_quad)           # (B, K, S_max, M_quad)
        log_z_grid = torch.logsumexp(sc_quad_grid, dim=-1) - math.log(m_quad)   # (B, K, S_max)

        # Index exact observed peak scores and scan log_Z for every physical peak instance
        p_b = inst_b[peak_inst]
        p_k = inst_k[peak_inst]
        p_ls = local_s[peak_inst]
        p_local = peak_bag_flat % p_bag
        p_scan = inst_scan[peak_inst]
        log_p_rearr = sc_obs_grid[p_b, p_k, p_local] - log_z_grid[p_b, p_k, p_ls] - batch.scan_log_range[p_scan].float()
        return log_p_rearr, r_share

    def _run_core(
        self,
        batch: UnifiedBatch,
        h_atom: torch.Tensor,
        h_mol: torch.Tensor,
        h_formula: torch.Tensor,
        atom_mz_coord: torch.Tensor,
        iso_info: dict[str, torch.Tensor],
        h_peak_bag: torch.Tensor,
        h_scan: torch.Tensor,
        h_bag: torch.Tensor,
        prior: dict[str, torch.Tensor],
        domain_ids: torch.Tensor,
        *,
        use_rearr: bool,
        bag_spec_map: torch.Tensor | None = None,
    ) -> UnifiedOutput:
        """Run exact matching, Head A physics + rearrangement, 2 sparse blocks, and Head B arbiter.

        `bag_spec_map` (optional `(B,)` int64 permutation) pairs bag `b`'s candidate graphs with
        bag `bag_spec_map[b]`'s already-encoded scans/peaks for zero-overhead SwapGuard training!
        """
        b, k = batch.cand_valid.shape
        p_bag = batch.bag_peak_valid.shape[1]
        d = self.cfg.d_model
        dev = h_atom.device

        if bag_spec_map is None:
            src_bag = torch.arange(b, device=dev, dtype=torch.int64)
        else:
            src_bag = bag_spec_map.long()

        # Build physical (bag, cand, scan) instances
        # Scan range per bag (from src_bag)
        s_lo = batch.bag_scan_off[src_bag]
        s_hi = batch.bag_scan_off[src_bag + 1]
        n_scans_bag = (s_hi - s_lo).clamp_min(0)  # (B,)

        # Expand valid (b, k) candidates x scans of src_bag[b]
        valid_bk = torch.nonzero(batch.cand_valid, as_tuple=False)  # (N_bk, 2)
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
        inst_scan = s_lo[inst_b] + local_s  # global scan index in [0, U_scans)

        # Expand isotope sub-rows per instance (guaranteed contiguous by row_spec & nondecreasing row_mass!)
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
        # Pre-index valid peaks per unique scan (U_scans)
        u_scans = batch.scan_pmz.shape[0]
        p_valid_flat = batch.bag_peak_valid.reshape(-1)
        p_idx_valid = torch.nonzero(p_valid_flat, as_tuple=False).squeeze(-1)  # indices into (B * P_bag)
        p_scan_valid = batch.bag_peak_scan.reshape(-1)[p_idx_valid].long()
        # Sort valid bag peaks by global scan ID so each scan has a contiguous slice
        p_ord = torch.argsort(p_scan_valid, stable=True)
        u_peak_flat = p_idx_valid[p_ord]  # maps unique peak u_p -> flat index in (B * P_bag)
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
        peak_bag_flat = u_peak_flat[peak_u_idx]  # flat index into (B * P_bag)

        # Pad (S, R, Q) to power-of-2 buckets on CUDA (strictly > real counts so dummy slots exist)
        # so Triton's `R`/`Q`/`S`/`capacity` `tl.constexpr` kernels compile only ~4 times total
        # instead of recompiling & leaking host RAM on every step!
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
        precomputed_match, eff_edges, eff_hits, match_stats = compact_match_exact(
            match_batch, edges=est_edges, hits=16, max_hits=32, min_edges_bucket=32768
        )
        if match_stats["edge_overflow_remaining"] > 0 or match_stats["hit_overflow_remaining"] > 0:
            raise RuntimeError(f"Unresolved compact_match_exact overflow: {match_stats}")

        # --- Head A: Factorized molecule-once CE-marginalized bond-cleavage + isotope logits ---
        # Compute intrinsic (U_tot, G, ITEMS) logits ONCE per unique formula (not per scan!)
        h_u_item = self.item_mlp(h_formula)
        with torch.amp.autocast(dev.type, enabled=False):
            mol_raw_g = self.item_out(h_u_item.float()).view(h_formula.shape[0], self.cfg.n_ce_grid, ITEMS)
            mol_k = self.mol_scan_key(h_u_item.float())  # (U_tot, 16)
        sub_base_u = iso_info["sub_base_u"][row_sub]  # (r_real,)
        sub_order = iso_info["sub_order"][row_sub].long()  # (r_real,)

        mono_mask = sub_order == 0
        mono_idx = torch.nonzero(mono_mask, as_tuple=False).squeeze(-1)
        mol_u_len = batch.formula_off[1:] - batch.formula_off[:-1]
        inst_u_len = mol_u_len[inst_mol]
        mono_inst_off = torch.zeros(n_inst + 1, device=dev, dtype=torch.int64)
        mono_inst_off[1:] = inst_u_len.cumsum(0)
        r_mono = int(mono_inst_off[-1].item())
        mono_spec = torch.repeat_interleave(torch.arange(n_inst, device=dev, dtype=torch.int64), inst_u_len)
        mono_u = batch.formula_off[inst_mol[mono_spec]] + (
            torch.arange(r_mono, device=dev, dtype=torch.int64) - mono_inst_off[mono_spec]
        )
        sub_to_mono = mono_inst_off[row_spec_real.long()] + (sub_base_u - batch.formula_off[inst_mol[row_spec_real.long()]])

        scan_eff = prior["scan_eff"]
        iv_all = precomputed_match[0]["item_valid"] if len(precomputed_match) == 2 else precomputed_match[0]
        iv_mono = torch.zeros(r_mono, device=dev, dtype=torch.int64)
        iv_mono[sub_to_mono[mono_idx]] = iv_all[:r_real][mono_idx]
        bits = torch.arange(ITEMS, device=dev, dtype=torch.int64)
        valid_mono = ((iv_mono[:, None] >> bits[None, :]) & 1) != 0  # (r_mono, ITEMS)
        m_scan = inst_scan[mono_spec]
        rho_mono = (batch.formula_mass[mono_u].float() / batch.scan_pmz[m_scan].float().clamp_min(1.0)).clamp(0.0, 1.2)

        with torch.amp.autocast(dev.type, enabled=False):
            scan_b = self.scan_item_bias(scan_eff.float()).view(scan_eff.shape[0], self.cfg.n_ce_grid, ITEMS)
            scan_q = self.scan_mol_query(scan_eff.float()).view(scan_eff.shape[0], self.cfg.n_ce_grid, 16)

        def _emit_log_p_mix(
            m_raw: torch.Tensor,
            m_key: torch.Tensor,
            s_bias: torch.Tensor,
            s_q: torch.Tensor,
            tw_all: torch.Tensor,
            pi_ce_all: torch.Tensor,
        ) -> torch.Tensor:
            with torch.amp.autocast(dev.type, enabled=False):
                # Low-rank formula x scan/CE modulation (r_mono, G) using zero-atomic safe_gather!
                mod = (safe_gather(m_key, mono_u).unsqueeze(1) * safe_gather(s_q, m_scan)).sum(dim=-1) / 4.0
                dr = rho_mono - 0.5
                tw = safe_gather(tw_all, m_scan)
                tr = (
                    tw[:, 0] * dr
                    + tw[:, 1] * (dr * dr)
                    + tw[:, 2] * (dr * dr * dr)
                    + tw[:, 3] * (torch.log(rho_mono.clamp_min(0.05)) - math.log(0.5))
                ).clamp(-6.0, 6.0)
                rg = safe_gather(m_raw, mono_u) + safe_gather(s_bias, m_scan) + (mod + tr[:, None]).unsqueeze(-1)
                rg = LOGIT_CAP * torch.tanh(rg / LOGIT_CAP)
                mg = rg.masked_fill(~valid_mono[:, None, :], -1e9)
                rm = mg.amax(dim=-1)
                im = rm.new_full((n_inst, self.cfg.n_ce_grid), -1e9).scatter_reduce(
                    0, mono_spec.unsqueeze(-1).expand(-1, self.cfg.n_ce_grid), rm, reduce="amax", include_self=True
                )
                im_s = torch.where(im > -1e8, im, 0.0).detach()
                eg = torch.exp((mg - im_s[mono_spec, :, None]).clamp(-40.0, 0.0)) * valid_mono[:, None, :].float()
                zg = segment_pool(eg.sum(dim=-1), mono_spec, n_inst, presorted=True).clamp_min(1e-30)
                pg = eg / safe_gather(zg, mono_spec, presorted=True).unsqueeze(-1)
                pi_i = safe_gather(pi_ce_all, inst_scan)
                pm = (pg * safe_gather(pi_i, mono_spec, presorted=True).unsqueeze(-1)).sum(dim=1)
                return torch.log(pm.clamp_min(1e-30)).masked_fill(~valid_mono, -1e9)

        if torch.is_grad_enabled() and r_mono > 0:
            log_p_mix = rematerialize(
                _emit_log_p_mix, mol_raw_g, mol_k, scan_b, scan_q, prior["trans_w"], prior["pi_ce"], use_reentrant=False
            )
        else:
            log_p_mix = _emit_log_p_mix(mol_raw_g, mol_k, scan_b, scan_q, prior["trans_w"], prior["pi_ce"])

        with torch.amp.autocast(dev.type, enabled=False):
            # Distribute to M+0/M+1/M+2 sub-rows with exact isotope log-shares!
            lpm_sub = safe_gather(log_p_mix, sub_to_mono)
            if self.cfg.use_isotopes:
                r_scan = inst_scan[row_spec_real.long()]
                iso_shares = order_log_shares(
                    (iso_info["u_w1"][sub_base_u], iso_info["u_w2"][sub_base_u]),
                    (iso_info["u_lw1"][sub_base_u], iso_info["u_lw2"][sub_base_u]),
                    safe_gather(prior["iso_log_t1"].unsqueeze(-1), r_scan).squeeze(-1),
                    safe_gather(prior["iso_log_t2"].unsqueeze(-1), r_scan).squeeze(-1),
                )  # (r_real, 3)
                sub_iso_log = iso_shares.gather(-1, sub_order.unsqueeze(-1)).squeeze(-1)  # (r_real,)
                row_logits_real = lpm_sub + sub_iso_log[:, None]
            else:
                row_logits_real = lpm_sub

            row_logits = torch.cat(
                (row_logits_real, torch.zeros((pad_r, ITEMS), device=dev, dtype=torch.float32)), dim=0
            ).contiguous()

            # Shared scan-level background logit per peak instance
            t_bg_real = safe_gather(prior["t_bg_bag"].reshape(-1, 1), peak_bag_flat).squeeze(-1).float()
            t_bg = torch.cat((t_bg_real, torch.zeros(pad_q, device=dev, dtype=torch.float32))).contiguous()

            ml_out = match_likelihood(
                match_batch,
                row_logits,
                t_bg,
                prior["offset_ppm"],
                prior["log_sigma_ppm"],
                prior["log_sigma_abs"],
                edges=eff_edges,
                hits=eff_hits,
                per_peak=True,
                edge_table=True,
                peak_signal=True,
                precomputed_match=precomputed_match,
            )

            peak_sig_cut_raw = ml_out["peak_signal"][:q_real]  # (Q_real,) log signal density (bond-cut + isotopes)
            # Replace -inf on unmatched peaks with -100.0 (exp(-100) == 0 in fp32) so autograd never hits -inf - (-inf)
            peak_sig_cut = torch.where(torch.isfinite(peak_sig_cut_raw), peak_sig_cut_raw, -100.0)
            ep_raw = ml_out["e_peak"].long()
            ei_raw = ml_out["e_item"].long()
            dm_raw = ml_out["e_dmz"].float()
            emz_raw = ml_out["e_mz"].float()
            n_edges_t = ml_out["edges"]
            e_valid = (ep_raw < q_real) & (ei_raw < r_real * ITEMS)

            # Bilateral absent-peak detectable mass via exact `item_presence` on monoisotopic anchors!
            # `log_p_mix` is ALREADY normalized across valid monoisotopic items per instance -> zero extra 2x sub-row exp/scatter!
            pres_words = item_presence(ml_out["e_item"], n_edges_t, r_cap, ITEMS)[:r_real]
            pres_mono_words = torch.zeros(r_mono, device=dev, dtype=torch.int64)
            pres_mono_words[sub_to_mono[mono_idx]] = pres_words[mono_idx]
            pres_mono = ((pres_mono_words[:, None] >> bits[None, :]) & 1) != 0
            absent_mono = valid_mono & ~pres_mono
            p_mono = torch.exp(log_p_mix.clamp(-30.0, 0.0)) * valid_mono.float()
            det_floor_m = safe_gather(prior["det_floor"].unsqueeze(-1), m_scan)
            det_p = torch.sigmoid((log_p_mix - det_floor_m) / self.cfg.det_slope)
            abs_mass_mono = (p_mono * det_p * absent_mono.float()).sum(dim=-1)
            missing_inst = segment_pool(abs_mass_mono.unsqueeze(-1), mono_spec, n_inst, presorted=True).squeeze(-1)

            # --- Competing Normalized Rearrangement Channel (`use_rearr=True/False`) ---
            if use_rearr:
                log_p_rearr, r_share_inst = self._compute_rearrangement(
                    batch,
                    h_atom,
                    h_mol,
                    atom_mz_coord,
                    scan_eff,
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
                log_cut_part = torch.log((1.0 - r_p).clamp_min(1e-6)) + peak_sig_cut
                log_rearr_part = torch.log(r_p.clamp_min(1e-6)) + log_p_rearr
                peak_sig_total = torch.logaddexp(log_cut_part, log_rearr_part)
            else:
                r_share_inst = torch.zeros((n_inst,), device=dev, dtype=torch.float32)
                peak_sig_total = peak_sig_cut

            # Combine signal density with shared scan-level background
            lr_p = batch.scan_log_range[inst_scan[peak_spec_real.long()]].float()
            bg_term = F.logsigmoid(t_bg_real) - lr_p
            sig_term_cut = peak_sig_cut + F.logsigmoid(-t_bg_real)
            sig_term_tot = peak_sig_total + F.logsigmoid(-t_bg_real)

            ll_peak_cut = torch.logaddexp(sig_term_cut, bg_term)
            ll_peak_tot = torch.logaddexp(sig_term_tot, bg_term)
            resp_tot = torch.sigmoid((sig_term_tot - bg_term).clamp(-30.0, 30.0))

            # Instance-level bilateral likelihoods (zero-atomic presorted segment_pool!)
            ps_l = peak_spec_real.long()
            inst_agg = segment_pool(
                torch.stack((peak_w_real * ll_peak_cut, peak_w_real * ll_peak_tot, peak_w_real * resp_tot), dim=-1),
                ps_l,
                n_inst,
                presorted=True,
            )
            ll_obs_cut_inst, ll_obs_tot_inst, expl_inst = inst_agg.unbind(-1)
            ll_bilat_cut_inst = ll_obs_cut_inst - self.cfg.absence_weight * missing_inst
            ll_bilat_tot_inst = ll_obs_tot_inst - self.cfg.absence_weight * missing_inst

            # Aggregate instances -> (B, K) cell means over active scans in each bag
            inst_active = spec_valid[:n_inst].float()
            bk_cnt = segment_pool(inst_active.unsqueeze(-1), inst_bk, bk_b.numel(), presorted=True).squeeze(-1).clamp_min(1.0)
            bk_agg = segment_pool(
                torch.stack(
                    (ll_bilat_tot_inst, ll_bilat_cut_inst, ll_obs_tot_inst, expl_inst, missing_inst, r_share_inst), dim=-1
                ) * inst_active.unsqueeze(-1),
                inst_bk,
                bk_b.numel(),
                presorted=True,
            ) / bk_cnt.unsqueeze(-1)
            bk_ll_tot, bk_ll_cut, bk_ll_obs, bk_expl, bk_miss, bk_rshare = bk_agg.unbind(-1)

            likelihood_score = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            ll_cut_only = torch.full((b, k), -torch.inf, device=dev, dtype=torch.float32)
            ll_obs_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            observed_support = torch.zeros((b, k), device=dev, dtype=torch.float32)
            missing_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)
            rearr_share_bk = torch.zeros((b, k), device=dev, dtype=torch.float32)

            likelihood_score[bk_b, bk_k] = bk_ll_tot
            ll_cut_only[bk_b, bk_k] = bk_ll_cut
            ll_obs_bk[bk_b, bk_k] = bk_ll_obs
            observed_support[bk_b, bk_k] = bk_expl
            missing_bk[bk_b, bk_k] = bk_miss
            rearr_share_bk[bk_b, bk_k] = bk_rshare
            rearr_delta_bk = (bk_ll_tot - bk_ll_cut)
            rearr_delta = torch.zeros((b, k), device=dev, dtype=torch.float32)
            rearr_delta[bk_b, bk_k] = rearr_delta_bk

        # --- 2 Sparse Peak-to-Ion/Atom Attention Blocks (compressed to active peaks & active rows!) ---
        e_idx = torch.nonzero(e_valid, as_tuple=False).squeeze(-1)
        ep_v = ep_raw[e_idx]
        ei_v = ei_raw[e_idx]
        er_v = ei_v // ITEMS
        ev_v = ei_v % ITEMS
        h_peak_ctx = safe_gather(h_peak_bag.reshape(b * p_bag, d), peak_bag_flat)  # (Q_real, d)
        z_peak = torch.zeros((q_real, d), device=dev, dtype=h_peak_ctx.dtype)

        if ep_v.numel() > 0:
            active_peaks, ep_local = torch.unique(ep_v, sorted=True, return_inverse=True)
            active_rows, er_local = torch.unique(er_v, sorted=True, return_inverse=True)
            h_node_state = safe_gather(h_formula, sub_base_u[active_rows])  # ONLY matched rows! (~10x smaller!)

            h_sh = ((ev_v // (N_LOSS * N_CARRIER)) - 3).float() / 3.0
            w_loss = ((ev_v // N_CARRIER) % N_LOSS).float() / float(max(1, N_LOSS - 1))
            car_b = (ev_v % N_CARRIER).float()
            iso_o = sub_order[er_v].float() / 2.0
            tol_e = (emz_raw[e_idx] * (MATCH_PPM * 1e-6)).clamp_min(MATCH_ABS)
            dmz_norm = (dm_raw[e_idx] / tol_e).clamp(-2.0, 2.0)
            logp_e = row_logits_real[er_v, ev_v].detach().clamp(-12.0, 0.0) / 12.0
            edge_attr = torch.stack(
                (h_sh, w_loss, car_b, iso_o, dmz_norm, logp_e, peak_w_real[ep_v], resp_tot[ep_v].detach()),
                dim=-1,
            )

            n_sp = len(self.sparse_blocks)
            for li, sblk in enumerate(self.sparse_blocks):
                z_peak, h_node_state = sblk(
                    z_peak,
                    h_peak_ctx,
                    h_node_state,
                    ep_v,
                    er_local,
                    edge_attr,
                    peak_w_real,
                    active_peaks,
                    ep_local,
                    update_nodes=(li < n_sp - 1),
                )

        # --- Head B: Same-Bag Peak Competition + Exact-Key Comparative Arbiter ---
        # Scatter per-instance peak evidence onto (B, K, P_bag) for exact leave-one-out rival competition
        p_local_in_bag = peak_bag_flat % p_bag  # local peak slot in [0, P_bag)
        p_b = inst_b[peak_spec_real.long()]
        p_k = inst_k[peak_spec_real.long()]

        with torch.amp.autocast(dev.type, enabled=False):
            ll_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            resp_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            w_grid = torch.zeros((b, k, p_bag), device=dev, dtype=torch.float32)
            ll_grid[p_b, p_k, p_local_in_bag] = ll_peak_tot.detach()
            resp_grid[p_b, p_k, p_local_in_bag] = resp_tot.detach()
            w_grid[p_b, p_k, p_local_in_bag] = peak_w_real

            # Normalize w across all scans in bag so competition scalars are invariant to scan count
            n_scans_f = n_scans_bag.clamp_min(1).float()[:, None, None]
            w_norm = w_grid / n_scans_f

            # Same-formula leave-one-out maxima using exact `_rival_max`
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

            # Candidate-level margins vs best rival in same bag (all valid candidates)
            safe_lik = likelihood_score.detach().masked_fill(~batch.cand_valid, -1e9)
            all_grp = torch.zeros_like(f_group)
            other_lik, lik_ex = _rival_max(safe_lik.unsqueeze(-1), all_grp, batch.cand_valid)
            ll_margin = ((safe_lik - other_lik.squeeze(-1)) * lik_ex.squeeze(-1)).clamp(-20.0, 20.0)
            other_miss, miss_ex = _rival_max((-missing_bk).unsqueeze(-1), all_grp, batch.cand_valid)
            miss_margin = ((-missing_bk - other_miss.squeeze(-1)) * miss_ex.squeeze(-1)).clamp(-2.0, 2.0)

            # Pool Z_peak into Z_cand_all and diagnostic Z_cand_diag (presorted zero-atomic segment_pool!)
            diag_w_peak = peak_w_real * torch.sigmoid(ll_adv_grid[p_b, p_k, p_local_in_bag])
            p_bk = inst_bk[peak_spec_real.long()]
            z_all_bk = segment_pool(z_peak.float() * peak_w_real.unsqueeze(-1), p_bk, bk_b.numel(), presorted=True) / bk_cnt.unsqueeze(-1)
            z_diag_bk = segment_pool(z_peak.float() * diag_w_peak.unsqueeze(-1), p_bk, bk_b.numel(), presorted=True) / bk_cnt.unsqueeze(-1)

            z_cand_all = torch.zeros((b, k, d), device=dev, dtype=h_bag.dtype)
            z_cand_diag = torch.zeros((b, k, d), device=dev, dtype=h_bag.dtype)
            z_cand_all[bk_b, bk_k] = z_all_bk.to(h_bag.dtype)
            z_cand_diag[bk_b, bk_k] = z_diag_bk.to(h_bag.dtype)

            # Center likelihood within bag so arbiter scalars stay scale-stable across mass/scan regimes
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
                    missing_bk.detach(),
                    miss_margin,
                    reach,
                    sg_hit,
                    sg_miss,
                    ll_peak_adv / 5.0,
                    rearr_delta.detach().clamp(-10.0, 10.0) / 5.0,
                    rearr_share_bk.detach(),
                ),
                dim=-1,
            ).masked_fill(~batch.cand_valid.unsqueeze(-1), 0.0)

            # Bag-level summary for [OUT_DB] and [OUT_ABSENT] tokens (strictly order-invariant!)
            sorted_lik = safe_lik.sort(dim=-1, descending=True).values
            top1_lik = torch.where(batch.cand_valid.any(dim=-1), sorted_lik[:, 0], 0.0).clamp(-20.0, 20.0)
            top2_lik = (
                torch.where(batch.cand_valid.sum(dim=-1) >= 2, sorted_lik[:, 1], top1_lik).clamp(-20.0, 20.0)
                if k >= 2
                else top1_lik
            )
            max_expl = observed_support.detach().masked_fill(~batch.cand_valid, 0.0).amax(dim=-1)
            mean_expl = (observed_support.detach() * valid_f).sum(dim=-1) / n_val.squeeze(-1)
            min_miss = missing_bk.detach().masked_fill(~batch.cand_valid, 1.0).amin(dim=-1)
            max_rshare = rearr_share_bk.detach().masked_fill(~batch.cand_valid, 0.0).amax(dim=-1)
            bag_summary = torch.stack(
                (
                    top1_lik / 10.0,
                    (top1_lik - top2_lik).clamp(0.0, 15.0) / 5.0,
                    max_expl,
                    mean_expl,
                    min_miss,
                    torch.log1p(n_val.squeeze(-1)) / 5.0,
                    torch.log1p(n_scans_bag.float()) / 3.0,
                    max_rshare,
                ),
                dim=-1,
            )

        arbiter_logit, out_db_logit, out_abs_logit, p_out_db, p_out_abs = self.arbiter(
            z_cand_all,
            z_cand_diag,
            cand_scalars,
            likelihood_score,
            h_bag[src_bag],
            bag_summary,
            batch.cand_valid,
            batch.cand_formula_id,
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
        """Forward pass.

        Args:
            batch: `UnifiedBatch` on CPU or CUDA.
            rearrangement_branch: Optional override (`True`/`False`) for clean branch-masked ablations.
            swap_bag_perm: Optional `(B,)` int64 permutation of query bags. When supplied, reuses the
                already-encoded Graph Trunk & Peak Trunk to return `(real_out, swapped_out)` cleanly!
            apply_training_dropout: Defaults to `self.training`. Applies `ce_dropout` (45%) and
                `domain_dropout` (15%) only when True.
        """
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

        # 1. Encode each unique candidate graph ONCE
        h_atom, h_mol, h_formula, atom_mz_coord = self.graph_trunk(batch)
        iso_info = self._expand_molecule_isotopes(batch)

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
            atom_mz_coord,
            iso_info,
            h_peak_bag,
            h_scan,
            h_bag,
            prior,
            domain_ids,
            use_rearr=use_rearr,
            bag_spec_map=None,
        )

        if swap_bag_perm is None:
            return real_out

        # 4. Zero-trunk-overhead swapped-spectrum forward pass for SwapGuard regularization!
        swap_out = self._run_core(
            batch,
            h_atom,
            h_mol,
            h_formula,
            atom_mz_coord,
            iso_info,
            h_peak_bag,
            h_scan,
            h_bag,
            prior,
            domain_ids,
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
    ce_aux_weight: float = 0.10,
    swap_weight: float = 0.50,
    rearr_swap_weight: float = 0.50,
) -> dict[str, torch.Tensor]:
    """Dual-head loss: pure generative NLL (Head A) + exact-key comparative CE & outside states (Head B) + SwapGuard."""
    b, k = real.arbiter_logit.shape
    dev = real.arbiter_logit.device

    # 1. Head A: Pure measured-spectrum generative NLL on present truth candidates ONLY
    is_present = (target_state >= 0) & (target_state < k)
    safe_tgt = target_state.clamp(0, k - 1)
    truth_lik = real.likelihood_score.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)
    present_ok = is_present & torch.isfinite(truth_lik)
    l_gen = -(truth_lik.masked_fill(~present_ok, 0.0)).sum() / present_ok.sum().clamp_min(1)

    # Also keep Head A discriminative calibration check (detached metric only, NOT backpropped into Head A if we want pure likelihood!)
    # Wait: let's add a tiny generative contrastive check on Head A? NO — prompt explicitly says:
    # "Head A (Measured-Spectrum Likelihood Head): proper bilateral observed + absent-peak measured-spectrum likelihood
    #  (validated independently so likelihood never collapses!)"
    # Pure NLL `-truth_lik` is the proper scoring rule for measured-spectrum likelihood!

    # 2. Candidate-invariant CE auxiliary supervision on scans with known, non-dropped CE
    ce_raw = batch.scan_ce.float()
    ce_known = torch.isfinite(ce_raw) & (ce_raw > 0.0)
    has_ce = ce_known.any(dim=-1) & batch.scan_valid
    if has_ce.any():
        # Soft target over CE_GRID_EV = (15, 30, 50, 75) eV using Gaussian kernel (sigma=12 eV)
        grid = torch.tensor(CE_GRID_EV, device=dev, dtype=torch.float32)  # (G,)
        # Average kernel over all reported CE entries of the scan (handles stepped CEs naturally!)
        ce_clean = torch.where(ce_known, ce_raw, 0.0)  # (U_scans, C)
        diff = (ce_clean.unsqueeze(-1) - grid[None, None, :]) / 12.0  # (U_scans, C, G)
        kern = torch.exp(-0.5 * diff * diff) * ce_known.unsqueeze(-1).float()
        soft_tgt = kern.sum(dim=1)  # (U_scans, G)
        soft_tgt = soft_tgt / soft_tgt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        log_pi = F.log_softmax(real.pi_ce_logits, dim=-1)
        ce_nll = -(soft_tgt * log_pi).sum(dim=-1)
        l_ce = (ce_nll * has_ce.float()).sum() / has_ce.sum().clamp_min(1)
    else:
        l_ce = l_gen.new_zeros(())

    # 3. Head B: Exact-key (K + 2)-way categorical cross-entropy over candidates + [OUT_DB, OUT_ABSENT]
    joint_logits = torch.cat(
        (real.arbiter_logit, real.outside_db_logit.unsqueeze(-1), real.outside_absent_logit.unsqueeze(-1)),
        dim=-1,
    )
    # Guard any degenerate empty bag
    tgt_ok = (target_state >= 0) & (target_state < k + 2)
    tgt_safe = target_state.clamp(0, k + 1)
    tgt_logit = joint_logits.gather(1, tgt_safe.unsqueeze(1)).squeeze(1)
    row_ok = tgt_ok & torch.isfinite(tgt_logit)
    lse = joint_logits.masked_fill(~row_ok.unsqueeze(-1), 0.0).logsumexp(dim=-1)
    arb_nll = (lse - tgt_logit.masked_fill(~row_ok, 0.0)).masked_fill(~row_ok, 0.0)
    l_arb = arb_nll.sum() / row_ok.sum().clamp_min(1)

    # 4. SwapGuard regularization on swapped-spectrum forward pass
    l_swap = l_gen.new_zeros(())
    l_rearr_swap = l_gen.new_zeros(())
    if swapped is not None:
        valid = batch.cand_valid
        active = valid.sum(dim=-1) >= 2
        if active.any():
            # (a) Uniformity over candidates under wrong spectrum
            sw_scores = swapped.arbiter_logit.float().masked_fill(~active.unsqueeze(-1), 0.0)
            n_v = valid.sum(dim=-1).float().clamp_min(1.0)
            mean_v = sw_scores.masked_fill(~valid, 0.0).sum(dim=-1) / n_v
            sw_lse = sw_scores.masked_fill(~valid, -torch.inf)
            sw_lse = torch.where(active.unsqueeze(-1), sw_lse, 0.0).logsumexp(dim=-1)
            l_unif = (sw_lse - mean_v - n_v.log()).clamp_min(0.0).masked_fill(~active, 0.0).sum() / active.sum().clamp_min(1)

            # (b) Rank covariance penalty between right and wrong arbiter rankings
            l_cov = _swap_rank_covariance(real.arbiter_logit, swapped.arbiter_logit)

            # (c) Wrong spectrum should fire OUT_ABSENT!
            sw_joint = torch.cat(
                (swapped.arbiter_logit, swapped.outside_db_logit.unsqueeze(-1), swapped.outside_absent_logit.unsqueeze(-1)),
                dim=-1,
            )
            sw_lse_j = sw_joint.masked_fill(~active.unsqueeze(-1), 0.0).logsumexp(dim=-1)
            l_sw_abs = ((sw_lse_j - swapped.outside_absent_logit).masked_fill(~active, 0.0)).sum() / active.sum().clamp_min(1)

            l_swap = l_unif + l_cov + 0.25 * l_sw_abs

            # (d) Rearrangement measured-spectrum specificity: wrong-spectrum rearr_delta must NOT be positive or spread!
            rd_sw = swapped.rearr_delta.masked_fill(~valid, 0.0)
            rd_mean = rd_sw.sum(dim=-1, keepdim=True) / n_v.unsqueeze(-1)
            rd_var = ((rd_sw - rd_mean).square() * valid.float()).sum(dim=-1) / n_v
            rd_pos = F.relu(rd_sw).square().sum(dim=-1) / n_v
            l_rearr_swap = ((rd_var + rd_pos) * active.float()).sum() / active.sum().clamp_min(1)

    total = (
        gen_weight * l_gen
        + arbiter_weight * l_arb
        + ce_aux_weight * l_ce
        + swap_weight * l_swap
        + rearr_swap_weight * l_rearr_swap
    )
    return {
        "loss": total,
        "l_gen": l_gen.detach(),
        "l_arb": l_arb.detach(),
        "l_ce": l_ce.detach(),
        "l_swap": l_swap.detach(),
        "l_rearr_swap": l_rearr_swap.detach(),
    }
