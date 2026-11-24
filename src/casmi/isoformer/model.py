"""IsoFormer: Unified Multi-Scan Dual-Grounded Axial Comparative Cross-Encoder.

Architecture (incorporating Stage 1 red-team fixes):
  1. Trainable O(M) Graph Adapter (1 TransformerBlock reusing `pair_code` bias) over frozen `omni-kin2`
     Graphormer token states `[glob, atom_1..atom_A]`, unpacked into compact `(M, A_batch, d_mol)` tensors
     handling up to max atoms (98+ on W1) dynamically with zero truncation.
  2. Multi-Scan Peak Trunk `Q_bag` (candidate-independent, physics-only: NO library, NO domain token):
     - Packs up to `P_max=256` peaks stratified across up to `S_max=12` diverse scans per query + explicit
       per-scan summary tokens.
     - Float64 phase-table Mass-Difference RoPE (`casmi.omni.query`) + `NaN`-safe pairwise scan-relation bias
       `(same_scan, same_adduct, same_polarity, delta_CE, |delta_CE|, both_ce_known, is_stepped_i, is_stepped_j)`
       so peaks align across CEs for breakdown curves and neutral losses.
     - Outputs: `q_peak (B_q, P, d)`, per-scan weights `rho_scan` (softmax-normalised over ALL scans of the
       query, multiplied by saturating `eff_n(S) = S / (1 + S / scan_sat)` so 19..106-scan `np500` queries
       cannot drown `r_iso`), and bounded `w_ll(q) = 2 * sigmoid(raw)` (init 1.0).
  3. Dual-Grounded `(B_q, K, P, d)` Cell Binding:
     - Stream A: Exact fragment-kinetics edge reduction (`responsibilities` + edge MLP + `segment_pool`) +
       peak scalars (`explained, L_p, log1p(n_edges), gate, logsigmoid(+-gate), log_w`). No raw `spec_ll`
       inside `r_iso` (preserves exact donor-centring gauge invariance).
     - Stream B: Peak->Atom cross-attention from `q_peak` to candidate `[glob, atom_1..atom_A]` using
       `flex_attention(..., return_lse=True)` on CUDA (zero `(B_q, K, H, P, A)` materialisation) +
       size-normalised `atom_lse - log(n_atoms + 1)` as unnormalised full-graph substructure match energy.
  4. Axial Comparative Stack (`L_ax` layers over `(B_q, K, P, d)`):
     - Arm 1A (`comparative=False`): Peak-axis self-attention (Mass-Diff RoPE + scan-pair bias) + FFN (`O(K)`).
     - Arm 1B (`comparative=True`): Same + Candidate-axis comparative self-attention at every peak `p`, with
       K/V masked to the unit-shared hard rival context `ctx_mask` (`K_ctx <= 32` by frozen `omni-kin2`
       per-scan `ll`), plus hard-context peak competition features (`reach_ctx`, `L_p - max_ctx L_p`) and 1
       post-pool candidate-axis comparative block. Strictly permutation-equivariant in `K` and 100% immune
       to adding random tail decoys.
  5. Scan-Aware + Peak-Aware Readout (fp32):
     - Multi-head peak attention pool + per-scan soft-min/mean/max summary over Stream A+B embeddings
       (veto-scan detector) -> zero-initialised `r_iso(q, k)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

from casmi.forward.data import ITEMS, MAX_SPD, N_BOND_CODES, N_SPD_CODES, SPD_MASKED, SPD_SELF
from casmi.forward.model import NOISE_GATE_BOUND
from casmi.inverse.model import Fourier
from casmi.isoformer.backbone import BackboneOut
from casmi.kernels.gather import gather, segment_pool
from casmi.omni.query import PHASE_MASSES, phase_table, rotary_freqs, rotary_tables, rotate
from casmi.omni.readout import DMZ_MAX, EDGE_SCALARS, ISO_ORDERS, LOG_SHARE_MIN, PEAK_SCALARS, responsibilities
from casmi.spectra import MAX_CE_VALUES
from casmi.transformer import ReLU2, TransformerBlock

N_FOURIER = 16
PEAK_RAW_IN = 4 * N_FOURIER + 6  # Fourier(mz), Fourier(loss), log_w, w, rank_frac, log_rank, mz/pmz, log1p(raw_peaks)
SCAN_PAIR_IN = 8  # same_scan, same_adduct, same_pol, dce, |dce|, both_ce, stepped_i, stepped_j
COMP_SCALARS = 3  # reach_ctx, (L_p - max_ctx L_p)/10, explained * (1 - reach_ctx)


@dataclass
class IsoFormerConfig:
    d_model: int = 192
    n_heads: int = 6
    q_layers: int = 3
    ax_layers: int = 3
    ffn_mult: int = 2
    d_mol: int = 256  # frozen omni-kin2 MoleculeEncoder width
    d_row: int = 128  # frozen omni-kin2 RowHead state width
    n_adducts: int = 64
    graph_adapter_layers: int = 1
    graph_adapter_heads: int = 8
    cross_heads: int = 6  # Peak->Atom heads (must divide d_model)
    comparative: bool = False  # False = Arm 1A (independent); True = Arm 1B (axial comparative)
    ctx_k: int = 32  # unit-shared hard-context size for comparative K/V masking
    p_max: int = 256  # max peaks per query bag
    s_max: int = 12  # max scans represented in Q_bag peak/scan tokens
    scan_sat: float = 8.0  # saturating effective-scan scale: S / (1 + S / scan_sat)
    dropout: float = 0.1
    grad_checkpoint: bool = False


class PeakBag(NamedTuple):
    """Dense multi-scan peak bag for `B_q` active queries (`(U, K_mem)` flattened to active or full `U * K_mem`)."""

    # Shape conventions: B_q = U * K_mem (inactive queries have all masks False), K_cand = C, P = bag peaks, S_bag <= s_max
    mz: torch.Tensor  # (B_q, P) float64
    pmz: torch.Tensor  # (B_q, P) float32
    w: torch.Tensor  # (B_q, P) float32
    rank_frac: torch.Tensor  # (B_q, P) float32
    log_rank: torch.Tensor  # (B_q, P) float32
    raw_peaks: torch.Tensor  # (B_q, P) float32
    valid: torch.Tensor  # (B_q, P) bool
    scan_idx: torch.Tensor  # (B_q, P) int64 in [0, S_bag)
    adduct: torch.Tensor  # (B_q, P) int64
    polarity: torch.Tensor  # (B_q, P) int64 (0 or 1)
    ce: torch.Tensor  # (B_q, P, MAX_CE_VALUES) float32 (may hold NaN)
    gate: torch.Tensor  # (B_q, P) float32 from backbone Q
    # Per-scan metadata for the S_bag scans represented in the bag:
    scan_valid: torch.Tensor  # (B_q, S_bag) bool
    scan_adduct: torch.Tensor  # (B_q, S_bag) int64
    scan_polarity: torch.Tensor  # (B_q, S_bag) int64
    scan_ce: torch.Tensor  # (B_q, S_bag, MAX_CE_VALUES) float32
    scan_pmz: torch.Tensor  # (B_q, S_bag) float32
    scan_raw_peaks: torch.Tensor  # (B_q, S_bag) float32
    scan_n_peaks: torch.Tensor  # (B_q, S_bag) float32
    # Mapping from (B_q, K_cand, P) -> flat instance-peak index in [0, P_inst), -1 where invalid/absent
    inst_peak: torch.Tensor  # (B_q, K_cand, P) int64
    # ALL scans of each query (for exact kinetic spec_ll aggregation, even when S_all > S_bag on np500!):
    all_scan_valid: torch.Tensor  # (B_q, S_all) bool
    all_scan_adduct: torch.Tensor  # (B_q, S_all) int64
    all_scan_polarity: torch.Tensor  # (B_q, S_all) int64
    all_scan_ce: torch.Tensor  # (B_q, S_all, MAX_CE_VALUES) float32
    all_scan_pmz: torch.Tensor  # (B_q, S_all) float32
    all_scan_raw_peaks: torch.Tensor  # (B_q, S_all) float32
    all_scan_n_peaks: torch.Tensor  # (B_q, S_all) float32
    all_scan_ll: torch.Tensor  # (B_q, K_cand, S_all) float32 exact kinetic spec_ll
    cand_mol: torch.Tensor  # (B_q, K_cand) int64 batch molecule index
    cand_valid: torch.Tensor  # (B_q, K_cand) bool
    # Unit-shared hard-context mask for Arm 1B comparative K/V attention: (B_q, K_cand) bool
    ctx_mask: torch.Tensor
    n_scans_total: torch.Tensor  # (B_q,) float32


class IsoFormerOut(NamedTuple):
    score: torch.Tensor  # (B_q, K_cand) float32 total score = ll_weighted + r_iso
    ll_weighted: torch.Tensor  # (B_q, K_cand) float32 w_eff * sum_s rho_s * spec_ll
    w_eff: torch.Tensor  # (B_q, K_cand) float32 exact weight for Scores.w
    r_iso: torch.Tensor  # (B_q, K_cand) float32 residual IsoFormer logit
    w_ll: torch.Tensor  # (B_q,) float32 query-only ll gate
    peak_grounding: torch.Tensor | None = None  # optional (B_q, K_cand, P) float32 mean peak attention weights


def _ce_features(ce: torch.Tensor, pmz: torch.Tensor) -> torch.Tensor:
    """NaN-safe CE + precursor m/z physics features, matching `ConditionEncoder` without library/domain."""
    known = torch.isfinite(ce)
    n = known.sum(-1, keepdim=True).clamp(min=1)
    vals = torch.where(known, ce, torch.zeros_like(ce))
    has = (known.sum(-1, keepdim=True) > 0).float()
    mean = vals.sum(-1, keepdim=True) / n
    lo = torch.where(known, ce, torch.full_like(ce, 1e4)).amin(-1, keepdim=True) * has
    hi = torch.where(known, ce, torch.full_like(ce, -1e4)).amax(-1, keepdim=True) * has
    stepped = (known.sum(-1, keepdim=True) > 1).float()
    freqs = torch.exp(torch.linspace(0, math.log(100.0), 8, device=ce.device, dtype=torch.float32))
    ang = (mean / 100.0) * freqs * math.pi
    return torch.cat(
        [
            has,
            mean / 100.0,
            lo / 100.0,
            hi / 100.0,
            n.float() / MAX_CE_VALUES,
            stepped,
            pmz[..., None].float() / 1000.0,
            torch.sin(ang) * has,
            torch.cos(ang) * has,
        ],
        dim=-1,
    )


def _scan_pair_features(
    adduct: torch.Tensor, polarity: torch.Tensor, ce: torch.Tensor
) -> torch.Tensor:
    """NaN-safe pairwise scan features `(B_q, S, S, SCAN_PAIR_IN)` for breakdown-curve & cross-adduct bias."""
    known = torch.isfinite(ce)
    has = known.any(-1)  # (B_q, S)
    n = known.sum(-1).clamp(min=1)
    mean_ce = torch.where(known, ce, torch.zeros_like(ce)).sum(-1) / n  # (B_q, S)
    stepped = (known.sum(-1) > 1).float()  # (B_q, S)

    S = adduct.shape[1]
    eye = torch.eye(S, device=adduct.device, dtype=torch.float32)[None, :, :]
    same_add = (adduct[:, :, None] == adduct[:, None, :]).float()
    same_pol = (polarity[:, :, None] == polarity[:, None, :]).float()
    both_ce = (has[:, :, None] & has[:, None, :]).float()
    dce = torch.where(both_ce > 0, (mean_ce[:, :, None] - mean_ce[:, None, :]) / 100.0, 0.0).clamp(-3.0, 3.0)
    adce = dce.abs()
    st_i = stepped[:, :, None].expand(-1, S, S)
    st_j = stepped[:, None, :].expand(-1, S, S)
    return torch.stack([eye.expand_as(same_add), same_add, same_pol, dce, adce, both_ce, st_i, st_j], dim=-1)


class GraphAdapter(nn.Module):
    """Lightweight O(M) trainable Transformer adapter on top of frozen Graphormer token states `(rows, L, d_mol)`."""

    def __init__(self, d_mol: int, heads: int, layers: int = 1, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.spd_bias = nn.Embedding(MAX_SPD + 2, heads)
        self.bond_bias = nn.Embedding(5, heads)
        self.virtual_bias = nn.Parameter(torch.zeros(2, heads))
        self.layers = nn.ModuleList(
            TransformerBlock(d_mol, heads, ffn_mult, dropout, qk_norm=True, zero_init=True, relu2=True)
            for _ in range(layers)
        )
        self.ln = nn.LayerNorm(d_mol)

    def _attention_bias(self, pair_code: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        rows, L, _ = pair_code.shape
        spd, bond = pair_code // N_BOND_CODES, pair_code % N_BOND_CODES
        zero = self.virtual_bias.new_zeros(1, self.heads)
        table = torch.cat([self.spd_bias.weight, self.virtual_bias, zero, self.bond_bias.weight, zero])
        codes = torch.arange(N_SPD_CODES + N_BOND_CODES, device=pair_code.device)[:, None, None]
        masked = spd == SPD_MASKED
        spd = torch.where(masked, SPD_SELF, spd)
        onehot = ((spd[:, None] == codes) | (bond[:, None] + N_SPD_CODES == codes)).to(dtype)
        bias = torch.bmm(table.T.to(dtype).expand(rows, -1, -1), onehot.flatten(2)).view(rows, self.heads, L, L)
        return bias.masked_fill(masked[:, None], -torch.inf)

    def forward(self, tok_h: torch.Tensor, pair_code: torch.Tensor) -> torch.Tensor:
        rows, L, _ = pair_code.shape
        x = tok_h.view(rows, L, -1)
        bias = self._attention_bias(pair_code, x.dtype)
        for layer in self.layers:
            x = layer(x, bias)
        return self.ln(x).view(rows * L, -1)


class MassRoPE(nn.Module):
    """Exact float64-phase-table Mass-Difference RoPE (reusing `casmi.omni.query`'s precision construction)."""

    def __init__(self, heads: int, hd: int):
        super().__init__()
        if hd % 4 != 0:
            raise ValueError(f"head dim {hd} must be divisible by 4 for MassRoPE")
        freqs = rotary_freqs(heads, hd // 4)
        self.register_buffer("cycles", (freqs.reshape(-1).double() / (2 * math.pi)).float(), persistent=False)
        self.register_buffer("phase", phase_table(freqs), persistent=False)
        for k, t in rotary_tables(heads, hd).items():
            self.register_buffer(f"rot_{k}", t, persistent=False)
        self.heads = heads
        self.hd = hd

    def angles(self, mz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(cos, sin)` of shape `(B, H, P, hd)` for `mz` `(B, P)` float64/float32."""
        B, P = mz.shape
        H, hd = self.heads, self.hd
        m = mz.clamp(min=0.0, max=float(PHASE_MASSES - 1))
        k = m.floor().long().clamp(0, PHASE_MASSES - 1)
        frac = (m - k.to(m.dtype)).float()
        # (B, P, H * pairs)
        ph = self.phase[k] + frac[..., None] * self.cycles[None, None, :]
        ang = (2.0 * math.pi) * torch.remainder(ph, 1.0)
        ang = ang.view(B, P, H, hd // 4).permute(0, 2, 1, 3)  # (B, H, P, pairs)
        c = torch.cos(ang)[..., self.rot_pair]
        s = torch.sin(ang)[..., self.rot_pair]
        cos = torch.where(self.rot_rotated, c, 1.0)
        sin = torch.where(self.rot_rotated, s * self.rot_sign, 0.0)
        return cos, sin

    def apply(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply pairwise rotation to `x` `(B, H, P, hd)`."""
        xf = x.float()
        swapped = xf.index_select(-1, self.rot_swap)
        return (xf * cos + swapped * sin).to(x.dtype)


@torch.compile(dynamic=True)
def _compiled_flex_peak(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    scan_idx: torch.Tensor,
    scan_bias: torch.Tensor,
    q_of_b: torch.Tensor,
) -> torch.Tensor:
    sb = scan_bias.to(torch.float32)
    si = scan_idx.to(torch.int32)
    qb_map = q_of_b.to(torch.int32)

    def score_mod(score, b, h, q_idx, kv_idx):
        qb = qb_map[b]
        sq = si[qb, q_idx]
        sk = si[qb, kv_idx]
        ok = valid[qb, kv_idx]
        keep = ok | (q_idx == kv_idx)
        return torch.where(keep, score + sb[qb, h, sq, sk], -1e9)

    return flex_attention(q, k, v, score_mod=score_mod)


@torch.compile(dynamic=True)
def _compiled_flex_atom(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    av_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def score_mod(score, b, h, q_idx, kv_idx):
        ok = av_c[b, kv_idx] | (kv_idx == 0)
        return torch.where(ok, score, -1e9)

    return flex_attention(q, k, v, score_mod=score_mod, return_lse=True)


def _peak_attention_with_scan_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    scan_idx: torch.Tensor,
    scan_bias: torch.Tensor,
    *,
    repeat_k: int = 1,
) -> torch.Tensor:
    """Multi-head peak attention `(N, H, P, hd)` with pairwise scan bias `(B_q, H, S, S)` and valid mask `(B_q, P)`.

    - For `Q_bag` (`repeat_k == 1`, small `B_q <= 16`, differentiable `scan_bias`): uses exact masked SDPA directly
      (only ~4 MB, zero Dynamo compiles, zero `requires_grad` guard clashes with `AxialLayer`).
    - For `AxialLayer` (`repeat_k > 1`, large `B_q * K`, detached `scan_bias`): uses compiled fused `flex_attention`
      on CUDA when `P >= 16` (zero `(B_q*K, H, P, P)` materialisation).
    """
    N, H, P, hd = q.shape
    B_q = valid.shape[0]
    if q.is_cuda and P >= 16 and repeat_k > 1:
        q_of_b = torch.arange(N, device=q.device, dtype=torch.int32) // repeat_k
        out = _compiled_flex_peak(q, k, v, valid, scan_idx, scan_bias.detach(), q_of_b)
        v_mask = valid.repeat_interleave(repeat_k, dim=0)
        return out * v_mask[:, None, :, None].to(out.dtype)

    # Exact dense SDPA (Q_bag with repeat_k == 1, CPU unit tests, or P < 16)
    idx_i = scan_idx[:, None, :, None].expand(B_q, H, P, P)
    idx_j = scan_idx[:, None, None, :].expand(B_q, H, P, P)
    # Gather scan_bias[b, h, scan_idx[b, i], scan_idx[b, j]]
    flat_sb = scan_bias.reshape(B_q * H, -1)
    S = scan_bias.shape[-1]
    pair_idx = (idx_i * S + idx_j).reshape(B_q * H, P * P)
    bias = flat_sb.gather(1, pair_idx).view(B_q, H, P, P)
    eye = torch.eye(P, device=q.device, dtype=torch.bool)[None, None, :, :]
    allowed = valid[:, None, None, :] | eye
    bias = bias.masked_fill(~allowed, -1e9)
    if repeat_k > 1:
        bias = bias.repeat_interleave(repeat_k, dim=0)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
    v_mask = valid.repeat_interleave(repeat_k, dim=0) if repeat_k > 1 else valid
    return out * v_mask[:, None, :, None].to(out.dtype)


class PeakAttnBlock(nn.Module):
    """Pre-norm peak self-attention block with Mass-Diff RoPE + scan-relation bias + ReLU^2 FFN."""

    def __init__(self, d: int, heads: int, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        rope: MassRoPE,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid: torch.Tensor,
        scan_idx: torch.Tensor,
        scan_bias: torch.Tensor,
        *,
        repeat_k: int = 1,
    ) -> torch.Tensor:
        N, P, d = x.shape
        H, hd = self.heads, self.hd
        q, k, v = self.qkv(self.ln1(x)).view(N, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        if repeat_k > 1:
            cos_r = cos.repeat_interleave(repeat_k, dim=0)
            sin_r = sin.repeat_interleave(repeat_k, dim=0)
        else:
            cos_r, sin_r = cos, sin
        q = rope.apply(q, cos_r, sin_r)
        k = rope.apply(k, cos_r, sin_r)
        a = _peak_attention_with_scan_bias(q, k, v, valid, scan_idx, scan_bias, repeat_k=repeat_k)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(N, P, d)))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class CandComparativeBlock(nn.Module):
    """Permutation-equivariant candidate-axis comparative self-attention block at every peak `p` (or post-pool).

    Keys and values are masked to `ctx_mask` (the unit-shared hard rival context, `K_ctx <= 32`) PLUS self,
    so easy uniform tail decoys NEVER pollute the comparative attention reference distribution!
    """

    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,  # (B_q, K, ..., d) where ... is P or empty
        cand_valid: torch.Tensor,  # (B_q, K) bool
        ctx_mask: torch.Tensor,  # (B_q, K) bool
    ) -> torch.Tensor:
        has_p = x.dim() == 4
        if has_p:
            B_q, K, P, d = x.shape
            h = self.ln(x).permute(0, 2, 1, 3).reshape(B_q * P, K, d)  # (B_q*P, K, d)
        else:
            B_q, K, d = x.shape
            P = 1
            h = self.ln(x)

        H, hd = self.heads, self.hd
        q, k, v = self.qkv(h).view(B_q * P, K, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))

        # Every candidate attends to the unit-shared hard context `ctx_mask` (and to itself so non-context
        # candidates have a well-defined anchor and never hit all-masked rows).
        eye = torch.eye(K, device=x.device, dtype=torch.bool)[None, :, :]
        kv_ok = (ctx_mask & cand_valid)[:, None, :] | eye  # (B_q, K, K)
        if has_p:
            attn_mask = kv_ok[:, None, None, :, :].expand(B_q, P, 1, K, K).reshape(B_q * P, 1, K, K)
        else:
            attn_mask = kv_ok[:, None, :, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.drop(self.out(a.transpose(1, 2).reshape(B_q * P, K, d)))
        if has_p:
            out = out.view(B_q, P, K, d).permute(0, 2, 1, 3)
            return x + out * cand_valid[:, :, None, None].to(x.dtype)
        return x + out * cand_valid[:, :, None].to(x.dtype)


class AxialLayer(nn.Module):
    """One IsoFormer axial layer: Peak-axis self-attention -> [optional Candidate-axis comparative attn] -> FFN."""

    def __init__(self, d: int, heads: int, ffn_mult: int, comparative: bool, dropout: float):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.ln_p = nn.LayerNorm(d)
        self.qkv_p = nn.Linear(d, 3 * d)
        self.out_p = nn.Linear(d, d)
        self.cand = CandComparativeBlock(d, heads, dropout) if comparative else None
        self.ln_f = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2(), nn.Dropout(dropout), nn.Linear(ffn_mult * d, d))
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out_p.weight)
        nn.init.zeros_(self.out_p.bias)
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(
        self,
        h: torch.Tensor,  # (B_q, K, P, d)
        rope: MassRoPE,
        cos: torch.Tensor,
        sin: torch.Tensor,
        peak_valid: torch.Tensor,  # (B_q, P)
        scan_idx: torch.Tensor,  # (B_q, P)
        scan_bias: torch.Tensor,  # (B_q, H, S, S)
        cand_valid: torch.Tensor,  # (B_q, K)
        ctx_mask: torch.Tensor,  # (B_q, K)
    ) -> torch.Tensor:
        B_q, K, P, d = h.shape
        H, hd = self.heads, self.hd
        x = h.reshape(B_q * K, P, d)
        q, k, v = self.qkv_p(self.ln_p(x)).view(B_q * K, P, 3, H, hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        cos_r = cos.repeat_interleave(K, dim=0)
        sin_r = sin.repeat_interleave(K, dim=0)
        q = rope.apply(q, cos_r, sin_r)
        k = rope.apply(k, cos_r, sin_r)
        a = _peak_attention_with_scan_bias(q, k, v, peak_valid, scan_idx, scan_bias, repeat_k=K)
        h = h + self.drop(self.out_p(a.transpose(1, 2).reshape(B_q, K, P, d)))
        if self.cand is not None:
            h = self.cand(h, cand_valid, ctx_mask)
        h = h + self.drop(self.ffn(self.ln_f(h)))
        return h * (cand_valid[:, :, None, None] & peak_valid[:, None, :, None]).to(h.dtype)


class PeakAtomCross(nn.Module):
    """Stream B: Peak->Atom cross-attention over `[glob, atom_1..atom_A]` with exact size-normalised `atom_lse`.

    Projects K, V ONCE per distinct batch molecule (`O(M)`), then attends from `(B_q, P)` queries to each
    candidate's molecule `[glob, atoms]` using fused `flex_attention(..., return_lse=True)` on CUDA.
    """

    def __init__(self, d_model: int, d_mol: int, heads: int):
        super().__init__()
        if d_model % heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by cross_heads {heads}")
        self.d_model = d_model
        self.heads = heads
        self.hd = d_model // heads
        self.q_ln = nn.LayerNorm(d_model)
        self.kv_ln = nn.LayerNorm(d_mol)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_mol, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.lse_proj = nn.Linear(heads, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q_peak: torch.Tensor,  # (B_q, P, d)
        mol_tokens: torch.Tensor,  # (M, A_batch, d_mol)
        mol_valid: torch.Tensor,  # (M, A_batch) bool
        mol_n_tokens: torch.Tensor,  # (M,) float32 = n_atoms + 1
        cand_mol: torch.Tensor,  # (B_q, K) int64
        cand_valid: torch.Tensor,  # (B_q, K) bool
    ) -> torch.Tensor:
        B_q, P, d = q_peak.shape
        K = cand_mol.shape[1]
        M, A, _ = mol_tokens.shape
        H, hd = self.heads, self.hd

        # O(M) projection for molecules; O(B_q * P) for peaks
        q = self.q_proj(self.q_ln(q_peak)).view(B_q, P, H, hd).permute(0, 2, 1, 3)  # (B_q, H, P, hd)
        kv = self.kv_proj(self.kv_ln(mol_tokens)).view(M, A, 2, H, hd).permute(2, 0, 3, 1, 4)
        k_mol, v_mol = kv[0], kv[1]  # (M, H, A, hd)
        q = F.rms_norm(q, (hd,))
        k_mol = F.rms_norm(k_mol, (hd,))

        cm = cand_mol.clamp(0, M - 1).reshape(-1)  # (B_q * K,)
        k_c = k_mol.index_select(0, cm)  # (B_q * K, H, A, hd)
        v_c = v_mol.index_select(0, cm)
        q_c = q.repeat_interleave(K, dim=0)  # (B_q * K, H, P, hd)
        av_c = mol_valid.index_select(0, cm)  # (B_q * K, A)
        n_tok_c = mol_n_tokens.index_select(0, cm).clamp(min=1.0)  # (B_q * K,)

        if q_c.is_cuda and P >= 16 and A >= 16:
            # Compiled FlexAttention gives fused O(1)-memory cross-attn AND exact per-head LSE!
            out, lse = _compiled_flex_atom(q_c, k_c, v_c, av_c)
            # lse: (B_q * K, H, P) float32 -> size-normalise by log(n_atoms + 1)
            lse_norm = (lse.float() - torch.log(n_tok_c)[:, None, None]).clamp(-10.0, 10.0)
            lse_feat = lse_norm.permute(0, 2, 1).view(B_q, K, P, H)
            h_atom = out.transpose(1, 2).reshape(B_q, K, P, d)
        else:
            # Exact dense path (CPU unit tests or tiny P/A)
            scale = 1.0 / math.sqrt(hd)
            logits = torch.matmul(q_c.float(), k_c.float().transpose(-1, -2)) * scale  # (N, H, P, A)
            keep = av_c[:, None, None, :] | (torch.arange(A, device=q.device)[None, None, None, :] == 0)
            logits = logits.masked_fill(~keep, -1e9)
            lse = torch.logsumexp(logits, dim=-1)  # (N, H, P)
            attn = torch.softmax(logits, dim=-1).to(v_c.dtype)
            out = torch.matmul(attn, v_c)
            lse_norm = (lse - torch.log(n_tok_c)[:, None, None]).clamp(-10.0, 10.0)
            lse_feat = lse_norm.permute(0, 2, 1).view(B_q, K, P, H)
            h_atom = out.transpose(1, 2).reshape(B_q, K, P, d)

        combined = self.out_proj(h_atom) + self.lse_proj(lse_feat.to(h_atom.dtype))
        return combined * cand_valid[:, :, None, None].to(h_atom.dtype)


class IsoFormer(nn.Module):
    """Unified Multi-Scan Dual-Grounded Axial Comparative Cross-Encoder."""

    def __init__(self, cfg: IsoFormerConfig):
        super().__init__()
        self.cfg = cfg
        d, H = cfg.d_model, cfg.n_heads
        if d % H != 0:
            raise ValueError(f"d_model {d} must be divisible by n_heads {H}")

        # 1. O(M) Graph Adapter on frozen omni-kin2 Graphormer states
        self.graph_adapter = (
            GraphAdapter(cfg.d_mol, cfg.graph_adapter_heads, cfg.graph_adapter_layers, ffn_mult=2, dropout=cfg.dropout)
            if cfg.graph_adapter_layers > 0
            else None
        )

        # 2. Candidate-independent Multi-Scan Peak Trunk Q_bag (physics-only: NO library, NO domain!)
        self.mz_fourier = Fourier(N_FOURIER, lo=1e-3, hi=2000.0)
        self.loss_fourier = Fourier(N_FOURIER, lo=1e-3, hi=2000.0)
        self.adduct_emb = nn.Embedding(cfg.n_adducts + 1, d)
        self.pol_emb = nn.Embedding(2, d)
        self.ce_mlp = nn.Sequential(nn.Linear(7 + 16, d), nn.GELU(), nn.Linear(d, d))
        self.peak_in = nn.Linear(PEAK_RAW_IN, d)
        self.scan_pair_mlp = nn.Sequential(
            nn.Linear(SCAN_PAIR_IN, 24), nn.GELU(), nn.Linear(24, H)
        )
        self.rope = MassRoPE(H, d // H)
        self.q_blocks = nn.ModuleList(
            PeakAttnBlock(d, H, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.q_layers)
        )
        self.q_ln = nn.LayerNorm(d)

        # Candidate-independent scan weighting (rho_scan over ALL scans) and query-only ll gate w_ll(q)
        self.scan_tok_mlp = nn.Sequential(
            nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, d // 2)
        )
        self.rho_head = nn.Linear(d // 2 + d, 1)
        self.w_ll_head = nn.Sequential(nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.rho_head.weight)
        nn.init.zeros_(self.rho_head.bias)
        nn.init.zeros_(self.w_ll_head[-1].weight)
        nn.init.zeros_(self.w_ll_head[-1].bias)

        # 3. Stream A: exact fragment-kinetics edge reduction (compact d_edge=64 on real edges only -> 25x less VRAM!)
        d_edge = 64
        self.d_edge = d_edge
        self.edge_row = nn.Linear(cfg.d_row, d_edge)
        self.edge_in = nn.Linear(EDGE_SCALARS + ISO_ORDERS * ITEMS, d_edge, bias=False)
        self.edge_mix = nn.Linear(d_edge, d_edge)
        self.edge_to_d = nn.Linear(d_edge, d, bias=False)
        self.edge_q = nn.Linear(d, d, bias=False)
        self.peak_psi = nn.Linear(PEAK_SCALARS, d, bias=False)
        self.comp_proj = nn.Linear(COMP_SCALARS, d, bias=False) if cfg.comparative else None

        # 4. Stream B: Peak->Atom cross-attention with size-normalised atom_lse
        self.peak_atom = PeakAtomCross(d, cfg.d_mol, cfg.cross_heads)
        self.cell_q = nn.Linear(d, d)
        self.cell_ln = nn.LayerNorm(d)

        # 5. Axial Comparative Stack
        self.ax_layers = nn.ModuleList(
            AxialLayer(d, H, cfg.ffn_mult, cfg.comparative, cfg.dropout) for _ in range(cfg.ax_layers)
        )
        self.ax_ln = nn.LayerNorm(d)

        # 6. Scan-aware + Peak-aware Readout (fp32)
        self.pool_attn = nn.Linear(d, H, bias=False)
        self.pool_attn_w = nn.Parameter(torch.zeros(H))
        self.pool_val = nn.Linear(d, d)
        self.scan_score = nn.Linear(d, d // 2)
        self.post_pool_proj = nn.Linear(d + 3 * (d // 2), d)
        self.post_cand = CandComparativeBlock(d, H, cfg.dropout) if cfg.comparative else None
        self.readout_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.readout_head[-1].weight)
        nn.init.zeros_(self.readout_head[-1].bias)

        self.output_layers: tuple[nn.Linear, ...] = (
            self.rho_head,
            self.w_ll_head[-1],
            self.readout_head[-1],
        )

    def _cond_embed(self, adduct: torch.Tensor, polarity: torch.Tensor, ce: torch.Tensor, pmz: torch.Tensor) -> torch.Tensor:
        add = adduct.clamp(min=-1, max=self.cfg.n_adducts - 1)
        add = torch.where(add >= 0, add, self.cfg.n_adducts)
        return self.adduct_emb(add) + self.pol_emb(polarity.clamp(0, 1)) + self.ce_mlp(_ce_features(ce, pmz))

    def _unpack_molecules(
        self, bb: BackboneOut
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Adapt frozen token states `O(M)` and gather `[glob, atom_1..atom_A]` padded to dynamic `A_batch`."""
        tok_h = bb.tok_h
        if self.graph_adapter is not None:
            tok_h = self.graph_adapter(tok_h, bb.pair_code)
        T, d_mol = tok_h.shape
        M = bb.mol_tok.shape[0]
        # Coarse A_batch bucketing (48 / 80 / 128+) avoids flex_attention Dynamo recompiles while never truncating 98-atom W1 mols!
        max_tok = int(bb.mol_atoms.max().item()) + 1
        if max_tok <= 48:
            A_batch = 48
        elif max_tok <= 80:
            A_batch = 80
        else:
            A_batch = max(128, ((max_tok + 15) // 16) * 16)
        offs = torch.arange(A_batch, device=tok_h.device)[None, :]  # (1, A_batch)
        n_tok = (bb.mol_atoms + 1).clamp(min=1)  # (M,)
        valid = offs < n_tok[:, None]  # (M, A_batch)
        idx = (bb.mol_tok[:, None] + offs).clamp(0, T - 1)
        mol_tokens = tok_h[idx] * valid[:, :, None].to(tok_h.dtype)
        return mol_tokens, valid, n_tok.float()

    def _encode_query_bag(
        self, bag: PeakBag
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run candidate-independent multi-scan `Q_bag` -> `(q_peak, q_summary, cos, sin, scan_bias, rho_all, w_ll)`."""
        B_q, P = bag.mz.shape
        mz32 = bag.mz.float()
        loss32 = (bag.pmz - mz32).clamp(min=-50.0)
        log_w = torch.log(bag.w.clamp(min=1e-8))
        raw_feat = torch.cat(
            [
                self.mz_fourier(mz32),
                self.loss_fourier(loss32),
                log_w[..., None] / 5.0,
                bag.w[..., None],
                bag.rank_frac[..., None],
                bag.log_rank[..., None] / 5.0,
                (mz32 / bag.pmz.clamp(min=1.0))[..., None],
                torch.log1p(bag.raw_peaks.clamp(min=0.0))[..., None] / 5.0,
            ],
            dim=-1,
        )
        h = self.peak_in(raw_feat) + self._cond_embed(bag.adduct, bag.polarity, bag.ce, bag.pmz)
        h = h * bag.valid[:, :, None].to(h.dtype)

        pair_feat = _scan_pair_features(bag.scan_adduct, bag.scan_polarity, bag.scan_ce)
        scan_bias = self.scan_pair_mlp(pair_feat).permute(0, 3, 1, 2).contiguous()  # (B_q, H, S_bag, S_bag)
        cos, sin = self.rope.angles(bag.mz)

        for blk in self.q_blocks:
            h = blk(h, self.rope, cos, sin, bag.valid, bag.scan_idx, scan_bias, repeat_k=1)
        q_peak = self.q_ln(h) * bag.valid[:, :, None].to(h.dtype)

        # Query summary (mean over valid peaks) for rho_scan & w_ll
        n_val = bag.valid.sum(dim=1, keepdim=True).clamp(min=1).float()
        q_summary = (q_peak.float() * bag.valid[:, :, None].float()).sum(dim=1) / n_val  # (B_q, d)

        # Candidate-independent scan weights & ll gate in exact fp32 (prevent bf16 quantisation & dtype mismatches)
        with torch.autocast(bag.mz.device.type, enabled=False):
            all_cond = self._cond_embed(bag.all_scan_adduct, bag.all_scan_polarity, bag.all_scan_ce, bag.all_scan_pmz)
            all_meta = torch.stack(
                [
                    torch.log1p(bag.all_scan_raw_peaks.clamp(min=0.0)) / 5.0,
                    torch.log1p(bag.all_scan_n_peaks.clamp(min=0.0)) / 5.0,
                ],
                dim=-1,
            )
            scan_tok = self.scan_tok_mlp(torch.cat([all_cond.float(), all_meta.float()], dim=-1))  # (B_q, S_all, d//2)
            q_exp = q_summary[:, None, :].expand(-1, scan_tok.shape[1], -1)
            rho_logits = self.rho_head(torch.cat([scan_tok, q_exp], dim=-1)).squeeze(-1)  # (B_q, S_all)
            rho_logits = rho_logits.masked_fill(~bag.all_scan_valid, -1e9)
            rho_all = torch.softmax(rho_logits, dim=-1) * bag.all_scan_valid.float()
            # Renormalise safely if all_scan_valid is all-False (padding query)
            rho_all = rho_all / rho_all.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            # Query-only scalar gate on ll: bounded in (0, 2), init 1.0 at zero weights
            pmz_q = (bag.all_scan_pmz * bag.all_scan_valid.float()).sum(1) / bag.all_scan_valid.sum(1).clamp(min=1).float()
            w_in = torch.cat([q_summary, (pmz_q / 1000.0)[:, None], torch.log1p(bag.n_scans_total)[:, None] / 4.0], dim=-1)
            w_ll = (2.0 * torch.sigmoid(self.w_ll_head(w_in).squeeze(-1))).float()  # (B_q,)
        return q_peak, q_summary, cos, sin, scan_bias, rho_all, w_ll

    def _stream_a_edges(
        self, bb: BackboneOut, bag: PeakBag, q_peak: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reduce exact kinetic `EdgeTable` messages into `(B_q, K, P, d)` + `(explained, log_mass)` `(B_q, K, P)`.

        Slices `EdgeTable` to exact live edges `E_real = int(t.n)` and runs the edge MLP at compact width
        `d_edge = 64` (projecting to `d_model` only AFTER pooling onto the `(B_q, K, P_bag)` grid), avoiding
        evaluating MLPs on 85-90% padding edges (~25-30x lower VRAM and ~10x faster than full-capacity `d_model`).
        """
        t = bb.table
        P_inst = bb.peak_w.shape[0]
        T_rows = bb.row_state.shape[0]
        B_q, K, P_bag = bag.inst_peak.shape

        # Slice to real edges only (1-word host read; eliminates ~2M zero-padded edges!)
        E_real = max(1, min(int(t.n.item()), t.peak.shape[0]))
        t_live = t._replace(
            peak=t.peak[:E_real],
            table_row=t.table_row[:E_real],
            iso=t.iso[:E_real],
            col=t.col[:E_real],
            log_share=t.log_share[:E_real],
            dmz=t.dmz[:E_real],
            ppm=t.ppm[:E_real],
            gate=t.gate[:E_real],
        )
        rp = responsibilities(t_live, P_inst, T_rows)
        real = rp.real
        mask = lambda x: torch.where(real, x.float(), 0.0)  # noqa: E731
        ls = mask(t_live.log_share).clamp(min=LOG_SHARE_MIN)
        dmz = mask(t_live.dmz).clamp(-DMZ_MAX, DMZ_MAX)
        scal = torch.stack(
            [
                ls / 10.0,
                dmz / 3.0,
                dmz**2 / 9.0,
                (mask(t_live.ppm) / 10.0).clamp(-5.0, 5.0),
                mask(t_live.gate) / NOISE_GATE_BOUND,
                (rp.lam / 10.0).clamp(min=-10.0),
            ],
            dim=-1,
        )
        kind = F.one_hot(
            torch.where(real, t_live.iso.clamp(0, ISO_ORDERS - 1) * ITEMS + t_live.col.clamp(0, ITEMS - 1), 0),
            ISO_ORDERS * ITEMS,
        )
        a_row = self.edge_row(bb.row_state.to(q_peak.dtype))
        edge_feat = self.edge_in(torch.cat([scal, kind.to(scal.dtype)], dim=-1).to(q_peak.dtype))
        pre = gather(a_row, torch.where(real, t_live.table_row, 0)) + edge_feat
        h_e = F.gelu(self.edge_mix(F.gelu(pre))).float()
        m_inst = segment_pool(rp.pi[:, None] * h_e, rp.dead, P_inst, presorted=True)  # (P_inst, d_edge) fp32

        # Gather compact `d_edge` into dense (B_q, K, P_bag) grid, then project once to `d_model`
        ip = bag.inst_peak
        ok = (ip >= 0) & (ip < P_inst) & bag.cand_valid[:, :, None] & bag.valid[:, None, :]
        ip_safe = torch.where(ok, ip, 0)
        m_grid = self.edge_to_d(m_inst[ip_safe].to(q_peak.dtype)) * ok[..., None].to(q_peak.dtype)
        has_grid = (rp.n_edges[ip_safe] > 0) & ok
        lm_grid = torch.where(has_grid, rp.log_mass[ip_safe], 0.0)
        ne_grid = torch.where(has_grid, rp.n_edges[ip_safe], 0.0)

        gate = bag.gate[:, None, :].expand(B_q, K, P_bag)
        log_w = torch.log(bag.w.clamp(min=1e-8))[:, None, :].expand(B_q, K, P_bag)
        hf = has_grid.float()
        psi = torch.stack(
            [
                hf,
                (lm_grid / 10.0).clamp(min=-10.0),
                hf * torch.log1p(ne_grid) / 2.0,
                gate / NOISE_GATE_BOUND,
                F.logsigmoid(gate) / NOISE_GATE_BOUND,
                F.logsigmoid(-gate) / NOISE_GATE_BOUND,
                log_w / 5.0,
            ],
            dim=-1,
        )
        stream_a = m_grid + self.peak_psi(psi.to(q_peak.dtype))
        stream_a = stream_a + self.edge_q(q_peak)[:, None, :, :] * hf[..., None].to(q_peak.dtype)
        return stream_a * ok[..., None].to(q_peak.dtype), has_grid, lm_grid, ok

    def _hard_ctx_competition(
        self, has_grid: torch.Tensor, lm_grid: torch.Tensor, ctx_mask: torch.Tensor, ok: torch.Tensor
    ) -> torch.Tensor:
        """Scale/tail-invariant `R_list`-style peak competition scalars over the unit-shared hard context `ctx_mask`."""
        in_ctx = (ctx_mask[:, :, None] & ok).float()  # (B_q, K, P)
        n_ctx = in_ctx.sum(dim=1, keepdim=True).clamp(min=1.0)
        reach = (has_grid.float() * in_ctx).sum(dim=1, keepdim=True) / n_ctx  # (B_q, 1, P)
        lm_ctx = torch.where(has_grid & (in_ctx > 0), lm_grid, torch.full_like(lm_grid, -1e9))
        best_lm = lm_ctx.amax(dim=1, keepdim=True)
        has_any = (has_grid & (in_ctx > 0)).any(dim=1, keepdim=True)
        rel = torch.where(has_grid & has_any, (lm_grid - best_lm).clamp(-100.0, 20.0) / 10.0, 0.0)
        uniq_hit = has_grid.float() * (1.0 - reach)
        feats = torch.stack([reach.expand_as(lm_grid), rel, uniq_hit], dim=-1)
        return feats * ok[..., None].float()

    def forward(self, bb: BackboneOut, bag: PeakBag, *, return_grounding: bool = False) -> IsoFormerOut:
        B_q, K, P = bag.inst_peak.shape
        dev = bag.mz.device

        # Bit-exact active-query compaction: skip dead padding queries (`~u.member`) through Q_bag, Stream A/B,
        # Axial stack and Readout (~1.5x faster and ~1.5x lower VRAM with zero approximation!).
        active_q = bag.cand_valid.any(dim=1) & bag.valid.any(dim=1)
        if not active_q.all():
            idx = torch.nonzero(active_q, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                z = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
                w1 = torch.ones((B_q,), dtype=torch.float32, device=dev)
                gr = torch.zeros((B_q, K, P), dtype=torch.float32, device=dev) if return_grounding else None
                return IsoFormerOut(z, z, z, z, w1, gr)
            sub_bag = PeakBag(*(t.index_select(0, idx) for t in bag))
            sub_out = self._forward_active(bb, sub_bag, return_grounding=return_grounding)
            score = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            ll_w = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            w_eff = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            r_iso = torch.zeros((B_q, K), dtype=torch.float32, device=dev)
            w_ll = torch.ones((B_q,), dtype=torch.float32, device=dev)
            score[idx] = sub_out.score.float()
            ll_w[idx] = sub_out.ll_weighted.float()
            w_eff[idx] = sub_out.w_eff.float()
            r_iso[idx] = sub_out.r_iso.float()
            w_ll[idx] = sub_out.w_ll.float()
            gr = None
            if return_grounding and sub_out.peak_grounding is not None:
                gr = torch.zeros((B_q, K, P), dtype=torch.float32, device=dev)
                gr[idx] = sub_out.peak_grounding.float()
            return IsoFormerOut(score, ll_w, w_eff, r_iso, w_ll, gr)

        return self._forward_active(bb, bag, return_grounding=return_grounding)

    def _forward_active(self, bb: BackboneOut, bag: PeakBag, *, return_grounding: bool = False) -> IsoFormerOut:
        B_q, K, P = bag.inst_peak.shape
        d, H = self.cfg.d_model, self.cfg.n_heads
        dev = bag.mz.device

        # 1. O(M) Graph Adapter + dynamic molecule token unpacking
        mol_tokens, mol_valid, mol_n_tok = self._unpack_molecules(bb)

        # 2. Candidate-independent multi-scan Q_bag
        q_peak, _q_sum, cos, sin, scan_bias, rho_all, w_ll = self._encode_query_bag(bag)

        # 3. Dual-grounded (B_q, K, P, d) cell binding
        stream_a, has_grid, lm_grid, ok = self._stream_a_edges(bb, bag, q_peak)
        stream_b = self.peak_atom(q_peak, mol_tokens, mol_valid, mol_n_tok, bag.cand_mol, bag.cand_valid)

        cell = self.cell_q(q_peak)[:, None, :, :] + stream_a + stream_b
        if self.comp_proj is not None:
            comp = self._hard_ctx_competition(has_grid, lm_grid, bag.ctx_mask, ok)
            cell = cell + self.comp_proj(comp.to(cell.dtype))
        h = F.gelu(self.cell_ln(cell)) * ok[..., None].to(cell.dtype)

        # 4. Axial Comparative Stack (Arm 1A: Peak-axis only; Arm 1B: Peak-axis + Hard-Ctx Candidate-axis)
        # Detach `scan_bias` inside the K-replicated Axial stack so `flex_attention` backward performs ZERO
        # 38,400-way atomic adds into `(B_q, H, S, S)` (`scan_pair_mlp` trains cleanly via `Q_bag`'s 3 layers!).
        ax_scan_bias = scan_bias.detach()
        for layer in self.ax_layers:
            if self.cfg.grad_checkpoint and self.training:
                h = checkpoint(
                    layer,
                    h,
                    self.rope,
                    cos,
                    sin,
                    bag.valid,
                    bag.scan_idx,
                    ax_scan_bias,
                    bag.cand_valid,
                    bag.ctx_mask,
                    use_reentrant=False,
                )
            else:
                h = layer(h, self.rope, cos, sin, bag.valid, bag.scan_idx, ax_scan_bias, bag.cand_valid, bag.ctx_mask)
        h = self.ax_ln(h)

        # 5. Scan-Aware + Peak-Aware Readout (fp32 for logit precision)
        with torch.autocast(dev.type, enabled=False):
            hf = h.float()
            log_w = torch.log(bag.w.clamp(min=1e-8))[:, None, :]  # (B_q, 1, P)
            # Multi-head peak attention pool
            a_logits = self.pool_attn(hf) + self.pool_attn_w[None, None, None, :] * log_w[..., None]  # (B_q, K, P, H)
            a_logits = a_logits.masked_fill(~ok[..., None], -1e9)
            a_w = torch.softmax(a_logits, dim=2) * ok[..., None].float()  # (B_q, K, P, H)
            val = self.pool_val(hf).view(B_q, K, P, H, d // H)
            peak_pool = (a_w[..., None] * val).sum(dim=2).reshape(B_q, K, d)

            # Per-scan soft-min / mean / max summary (veto-scan detector over Stream A+B embeddings, zero spec_ll leak)
            S_bag = bag.scan_valid.shape[1]
            s_emb = self.scan_score(hf)  # (B_q, K, P, d//2)
            # Average peaks within each scan slot s in 0..S_bag-1
            s_idx = bag.scan_idx[:, None, :, None].expand(B_q, K, P, 1)  # (B_q, K, P, 1)
            s_onehot = F.one_hot(s_idx.squeeze(-1).clamp(0, S_bag - 1), S_bag).float() * ok[..., None].float()
            # (B_q, K, S_bag, P) @ (B_q, K, P, d//2) -> (B_q, K, S_bag, d//2)
            s_cnt = s_onehot.sum(dim=2).clamp(min=1.0)  # (B_q, K, S_bag)
            s_has = (s_onehot.sum(dim=2) > 0) & bag.cand_valid[:, :, None]  # (B_q, K, S_bag)
            s_mean_emb = torch.matmul(s_onehot.transpose(-1, -2), s_emb) / s_cnt[..., None]

            n_s = s_has.sum(dim=2, keepdim=True).clamp(min=1).float()
            scan_mean = (s_mean_emb * s_has[..., None].float()).sum(dim=2) / n_s
            s_for_min = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, 1e4))
            s_for_max = torch.where(s_has[..., None], s_mean_emb, torch.full_like(s_mean_emb, -1e4))
            has_any_s = s_has.any(dim=2, keepdim=True).float()
            # Smooth soft-min / soft-max across scans (temperature 1.0) for differentiable veto gradients
            scan_smin = -torch.logsumexp(-s_for_min, dim=2) * has_any_s
            scan_smax = torch.logsumexp(s_for_max, dim=2) * has_any_s

            pooled = self.post_pool_proj(torch.cat([peak_pool, scan_mean, scan_smin, scan_smax], dim=-1))
            if self.post_cand is not None:
                pooled = self.post_cand(pooled, bag.cand_valid, bag.ctx_mask)
            r_iso = self.readout_head(pooled).squeeze(-1) * bag.cand_valid.float()  # (B_q, K)

            # 6. Exact kinetic likelihood aggregation with saturating multi-scan weight
            # eff_n(S) = S / (1 + S / scan_sat): ~S for S=1..4, saturates smoothly at scan_sat for S=19..106!
            s_tot = bag.n_scans_total.clamp(min=0.0)
            eff_n = s_tot / (1.0 + s_tot / self.cfg.scan_sat)
            w_eff_q = w_ll * eff_n  # (B_q,)
            # Weighted average spec_ll across ALL scans of the query (sum_s rho_all[q, s] = 1)
            ll_avg = (bag.all_scan_ll * rho_all[:, None, :]).sum(dim=-1)  # (B_q, K)
            ll_weighted = (w_eff_q[:, None] * ll_avg) * bag.cand_valid.float()
            w_eff = w_eff_q[:, None].expand(B_q, K) * bag.cand_valid.float()
            score = ll_weighted + r_iso

        grounding = a_w.mean(dim=-1) if return_grounding else None
        return IsoFormerOut(score=score, ll_weighted=ll_weighted, w_eff=w_eff, r_iso=r_iso, w_ll=w_ll, peak_grounding=grounding)
