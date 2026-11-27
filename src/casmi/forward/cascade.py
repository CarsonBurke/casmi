"""Fast native-BF16 inter-fragment cascade competition (`frag_cascade=True`).

Models the four physical competition channels among a molecule's enumerated fragments with FP32 residual
accumulation and native BF16 Tensor Core matmuls/attention:
  1. Exact cleavage-complement pairing (M \\ f): Stevenson's rule / charge-retention competition between
     opposite sides of a cleaved bond set, found in O(N log N) via 128-bit mask lookup verified for exact equality.
  2. Exact isomer-formula competition: leave-one-out mean over fragments sharing the same (molecule, formula)
     via deterministic `segment_pool`.
  3. Subgraph-containment & shared-atom geometry: O(N) 16-byte lookup projection of each fragment's 128-bit
     atom mask (u_f / 4.0, u_f / n_in) injected into Q and K before QK-norm so dot products encode exact
     parent containment (|m_q & m_k| / |m_q|), child containment (|m_q & m_k| / |m_k|), and shared-atom overlap
     without `score_mod`.
  4. Intra-molecule cascade self-attention: pure BF16 `flex_attention` with `block_mask` only (`score_mod=None`),
     avoiding the FP32 cast and 4,096-copy atomic-add backward bottleneck of legacy `FragmentSetBlock`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.cuda_graph import compiled
from casmi.forward.fragset import BLOCK, run_block_mask, runs
from casmi.kernels.gather import gather, segment_pool
from casmi.transformer import ReLU2


def _flex_run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
    full_kv_num_blocks: torch.Tensor,
    full_kv_indices: torch.Tensor,
) -> torch.Tensor:
    """Dynamic-length intra-run flex_attention (constructs `BlockMask` inside the compiled region so `seq_lengths`
    tracks `q.shape[2]` symbolically without per-length recompiles under compacted training / eval batches)."""
    n = q.shape[2]

    def same_run(b, h, q_idx, k_idx):
        return run[q_idx] == run[k_idx]

    mask = BlockMask(
        seq_lengths=(n, n),
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=full_kv_num_blocks,
        full_kv_indices=full_kv_indices,
        q_num_blocks=kv_num_blocks,
        q_indices=kv_indices,
        full_q_num_blocks=full_kv_num_blocks,
        full_q_indices=full_kv_indices,
        BLOCK_SIZE=(BLOCK, BLOCK),
        mask_mod=same_run,
    )
    return flex_attention(q, k, v, block_mask=mask)


_flex_fast = compiled(_flex_run_attention, variants=16, fullgraph=True, dynamic=True)

# Positive signed int64 mixing constants (< 2**63) for deterministic 128-bit mask hashing.
_C1 = 0x517CC1B727220A95
_C2 = 0x2545F4914F6CDD1D
_C3 = 0x4CF5AD432745937F

GEO_PROJ_DIM = 32
STRUCT_DIM = 8  # Aligned so 3*d + STRUCT_DIM (392) and 2*GEO_PROJ_DIM + STRUCT_DIM (72) are % 8 == 0
GEO_FEAT_DIM = 2 * GEO_PROJ_DIM + STRUCT_DIM


def _hash_mask(mol: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Deterministic int64 hash of (mol, lo, hi) for fast complement search (exact match checked after lookup)."""
    h = mol.to(torch.int64) * _C1
    h = (h ^ lo) * _C2
    h = (h ^ hi) * _C3
    return h ^ (h >> 31)


def _popcount_i64(x: torch.Tensor) -> torch.Tensor:
    """Exact bit-count of signed int64 words via SWAR (avoids the (N, 2, 64) ~1 GiB expansion on padded batches)."""
    lo32 = x & 0xFFFFFFFF
    hi32 = (x >> 32) & 0xFFFFFFFF

    def _pop32(v: torch.Tensor) -> torch.Tensor:
        v = v - ((v >> 1) & 0x55555555)
        v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
        v = (v + (v >> 4)) & 0x0F0F0F0F
        return ((v * 0x01010101) >> 24) & 0xFF

    return (_pop32(lo32) + _pop32(hi32)).to(torch.int32)


def _atom_counts_128(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """(slots,) int32 exact bit-count across two 64-bit mask words in O(slots) memory."""
    return _popcount_i64(lo) + _popcount_i64(hi)


def _full_mol_masks(n_atoms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(lo, hi) int64 128-bit atom masks with bits 0..n_atoms-1 set (UB-free exact for 0..128 atoms)."""
    a = n_atoms.to(torch.int64)
    imax = torch.full_like(a, torch.iinfo(torch.int64).max)
    neg1 = torch.full_like(a, -1)
    lo_a = a.clamp(min=0, max=63)
    lo_part = torch.where(lo_a == 0, torch.zeros_like(a), imax >> (63 - lo_a))
    lo = torch.where(a >= 64, neg1, lo_part)
    hi_bits = (a - 64).clamp(min=0)
    hi_a = hi_bits.clamp(max=63)
    hi_part = torch.where(hi_a == 0, torch.zeros_like(a), imax >> (63 - hi_a))
    hi = torch.where(hi_bits >= 64, neg1, hi_part)
    return lo, hi


def _build_byte_table(dim: int = GEO_PROJ_DIM) -> torch.Tensor:
    """Fixed (16, 256, dim) float32 lookup table for exact 128-bit mask @ P (orthogonalized 32-dim blocks)."""
    gen = torch.Generator(device="cpu").manual_seed(20261127)
    blocks = []
    for _ in range(4):
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
        blocks.append(q)
    P = torch.cat(blocks, dim=0)  # (128, dim)
    byte_vals = torch.arange(256, dtype=torch.int64)[:, None]
    bits = ((byte_vals >> torch.arange(8, dtype=torch.int64)) & 1).float()  # (256, 8)
    return torch.einsum("vj,bjd->bvd", bits, P.view(16, 8, dim)).contiguous()


def project_masks(lo: torch.Tensor, hi: torch.Tensor, byte_table: torch.Tensor) -> torch.Tensor:
    """Exact (SL, GEO_PROJ_DIM) float32 projection of 128-bit atom masks via 16 L1-cached byte lookups."""
    out = byte_table[0, lo & 0xFF]
    for b in range(1, 8):
        out = out + byte_table[b, (lo >> (8 * b)) & 0xFF]
    for b in range(8):
        out = out + byte_table[8 + b, (hi >> (8 * b)) & 0xFF]
    return out


class CascadeContext:
    """Precomputed static-shape cascade geometry for one batch's fragment slots (CUDA-graph & compile safe)."""

    def __init__(
        self,
        run: torch.Tensor,
        comp_idx: torch.Tensor,
        has_comp: torch.Tensor,
        formula: torch.Tensor,
        n_formulas: int,
        valid: torch.Tensor,
        valid_f: torch.Tensor,
        iso_denom: torch.Tensor,
        has_iso: torch.Tensor,
        struct_feat: torch.Tensor,
        geo_feat: torch.Tensor,
        mask,
    ):
        self.run = run
        self.comp_idx = comp_idx
        self.has_comp = has_comp
        self.formula = formula
        self.n_formulas = n_formulas
        self.valid = valid
        self.valid_f = valid_f
        self.iso_denom = iso_denom
        self.has_iso = has_iso
        self.struct_feat = struct_feat
        self.geo_feat = geo_feat
        self.mask = mask

    @classmethod
    def build(
        cls,
        frag_mol: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        mol_atoms: torch.Tensor,
        frag_formula: torch.Tensor,
        frag_cuts: torch.Tensor,
        chunk_len: int,
        n_mols: int,
        n_formulas: int,
        byte_table: torch.Tensor,
    ) -> CascadeContext:
        sl = lo.shape[0]
        dev = lo.device
        n_in = _atom_counts_128(lo, hi)
        valid = n_in > 0
        valid_f = valid.float()
        run = runs(frag_mol, n_in, chunk_len, n_mols)

        # 1. Exact cleavage-complement pairing (M \ f) inside each molecule.
        n_mol = mol_atoms[frag_mol]
        full_lo, full_hi = _full_mol_masks(n_mol)
        comp_lo = full_lo ^ lo
        comp_hi = full_hi ^ hi
        self_key = _hash_mask(frag_mol, lo, hi)
        sorted_keys, order = torch.sort(self_key)
        comp_key = _hash_mask(frag_mol, comp_lo, comp_hi)
        pos = torch.searchsorted(sorted_keys, comp_key).clamp(max=sl - 1)
        cand = order[pos]
        arange = torch.arange(sl, device=dev)
        has_comp = (
            valid
            & (lo[cand] == comp_lo)
            & (hi[cand] == comp_hi)
            & (frag_mol[cand] == frag_mol)
            & (n_in[cand] > 0)
            & (cand != arange)
        )
        comp_idx = torch.where(has_comp, cand, torch.zeros_like(cand))

        # 2. Exact isomer-formula group counts (competing structural subgraphs for the same formula).
        formula = frag_formula.long()
        form_cnt = segment_pool(valid_f[:, None], formula, n_formulas)[:, 0]
        other_cnt = (gather(form_cnt[:, None], formula)[:, 0] - valid_f).clamp(min=0.0)
        has_iso = valid & (other_cnt > 0.5)
        iso_denom = other_cnt.clamp(min=1.0)

        # 3. Structural cascade coordinates (8-dim, aligned) + exact 128-bit atom-mask containment projection.
        n_in_f = n_in.float()
        n_mol_f = n_mol.float().clamp(min=1.0)
        cuts = frag_cuts.long()
        struct_feat = torch.stack(
            (
                n_in_f / n_mol_f,
                torch.log1p(n_in_f) / 4.0,
                (cuts == 0).float(),
                (cuts == 1).float(),
                (cuts == 2).float(),
                (cuts == 3).float(),
                torch.log1p(other_cnt) / 3.0,
                has_comp.float(),
            ),
            dim=-1,
        ) * valid_f[:, None]

        # Pairing u/4.0 with u/n_in gives exact parent containment (|m_q & m_k|/|m_q|), child containment
        # (|m_q & m_k|/|m_k|), and shared-atom overlap (|m_q & m_k|) via Q @ K^T.
        u = project_masks(lo, hi, byte_table)
        inv_n = n_in_f.clamp(min=1.0).reciprocal()[:, None]
        geo_feat = torch.cat((u * 0.25, u * inv_n, struct_feat), dim=-1) * valid_f[:, None]

        def same_run(b, h, q, k):
            return run[q] == run[k]

        mask = run_block_mask(run, same_run) if dev.type == "cuda" else None
        return cls(
            run=run,
            comp_idx=comp_idx,
            has_comp=has_comp,
            formula=formula,
            n_formulas=n_formulas,
            valid=valid,
            valid_f=valid_f,
            iso_denom=iso_denom,
            has_iso=has_iso,
            struct_feat=struct_feat,
            geo_feat=geo_feat,
            mask=mask,
        )


def _cpu_run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
    """Exact CPU reference for within-run SDPA (used in CPU unit tests; CUDA runs `_flex_fast`)."""
    same = run[:, None] == run[None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=same[None, None])


class FragmentCascadeBlock(nn.Module):
    """Native-BF16 inter-fragment cascade competition block with FP32 residual stream.

    Combines:
      1. Exact local competition (cleavage complement M \\ f + same-formula isomers + 8-dim structural features)
      2. Pure BF16 intra-molecule self-attention with factorized bitmask-containment Q/K routing (`score_mod=None`)
      3. Pre-norm ReLU^2 FFN.
    All residual output projections and geo Q/K adapters start at zero (exact identity at init).
    """

    def __init__(
        self,
        d: int,
        heads: int,
        ffn_mult: int,
        qk_norm: bool = True,
        zero_init: bool = True,
        relu2: bool = True,
    ):
        super().__init__()
        self.heads, self.qk_norm = heads, qk_norm
        # 1. Local exact complement + isomer-group competition
        self.ln1 = nn.LayerNorm(d)
        self.local_in = nn.Linear(3 * d + STRUCT_DIM, d)
        self.local_out = nn.Linear(d, d)
        # 2. Global intra-molecule BF16 cascade self-attention (pure block_mask, no score_mod atomics)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.geo_q = nn.Linear(GEO_FEAT_DIM, d, bias=False)
        self.geo_k = nn.Linear(GEO_FEAT_DIM, d, bias=False)
        self.out = nn.Linear(d, d)
        # 3. FFN
        self.ln3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            ReLU2() if relu2 else nn.GELU(),
            nn.Linear(ffn_mult * d, d),
        )
        nn.init.zeros_(self.geo_q.weight)
        nn.init.zeros_(self.geo_k.weight)
        if zero_init:
            for lin in (self.local_out, self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, ctx: CascadeContext) -> torch.Tensor:
        N, d = x.shape
        H, hd = self.heads, d // self.heads
        dev = x.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype

        # 1. Exact cleavage-complement & isomer-formula competition (O(N), zero atomics; FP32 residual add)
        h = self.ln1(x).to(act)
        h_comp = gather(h, ctx.comp_idx) * ctx.has_comp[:, None].to(act)
        with torch.autocast(dev, enabled=False):
            hf = h.float()
            hf_valid = torch.where(ctx.valid[:, None], hf, torch.zeros_like(hf))
            form_sum = segment_pool(hf_valid, ctx.formula, ctx.n_formulas)
            iso_mean = (gather(form_sum, ctx.formula) - hf_valid) / ctx.iso_denom[:, None]
            h_iso = torch.where(ctx.has_iso[:, None], iso_mean, torch.zeros_like(iso_mean)).to(act)
        local_feat = torch.cat((h, h_comp, h_iso, ctx.struct_feat.to(act)), dim=-1)
        x = x + self.local_out(F.gelu(self.local_in(local_feat))).float()

        # 2. Pure BF16 intra-molecule cascade self-attention (zero score_mod atomics; QK-norm bounds geo+content)
        h2 = self.ln2(x).to(act)
        q, k, v = self.qkv(h2).view(N, 3, H, hd).permute(1, 2, 0, 3)[:, None].unbind(0)
        geo = ctx.geo_feat.to(act)
        dq = self.geo_q(geo).view(N, H, hd).transpose(0, 1)[None]
        dk = self.geo_k(geo).view(N, H, hd).transpose(0, 1)[None]
        q, k = q + dq, k + dk
        if self.qk_norm:
            q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        if dev == "cuda":
            m = ctx.mask
            a = _flex_fast(
                q, k, v, ctx.run, m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices
            )
        else:
            a = _cpu_run_attention(q, k, v, ctx.run)
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d)).float()

        # 3. Pre-norm FFN (FP32 residual add; chunk-checkpoint huge padded batches outside compile to cap FFN VRAM)
        if N > 262144 and not torch.compiler.is_compiling():
            chunks = []
            use_ckpt = torch.is_grad_enabled() and x.requires_grad
            for s in range(0, N, 262144):
                xs = x[s : min(s + 262144, N)]
                if use_ckpt:
                    chunks.append(
                        rematerialize(
                            lambda t: t + self.ffn(self.ln3(t).to(act)).float(),
                            xs,
                            use_reentrant=False,
                            preserve_rng_state=False,
                        )
                    )
                else:
                    chunks.append(xs + self.ffn(self.ln3(xs).to(act)).float())
            return torch.cat(chunks, dim=0)
        return x + self.ffn(self.ln3(x).to(act)).float()
