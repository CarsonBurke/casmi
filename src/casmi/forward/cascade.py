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

import math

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
ION_MODES = 3  # 0: pos_protic ([M+H]+/[M+NH4]+/solvent), 1: pos_metal ([M+Na]+/[M+K]+), 2: neg_anion ([M-H]-/[M+Cl]-/formate)
_SSMAX_REF_LOG_N = math.log(256.0)
_SSMAX_INIT_ALPHA = math.log(math.e - 1.0)  # softplus(alpha) == 1.0 at init


def adduct_ion_modes(adducts: tuple[str, ...] | list[str]) -> list[int]:
    """Deterministic chemical mapping from adduct strings to 3 ionization-competition modes (zero dataset IDs).

    Uses `casmi.forward.kinetics.adduct_tables` (`ADDUCT_CLASSES = protonated, metal, solvent, deprotonated, anion`):
      - 0: protonated / protic-solvent positive ions (`[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, ...)
      - 1: alkali-metal positive ions (`[M+Na]+`, `[M+K]+`, `[M+2Na-H]+`, ...)
      - 2: deprotonated / anion negative ions (`[M-H]-`, `[M+Cl]-`, `[M+CH2O2-H]-`, ...)
    """
    from casmi.forward.kinetics import adduct_tables

    cls = adduct_tables(tuple(adducts))["cls"]
    return [0 if int(c) in (0, 2) else (1 if int(c) == 1 else 2) for c in cls]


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
        log_n_ratio: torch.Tensor | None = None,
        sdpa_plan: tuple | None = None,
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
        self.log_n_ratio = log_n_ratio
        self.sdpa_plan = sdpa_plan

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
        *,
        scale_invariant: bool = False,
        asymmetric: bool = False,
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
        u = project_masks(lo, hi, byte_table)
        log_n_ratio = None
        if scale_invariant:
            # Exact per-molecule fragment count for scale-invariant isomer fractions and SSMax temperature.
            fm_long = frag_mol.long()
            mol_frags = segment_pool(valid_f[:, None], fm_long, n_mols)[:, 0]
            n_frags_mol = gather(mol_frags[:, None], fm_long)[:, 0].clamp(min=1.0)
            log_n_mol = torch.log1p(n_mol_f).clamp(min=1.0)
            log_n_frags = torch.log1p(n_frags_mol).clamp(min=1.0)
            struct_feat = torch.stack(
                (
                    n_in_f / n_mol_f,
                    torch.log1p(n_in_f) / log_n_mol,
                    (cuts == 0).float(),
                    (cuts == 1).float(),
                    (cuts == 2).float(),
                    (cuts == 3).float(),
                    torch.log1p(other_cnt) / log_n_frags,
                    has_comp.float(),
                ),
                dim=-1,
            ) * valid_f[:, None]
            # Bounded-norm geometry (every block norm <= 1.0 for all n_in in 1..128):
            # - asymmetric=True (v4.3): (u / sqrt(n_in), u / n_in) gives exact symmetric cosine overlap, exact
            #   child-in-parent indicator (|m_q & m_k| / n_k) / sqrt(n_q) constant over all children k <= q, and
            #   immediate-parent routing (|m_q & m_k| / n_q) / sqrt(n_k), with zero sqrt(n_in) blowup.
            # - asymmetric=False (v4.2): (u / sqrt(n_in), u / sqrt(n_mol)).
            inv_sqrt_in = n_in_f.clamp(min=1.0).rsqrt()[:, None]
            second_scale = (
                n_in_f.clamp(min=1.0).reciprocal()[:, None]
                if asymmetric
                else n_mol_f.rsqrt()[:, None]
            )
            geo_feat = torch.cat((u * inv_sqrt_in, u * second_scale, struct_feat), dim=-1) * valid_f[:, None]
            # Strictly positive smooth SSMax ratio: 0.25 at N<=4, 0.50 at N=16, 1.00 at N=256, 1.58 at N=6440.
            log_n_ratio = (torch.log(n_frags_mol.clamp(min=2.0)) / _SSMAX_REF_LOG_N).clamp(min=0.25)
        else:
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
            inv_n = n_in_f.clamp(min=1.0).reciprocal()[:, None]
            geo_feat = torch.cat((u * 0.25, u * inv_n, struct_feat), dim=-1) * valid_f[:, None]

        def same_run(b, h, q, k):
            return run[q] == run[k]

        can_flex = _can_flex_cascade(dev)
        mask = run_block_mask(run, same_run) if can_flex else None
        sdpa_plan = None if can_flex else _build_packed_sdpa_plan(run, valid=valid)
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
            log_n_ratio=log_n_ratio,
            sdpa_plan=sdpa_plan,
        )


def _can_flex_cascade(device: torch.device) -> bool:
    """FlexAttention requires Ampere+ (SM80+); Kaggle T4 (SM75) and CPU use packed per-run SDPA."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


_PACKED_SDPA_MAX_ELEMS = 4_194_304  # 16 MiB FP32 attention matrix cap (safe on 15 GiB Kaggle T4 SM75!)


def _build_packed_sdpa_plan(
    run: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    h_ref: int = 4,
) -> tuple[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor], ...]:
    """Precompute length-bucketed, memory-capped gather/scatter indices ONCE per batch (`CascadeContext.build`)
    so multi-layer T4 SM75 cascade inference incurs zero per-layer CPU-GPU syncs or index rebuilds."""
    if run.numel() == 0:
        return ()
    dev = run.device
    _, counts = torch.unique_consecutive(run, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    if valid is not None:
        keep = valid[starts]
        starts = starts[keep]
        counts = counts[keep]
        if counts.numel() == 0:
            return ()

    c_cpu = counts.cpu().tolist()
    s_cpu = starts.cpu().tolist()
    buckets: dict[int, list[tuple[int, int]]] = {}
    for st, cnt in zip(s_cpu, c_cpu, strict=True):
        b = 16
        while b < cnt:
            b <<= 1
        buckets.setdefault(b, []).append((st, cnt))

    plan: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _, pairs in buckets.items():
        l_max = max(cnt for _, cnt in pairs)
        q_chunk = min(l_max, max(64, _PACKED_SDPA_MAX_ELEMS // max(1, h_ref * l_max)))
        r_chunk = max(1, _PACKED_SDPA_MAX_ELEMS // max(1, h_ref * q_chunk * l_max))
        for r0 in range(0, len(pairs), r_chunk):
            sub = pairs[r0 : r0 + r_chunk]
            n_sub = len(sub)
            sub_starts = torch.tensor([st for st, _ in sub], device=dev, dtype=torch.long)
            sub_counts = torch.tensor([cnt for _, cnt in sub], device=dev, dtype=torch.long)
            total_tok = sum(cnt for _, cnt in sub)
            run_id = torch.repeat_interleave(torch.arange(n_sub, device=dev, dtype=torch.long), sub_counts)
            local_off = torch.cumsum(sub_counts, 0) - sub_counts
            local_pos = torch.arange(total_tok, device=dev, dtype=torch.long) - local_off[run_id]
            src_idx = sub_starts[run_id] + local_pos
            flat_idx = run_id * l_max + local_pos
            pos = torch.arange(l_max, device=dev)[None, :]
            attn_mask = (pos < sub_counts[:, None])[:, None, None, :]  # (R, 1, 1, L_max)
            plan.append((n_sub, l_max, src_idx, flat_idx, attn_mask))
    return tuple(plan)


def _packed_run_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    plan: tuple | None = None,
) -> torch.Tensor:
    """Exact deterministic memory-bounded within-run SDPA fallback for CPU and pre-Ampere GPUs (Kaggle T4 SM75).

    Buckets contiguous runs by length and chunks both batch and query dimensions so peak attention-matrix memory
    stays <= ~16 MiB even under deterministic Math SDPA on heavy natural products (`L >> 256`) and large batches,
    eliminating the O(n_runs * L_max^2) 26+ GiB VRAM blowup of naive global padding. Skips pure-padding runs when
    `valid` is provided and reuses precomputed `CascadeContext.sdpa_plan` across cascade layers.
    """
    _, H, N, hd = q.shape
    if N == 0:
        return q.new_empty(q.shape)
    dev = q.device
    if plan is None:
        plan = _build_packed_sdpa_plan(run, valid=valid, h_ref=H)
    if not plan:
        return torch.zeros(q.shape, device=dev, dtype=v.dtype)

    work_dtype = v.dtype
    q_nhd = q[0].to(work_dtype).transpose(0, 1)  # (N, H, hd)
    k_nhd = k[0].to(work_dtype).transpose(0, 1)
    v_nhd = v[0].transpose(0, 1)
    out_nhd = torch.zeros((N, H, hd), device=dev, dtype=work_dtype)

    for n_sub, l_max, src_idx, flat_idx, attn_mask in plan:
        q_chunk = min(l_max, max(64, _PACKED_SDPA_MAX_ELEMS // max(1, H * l_max)))
        q_pad = torch.zeros((n_sub * l_max, H, hd), device=dev, dtype=work_dtype)
        k_pad = torch.zeros((n_sub * l_max, H, hd), device=dev, dtype=work_dtype)
        v_pad = torch.zeros((n_sub * l_max, H, hd), device=dev, dtype=work_dtype)
        q_pad[flat_idx] = q_nhd[src_idx]
        k_pad[flat_idx] = k_nhd[src_idx]
        v_pad[flat_idx] = v_nhd[src_idx]
        q_b = q_pad.view(n_sub, l_max, H, hd).transpose(1, 2)
        k_b = k_pad.view(n_sub, l_max, H, hd).transpose(1, 2)
        v_b = v_pad.view(n_sub, l_max, H, hd).transpose(1, 2)

        if q_chunk >= l_max:
            out_b = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=attn_mask)
        else:
            out_b = torch.empty_like(q_b)
            for q0 in range(0, l_max, q_chunk):
                q1 = min(l_max, q0 + q_chunk)
                out_b[:, :, q0:q1, :] = F.scaled_dot_product_attention(
                    q_b[:, :, q0:q1, :], k_b, v_b, attn_mask=attn_mask
                ).to(work_dtype)
        out_nhd[src_idx] = out_b.to(work_dtype).transpose(1, 2).reshape(n_sub * l_max, H, hd)[flat_idx]
    return out_nhd.transpose(0, 1)[None]


def _cpu_run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    plan: tuple | None = None,
) -> torch.Tensor:
    """Exact CPU / SM75 reference for within-run SDPA (SM80+ CUDA runs `_flex_fast`)."""
    return _packed_run_sdpa(q, k, v, run, valid=valid, plan=plan)


def _local_competition(h: torch.Tensor, ctx: CascadeContext, dev: str, act: torch.dtype) -> torch.Tensor:
    """Concatenate (h, cleavage complement M \\ f, leave-one-out same-formula isomer mean, struct_feat)."""
    h_comp = gather(h, ctx.comp_idx) * ctx.has_comp[:, None].to(act)
    with torch.autocast(dev, enabled=False):
        hf = h.float()
        hf_valid = torch.where(ctx.valid[:, None], hf, torch.zeros_like(hf))
        form_sum = segment_pool(hf_valid, ctx.formula, ctx.n_formulas)
        iso_mean = (gather(form_sum, ctx.formula) - hf_valid) / ctx.iso_denom[:, None]
        h_iso = torch.where(ctx.has_iso[:, None], iso_mean, torch.zeros_like(iso_mean)).to(act)
    return torch.cat((h, h_comp, h_iso, ctx.struct_feat.to(act)), dim=-1)


class FragmentCascadeBlock(nn.Module):
    """Native-BF16 inter-fragment cascade competition block with FP32 residual stream.

    Combines:
      1. Exact local competition (cleavage complement M \\ f + same-formula isomers + 8-dim structural features)
      2. Pure BF16 intra-molecule self-attention with factorized bitmask-containment Q/K routing (`score_mod=None`)
         and optional Scalable-Softmax (`ssmax=True`) per-head `log(N_mol)` temperature scaling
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
        ssmax: bool = False,
    ):
        super().__init__()
        self.heads, self.qk_norm, self.ssmax = heads, qk_norm, ssmax
        # 1. Local exact complement + isomer-group competition
        self.ln1 = nn.LayerNorm(d)
        self.local_in = nn.Linear(3 * d + STRUCT_DIM, d)
        self.local_out = nn.Linear(d, d)
        # 2. Global intra-molecule BF16 cascade self-attention (pure block_mask, no score_mod atomics)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.geo_q = nn.Linear(GEO_FEAT_DIM, d, bias=False)
        self.geo_k = nn.Linear(GEO_FEAT_DIM, d, bias=False)
        if ssmax:
            # Per-head smooth exponent s_h = softplus(ssmax_alpha) initialized to 1.0 so
            # q_scale = (log(max(N_mol, 2)) / log(256)) ** s_h is strictly positive for all N >= 2.
            self.ssmax_alpha = nn.Parameter(torch.full((heads,), _SSMAX_INIT_ALPHA))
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
        local_feat = _local_competition(h, ctx, dev, act)
        x = x + self.local_out(F.gelu(self.local_in(local_feat))).float()

        # 2. Pure BF16 intra-molecule cascade self-attention (zero score_mod atomics; QK-norm + optional SSMax)
        h2 = self.ln2(x).to(act)
        q, k, v = self.qkv(h2).view(N, 3, H, hd).permute(1, 2, 0, 3)[:, None].unbind(0)
        geo = ctx.geo_feat.to(act)
        dq = self.geo_q(geo).view(N, H, hd).transpose(0, 1)[None]
        dk = self.geo_k(geo).view(N, H, hd).transpose(0, 1)[None]
        q, k = q + dq, k + dk
        if self.qk_norm:
            q, k = F.rms_norm(q, (hd,)).to(act), F.rms_norm(k, (hd,)).to(act)
        if self.ssmax and ctx.log_n_ratio is not None:
            with torch.autocast(dev, enabled=False):
                s = F.softplus(self.ssmax_alpha.float()).clamp(max=2.5)
                q_scale = ctx.log_n_ratio[:, None].pow(s[None, :]).transpose(0, 1)[None, :, :, None]
                q = (q.float() * q_scale).to(act)
        if _can_flex_cascade(x.device):
            m = ctx.mask
            a = _flex_fast(
                q, k, v, ctx.run, m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices
            )
        else:
            a = _cpu_run_attention(q, k, v, ctx.run, valid=ctx.valid, plan=ctx.sdpa_plan)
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


class IonModeCascadeHead(nn.Module):
    """Lightweight ionization-mode-specific Stevenson complement + isomer competition head (runs once per molecule).

    Outputs `(SL, n_modes, d)` FP32 fragment states so positive-protic, alkali-metal, and negative/anion modes
    learn independent (including opposite-sign) charge-retention competition without extra attention passes.
    """

    def __init__(self, d: int, n_modes: int = ION_MODES, zero_init: bool = True):
        super().__init__()
        self.d = d
        self.n_modes = n_modes
        self.ln = nn.LayerNorm(d)
        self.mlp_in = nn.Linear(3 * d + STRUCT_DIM, 2 * d)
        self.mlp_out = nn.Linear(2 * d, n_modes * d)
        if zero_init:
            nn.init.zeros_(self.mlp_out.weight)
            nn.init.zeros_(self.mlp_out.bias)

    def forward(self, x: torch.Tensor, ctx: CascadeContext) -> torch.Tensor:
        N, d = x.shape
        dev = x.device.type
        act = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else x.dtype
        h = self.ln(x).to(act)
        feat = _local_competition(h, ctx, dev, act)
        delta = self.mlp_out(F.gelu(self.mlp_in(feat))).view(N, self.n_modes, d).float()
        return x[:, None, :] + delta
