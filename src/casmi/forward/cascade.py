"""Fast native-BF16 inter-fragment cascade competition (`frag_cascade=True`).

Models the four physical competition channels among a molecule's enumerated fragments with FP32 residual
accumulation and native BF16 Tensor Core matmuls/attention:
  1. Exact cleavage-complement pairing (M \\ f): Stevenson's rule / charge-retention competition between
     opposite sides of a cleaved bond set, found in O(N log N) via 128-bit mask lookup verified for exact equality.
  2. Exact isomer-formula competition: leave-one-out mean over fragments sharing the same (molecule, formula)
     via deterministic `segment_pool`.
  3. Subgraph-containment & shared-atom geometry:
     - `dag_mode=False` (v4.0): O(N) 16-byte lookup projection (u_f / 4.0, u_f / n_in) injected into Q and K.
     - `dag_mode=True` (v4.4): zero-atomic 4-head exact 128-bit DAG `mask_mod` (children, parents, disjoint, global).
     - `dag_mode="hybrid"` (v4.5): Heads 0+1 exact 128-bit DAG `mask_mod` (children, parents, zero geo_q/geo_k blowup)
       + Heads 2+3 full-molecule `same_run` with continuous v4.0 `geo_q`/`geo_k` overlap routing.
  4. Intra-molecule cascade self-attention: BF16 `flex_attention` on SM80+, packed SDPA for CPU and T4, and
     an opt-in shape-static ragged FP16 backend for full within-run inference on SM75+.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
import triton
from torch import nn
from torch.library import triton_op, wrap_triton
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint as rematerialize

from casmi.cuda_graph import compiled
from casmi.forward.fragset import BLOCK, band_width, run_block_mask, runs
from casmi.kernels.dag_run_attention import (
    build_run_tile_plan,
    query_tile_for_head_dim,
    triton_dag_run_attention,
)
from casmi.kernels.gather import (
    _BLOCK as _GATHER_BLOCK,
    _block_finish_kernel,
    _block_sums_kernel,
    gather,
    injective_gather,
    segment_pool,
)
from casmi.kernels.run_attention import fp16_run_attention, run_attention_plan
from casmi.transformer import ReLU2

DAG_MODES = (False, True, "hybrid")


def run_all_partial_blocks(run: torch.Tensor, width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """All reachable intra-run blocks `[first_i..last_i]` marked partial so head-specific `mask_mod` runs everywhere."""
    nb = -(-run.shape[0] // BLOCK)
    pad = run[-1:] + 1
    r = torch.cat([run, pad.expand(nb * BLOCK - run.shape[0])]).view(nb, BLOCK)
    lo, hi = r[:, 0].contiguous(), r[:, -1].contiguous()
    first = torch.searchsorted(hi, lo)
    last = torch.searchsorted(lo, hi, right=True) - 1
    w = width or band_width(run.shape[0])
    n_tot = (last - first + 1).clamp(min=0, max=w)
    t = torch.arange(w, device=run.device)
    indices = torch.where(t < n_tot[:, None], first[:, None] + t, 0)
    return n_tot.to(torch.int32)[None, None].contiguous(), indices.to(torch.int32)[None, None].contiguous()


def dag_head_mask(
    run: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    h: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    *,
    hybrid: bool = False,
) -> torch.Tensor:
    """Exact 128-bit 4-head structural DAG attention mask (`score_mod=None`, zero atomics, 100% N_mol-invariant).

    Head types (`h & 3`):
      - 0: exact subgraph children (`k <= q`, downward fragmentation cascade) + self
      - 1: exact subgraph parents (`q <= k`, upward precursor cascade, incl. 2-cut ring cleavages) + self
      - 2: exact disjoint competitors (`(m_q & m_k) == 0`) + self when `hybrid=False`; full `same_run` when `hybrid=True`
      - 3: full molecule global competition (`same_run`)
    """
    same = run[qi] == run[ki]
    lq, hq, lk, hk = lo[qi], hi[qi], lo[ki], hi[ki]
    is_child = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
    is_parent = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
    ht = h & 3
    if hybrid:
        ok = ((ht == 0) & is_child) | ((ht == 1) & is_parent) | (ht >= 2) | (qi == ki)
    else:
        is_disj = ((lq & lk) == 0) & ((hq & hk) == 0)
        ok = ((ht == 0) & is_child) | ((ht == 1) & is_parent) | ((ht == 2) & is_disj) | (ht == 3) | (qi == ki)
    return same & ok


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


def _flex_dag_mask_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
) -> torch.Tensor:
    """Dynamic-length zero-atomic BF16 flex_attention with exact 128-bit 4-head DAG `mask_mod` (`score_mod=None`)."""
    n = q.shape[2]

    def mask_mod(b, h, qi, ki):
        return dag_head_mask(run, lo, hi, h, qi, ki, hybrid=False)

    mask = BlockMask(
        seq_lengths=(n, n),
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=kv_num_blocks,
        q_indices=kv_indices,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(BLOCK, BLOCK),
        mask_mod=mask_mod,
    )
    return flex_attention(q, k, v, block_mask=mask)


def _flex_hybrid_dag_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
) -> torch.Tensor:
    """Dynamic-length zero-atomic BF16 flex_attention with 2+2 hybrid DAG `mask_mod` (H0 child, H1 parent, H2-3 full)."""
    n = q.shape[2]

    def mask_mod(b, h, qi, ki):
        return dag_head_mask(run, lo, hi, h, qi, ki, hybrid=True)

    mask = BlockMask(
        seq_lengths=(n, n),
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=kv_num_blocks,
        q_indices=kv_indices,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(BLOCK, BLOCK),
        mask_mod=mask_mod,
    )
    return flex_attention(q, k, v, block_mask=mask)


def _flex_dag_2h_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    run: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    kv_num_blocks: torch.Tensor,
    kv_indices: torch.Tensor,
) -> torch.Tensor:
    """Dynamic-length zero-atomic BF16 flex_attention for 2-type exact 128-bit DAG heads (h&1==0 child, h&1==1 parent)."""
    n = q.shape[2]

    def mask_mod(b, h, qi, ki):
        same = run[qi] == run[ki]
        lq, hq, lk, hk = lo[qi], hi[qi], lo[ki], hi[ki]
        is_child = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
        is_parent = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
        ok = torch.where((h & 1) == 1, is_parent, is_child) | (qi == ki)
        return same & ok

    mask = BlockMask(
        seq_lengths=(n, n),
        kv_num_blocks=kv_num_blocks,
        kv_indices=kv_indices,
        full_kv_num_blocks=None,
        full_kv_indices=None,
        q_num_blocks=kv_num_blocks,
        q_indices=kv_indices,
        full_q_num_blocks=None,
        full_q_indices=None,
        BLOCK_SIZE=(BLOCK, BLOCK),
        mask_mod=mask_mod,
    )
    return flex_attention(q, k, v, block_mask=mask)


_flex_fast = compiled(_flex_run_attention, variants=16, fullgraph=True, dynamic=True)
_flex_dag = compiled(_flex_dag_mask_attention, variants=16, fullgraph=True, dynamic=True)
_flex_hybrid_dag = compiled(_flex_hybrid_dag_attention, variants=16, fullgraph=True, dynamic=True)
_flex_dag_2h = compiled(_flex_dag_2h_attention, variants=16, fullgraph=True, dynamic=True)


@triton_op("casmi::segment_sum_plan", mutates_args={})
def _segment_sum_plan(
    grad: torch.Tensor,
    keys: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """`segment_sum` reusing precomputed `(keys, perm, offsets)` so `torch.sort` + `searchsorted` run once."""
    if grad.device.type != "cuda":
        keep = (keys >= 0) & (keys < rows)
        return (
            torch.zeros(rows, grad.shape[1], device=grad.device, dtype=torch.float32)
            .index_add_(0, keys[keep], grad.float().index_select(0, perm[keep]))
            .to(grad.dtype)
        )
    grad = grad.contiguous()
    nnz, F = keys.shape[0], grad.shape[1]
    blocks = triton.cdiv(nnz, _GATHER_BLOCK)
    out = torch.zeros(rows, F, device=grad.device, dtype=grad.dtype)
    partial = torch.empty(blocks, 2, F, device=grad.device, dtype=torch.float32)
    block_f = min(64, triton.next_power_of_2(F))
    if blocks:
        grid = (blocks, triton.cdiv(F, block_f))
        wrap_triton(_block_sums_kernel)[grid](
            grad,
            perm,
            keys,
            offsets,
            out,
            partial,
            nnz,
            rows,
            F,
            grad.stride(0),
            out.stride(0),
            1,
            BLOCK=_GATHER_BLOCK,
            BLOCK_F=block_f,
        )
        wrap_triton(_block_finish_kernel)[grid](
            keys,
            offsets,
            out,
            partial,
            rows,
            F,
            out.stride(0),
            BLOCK=_GATHER_BLOCK,
            BLOCK_F=block_f,
            BLOCK_B=16,
        )
    return out


@_segment_sum_plan.register_fake
def _segment_sum_plan_fake(
    grad: torch.Tensor,
    keys: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    return grad.new_empty((rows, grad.shape[1]))


@_segment_sum_plan.register_kernel("cpu")
def _segment_sum_plan_cpu(
    grad: torch.Tensor,
    keys: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    keep = (keys >= 0) & (keys < rows)
    return (
        torch.zeros(rows, grad.shape[1], dtype=torch.float32)
        .index_add_(0, keys[keep], grad.float().index_select(0, perm[keep]))
        .to(grad.dtype)
    )


class _SegmentPoolPlan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        idx: torch.Tensor,
        keys: torch.Tensor,
        perm: torch.Tensor,
        offsets: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.rows = rows
        return _segment_sum_plan(x, keys, perm, offsets, rows)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (idx,) = ctx.saved_tensors
        inside = (idx >= 0) & (idx < ctx.rows)
        return (
            grad.index_select(0, idx.clamp(0, ctx.rows - 1)) * inside[:, None].to(grad.dtype),
            None,
            None,
            None,
            None,
            None,
        )


class _GatherPlan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        idx: torch.Tensor,
        keys: torch.Tensor,
        perm: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(keys, perm, offsets)
        ctx.rows = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        keys, perm, offsets = ctx.saved_tensors
        return _segment_sum_plan(grad, keys, perm, offsets, ctx.rows), None, None, None, None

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
        geo_feat: torch.Tensor | None,
        mask,
        log_n_ratio: torch.Tensor | None = None,
        sdpa_plan: tuple | None = None,
        lo: torch.Tensor | None = None,
        hi: torch.Tensor | None = None,
        dag_kv_num_blocks: torch.Tensor | None = None,
        dag_kv_indices: torch.Tensor | None = None,
        ragged_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        triton_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        formula_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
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
        self.lo = lo
        self.hi = hi
        self.dag_kv_num_blocks = dag_kv_num_blocks
        self.dag_kv_indices = dag_kv_indices
        self.ragged_plan = ragged_plan
        self.triton_plan = triton_plan
        self.formula_plan = formula_plan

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
        byte_table: torch.Tensor | None,
        *,
        scale_invariant: bool = False,
        asymmetric: bool = False,
        exact_dag: bool | str = False,
        head_dim: int | None = None,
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
        # Enforce strict self-inverse involution so injective_gather backward needs zero sort.
        has_comp = has_comp & has_comp[cand] & (cand[cand] == arange)
        comp_idx = torch.where(has_comp, cand, arange)

        # 2. Exact isomer-formula group counts (competing structural subgraphs for the same formula).
        # Precompute (keys, perm, offsets) once per batch so all cascade layers skip redundant torch.sort().
        formula = frag_formula.long()
        f_keys, f_perm = torch.sort(formula, stable=True)
        f_offsets = torch.searchsorted(f_keys, torch.arange(n_formulas + 1, device=dev, dtype=f_keys.dtype))
        formula_plan = (f_keys, f_perm, f_offsets)
        form_cnt = _segment_sum_plan(valid_f[:, None], f_keys, f_perm, f_offsets, n_formulas)[:, 0]
        other_cnt = (form_cnt.index_select(0, formula) - valid_f).clamp(min=0.0)
        has_iso = valid & (other_cnt > 0.5)
        iso_denom = other_cnt.clamp(min=1.0)

        # 3. Structural cascade coordinates (8-dim, aligned) + exact 128-bit atom-mask containment geometry.
        n_in_f = n_in.float()
        n_mol_f = n_mol.float().clamp(min=1.0)
        cuts = frag_cuts.long()
        log_n_ratio = None
        geo_feat: torch.Tensor | None = None
        if exact_dag is True:
            # v4.4 exact-DAG: exact v4.0 absolute structural features, no geo_feat projection needed.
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
        elif scale_invariant:
            assert byte_table is not None
            u = project_masks(lo, hi, byte_table)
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
            inv_sqrt_in = n_in_f.clamp(min=1.0).rsqrt()[:, None]
            second_scale = (
                n_in_f.clamp(min=1.0).reciprocal()[:, None]
                if asymmetric
                else n_mol_f.rsqrt()[:, None]
            )
            geo_feat = torch.cat((u * inv_sqrt_in, u * second_scale, struct_feat), dim=-1) * valid_f[:, None]
            log_n_ratio = (torch.log(n_frags_mol.clamp(min=2.0)) / _SSMAX_REF_LOG_N).clamp(min=0.25)
        else:
            # v4.0 (exact_dag=False) AND v4.5 hybrid (exact_dag="hybrid"): exact v4.0 absolute struct8 + geo_feat.
            assert byte_table is not None
            u = project_masks(lo, hi, byte_table)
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
            inv_n = n_in_f.clamp(min=1.0).reciprocal()[:, None]
            geo_feat = torch.cat((u * 0.25, u * inv_n, struct_feat), dim=-1) * valid_f[:, None]

        def same_run(b, h, q, k):
            return run[q] == run[k]

        can_flex = _can_flex_cascade(dev)
        use_dag_mask = exact_dag is True or exact_dag == "hybrid"
        ragged_plan = None
        triton_plan = None
        if use_dag_mask:
            mask = run_block_mask(run, same_run) if (exact_dag == "hybrid" and can_flex) else None
            dag_nb, dag_idx = run_all_partial_blocks(run) if can_flex else (None, None)
            if not can_flex and _can_triton_run_attn(dev, head_dim):
                assert head_dim is not None
                triton_plan = build_run_tile_plan(
                    run, valid, n_mols + -(-sl // chunk_len), query_tile=query_tile_for_head_dim(head_dim)
                )
            sdpa_plan = None
        else:
            use_ragged = _can_ragged_fp16(dev, head_dim)
            if use_ragged:
                ragged_plan = run_attention_plan(run, valid, n_mols + sl // chunk_len)
                geo_feat = geo_feat.to(torch.float16)
            elif not can_flex and _can_triton_run_attn(dev, head_dim):
                assert head_dim is not None
                triton_plan = build_run_tile_plan(
                    run, valid, n_mols + -(-sl // chunk_len), query_tile=query_tile_for_head_dim(head_dim)
                )
            mask = run_block_mask(run, same_run) if can_flex and not use_ragged else None
            dag_nb, dag_idx = None, None
            sdpa_plan = None if (can_flex or use_ragged or triton_plan is not None) else _build_packed_sdpa_plan(run, valid=valid)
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
            lo=lo if use_dag_mask else None,
            hi=hi if use_dag_mask else None,
            dag_kv_num_blocks=dag_nb,
            dag_kv_indices=dag_idx,
            ragged_plan=ragged_plan,
            triton_plan=triton_plan,
            formula_plan=formula_plan,
        )


def _can_flex_cascade(device: torch.device) -> bool:
    """FlexAttention requires Ampere+ (SM80+)."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def supports_triton_run_attn(device: torch.device, head_dim: int | None, dtype: torch.dtype) -> bool:
    """Whether SM75+ deterministic Triton FlashAttention applies for inference on `(device, head_dim, dtype)`."""
    if (
        device.type != "cuda"
        or head_dim not in (16, 32, 64, 128)
        or dtype not in (torch.float16, torch.bfloat16)
        or os.environ.get("CASMI_CASCADE_TRITON_RUN", "1") == "0"
    ):
        return False
    cap = torch.cuda.get_device_capability(device)
    # SM75 (T4) supports FP16 Tensor Cores; BF16 requires Ampere+ (SM80+).
    return cap >= ((8, 0) if dtype == torch.bfloat16 else (7, 5))


def _can_triton_run_attn(device: torch.device, head_dim: int | None) -> bool:
    """SM75+ (T4 through Blackwell) deterministic Triton FlashAttention for FP16/BF16 inference."""
    if torch.is_grad_enabled() or not torch.is_autocast_enabled("cuda"):
        return False
    return supports_triton_run_attn(device, head_dim, torch.get_autocast_dtype("cuda"))


def _can_ragged_fp16(device: torch.device, head_dim: int | None) -> bool:
    if (device.type != "cuda" or head_dim is None or not 16 <= head_dim <= 128 or head_dim % 8
            or torch.is_grad_enabled() or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.float16):
        return False
    return (os.environ.get("CASMI_FORWARD_RAGGED_FP16") == "1"
            and torch.cuda.get_device_capability(device) >= (7, 5))


_PACKED_SDPA_MAX_ELEMS = 4_194_304  # 16 MiB FP32 attention matrix cap (safe on 15 GiB Kaggle T4 SM75!)
_PACKED_DAG_MAX_ELEMS = 16_777_216  # 16M elems attention mask cap for SM75 T4 DAG fallback


@torch.compiler.disable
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


@torch.compiler.disable
def _packed_dag_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ctx: CascadeContext,
    *,
    hybrid: bool = False,
) -> torch.Tensor:
    """Exact deterministic within-run DAG-masked SDPA fallback for CPU and pre-Ampere GPUs (e.g. Kaggle T4 SM75).

    Packs small/medium runs (`L <= 512`) into one batched `(R, H, L_max, L_max)` call and processes any heavy
    `L > 512` molecule run individually so peak mask memory stays bounded (<= ~225 MB even at 7,500 fragments).
    """
    _, H, N, hd = q.shape
    if N == 0:
        return q.new_empty(q.shape)
    dev = q.device
    target_dtype = v.dtype
    q = q.to(target_dtype)
    k = k.to(target_dtype)
    assert ctx.lo is not None and ctx.hi is not None
    _, counts = torch.unique_consecutive(ctx.run, return_counts=True)
    starts = torch.cumsum(counts, 0) - counts
    out_flat = v.new_zeros((N, H, hd))
    ht = torch.arange(H, device=dev, dtype=torch.long) & 3  # (H,)
    valid = getattr(ctx, "valid", None)
    if valid is not None:
        keep = valid[starts]
        starts = starts[keep]
        counts = counts[keep]

    def _run_mask(lo_b: torch.Tensor, hi_b: torch.Tensor, valid_k: torch.Tensor) -> torch.Tensor:
        # lo_b, hi_b: (R, L); valid_k: (R, L) -> returns (R, H, L, L) bool
        R, L = lo_b.shape
        lq, hq = lo_b[:, :, None], hi_b[:, :, None]
        lk, hk = lo_b[:, None, :], hi_b[:, None, :]
        is_c = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
        is_p = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
        eye = torch.eye(L, device=dev, dtype=torch.bool)[None, :, :]
        hs = ht[None, :, None, None]
        if hybrid:
            ok = ((hs == 0) & is_c[:, None]) | ((hs == 1) & is_p[:, None]) | (hs >= 2) | eye[:, None]
        else:
            is_d = ((lq & lk) == 0) & ((hq & hk) == 0)
            ok = ((hs == 0) & is_c[:, None]) | ((hs == 1) & is_p[:, None]) | ((hs == 2) & is_d[:, None]) | (hs == 3) | eye[:, None]
        # Mask out padded keys while keeping column 0 open for padded query rows (discarded on unpack) -> zero NaNs.
        vk = valid_k[:, None, None, :]
        pad_q = ~valid_k[:, None, :, None]
        col0 = torch.zeros(L, device=dev, dtype=torch.bool)
        col0[0] = True
        return (ok & vk) | (pad_q & col0[None, None, None, :])

    counts_list = counts.tolist()
    starts_list = starts.tolist()
    small = [(s, c) for s, c in zip(starts_list, counts_list, strict=True) if c <= 512]
    large = [(s, c) for s, c in zip(starts_list, counts_list, strict=True) if c > 512]

    if small:
        # Length-bucket and chunk along r_cnt so (r_chunk * H * l_max^2) <= 16M elems (~256 MiB peak)
        # under SM75 T4 FP16 Math-SDPA fallback — eliminating any O(R * H * 512^2) OOM risk!
        max_elems = 16_777_216
        q_t = q[0].transpose(0, 1)  # (N, H, hd)
        k_t = k[0].transpose(0, 1)
        v_t = v[0].transpose(0, 1)
        buckets: dict[int, list[tuple[int, int]]] = {}
        for s, c in small:
            if c <= 64:
                bk = 64
            elif c <= 128:
                bk = 128
            elif c <= 256:
                bk = 256
            else:
                bk = 512
            buckets.setdefault(bk, []).append((s, c))
        for _bk, grp in buckets.items():
            l_max = max(c for _, c in grp)
            denom = max(1, H * l_max * l_max)
            r_step = max(1, max_elems // denom)
            pos = torch.arange(l_max, device=dev, dtype=torch.long)[None, :]
            for start_i in range(0, len(grp), r_step):
                sub = grp[start_i : start_i + r_step]
                r_cnt = len(sub)
                c_t = torch.tensor([c for _, c in sub], device=dev, dtype=torch.long)
                s_t = torch.tensor([s for s, _ in sub], device=dev, dtype=torch.long)
                valid_k = pos < c_t[:, None]  # (R, L)
                src_idx = (s_t[:, None] + pos.clamp(max=l_max - 1)).clamp(max=N - 1)
                flat_src = src_idx[valid_k]
                q_b = q.new_zeros((r_cnt, l_max, H, hd))
                k_b = k.new_zeros((r_cnt, l_max, H, hd))
                v_b = v.new_zeros((r_cnt, l_max, H, hd))
                lo_b = torch.zeros((r_cnt, l_max), device=dev, dtype=torch.int64)
                hi_b = torch.zeros((r_cnt, l_max), device=dev, dtype=torch.int64)
                q_b[valid_k] = q_t[flat_src]
                k_b[valid_k] = k_t[flat_src]
                v_b[valid_k] = v_t[flat_src]
                lo_b[valid_k] = ctx.lo[flat_src]
                hi_b[valid_k] = ctx.hi[flat_src]
                amask = _run_mask(lo_b, hi_b, valid_k)
                out_b = F.scaled_dot_product_attention(
                    q_b.transpose(1, 2), k_b.transpose(1, 2), v_b.transpose(1, 2), attn_mask=amask
                )
                out_flat[flat_src] = out_b.to(out_flat.dtype).transpose(1, 2)[valid_k]

    max_elems = _PACKED_DAG_MAX_ELEMS
    for s, c in large:
        sl = slice(s, s + c)
        lo_k = ctx.lo[sl][None]
        hi_k = ctx.hi[sl][None]
        k_sl = k[:, :, sl, :]
        v_sl = v[:, :, sl, :]
        q_chunk = min(c, max(64, max_elems // max(1, H * c)))
        if q_chunk >= c:
            valid_k = torch.ones((1, c), device=dev, dtype=torch.bool)
            amask = _run_mask(lo_k, hi_k, valid_k)
            out_single = F.scaled_dot_product_attention(q[:, :, sl, :], k_sl, v_sl, attn_mask=amask)
            out_flat[sl] = out_single.to(out_flat.dtype)[0].transpose(0, 1)
        else:
            hs = ht[None, :, None, None]
            k_pos = torch.arange(c, device=dev, dtype=torch.long)[None, :]
            for q0 in range(0, c, q_chunk):
                q1 = min(c, q0 + q_chunk)
                lq = lo_k[:, q0:q1, None]
                hq = hi_k[:, q0:q1, None]
                lk = lo_k[:, None, :]
                hk = hi_k[:, None, :]
                is_c = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
                is_p = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
                q_pos = torch.arange(q0, q1, device=dev, dtype=torch.long)[:, None]
                eye_blk = (q_pos == k_pos)[None, :, :]
                if hybrid:
                    ok = ((hs == 0) & is_c[:, None]) | ((hs == 1) & is_p[:, None]) | (hs >= 2) | eye_blk[:, None]
                else:
                    is_d = ((lq & lk) == 0) & ((hq & hk) == 0)
                    ok = (
                        ((hs == 0) & is_c[:, None])
                        | ((hs == 1) & is_p[:, None])
                        | ((hs == 2) & is_d[:, None])
                        | (hs == 3)
                        | eye_blk[:, None]
                    )
                out_blk = F.scaled_dot_product_attention(
                    q[:, :, s + q0 : s + q1, :], k_sl, v_sl, attn_mask=ok
                )
                out_flat[s + q0 : s + q1] = out_blk.to(out_flat.dtype)[0].transpose(0, 1)

    return out_flat.transpose(0, 1)[None]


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
    h_comp = injective_gather(h, ctx.comp_idx, None) * ctx.has_comp[:, None].to(act)
    with torch.autocast(dev, enabled=False):
        hf = h.float()
        hf_valid = torch.where(ctx.valid[:, None], hf, torch.zeros_like(hf))
        if ctx.formula_plan is not None:
            f_keys, f_perm, f_offsets = ctx.formula_plan
            form_sum = _SegmentPoolPlan.apply(hf_valid, ctx.formula, f_keys, f_perm, f_offsets, ctx.n_formulas)
            form_gathered = _GatherPlan.apply(form_sum, ctx.formula, f_keys, f_perm, f_offsets)
        else:
            form_sum = segment_pool(hf_valid, ctx.formula, ctx.n_formulas)
            form_gathered = gather(form_sum, ctx.formula)
        iso_mean = (form_gathered - hf_valid) / ctx.iso_denom[:, None]
        h_iso = torch.where(ctx.has_iso[:, None], iso_mean, torch.zeros_like(iso_mean)).to(act)
    return torch.cat((h, h_comp, h_iso, ctx.struct_feat.to(act)), dim=-1)


class FragmentCascadeBlock(nn.Module):
    """Native-BF16 inter-fragment cascade competition block with FP32 residual stream.

    Combines:
      1. Exact local competition (cleavage complement M \\ f + same-formula isomers + 8-dim structural features)
      2. Pure BF16 intra-molecule self-attention (`score_mod=None`):
         - `exact_dag=False`: factorized bitmask-containment Q/K routing + optional `ssmax`
         - `exact_dag=True`: 4-head exact 128-bit DAG `mask_mod` (children, parents, disjoint, global)
         - `exact_dag="hybrid"`: 2+2 hybrid — Heads 0+1 exact 128-bit DAG (children, parents, zero geo blowup)
           + Heads 2+3 full-molecule `same_run` with continuous v4.0 `geo_q`/`geo_k` overlap routing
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
        exact_dag: bool | str = False,
    ):
        super().__init__()
        if not (isinstance(exact_dag, bool) or exact_dag == "hybrid"):
            raise ValueError(f"exact_dag must be one of {DAG_MODES}, got {exact_dag!r}")
        if exact_dag == "hybrid" and (heads < 4 or heads % 4 != 0):
            raise ValueError(f"exact_dag='hybrid' requires heads divisible by 4, got {heads}")
        self.heads, self.qk_norm, self.ssmax, self.exact_dag = heads, qk_norm, ssmax, exact_dag
        # 1. Local exact complement + isomer-group competition
        self.ln1 = nn.LayerNorm(d)
        self.local_in = nn.Linear(3 * d + STRUCT_DIM, d)
        self.local_out = nn.Linear(d, d)
        # 2. Global intra-molecule BF16 cascade self-attention
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        if exact_dag == "hybrid":
            # Continuous v4.0 geometry ONLY on the full-molecule heads (H // 2 heads: h & 3 in {2, 3}),
            # leaving exact DAG Heads 0 & 1 completely free of u*0.25 sqrt(n_in) blowup!
            self.geo_q = nn.Linear(GEO_FEAT_DIM, d // 2, bias=False)
            self.geo_k = nn.Linear(GEO_FEAT_DIM, d // 2, bias=False)
            nn.init.zeros_(self.geo_q.weight)
            nn.init.zeros_(self.geo_k.weight)
        elif not exact_dag:
            self.geo_q = nn.Linear(GEO_FEAT_DIM, d, bias=False)
            self.geo_k = nn.Linear(GEO_FEAT_DIM, d, bias=False)
            nn.init.zeros_(self.geo_q.weight)
            nn.init.zeros_(self.geo_k.weight)
            if ssmax:
                self.ssmax_alpha = nn.Parameter(torch.full((heads,), _SSMAX_INIT_ALPHA))
        self.out = nn.Linear(d, d)
        # 3. FFN
        self.ln3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            ReLU2() if relu2 else nn.GELU(),
            nn.Linear(ffn_mult * d, d),
        )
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
        del h, local_feat

        # 2. Pure BF16 intra-molecule cascade self-attention
        h2 = self.ln2(x).to(act)
        q, k, v = self.qkv(h2).view(N, 3, H, hd).permute(1, 2, 0, 3)[:, None].unbind(0)
        del h2
        split_hybrid_flex = self.exact_dag == "hybrid" and _can_flex_cascade(x.device) and ctx.mask is not None
        if split_hybrid_flex:
            assert ctx.geo_feat is not None
            geo = ctx.geo_feat.to(act)
            dq = self.geo_q(geo).view(N, H // 2, hd).transpose(0, 1)[None]
            dk = self.geo_k(geo).view(N, H // 2, hd).transpose(0, 1)[None]
            del geo
            if H == 4:
                q_dag, q_glob = q[:, :2].contiguous(), (q[:, 2:] + dq).contiguous()
                k_dag, k_glob = k[:, :2].contiguous(), (k[:, 2:] + dk).contiguous()
                v_dag, v_glob = v[:, :2].contiguous(), v[:, 2:].contiguous()
            else:
                g = H // 4
                q_g = q.view(1, g, 4, N, hd)
                k_g = k.view(1, g, 4, N, hd)
                v_g = v.view(1, g, 4, N, hd)
                q_dag = q_g[:, :, :2].reshape(1, H // 2, N, hd)
                k_dag = k_g[:, :, :2].reshape(1, H // 2, N, hd)
                v_dag = v_g[:, :, :2].reshape(1, H // 2, N, hd)
                q_glob = (q_g[:, :, 2:] + dq.view(1, g, 2, N, hd)).reshape(1, H // 2, N, hd)
                k_glob = (k_g[:, :, 2:] + dk.view(1, g, 2, N, hd)).reshape(1, H // 2, N, hd)
                v_glob = v_g[:, :, 2:].reshape(1, H // 2, N, hd)
            del q, k, v, dq, dk
            if self.qk_norm:
                q_dag, k_dag = F.rms_norm(q_dag, (hd,)).to(v_dag.dtype), F.rms_norm(k_dag, (hd,)).to(v_dag.dtype)
                q_glob, k_glob = F.rms_norm(q_glob, (hd,)).to(v_glob.dtype), F.rms_norm(k_glob, (hd,)).to(v_glob.dtype)
            m = ctx.mask
            a_dag = _flex_dag_2h(q_dag, k_dag, v_dag, ctx.run, ctx.lo, ctx.hi, ctx.dag_kv_num_blocks, ctx.dag_kv_indices)
            a_glob = _flex_fast(
                q_glob, k_glob, v_glob, ctx.run, m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices
            )
            del q_dag, k_dag, v_dag, q_glob, k_glob, v_glob
            if H == 4:
                a = torch.cat((a_dag, a_glob), dim=1)
            else:
                g = H // 4
                a = torch.cat((a_dag.view(1, g, 2, N, hd), a_glob.view(1, g, 2, N, hd)), dim=2).reshape(1, H, N, hd)
            del a_dag, a_glob
        else:
            if self.exact_dag == "hybrid":
                assert ctx.geo_feat is not None
                geo = ctx.geo_feat.to(act)
                dq = self.geo_q(geo).view(N, H // 2, hd).transpose(0, 1)[None]
                dk = self.geo_k(geo).view(N, H // 2, hd).transpose(0, 1)[None]
                # Inject continuous geo ONLY into global heads (h & 3 in {2, 3}); DAG heads (0, 1) stay pure!
                if H == 4:
                    q = torch.cat((q[:, :2], q[:, 2:] + dq), dim=1)
                    k = torch.cat((k[:, :2], k[:, 2:] + dk), dim=1)
                else:
                    q_g = q.view(1, H // 4, 4, N, hd)
                    k_g = k.view(1, H // 4, 4, N, hd)
                    dq_g = dq.view(1, H // 4, 2, N, hd)
                    dk_g = dk.view(1, H // 4, 2, N, hd)
                    q = torch.cat((q_g[:, :, :2], q_g[:, :, 2:] + dq_g), dim=2).reshape(1, H, N, hd)
                    k = torch.cat((k_g[:, :, :2], k_g[:, :, 2:] + dk_g), dim=2).reshape(1, H, N, hd)
            elif not self.exact_dag:
                assert ctx.geo_feat is not None
                geo = ctx.geo_feat.to(act)
                q = q + self.geo_q(geo).view(N, H, hd).transpose(0, 1)[None]
                k = k + self.geo_k(geo).view(N, H, hd).transpose(0, 1)[None]
                del geo
            if self.qk_norm:
                q, k = F.rms_norm(q, (hd,)).to(v.dtype), F.rms_norm(k, (hd,)).to(v.dtype)
            if not self.exact_dag and self.ssmax and ctx.log_n_ratio is not None:
                with torch.autocast(dev, enabled=False):
                    s = F.softplus(self.ssmax_alpha.float()).clamp(max=2.5)
                    q_scale = ctx.log_n_ratio[:, None].pow(s[None, :]).transpose(0, 1)[None, :, :, None]
                    q = (q.float() * q_scale).to(v.dtype)

            if self.exact_dag is True or self.exact_dag == "hybrid":
                is_hybrid = self.exact_dag == "hybrid"
                if _can_flex_cascade(x.device):
                    fn = _flex_hybrid_dag if is_hybrid else _flex_dag
                    a = fn(q, k, v, ctx.run, ctx.lo, ctx.hi, ctx.dag_kv_num_blocks, ctx.dag_kv_indices)
                elif ctx.triton_plan is not None and v.dtype in (torch.float16, torch.bfloat16):
                    a = triton_dag_run_attention(
                        q[0].transpose(0, 1),
                        k[0].transpose(0, 1),
                        v[0].transpose(0, 1),
                        ctx.triton_plan,
                        lo=ctx.lo,
                        hi=ctx.hi,
                        exact_dag=self.exact_dag,
                    ).transpose(0, 1)[None]
                else:
                    a = _packed_dag_sdpa(q, k, v, ctx, hybrid=is_hybrid)
            else:
                if ctx.ragged_plan is not None:
                    a = fp16_run_attention(
                        q[0].transpose(0, 1).to(v.dtype), k[0].transpose(0, 1).to(v.dtype), v[0].transpose(0, 1),
                        ctx.valid, *ctx.ragged_plan,
                    ).transpose(0, 1)[None]
                elif _can_flex_cascade(x.device):
                    m = ctx.mask
                    a = _flex_fast(
                        q, k, v, ctx.run, m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices
                    )
                elif ctx.triton_plan is not None and v.dtype in (torch.float16, torch.bfloat16):
                    a = triton_dag_run_attention(
                        q[0].transpose(0, 1),
                        k[0].transpose(0, 1),
                        v[0].transpose(0, 1),
                        ctx.triton_plan,
                        exact_dag=False,
                    ).transpose(0, 1)[None]
                else:
                    a = _cpu_run_attention(q, k, v, ctx.run, valid=ctx.valid, plan=ctx.sdpa_plan)
            del q, k, v
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d)).float()
        del a

        # 3. Pre-norm FFN (FP32 residual add; chunk-checkpoint huge padded batches outside compile to cap FFN VRAM)
        if not torch.compiler.is_compiling() and N > 262144:
            if not torch.is_grad_enabled():
                for xs in x.split(262144):
                    xs.add_(self.ffn(self.ln3(xs).to(act)).float())
                return x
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
