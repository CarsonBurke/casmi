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

from casmi.cuda_graph import compiled
from casmi.forward.fragset import BLOCK, atom_counts, band_width, run_block_mask, runs
from casmi.kernels.gather import gather, segment_pool
from casmi.transformer import ReLU2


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
) -> torch.Tensor:
    """Exact 128-bit 4-head structural DAG attention mask (`score_mod=None`, zero atomics, 100% N_mol-invariant).

    Head types (`h & 3`):
      - 0: exact subgraph children (`k <= q`, downward fragmentation cascade) + self
      - 1: exact subgraph parents (`q <= k`, upward precursor cascade, incl. 2-cut ring cleavages) + self
      - 2: exact disjoint / opposite-side competitors (`(m_q & m_k) == 0`, Stevenson charge-retention) + self
      - 3: full molecule global competition (`same_run`)
    """
    same = run[qi] == run[ki]
    lq, hq, lk, hk = lo[qi], hi[qi], lo[ki], hi[ki]
    is_child = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
    is_parent = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
    is_disj = ((lq & lk) == 0) & ((hq & hk) == 0)
    ht = h & 3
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
    """Dynamic-length intra-run flex_attention (constructs BlockMask inside compiled region for zero recompiles)."""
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
        return dag_head_mask(run, lo, hi, h, qi, ki)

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
        lo: torch.Tensor | None = None,
        hi: torch.Tensor | None = None,
        dag_kv_num_blocks: torch.Tensor | None = None,
        dag_kv_indices: torch.Tensor | None = None,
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
        self.lo = lo
        self.hi = hi
        self.dag_kv_num_blocks = dag_kv_num_blocks
        self.dag_kv_indices = dag_kv_indices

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
        exact_dag: bool = False,
    ) -> CascadeContext:
        sl = lo.shape[0]
        dev = lo.device
        n_in = atom_counts(lo, hi)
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

        # 3. Structural cascade coordinates (8-dim, aligned) + exact 128-bit atom-mask containment geometry.
        n_in_f = n_in.float()
        n_mol_f = n_mol.float().clamp(min=1.0)
        cuts = frag_cuts.long()
        log_n_ratio = None
        geo_feat: torch.Tensor | None = None
        if exact_dag:
            # Exact v4.0 absolute structural features (preserving absolute log1p(n_in) and exact isomer log(K)
            # with zero N_mol distortion); attention routing uses exact 128-bit bitmask DAG relations in score_mod.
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
            # Pairing u/4.0 with u/n_in gives exact parent containment (|m_q & m_k|/|m_q|), child containment
            # (|m_q & m_k|/|m_k|), and shared-atom overlap (|m_q & m_k|) via Q @ K^T.
            inv_n = n_in_f.clamp(min=1.0).reciprocal()[:, None]
            geo_feat = torch.cat((u * 0.25, u * inv_n, struct_feat), dim=-1) * valid_f[:, None]

        def same_run(b, h, q, k):
            return run[q] == run[k]

        if exact_dag:
            mask = None
            dag_nb, dag_idx = run_all_partial_blocks(run) if dev.type == "cuda" else (None, None)
        else:
            mask = run_block_mask(run, same_run) if dev.type == "cuda" else None
            dag_nb, dag_idx = None, None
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
            lo=lo if exact_dag else None,
            hi=hi if exact_dag else None,
            dag_kv_num_blocks=dag_nb,
            dag_kv_indices=dag_idx,
        )


def _cpu_run_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, run: torch.Tensor) -> torch.Tensor:
    """Exact CPU reference for within-run SDPA (used in CPU unit tests; CUDA runs `_flex_fast`)."""
    same = run[:, None] == run[None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=same[None, None])


def _cpu_dag_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ctx: CascadeContext) -> torch.Tensor:
    """Exact CPU reference for 4-head exact 128-bit DAG masked SDPA."""
    _, h_cnt, n, _ = q.shape
    idx = torch.arange(n, device=q.device)
    hs = torch.arange(h_cnt, device=q.device)[:, None, None]
    assert ctx.lo is not None and ctx.hi is not None
    mask = dag_head_mask(ctx.run, ctx.lo, ctx.hi, hs, idx[None, :, None], idx[None, None, :])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])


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
        exact_dag: bool = False,
    ):
        super().__init__()
        self.heads, self.qk_norm, self.ssmax, self.exact_dag = heads, qk_norm, ssmax, exact_dag
        # 1. Local exact complement + isomer-group competition
        self.ln1 = nn.LayerNorm(d)
        self.local_in = nn.Linear(3 * d + STRUCT_DIM, d)
        self.local_out = nn.Linear(d, d)
        # 2. Global intra-molecule BF16 cascade self-attention
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        if not exact_dag:
            self.geo_q = nn.Linear(GEO_FEAT_DIM, d, bias=False)
            self.geo_k = nn.Linear(GEO_FEAT_DIM, d, bias=False)
            nn.init.zeros_(self.geo_q.weight)
            nn.init.zeros_(self.geo_k.weight)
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

        # 2. Pure BF16 intra-molecule cascade self-attention (exact 128-bit DAG score_mod OR factorized geo Q/K)
        h2 = self.ln2(x).to(act)
        q, k, v = self.qkv(h2).view(N, 3, H, hd).permute(1, 2, 0, 3)[:, None].unbind(0)
        if not self.exact_dag:
            assert ctx.geo_feat is not None
            geo = ctx.geo_feat.to(act)
            dq = self.geo_q(geo).view(N, H, hd).transpose(0, 1)[None]
            dk = self.geo_k(geo).view(N, H, hd).transpose(0, 1)[None]
            q, k = q + dq, k + dk
        if self.qk_norm:
            q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
        if not self.exact_dag and self.ssmax and ctx.log_n_ratio is not None:
            with torch.autocast(dev, enabled=False):
                s = F.softplus(self.ssmax_alpha.float()).clamp(max=2.5)
                q_scale = ctx.log_n_ratio[:, None].pow(s[None, :]).transpose(0, 1)[None, :, :, None]
                q = (q.float() * q_scale).to(act)
        if self.exact_dag:
            if dev == "cuda":
                a = _flex_dag(q, k, v, ctx.run, ctx.lo, ctx.hi, ctx.dag_kv_num_blocks, ctx.dag_kv_indices)
            else:
                a = _cpu_dag_attention(q, k, v, ctx)
        else:
            if dev == "cuda":
                m = ctx.mask
                a = _flex_fast(
                    q, k, v, ctx.run, m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices
                )
            else:
                a = _cpu_run_attention(q, k, v, ctx.run)
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d)).float()

        # 3. Pre-norm FFN (FP32 residual add)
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
