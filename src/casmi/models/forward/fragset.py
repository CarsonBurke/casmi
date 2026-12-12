"""Attention across a molecule's fragments (the forward model's `frag_layers`).

The forward model scores every fragment on its own and normalises the item logits across the spectrum, so a
fragment's intensity cannot depend on which other fragments its molecule forms: which side of a cleaved bond
keeps the charge, whether a fragment is an intermediate that fragments further, or whether an isomeric fragment
competes for its peak. These blocks let each fragment slot attend to the other fragments of its molecule, with a
learned per-head bias by how the two fragments relate (`relations`).

A batch's fragment slots (`casmi.forward.data.BatchShape`) hold each molecule's fragments in one contiguous run;
the padding at the end of each token row's chunks is a run of its own. Attention is restricted to a slot's run
(document masking), so the block mask is a band whose extent per block follows from the runs alone, built in
index arithmetic with no dense mask (`run_block_mask`): every shape is static, so the train step stays one CUDA
graph.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from casmi.cuda_graph import compiled
from casmi.molstore import MAX_FRAGMENTS
from casmi.transformer import ReLU2

BLOCK = 128
# Flex attention is only a fused kernel compiled (eager it materialises the scores and cannot be captured in a
# CUDA graph); inside an already compiled model this is inlined. No backward on the CPU: the blocks run on CUDA.
# Called on its own only from an eager forward (a diagnostic pass over one of the process's static batches), so its
# shapes are those batches' fragment slots: a trainer's step shapes and its read shapes, each in up to two dtypes.
_flex = compiled(flex_attention, variants=16, fullgraph=True)
# How fragment `k` relates to fragment `q` (atom sets): itself, a proper subset of it (a further fragment of
# `q`), a proper superset (a precursor of `q`), its complement in the molecule (the other side of the same
# cleavage), disjoint otherwise, or overlapping. Each, besides itself, also when the two share a formula
# (isomeric fragments, which compete for the same peaks).
RELATIONS = ("self", "child", "parent", "complement", "disjoint", "overlap")
N_RELATIONS = 2 * len(RELATIONS)
# Flex attention accumulates the gradient of a captured bias with one atomic add per score element, into the
# few (head, relation) entries a tile reads: heavily contended. Each (query, key) pair reads one of
# BIAS_COPIES ** 2 copies of the table instead, by the low bits of both indices (autograd sums them back), so
# the elements of a BLOCK x BLOCK tile that share an address are (BLOCK / BIAS_COPIES) ** 2 per relation. Keyed
# by the key's bits alone (64 copies, 128 elements an address) the backward was 16 times the forward and the
# step 9 times fwd-v2's. The sum is still atomic, so the bias's gradient is not bitwise reproducible.
BIAS_COPIES = 64


def runs(frag_mol: torch.Tensor, n_in: torch.Tensor, chunk_len: int, mols: int) -> torch.Tensor:
    """(slots,) int32 run index of every fragment slot, non-decreasing: consecutive slots of one molecule
    share a run, and the padding slots of a chunk form a run of their own. `n_in` is each slot's atom count
    (padding: 0)."""
    chunk = torch.arange(frag_mol.shape[0], device=frag_mol.device) // chunk_len
    key = torch.where(n_in > 0, frag_mol, mols + chunk)
    # The first slot is not counted as a start, so the scan itself is the run index (see FragmentContext).
    start = torch.zeros_like(key, dtype=torch.bool)
    start[1:] = key[1:] != key[:-1]
    return torch.cumsum(start, 0, dtype=torch.int32)


def atom_counts(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """(slots,) int32 atom count of every fragment slot, from its atom mask's two 64-bit words. One reduction
    over both words, so attention can capture it as is (`FragmentContext`)."""
    bits = torch.stack((lo, hi), 1)[..., None] >> torch.arange(64, device=lo.device)
    return (bits & 1).sum((1, 2), dtype=torch.int32)


def band_width(slots: int) -> int:
    """Most key blocks a query block can reach: those of the runs its first and last slots belong to, each at
    most MAX_FRAGMENTS slots, and their boundary blocks."""
    return min(-(-slots // BLOCK), 2 * -(-MAX_FRAGMENTS // BLOCK) + 4)


def run_block_mask(run: torch.Tensor, mask_mod, kv_run: torch.Tensor | None = None,
                   width: int | None = None) -> BlockMask:
    """The BlockMask of attention within runs (`run` non-decreasing): query i attends to key j only if both lie in
    one run. Self-attention by default; with `kv_run` (non-decreasing too) cross attention from a sequence of runs
    `run` to one of runs `kv_run`. A last, partial block is completed by a run of its own (outside the sequence,
    which flex attention bounds). `width`: the most key blocks one query block can reach (default `band_width`'s,
    which assumes runs of at most MAX_FRAGMENTS slots; longer runs need a wider band, at most the key blocks).

    Block j is reachable from block i if their run ranges overlap; with run ranges non-decreasing, those j
    are contiguous, [first_i, last_i]. Of them, the blocks lying wholly within the single run of a block i
    that lies within one run are full (no mask_mod); they too are contiguous, [fs_i, fe_i], inside the reach,
    which leaves partial blocks on either side. The relation is symmetric, so the transposed (query-side)
    tables are the same construction with the roles swapped (equal to the key-side ones for self-attention)."""
    pad = run[-1:] + 1 if kv_run is None else torch.maximum(run[-1:], kv_run[-1:]) + 1

    def blocks(r: torch.Tensor):
        nb = -(-r.shape[0] // BLOCK)
        r = torch.cat([r, pad.expand(nb * BLOCK - r.shape[0])]).view(nb, BLOCK)
        return r[:, 0].contiguous(), r[:, -1].contiguous()

    q_lo, q_hi = blocks(run)
    if kv_run is None:
        kv = q = _reach(q_lo, q_hi, q_lo, q_hi, width or band_width(run.shape[0]))
        lengths = (run.shape[0], run.shape[0])
    else:
        k_lo, k_hi = blocks(kv_run)
        kv = _reach(q_lo, q_hi, k_lo, k_hi, width or k_lo.shape[0])
        q = _reach(k_lo, k_hi, q_lo, q_hi, width or q_lo.shape[0])
        lengths = (run.shape[0], kv_run.shape[0])
    return BlockMask(seq_lengths=lengths, kv_num_blocks=kv[0], kv_indices=kv[1], full_kv_num_blocks=kv[2],
                     full_kv_indices=kv[3], q_num_blocks=q[0], q_indices=q[1], full_q_num_blocks=q[2],
                     full_q_indices=q[3], BLOCK_SIZE=(BLOCK, BLOCK), mask_mod=mask_mod)


def _reach(lo: torch.Tensor, hi: torch.Tensor, k_lo: torch.Tensor, k_hi: torch.Tensor, W: int):
    """`run_block_mask`'s tables of query blocks with run ranges [lo, hi] over key blocks with [k_lo, k_hi] (both
    non-decreasing): partial and full block counts and indices, (1, 1, query blocks[, W]) int32 each. A query block
    within one run may have no full key block (in cross attention a key block can straddle its run): then every
    block of its reach is partial."""
    first = torch.searchsorted(k_hi, lo)
    last = torch.searchsorted(k_lo, hi, right=True) - 1
    fs = torch.searchsorted(k_lo, lo)
    fe = torch.searchsorted(k_hi, hi, right=True) - 1
    has_full = (lo == hi) & (fs <= fe)
    fs = torch.where(has_full, fs, last + 1)
    fe = torch.where(has_full, fe, last)
    n_left, n_right, n_full = (fs - first).clamp(min=0), (last - fe).clamp(min=0), fe - fs + 1
    t = torch.arange(W, device=lo.device)
    left = n_left[:, None]
    partial = torch.where(t < left, first[:, None] + t, fe[:, None] + 1 + t - left)
    partial = torch.where(t < left + n_right[:, None], partial, 0)
    full = torch.where(t < n_full[:, None], fs[:, None] + t, 0)
    i32 = lambda x: x.to(torch.int32)[None, None].contiguous()  # noqa: E731
    return i32(n_left + n_right), i32(partial), i32(n_full), i32(full)


class FragmentContext:
    """What attention across fragments reads of a batch's fragment slots: each slot's run, atom mask (two
    64-bit words), atom count, its molecule's atom count and its formula; and the block mask of the runs.

    The score and mask mods capture these, and each must be an input of the compiled graph, an elementwise
    function of inputs, or a buffer Inductor materialises (a reduction's or a scan's own output). Flex
    attention's forward lowering inlines a captured expression into the kernel before it realises the
    captures, and fixes the layout of the capture alone, not of the buffers the expression reads: an
    elementwise function of a reduction (the atom count as the sum of two) then fails to compile ("convert
    FlexibleLayout to FixedLayout first"). Training hides this, the captures being saved for the backward
    and so realised as the forward graph's outputs; evaluation, without autograd, does not."""

    def __init__(self, run: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, n_in: torch.Tensor,
                 n_mol: torch.Tensor, formula: torch.Tensor):
        i32 = lambda x: x.to(torch.int32)  # noqa: E731  (narrow loads in the attention kernels)
        self.run, self.lo, self.hi = run, lo, hi
        self.n_in, self.n_mol, self.formula = i32(n_in), i32(n_mol), i32(formula)

        def same_run(b, h, q, k):
            return run[q] == run[k]

        self.mask = run_block_mask(run, same_run)

    def relation(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """RELATIONS code of slot `k` to slot `q` (plus len(RELATIONS) when they share a formula), elementwise."""
        lo, hi = self.lo, self.hi
        lq, hq, lk, hk = lo[q], hi[q], lo[k], hi[k]
        k_in_q = ((lk & ~lq) == 0) & ((hk & ~hq) == 0)
        q_in_k = ((lq & ~lk) == 0) & ((hq & ~hk) == 0)
        disjoint = ((lq & lk) == 0) & ((hq & hk) == 0)
        complement = disjoint & (self.n_in[q] + self.n_in[k] == self.n_mol[q])
        code = torch.where(complement, 3, torch.where(disjoint, 4, 5))
        code = torch.where(q_in_k, 2, code)
        code = torch.where(k_in_q, 1, code)
        code = torch.where(q == k, 0, code)
        isomer = (self.formula[q] == self.formula[k]) & (q != k)
        return code + len(RELATIONS) * isomer.to(code.dtype)


class FragmentSetBlock(nn.Module):
    """Pre-norm self-attention and MLP over fragment slots (slots, d), attention within each slot's run, with
    a learned per-head bias by relation (`FragmentContext.relation`); the recipe of
    `casmi.transformer.TransformerBlock` (RMS-normalised queries and keys, zero-initialised residual outputs,
    ReLU^2)."""

    def __init__(self, d: int, heads: int, ffn_mult: int, qk_norm: bool = True, zero_init: bool = True,
                 relu2: bool = True):
        super().__init__()
        self.heads, self.qk_norm = heads, qk_norm
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), ReLU2() if relu2 else nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.rel_bias = nn.Parameter(torch.zeros(heads, N_RELATIONS))
        if zero_init:
            for lin in (self.out, self.ffn[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor, ctx: FragmentContext) -> torch.Tensor:
        N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(N, 3, self.heads, d // self.heads).permute(1, 2, 0, 3)[:, None].unbind(0)
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        if torch.is_grad_enabled() and self.rel_bias.requires_grad:
            bias = self.rel_bias[:, None].expand(-1, BIAS_COPIES * BIAS_COPIES, -1).contiguous()

            def score_mod(score, b, h, qi, ki):
                copy = (qi & (BIAS_COPIES - 1)) * BIAS_COPIES + (ki & (BIAS_COPIES - 1))
                return score + bias[h, copy, ctx.relation(qi, ki)]
        else:  # no gradient, no contention: the table itself
            def score_mod(score, b, h, qi, ki):
                return score + self.rel_bias[h, ctx.relation(qi, ki)]

        a = _flex(q, k, v, score_mod=score_mod, block_mask=ctx.mask)  # (1, heads, N, d / heads)
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d))
        return x + self.ffn(self.ln2(x))
