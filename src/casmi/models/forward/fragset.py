from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from casmi.nn.cuda_graph import compiled
from casmi.core.molstore import MAX_FRAGMENTS
from casmi.nn.transformer import ReLU2

BLOCK = 128
_flex = compiled(flex_attention, variants=16, fullgraph=True)
RELATIONS = ("self", "child", "parent", "complement", "disjoint", "overlap")
N_RELATIONS = 2 * len(RELATIONS)
BIAS_COPIES = 64


def runs(frag_mol: torch.Tensor, n_in: torch.Tensor, chunk_len: int, mols: int) -> torch.Tensor:
    chunk = torch.arange(frag_mol.shape[0], device=frag_mol.device) // chunk_len
    key = torch.where(n_in > 0, frag_mol, mols + chunk)
    start = torch.zeros_like(key, dtype=torch.bool)
    start[1:] = key[1:] != key[:-1]
    return torch.cumsum(start, 0, dtype=torch.int32)


def atom_counts(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    bits = torch.stack((lo, hi), 1)[..., None] >> torch.arange(64, device=lo.device)
    return (bits & 1).sum((1, 2), dtype=torch.int32)


def band_width(slots: int) -> int:
    return min(-(-slots // BLOCK), 2 * -(-MAX_FRAGMENTS // BLOCK) + 4)


def run_block_mask(run: torch.Tensor, mask_mod, kv_run: torch.Tensor | None = None,
                   width: int | None = None) -> BlockMask:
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
    def __init__(self, run: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, n_in: torch.Tensor,
                 n_mol: torch.Tensor, formula: torch.Tensor):
        i32 = lambda x: x.to(torch.int32)  # noqa: E731  (narrow loads in the attention kernels)
        self.run, self.lo, self.hi = run, lo, hi
        self.n_in, self.n_mol, self.formula = i32(n_in), i32(n_mol), i32(formula)

        def same_run(b, h, q, k):
            return run[q] == run[k]

        self.mask = run_block_mask(run, same_run)

    def relation(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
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
        else:
            def score_mod(score, b, h, qi, ki):
                return score + self.rel_bias[h, ctx.relation(qi, ki)]

        a = _flex(q, k, v, score_mod=score_mod, block_mask=ctx.mask)
        x = x + self.out(a[0].transpose(0, 1).reshape(N, d))
        return x + self.ffn(self.ln2(x))
