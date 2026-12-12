"""Fragment evidence of the inverse model's cross head on the GPU, bit for bit what `casmi.inverse.fragments` computes
on the host.

`fragment_masses` recomputes the neutral mass of stored fragments (their atom masks, mass-ascending per molecule as
`molecule_fragments` sorted them) by the enumeration's own float64 sum: the atoms' masses added in atom order onto
0.0. `match_fragments` is `casmi.inverse.fragments.match_fragments`: per pair of a molecule and a spectrum, each query
lane searches the molecule's masses for every ion delta and hydrogen shift (the same order: delta, then shift, then
mass), keeps the fewest cuts plus |shift|, the union of those fragments' atoms and the code of the smallest |error|
(the first of equal ones), and writes the pair's code, unpacked atoms and statistics straight into a batch's views.

Both run without floating-point contraction (`enable_fp_fusion=False`): the host computes `mz - delta - dh * M_H` and
`tol_ppm * 1e-6 * mz` as separately rounded operations, and a fused multiply-add would round once. Division and the
float64 to float32 conversions are IEEE round-to-nearest on both sides; log1p of the match count comes from a table
the host computes with the same libm (`log1p_table`).
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from casmi.inverse.fragments import M_H, MAX_DH, MAX_FRAGMENTS, N_DH
from casmi.molgraph import MAX_ATOMS

SEARCH_STEPS = int(np.ceil(np.log2(MAX_FRAGMENTS + 1)))  # binary search steps over at most MAX_FRAGMENTS masses
MAX_MATCHES = 2 * N_DH * MAX_FRAGMENTS  # a query's matches: every fragment in every window
_DH_MASS = tuple(float(dh) * M_H for dh in range(-MAX_DH, MAX_DH + 1))  # as the host's `dh * M_H`


def log1p_table(device) -> torch.Tensor:
    """log1p(n) as float32 for every match count n (what `match_fragments` stores: float64 log1p, then rounded)."""
    return torch.from_numpy(np.log1p(np.arange(MAX_MATCHES + 1, dtype=np.float64)).astype(np.float32)).to(device)


@triton.jit
def _popcount(x):
    """Set bits of int64 words (two's complement; the masks keep arithmetic shifts' sign fill out of every sum)."""
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56


@triton.jit
def _masses_kernel(lo_words, hi_words, frag_src, frag_hi, frag_mol, atom_mass, out, n, ATOMS: tl.constexpr,
                   BLOCK: tl.constexpr):
    """out[f] = the atom masses of fragment f's mask (store entry frag_src[f]; its high word at frag_hi[f], -1: none)
    summed in atom order from 0.0, atom_mass[frag_mol[f]] the molecule's (ATOMS) atom masses."""
    f = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = f < n
    lo = tl.load(lo_words + tl.load(frag_src + f, mask=ok, other=0), mask=ok, other=0)
    h = tl.load(frag_hi + f, mask=ok, other=-1)
    hi = tl.load(hi_words + tl.maximum(h, 0), mask=ok & (h >= 0), other=0)
    row = atom_mass + tl.load(frag_mol + f, mask=ok, other=0).to(tl.int64) * ATOMS
    mass = tl.zeros([BLOCK], tl.float64)
    for a in tl.static_range(ATOMS):
        word = lo if a < 64 else hi
        bit = ((word >> (a % 64)) & 1) != 0
        # A clear bit adds 0.0, which leaves a nonnegative float64 sum unchanged.
        mass = mass + tl.where(bit, tl.load(row + a, mask=ok & bit, other=0.0), 0.0)
    tl.store(out + f, mass, mask=ok)


@triton.jit
def _match_kernel(pair_mol, pair_spec, pair_dest, mol_start, mol_count, mol_src, mol_hi, masses, cuts, lo_words,
                  hi_words, query_mz, n_query, deltas, log1p, out_code, out_atoms, out_stat, consts,
                  QUERIES: tl.constexpr, BLOCK_Q: tl.constexpr, STEPS: tl.constexpr, MAX_DH: tl.constexpr):
    """Pair p = program: molecule pair_mol[p] (its fragments' masses at masses[mol_start[i]:][:mol_count[i]], their
    store entries from mol_src[i], high words from mol_hi[i] or none) against spectrum pair_spec[p]'s first
    n_query[s] queries; results into rows pair_dest[p] of out_code (QUERIES), out_atoms (QUERIES, 128) and out_stat
    (QUERIES, 3), left untouched where nothing matches. `consts` (float64): the ppm tolerance's factor, the absolute
    tolerance and the hydrogen shifts' masses (float scalars would reach the kernel as float32)."""
    p = tl.program_id(0)
    i = tl.load(pair_mol + p).to(tl.int64)
    s = tl.load(pair_spec + p).to(tl.int64)
    dest = tl.load(pair_dest + p).to(tl.int64)
    base = tl.load(mol_start + i)
    nf = tl.load(mol_count + i)
    src = tl.load(mol_src + i)
    hsrc = tl.load(mol_hi + i)
    nq = tl.load(n_query + s)
    if (nf > 0) & (nq > 0):
        wide = hsrc >= 0
        last_hi = tl.load(hi_words + tl.maximum(hsrc, 0) + nf - 1, mask=wide, other=0)
        atoms = _popcount(tl.load(lo_words + src + nf - 1)) + _popcount(last_hi)  # the heaviest: the molecule
        q = tl.arange(0, BLOCK_Q)
        qok = q < nq
        mz = tl.load(query_mz + s * QUERIES + q, mask=qok, other=0.0)
        tol = tl.maximum(tl.load(consts) * mz, tl.load(consts + 1))
        best_pen = tl.full([BLOCK_Q], 255, tl.int32)
        best_err = tl.full([BLOCK_Q], float("inf"), tl.float64)
        code = tl.zeros([BLOCK_Q], tl.int32)
        n = tl.zeros([BLOCK_Q], tl.int32)
        u0 = tl.zeros([BLOCK_Q], tl.int64)
        u1 = tl.zeros([BLOCK_Q], tl.int64)
        for k in tl.static_range(2):
            d = tl.load(deltas + s * 2 + k)
            if d == d:  # NaN: the adduct has no carrier
                for t in tl.static_range(2 * MAX_DH + 1):
                    target = mz - d - tl.load(consts + 2 + t)
                    lower = target - tol
                    upper = target + tol
                    # searchsorted(masses, lower, side="left"): the first mass >= lower.
                    a = tl.zeros([BLOCK_Q], tl.int64)
                    b = tl.zeros([BLOCK_Q], tl.int64) + nf
                    for _ in tl.static_range(STEPS):
                        go = a < b
                        mid = (a + b) // 2
                        m = tl.load(masses + base + mid, mask=qok & go, other=0.0)
                        less = m < lower
                        a = tl.where(go & less, mid + 1, a)
                        b = tl.where(go & ~less, mid, b)
                    j = a
                    m = tl.load(masses + base + j, mask=qok & (j < nf), other=float("inf"))
                    active = qok & (j < nf) & (m <= upper)
                    while tl.max(active.to(tl.int32), axis=0) > 0:
                        c = tl.load(cuts + src + j, mask=active, other=0).to(tl.int32)
                        w0 = tl.load(lo_words + src + j, mask=active, other=0)
                        w1 = tl.load(hi_words + tl.maximum(hsrc, 0) + j, mask=active & wide, other=0)
                        pen = c + (t - MAX_DH if t >= MAX_DH else MAX_DH - t)
                        err = target - m
                        n = tl.where(active, n + 1, n)
                        fewer = active & (pen < best_pen)
                        best_pen = tl.where(fewer, pen, best_pen)
                        best_err = tl.where(fewer, float("inf"), best_err)
                        u0 = tl.where(fewer, 0, u0)
                        u1 = tl.where(fewer, 0, u1)
                        tie = active & (pen == best_pen)
                        u0 = tl.where(tie, u0 | w0, u0)
                        u1 = tl.where(tie, u1 | w1, u1)
                        closer = tie & (tl.abs(err) < tl.abs(best_err))
                        best_err = tl.where(closer, err, best_err)
                        code = tl.where(closer, 1 + 2 * (c * (2 * MAX_DH + 1) + t) + k, code)
                        j = tl.where(active, j + 1, j)
                        m = tl.load(masses + base + j, mask=active & (j < nf), other=float("inf"))
                        active = active & (j < nf) & (m <= upper)
        hit = qok & (n > 0)
        row = dest * QUERIES + q
        tl.store(out_code + row, code.to(tl.uint8), mask=hit)
        tl.store(out_stat + row * 3, tl.load(log1p + n, mask=hit, other=0.0), mask=hit)
        share = (_popcount(u0) + _popcount(u1)).to(tl.float64) / atoms.to(tl.float64)
        tl.store(out_stat + row * 3 + 1, share.to(tl.float32), mask=hit)
        tl.store(out_stat + row * 3 + 2, (best_err / tol).to(tl.float32), mask=hit)
        bit = tl.arange(0, 64)
        cell = out_atoms + row[:, None] * 128 + bit[None, :]
        both = hit[:, None] & (bit[None, :] >= 0)
        tl.store(cell, ((u0[:, None] >> bit[None, :]) & 1).to(tl.uint8), mask=both)
        tl.store(cell + 64, ((u1[:, None] >> bit[None, :]) & 1).to(tl.uint8), mask=both)


def fragment_masses(lo_words: torch.Tensor, hi_words: torch.Tensor, frag_src: torch.Tensor, frag_hi: torch.Tensor,
                    frag_mol: torch.Tensor, atom_mass: torch.Tensor, block: int = 256) -> torch.Tensor:
    """Masses (float64) of fragments frag_src (entries of lo_words; high words at frag_hi, -1: none) of molecules
    frag_mol, whose atom masses are atom_mass (molecules, MAX_ATOMS) float64."""
    n = len(frag_src)
    out = torch.empty(n, dtype=torch.float64, device=frag_src.device)
    if n:
        assert atom_mass.shape[1] == MAX_ATOMS and atom_mass.dtype == torch.float64
        _masses_kernel[(triton.cdiv(n, block),)](lo_words, hi_words, frag_src, frag_hi, frag_mol, atom_mass, out, n,
                                                 ATOMS=MAX_ATOMS, BLOCK=block, enable_fp_fusion=False)
    return out


def match_fragments(pair_mol: torch.Tensor, pair_spec: torch.Tensor, pair_dest: torch.Tensor, mol_start: torch.Tensor,
                    mol_count: torch.Tensor, mol_src: torch.Tensor, mol_hi: torch.Tensor, masses: torch.Tensor,
                    cuts: torch.Tensor, lo_words: torch.Tensor, hi_words: torch.Tensor, query_mz: torch.Tensor,
                    n_query: torch.Tensor, deltas: torch.Tensor, log1p: torch.Tensor, out_code: torch.Tensor,
                    out_atoms: torch.Tensor, out_stat: torch.Tensor, tol_ppm: float, tol_abs: float) -> None:
    """`casmi.inverse.fragments.match_fragments` into batch views out_code (pairs, Q) uint8, out_atoms (pairs, Q,
    MAX_ATOMS) bool/uint8 and out_stat (pairs, Q, 3) float32 (rows pair_dest; the views zeroed where nothing matches).
    Molecule i's fragments: masses[mol_start[i]:][:mol_count[i]] (`fragment_masses`), cuts and low words from entry
    mol_src[i], high words from mol_hi[i] (-1: none). query_mz (spectra, Q) float64, n_query (spectra,) int32, deltas
    (spectra, 2) float64."""
    P, Q = len(pair_mol), query_mz.shape[1]
    if not P:
        return
    assert out_atoms.shape[-1] == 128 and out_stat.shape[-1] == 3 and out_code.shape[-1] == Q
    for t in (out_code, out_atoms, out_stat, query_mz, deltas):
        assert t.is_contiguous()
    _match_kernel[(P,)](pair_mol, pair_spec, pair_dest, mol_start, mol_count, mol_src, mol_hi, masses, cuts, lo_words,
                        hi_words, query_mz, n_query, deltas, log1p, out_code, out_atoms.view(torch.uint8), out_stat,
                        torch.tensor([tol_ppm * 1e-6, tol_abs, *_DH_MASS], dtype=torch.float64).to(query_mz.device,
                                                                                                   non_blocking=True),
                        QUERIES=Q, BLOCK_Q=triton.next_power_of_2(Q),
                        STEPS=SEARCH_STEPS, MAX_DH=MAX_DH, enable_fp_fusion=False)
