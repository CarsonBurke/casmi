"""Fragment means and attention without expanded membership or copied token rows.

The atom-side inputs are FP32, including under autocast. All sums and divisions
stay FP32; only the output is rounded to the requested dtype. The three pooled
blocks are written side by side into one (slots, 3d) tensor, the layout the
fragment MLP's first layer reads, so no concatenation copies them again.
Each backward program owns a token tile and visits that row's chunks in stable
order. Molecule sums and their adjoints use stable grouped reductions as well:
there are no floating-point atomics, including for padding slots owned by mol 0.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _membership(lo, hi, base, pos):
    j = pos - base
    word = tl.where(j < 64, lo, hi).to(tl.uint64)
    return (((word >> (j & 63)) & 1) != 0) & (j >= 0) & (j < 128)


def _groups(index: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-size CSR, including empty groups; no scalar reads or host syncs."""
    order = torch.argsort(index, stable=True)
    starts = torch.searchsorted(index[order], torch.arange(size + 1, device=index.device, dtype=index.dtype))
    return order, starts


@triton.jit
def _molecule_sum(H, ORDER, START, OUT, D: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    m, block = tl.program_id(0), tl.program_id(1)
    d = block * BD + tl.arange(0, BD)
    r = tl.arange(0, BT)
    begin, end = tl.load(START + m), tl.load(START + m + 1)
    acc = tl.full((BD,), 0, tl.float32)
    for start in range(begin, end, BT):
        ix = tl.load(ORDER + start + r, start + r < end, 0)
        h = tl.load(H + ix[:, None] * D + d[None, :], (start + r[:, None] < end) & (d[None, :] < D), 0)
        acc += tl.sum(h, 0)
    tl.store(OUT + m * D + d, acc, d < D)


@triton.jit
def _pool_forward(H, W, V, LO, HI, BASE, ROW, FM, NA, MS, OUT, A32, DEN, COUNT,
                  L: tl.constexpr, D: tl.constexpr, P: tl.constexpr, F: tl.constexpr,
                  HD: tl.constexpr, BF: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr, SAVE: tl.constexpr):
    chunk, tile, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    f = chunk * F + tile * BF + tl.arange(0, BF)
    d = head * HD + tl.arange(0, BD)
    k = tl.arange(0, BK)
    valid = tile * BF + tl.arange(0, BF) < F
    lo, hi = tl.load(LO + f, valid, 0), tl.load(HI + f, valid, 0)
    base = tl.load(BASE + f, valid, 0)
    row = tl.load(ROW + chunk)
    sh, sv = tl.full((BF, BD), 0, tl.float32), tl.full((BF, BD), 0, tl.float32)
    den, n = tl.full((BF,), 0, tl.float32), tl.full((BF,), 0, tl.float32)
    for start in range(tl.cdiv(L, BK)):
        pos = start * BK + k
        member = _membership(lo[:, None], hi[:, None], base[:, None], pos[None, :]) & (pos[None, :] < L)
        mask = member.to(tl.float32)
        part_n = tl.sum(member.to(tl.int32), 1)
        n += part_n
        if tl.sum(part_n, 0) > 0:
            ix = row * L + pos
            h = tl.load(H + ix[:, None] * D + d[None, :], (pos[:, None] < L) & (tl.arange(0, BD)[None, :] < HD), 0)
            v = tl.load(V + ix[:, None] * D + d[None, :], (pos[:, None] < L) & (tl.arange(0, BD)[None, :] < HD), 0)
            w = tl.load(W + ix * P + head, pos < L, 0)
            sh = tl.dot(mask, h, sh, input_precision="ieee")
            sv = tl.dot(mask, v, sv, input_precision="ieee")
            den += tl.sum(mask * w[None, :], 1)
    m = tl.load(FM + f, valid, 0)
    atoms = tl.load(NA + m).to(tl.float32)
    total = tl.load(MS + m[:, None] * D + d[None, :], valid[:, None] & (tl.arange(0, BD)[None, :] < HD), 0)
    a = sv / tl.maximum(den[:, None], 1.1754943508222875e-38)
    outmask = valid[:, None] & (tl.arange(0, BD)[None, :] < HD)
    f64 = f.to(tl.int64)
    out = OUT + f64[:, None] * (3 * D) + d[None, :]
    tl.store(out, sh / tl.maximum(n[:, None], 1), outmask)
    tl.store(out + D, a, outmask)
    tl.store(out + 2 * D, (total - sh) / tl.maximum((atoms - n)[:, None], 1), outmask)
    if SAVE:
        tl.store(A32 + f64[:, None] * D + d[None, :], a, outmask)
        tl.store(DEN + f64 * P + head, den, valid)
        if head == 0:
            tl.store(COUNT + f, n, valid)


@triton.jit
def _molecule_grad(GO, N, NA, ORDER, START, OUT, D: tl.constexpr, BD: tl.constexpr, BF: tl.constexpr,
                   GS0: tl.constexpr, GS1: tl.constexpr, PARTS: tl.constexpr):
    # Put every feature/partial of one molecule next to each other in launch
    # order, so a large molecule is shared across SMs rather than left as a tail.
    pid = tl.program_id(0)
    blocks = tl.cdiv(D, BD)
    m, block = pid // (PARTS * blocks), pid % blocks
    part = (pid // blocks) % PARTS
    d = block * BD + tl.arange(0, BD)
    f = tl.arange(0, BF)
    begin, end = tl.load(START + m), tl.load(START + m + 1)
    atoms = tl.load(NA + m).to(tl.float32)
    acc = tl.full((BD,), 0, tl.float32)
    for start in range(begin + part * BF, end, PARTS * BF):
        slot = tl.load(ORDER + start + f, start + f < end, 0)
        n = tl.load(N + slot, start + f < end, 0)
        slot64 = slot.to(tl.int64)
        g = tl.load(GO + slot64[:, None] * GS0 + d[None, :] * GS1,
                    (start + f[:, None] < end) & (d[None, :] < D), 0)
        acc += tl.sum(g / tl.maximum((atoms - n)[:, None], 1), 0)
    tl.store(OUT + (m * PARTS + part) * D + d, acc, d < D)


@triton.jit
def _sum_molecule_grad(PARTIAL, OUT, D: tl.constexpr, BD: tl.constexpr, PARTS: tl.constexpr):
    m, block = tl.program_id(0), tl.program_id(1)
    d = block * BD + tl.arange(0, BD)
    part = tl.arange(0, PARTS)
    partial = tl.load(PARTIAL + (m * PARTS + part[:, None]) * D + d[None, :], d[None, :] < D, 0)
    tl.store(OUT + m * D + d, tl.sum(partial, 0), d < D)


@triton.jit
def _pool_backward(GI, GA, GO, A, DEN, N, LO, HI, BASE, FM, NA, TM, ORDER, START, MG, GH, GW, GV,
                   L: tl.constexpr, D: tl.constexpr, P: tl.constexpr, F: tl.constexpr,
                   HD: tl.constexpr, BL: tl.constexpr, BD: tl.constexpr, BF: tl.constexpr,
                   GI0: tl.constexpr, GI1: tl.constexpr, GA0: tl.constexpr, GA1: tl.constexpr,
                   GO0: tl.constexpr, GO1: tl.constexpr):
    # Adjacent programs own adjacent atom tiles of the same row. They revisit
    # identical slot adjoints, keeping those reads together in L2 rather than
    # interleaving the working sets of every token row.
    tile, row, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pos = tile * BL + tl.arange(0, BL)
    d = head * HD + tl.arange(0, BD)
    rf = tl.arange(0, BF)
    dh, dv = tl.full((BL, BD), 0, tl.float32), tl.full((BL, BD), 0, tl.float32)
    dw = tl.full((BL,), 0, tl.float32)
    begin, end = tl.load(START + row), tl.load(START + row + 1)
    for ci in range(begin, end):
        chunk = tl.load(ORDER + ci)
        for block in range(tl.cdiv(F, BF)):
            f = chunk * F + block * BF + rf
            valid = block * BF + rf < F
            lo, hi = tl.load(LO + f, valid, 0), tl.load(HI + f, valid, 0)
            base = tl.load(BASE + f, valid, 0)
            member = _membership(lo[None, :], hi[None, :], base[None, :], pos[:, None]) & valid[None, :]
            mask = member.to(tl.float32)
            if tl.sum(member.to(tl.int32)) > 0:
                n = tl.load(N + f, valid, 0)
                m = tl.load(FM + f, valid, 0)
                atoms = tl.load(NA + m).to(tl.float32)
                f64 = f.to(tl.int64)
                den = tl.load(DEN + f64 * P + head, valid, 0)
                denom = tl.maximum(den, 1.1754943508222875e-38)
                fmask = valid[:, None] & (tl.arange(0, BD)[None, :] < HD)
                gi = tl.load(GI + f64[:, None] * GI0 + d[None, :] * GI1, fmask, 0).to(tl.float32)
                ga = tl.load(GA + f64[:, None] * GA0 + d[None, :] * GA1, fmask, 0).to(tl.float32)
                go = tl.load(GO + f64[:, None] * GO0 + d[None, :] * GO1, fmask, 0).to(tl.float32)
                a = tl.load(A + f64[:, None] * D + d[None, :], fmask, 0)
                gs = gi / tl.maximum(n[:, None], 1) - go / tl.maximum((atoms - n)[:, None], 1)
                # Empty slots contain no edges. Mask before the dot to prevent an
                # otherwise irrelevant 0 * inf when a gradient / FP32.tiny overflows.
                gn = tl.where(n[:, None] > 0, ga / denom[:, None], 0)
                gd = tl.where(den >= 1.1754943508222875e-38, -tl.sum(ga * a, 1) / denom, 0)
                dh = tl.dot(mask, gs, dh, input_precision="ieee")
                dv = tl.dot(mask, gn, dv, input_precision="ieee")
                dw += tl.sum(mask * gd[None, :], 1)
    tok = row * L + pos
    m = tl.load(TM + tok, pos < L, 0)
    mg = tl.load(MG + m[:, None] * D + d[None, :], (pos[:, None] < L) & (tl.arange(0, BD)[None, :] < HD), 0)
    outmask = (pos[:, None] < L) & (tl.arange(0, BD)[None, :] < HD)
    tl.store(GH + tok[:, None] * D + d[None, :], dh + mg, outmask)
    tl.store(GV + tok[:, None] * D + d[None, :], dv, outmask)
    tl.store(GW + tok * P + head, dw, pos < L)


@triton_op("casmi::fragment_pool_forward", mutates_args={})
def _forward(h: torch.Tensor, w: torch.Tensor, v: torch.Tensor, lo: torch.Tensor,
             hi: torch.Tensor, base: torch.Tensor, chunk_row: torch.Tensor, frag_mol: torch.Tensor,
             tok_mol: torch.Tensor, mol_atoms: torch.Tensor, output_dtype: torch.dtype,
             save_attention: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, length, d = h.shape
    p, slots, chunks, mols = w.shape[-1], lo.numel(), chunk_row.numel(), mol_atoms.numel()
    hd = d // p
    token_order, token_start = _groups(tok_mol.reshape(-1), mols)
    total = h.new_empty((mols, d))
    wrap_triton(_molecule_sum)[(mols, triton.cdiv(d, 64))](h, token_order, token_start, total, d, 64, 64)
    out = torch.empty((slots, 3 * d), device=h.device, dtype=output_dtype)
    saved_slots = slots if save_attention else 0
    a32, den, count = h.new_empty((saved_slots, d)), h.new_empty((saved_slots, p)), h.new_empty((saved_slots,))
    wrap_triton(_pool_forward)[(chunks, triton.cdiv(slots // chunks, 32), p)](
        h, w, v, lo, hi, base, chunk_row, frag_mol, mol_atoms, total, out, a32, den, count,
        length, d, p, slots // chunks, hd, 32, max(16, triton.next_power_of_2(hd)), 32, save_attention,
        enable_fp_fusion=False)
    return out, a32, den, count


@triton_op("casmi::fragment_pool_backward", mutates_args={})
def _backward(grad: torch.Tensor, a32: torch.Tensor,
              den: torch.Tensor, count: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
              base: torch.Tensor, chunk_row: torch.Tensor, frag_mol: torch.Tensor,
              tok_mol: torch.Tensor, mol_atoms: torch.Tensor, rows: int, length: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    slots, d = a32.shape
    p, chunks, mols = den.shape[-1], chunk_row.numel(), mol_atoms.numel()
    gi, ga, go = grad[:, :d], grad[:, d:2 * d], grad[:, 2 * d:]
    order, start = _groups(chunk_row, rows)
    mo, ms = _groups(frag_mol, mols)
    mg = a32.new_empty((mols, d))
    # Padding belongs to molecule 0 even when its chunks belong to other rows.
    # Split each sorted group's tiles to avoid a long, low-occupancy mol-0 tail;
    # a fixed tree combines the parts without changing ownership or using atomics.
    parts = 32
    partial = a32.new_empty((mols, parts, d))
    wrap_triton(_molecule_grad)[(mols * parts * triton.cdiv(d, 64),)](
        go, count, mol_atoms, mo, ms, partial, d, 64, 64, *go.stride(), parts, enable_fp_fusion=False)
    wrap_triton(_sum_molecule_grad)[(mols, triton.cdiv(d, 64))](partial, mg, d, 64, parts)
    gh, gv = [a32.new_empty((rows, length, d)) for _ in range(2)]
    gw = a32.new_empty((rows, length, p))
    wrap_triton(_pool_backward)[(triton.cdiv(length, 32), rows, p)](
        gi, ga, go, a32, den, count, lo, hi, base, frag_mol, mol_atoms, tok_mol, order, start, mg, gh, gw, gv,
        length, d, p, slots // chunks, d // p, 32, max(16, triton.next_power_of_2(d // p)), 32,
        *gi.stride(), *ga.stride(), *go.stride(),
        enable_fp_fusion=False)
    return gh, gw, gv


def _setup_context(ctx, inputs, output):
    h, w, v, lo, hi, base, chunk_row, frag_mol, tok_mol, mol_atoms, dtype, save_attention = inputs
    ctx.save_for_backward(*output[1:], lo, hi, base, chunk_row, frag_mol, tok_mol, mol_atoms)
    ctx.mark_non_differentiable(*output[1:])
    ctx.rows, ctx.length = h.shape[0], h.shape[1]


def _autograd_backward(ctx, grad, _a, _d, _n):
    a, den, n, lo, hi, base, rows, fm, tm, atoms = ctx.saved_tensors
    gh, gw, gv = _backward(grad.contiguous(), a, den, n, lo, hi, base, rows, fm, tm, atoms, ctx.rows, ctx.length)
    return gh, gw, gv, None, None, None, None, None, None, None, None, None


_forward.register_autograd(_autograd_backward, setup_context=_setup_context)


def fragment_pool_reference(h32: torch.Tensor, w: torch.Tensor, wv: torch.Tensor, frag_lo: torch.Tensor,
                            frag_hi: torch.Tensor, frag_base: torch.Tensor, chunk_row: torch.Tensor,
                            frag_mol: torch.Tensor, tok_mol: torch.Tensor, mol_atoms: torch.Tensor,
                            *, output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """`fragment_pool` in plain torch ops, differentiable by autograd: the membership matrix from the bit masks,
    each chunk's copy of its token row, and batched products. The CPU implementation, and the tests' oracle."""
    rows, length, d = h32.shape
    slots, chunks, p = frag_lo.numel(), chunk_row.numel(), w.shape[-1]
    with torch.autocast(h32.device.type, enabled=False):
        j = torch.arange(length, device=h32.device) - frag_base.view(chunks, -1, 1)
        word = torch.where(j < 64, frag_lo.view(chunks, -1, 1), frag_hi.view(chunks, -1, 1))
        member = ((((word >> (j & 63)) & 1) == 1) & (j >= 0) & (j < 128)).to(h32.dtype)
        packed = torch.cat([h32, wv, w], -1)[chunk_row]
        sh, num, den = torch.bmm(member, packed).view(slots, -1).split([d, d, p], -1)
        ai = (num.view(slots, p, -1) / den[..., None].clamp_min(torch.finfo(h32.dtype).tiny)).reshape(slots, d)
        n = member.sum(-1).view(slots, 1)
        total = h32.new_zeros(mol_atoms.numel(), d).index_add(0, tok_mol.reshape(-1), h32.reshape(-1, d))
        mi = sh / n.clamp_min(1)
        mo = (total[frag_mol] - sh) / (mol_atoms[frag_mol, None] - n).clamp_min(1)
    return torch.cat([mi, ai, mo], -1).to(output_dtype)


def fragment_pool(h32: torch.Tensor, w: torch.Tensor, wv: torch.Tensor, frag_lo: torch.Tensor,
                  frag_hi: torch.Tensor, frag_base: torch.Tensor, chunk_row: torch.Tensor,
                  frag_mol: torch.Tensor, tok_mol: torch.Tensor, mol_atoms: torch.Tensor,
                  *, output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return ``[mean_in | attn_in | mean_out]`` (slots, 3d) for every slot, including padding.

    ``h32``/``wv`` are contiguous (rows, row_len, d), ``w`` is (rows, row_len,
    heads), all CUDA FP32. Heads divide d, with at most 64 features per head.
    Flattened slot vectors are chunk-major, with equal slots per chunk; bits
    index atoms relative to each slot's ``frag_base`` in ``chunk_row[chunk]``.
    ``tok_mol`` is the flattened token-to-molecule map; ``frag_mol`` includes
    padding ownership (normally 0). Integer metadata is contiguous int32/int64;
    the two atom masks are int64 bit patterns. Index values must be in range.

    Neither chunks nor slots need sorted ownership. All grouping happens on
    device, with fixed output sizes, so compilation and graph replay are safe.
    ``mol_sum`` includes every token assigned to a molecule: callers zero
    nonatom h32 exactly as in ForwardModel. The attention weights and weighted
    values retain independent gradients, which flow into pool_q and pool_v.

    On the CPU (tests, toy runs) it is `fragment_pool_reference`, the same function in plain torch ops.
    """
    if h32.device.type == "cpu":
        return fragment_pool_reference(h32, w, wv, frag_lo, frag_hi, frag_base, chunk_row, frag_mol, tok_mol,
                                       mol_atoms, output_dtype=output_dtype)
    if h32.device.type != "cuda":
        raise ValueError("fragment_pool runs on CUDA or the CPU")
    tensors = (h32, w, wv, frag_lo, frag_hi, frag_base, chunk_row, frag_mol, tok_mol, mol_atoms)
    if any(x.device != h32.device or not x.is_contiguous() for x in tensors):
        raise ValueError("fragment_pool requires contiguous inputs on one CUDA device")
    if any(x.dtype != torch.float32 for x in (h32, w, wv)):
        raise ValueError("pooling inputs must be FP32, including under autocast")
    if h32.ndim != 3 or wv.shape != h32.shape or w.shape[:2] != h32.shape[:2] or w.ndim != 3:
        raise ValueError("expected (rows, tokens, features) inputs")
    if output_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("supported output dtypes: FP32/BF16/FP16")
    d, p, slots, chunks = h32.shape[-1], w.shape[-1], frag_lo.numel(), chunk_row.numel()
    if d < 1 or p < 1 or d % p or d // p > 64 or min(h32.shape[:2]) < 1 or chunks < 1 or slots < 1 or slots % chunks:
        raise ValueError("invalid pooling shape (features per head must be <= 64)")
    if frag_lo.dtype != torch.int64 or frag_hi.dtype != torch.int64:
        raise ValueError("fragment masks must be int64 bit patterns")
    metadata = (frag_base, chunk_row, frag_mol, tok_mol, mol_atoms)
    if any(x.dtype not in (torch.int32, torch.int64) for x in metadata):
        raise ValueError("index metadata must be int32 or int64")
    if any(x.shape != frag_lo.shape for x in (frag_hi, frag_base, frag_mol)) or frag_lo.ndim != 1:
        raise ValueError("slot metadata must be equally sized vectors")
    if chunk_row.ndim != 1 or mol_atoms.ndim != 1 or mol_atoms.numel() < 1 or tok_mol.numel() != h32.shape[0] * h32.shape[1]:
        raise ValueError("invalid token/molecule metadata shape")
    save_attention = torch.is_grad_enabled() and any(x.requires_grad for x in (h32, w, wv))
    return _forward(h32, w, wv, frag_lo, frag_hi, frag_base, chunk_row, frag_mol,
                    tok_mol, mol_atoms, output_dtype, save_attention)[0]
