"""Fragment-slot MLP with fused BF16 GEMM epilogues and deterministic table sums.

The affine table contributions are already shared across slots by the caller.
This module never expands them to separate (slots, hidden) tensors. Forward
adds the three directed-bond rows in FP32, then the formula, molecule and cut
count contributions in the reference order, rounds to the activation dtype,
and evaluates exact (erf) GELU. Backward retains both the quantized preactivation
and GELU output: the latter is needed for Linear2's weight adjoint. The BF16
Linear2 input-adjoint GEMM fuses its GELU derivative and writes one BF16 adjoint,
read directly by the first-layer GEMMs and
four deterministic FP32 segmented reductions. In particular, it never writes
a (slots, hidden) FP32 adjoint just to reduce it into the small tables.

BF16 GEMM1 fuses the bias, table reads, casts and GELU; Linear2, weight-adjoint
GEMMs, LayerNorm and the subsequent projection stay visible to Inductor/cuBLAS.
FP32 keeps library GEMMs and the fused gather/GELU boundary. Recomputing
GEMM1 would add more compute than the retained BF16 preactivation saves in
bandwidth. No floating-point atomics or host reads are used. The index contents
may change between CUDA-graph replays; their shapes and table sizes stay fixed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton
from triton.language.extra.cuda import libdevice

from casmi.kernels.gather import _BLOCK, _block_finish_kernel, _block_sums_kernel


@triton.jit
def _linear_gather_gelu(X, W, BIAS, C, Fm, M, N, DI, FI, MI, NI, Y, Z,
                        S: tl.constexpr, D: tl.constexpr, K: tl.constexpr, WS: tl.constexpr,
                        WK: tl.constexpr, BS: tl.constexpr,
                        SAVE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(S, BM), tl.cdiv(D, BN)
    group = pid // (8 * nn)
    first_m = group * 8
    gm = tl.minimum(nm - first_m, 8)
    mi, ni = first_m + (pid % (8 * nn)) % gm, (pid % (8 * nn)) // gm
    row = mi * BM + tl.arange(0, BM)
    col = ni * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(tl.cdiv(K, BK)):
        k = j * BK + kk
        x = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < S) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * WK + col[None, :] * WS, (k[:, None] < K) & (col[None, :] < D), 0)
        acc = tl.dot(x, w, acc)
    bias = tl.load(BIAS + col * BS, col < D, 0).to(tl.float32)
    z = (acc + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    i0 = tl.load(DI + row * 3, row < S, 0)
    i1 = tl.load(DI + row * 3 + 1, row < S, 0)
    i2 = tl.load(DI + row * 3 + 2, row < S, 0)
    mask = (row[:, None] < S) & (col[None, :] < D)
    c = tl.load(C + i0[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    c += tl.load(C + i1[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    c += tl.load(C + i2[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    z += c
    fi, mi, ni = tl.load(FI + row, row < S, 0), tl.load(MI + row, row < S, 0), tl.load(NI + row, row < S, 0)
    z += tl.load(Fm + fi[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    z += tl.load(M + mi[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    z += tl.load(N + ni[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    z = z.to(tl.bfloat16).to(tl.float32)
    y = (0.5 * z) * (1.0 + libdevice.erf(z * 0.7071067811865476))
    tl.store(Y + row[:, None] * D + col[None, :], y, mask)
    if SAVE:
        tl.store(Z + row[:, None] * D + col[None, :], z, mask)


@triton.jit
def _linear_gelu_grad(G, W, Z, OUT, S: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
                      W0: tl.constexpr, W1: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                      BK: tl.constexpr):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(S, BM), tl.cdiv(D, BN)
    group = pid // (8 * nn)
    first = group * 8
    gm = tl.minimum(nm - first, 8)
    mi, ni = first + (pid % (8 * nn)) % gm, (pid % (8 * nn)) // gm
    row, col, kk = mi * BM + tl.arange(0, BM), ni * BN + tl.arange(0, BN), tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(tl.cdiv(K, BK)):
        k = j * BK + kk
        g = tl.load(G + row[:, None] * K + k[None, :], (row[:, None] < S) & (k[None, :] < K), 0)
        w = tl.load(W + k[:, None] * W0 + col[None, :] * W1,
                    (k[:, None] < K) & (col[None, :] < D), 0)
        acc = tl.dot(g, w, acc)
    # The Linear2 adjoint was BF16 before the original GELU backward.
    g = acc.to(tl.bfloat16).to(tl.float32)
    mask = (row[:, None] < S) & (col[None, :] < D)
    z = tl.load(Z + row[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    derivative = (0.5 * (1.0 + libdevice.erf(z * 0.7071067811865476))
                  + z * 0.3989422804014327 * tl.exp(-0.5 * z * z))
    tl.store(OUT + row[:, None] * D + col[None, :], g * derivative, mask)


@triton.jit
def _uniform_or_segmented(grad, perm, keys, offsets, out, partial, nnz, rows, D: tl.constexpr,
                          K: tl.constexpr, BF: tl.constexpr, BLOCK: tl.constexpr):
    """A uniform sorted block needs one sum, not a segmented prefix scan.

    Molecule/count groups and the dummy directed-bond row occupy many whole
    blocks. Mixed blocks keep the general algorithm, so short formula groups
    and arbitrary skew still work without serial loops per destination row.
    """
    b = tl.program_id(0)
    lo = b * BLOCK
    first = tl.load(keys + lo)
    last = tl.load(keys + lo + BLOCK - 1, lo + BLOCK <= nnz, -1)
    if (first == last) & (first >= 0) & (first < rows):
        cols = tl.program_id(1) * BF + tl.arange(0, BF)
        j = lo + tl.arange(0, BLOCK)
        src = tl.load(perm + j) // K
        values = tl.load(grad + src[:, None] * D + cols[None, :], cols[None, :] < D, 0).to(tl.float32)
        val = tl.sum(values, 0)
        start, end = tl.load(offsets + first), tl.load(offsets + first + 1)
        if (start == lo) & (end == lo + BLOCK):
            tl.store(out + first * D + cols, val, cols < D)
        else:
            tl.store(partial + (b * 2) * D + cols, val, cols < D)
    else:
        _block_sums_kernel(grad, perm, keys, offsets, out, partial, nnz, rows, D, D, D, K,
                           BLOCK=BLOCK, BLOCK_F=BF)


@triton.jit
def _gather_gelu(H, C, Fm, M, N, DI, FI, MI, NI, Y, Z,
                 S: tl.constexpr, D: tl.constexpr, SAVE: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    row, col = x // D, x % D
    mask = row < S
    i0 = tl.load(DI + row * 3, mask, 0)
    i1 = tl.load(DI + row * 3 + 1, mask, 0)
    i2 = tl.load(DI + row * 3 + 2, mask, 0)
    c = tl.load(C + i0 * D + col, mask, 0).to(tl.float32)
    c += tl.load(C + i1 * D + col, mask, 0).to(tl.float32)
    c += tl.load(C + i2 * D + col, mask, 0).to(tl.float32)
    z = tl.load(H + x, mask, 0).to(tl.float32) + c
    fi, mi, ni = tl.load(FI + row, mask, 0), tl.load(MI + row, mask, 0), tl.load(NI + row, mask, 0)
    z += tl.load(Fm + fi * D + col, mask, 0).to(tl.float32)
    z += tl.load(M + mi * D + col, mask, 0).to(tl.float32)
    z += tl.load(N + ni * D + col, mask, 0).to(tl.float32)
    # Rounding before GELU is part of the original autocast function.
    z = z.to(Y.dtype.element_ty).to(tl.float32)
    y = (0.5 * z) * (1.0 + libdevice.erf(z * 0.7071067811865476))
    tl.store(Y + x, y, mask)
    if SAVE:
        tl.store(Z + x, z, mask)


@triton.jit
def _gelu_grad(G, Z, DZ, ELEMENTS: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    mask = x < ELEMENTS
    z = tl.load(Z + x, mask, 0).to(tl.float32)
    g = tl.load(G + x, mask, 0).to(tl.float32)
    derivative = (0.5 * (1.0 + libdevice.erf(z * 0.7071067811865476))
                  + z * 0.3989422804014327 * tl.exp(-0.5 * z * z))
    tl.store(DZ + x, g * derivative, mask)


@triton_op("casmi::fragment_table_sum", mutates_args={})
def _table_sum(grad: torch.Tensor, idx: torch.Tensor, rows: int, dtype: torch.dtype) -> torch.Tensor:
    """`segment_sum` with an independent output dtype; BF16 inputs still accumulate in FP32.

    Reuse the existing load-balanced segmented algorithm: a serial program per
    destination row is catastrophic for the padding/dummy rows. Keeping the
    slot adjoint in BF16 halves its traffic without rounding any partial sums.
    """
    keys, perm = torch.sort(idx.reshape(-1), stable=True)
    offsets = torch.searchsorted(keys, torch.arange(rows + 1, device=idx.device, dtype=keys.dtype))
    nnz, features = keys.numel(), grad.shape[1]
    blocks = triton.cdiv(nnz, _BLOCK)
    out = torch.zeros((rows, features), device=grad.device, dtype=dtype)  # rows without entries
    partial = torch.empty((blocks, 2, features), device=grad.device, dtype=torch.float32)
    block_f = min(64, triton.next_power_of_2(features))
    if blocks:
        grid = (blocks, triton.cdiv(features, block_f))
        wrap_triton(_uniform_or_segmented)[grid](
            grad, perm, keys, offsets, out, partial, nnz, rows, features,
            1 if idx.ndim == 1 else idx.shape[1], block_f, _BLOCK)
        # One program per block, not per table row (`segment_sum`'s finish): most rows lie within a block.
        wrap_triton(_block_finish_kernel)[grid](
            keys, offsets, out, partial, rows, features, features, BLOCK=_BLOCK, BLOCK_F=block_f, BLOCK_B=16)
    return out


@triton_op("casmi::fragment_gather_gelu", mutates_args={})
def _activation(h: torch.Tensor, cut: torch.Tensor, form: torch.Tensor, mol: torch.Tensor,
                counts: torch.Tensor, directed: torch.Tensor, formula: torch.Tensor,
                fm: torch.Tensor, nc: torch.Tensor, save: bool) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(h)
    pre = torch.empty_like(h) if save else h.new_empty((0, h.shape[1]))
    wrap_triton(_gather_gelu)[(triton.cdiv(h.numel(), 1024),)](
        h, cut, form, mol, counts, directed, formula, fm, nc, out, pre,
        h.shape[0], h.shape[1], save, 1024, enable_fp_fusion=False)
    return out, pre


@triton_op("casmi::fragment_gelu_backward", mutates_args={})
def _activation_grad(grad: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(pre)
    grad = grad.contiguous()
    wrap_triton(_gelu_grad)[(triton.cdiv(pre.numel(), 1024),)](
        grad, pre, out, pre.numel(), 1024, enable_fp_fusion=False)
    return out


def _setup(ctx, inputs, output):
    _, cut, form, mol, counts, directed, formula, fm, nc, _ = inputs
    ctx.save_for_backward(output[1], directed, formula, fm, nc)
    ctx.rows = (cut.shape[0], form.shape[0], mol.shape[0], counts.shape[0])
    ctx.dtypes = (cut.dtype, form.dtype, mol.dtype, counts.dtype)
    ctx.mark_non_differentiable(output[1])


def _backward(ctx, grad, _pre):
    pre, directed, formula, fm, nc = ctx.saved_tensors
    dh = _activation_grad(grad, pre)
    tables = tuple(_table_sum(dh, idx, rows, dtype) for idx, rows, dtype in
                   zip((directed, formula, fm, nc), ctx.rows, ctx.dtypes, strict=True))
    return dh, *tables, None, None, None, None, None


_activation.register_autograd(_backward, setup_context=_setup)


@triton_op("casmi::fragment_linear_gather_gelu", mutates_args={})
def _linear_activation(pooled: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                       cut: torch.Tensor, form: torch.Tensor, mol: torch.Tensor,
                       counts: torch.Tensor, directed: torch.Tensor, formula: torch.Tensor,
                       fm: torch.Tensor, nc: torch.Tensor, save: bool) -> tuple[torch.Tensor, torch.Tensor]:
    slots, k = pooled.shape
    features = weight.shape[0]
    out = pooled.new_empty((slots, features))
    pre = torch.empty_like(out) if save else pooled.new_empty((0, features))
    wrap_triton(_linear_gather_gelu)[(triton.cdiv(slots, 64) * triton.cdiv(features, 128),)](
        pooled, weight, bias, cut, form, mol, counts, directed, formula, fm, nc, out, pre,
        slots, features, k, *weight.stride(), bias.stride(0), save, 64, 128, 64,
        num_warps=4, num_stages=3, enable_fp_fusion=False)
    return out, pre


@triton_op("casmi::fragment_linear_gelu_backward", mutates_args={})
def _linear_activation_grad(grad: torch.Tensor, weight: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    grad = grad.contiguous()
    slots, features = pre.shape
    out = torch.empty_like(pre)
    wrap_triton(_linear_gelu_grad)[(triton.cdiv(slots, 64) * triton.cdiv(features, 128),)](
        grad, weight, pre, out, slots, grad.shape[1], features, *weight.stride(), 64, 128, 32,
        num_warps=4, num_stages=3, enable_fp_fusion=False)
    return out


@triton_op("casmi::fragment_two_linear", mutates_args={})
def _two_linear(pooled: torch.Tensor, first: torch.Tensor, bias: torch.Tensor,
                cut: torch.Tensor, form: torch.Tensor, mol: torch.Tensor, counts: torch.Tensor,
                second: torch.Tensor, second_bias: torch.Tensor, directed: torch.Tensor,
                formula: torch.Tensor, fm: torch.Tensor, nc: torch.Tensor, save: bool,
                fuse_first: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if fuse_first:
        hidden, pre = _linear_activation(pooled, first, bias, cut, form, mol, counts,
                                         directed, formula, fm, nc, save)
    else:
        hidden, pre = _activation(F.linear(pooled, first, bias), cut, form, mol, counts,
                                  directed, formula, fm, nc, save)
    out = F.linear(hidden, second, second_bias)
    return out, pre, hidden if save else pooled.new_empty((0, first.shape[0]))


def _two_setup(ctx, inputs, output):
    pooled, first, _, cut, form, mol, counts, second, _, directed, formula, fm, nc, _, _ = inputs
    ctx.save_for_backward(pooled, first, second, output[1], output[2], directed, formula, fm, nc)
    ctx.rows = (cut.shape[0], form.shape[0], mol.shape[0], counts.shape[0])
    ctx.dtypes = (cut.dtype, form.dtype, mol.dtype, counts.dtype)
    ctx.mark_non_differentiable(output[1], output[2])


def _two_backward(ctx, grad, _pre, _hidden):
    pooled, first, second, pre, hidden, directed, formula, fm, nc = ctx.saved_tensors
    dh = _linear_activation_grad(grad, second, pre)
    tables = tuple(_table_sum(dh, idx, rows, dtype) for idx, rows, dtype in
                   zip((directed, formula, fm, nc), ctx.rows, ctx.dtypes, strict=True))
    return (dh @ first, dh.T @ pooled, dh.sum(0), *tables, grad.T @ hidden, grad.sum(0),
            None, None, None, None, None, None)


_two_linear.register_autograd(_two_backward, setup_context=_two_setup)


def fragment_mlp(pooled: torch.Tensor, first_weight: torch.Tensor, first_bias: torch.Tensor,
                 per_cut: torch.Tensor, per_form: torch.Tensor, per_mol: torch.Tensor,
                 cuts_table: torch.Tensor, second_weight: torch.Tensor, second_bias: torch.Tensor,
                 norm_weight: torch.Tensor, norm_bias: torch.Tensor, directed: torch.Tensor,
                 frag_formula: torch.Tensor, frag_mol: torch.Tensor, frag_cuts: torch.Tensor,
                 *, eps: float = 1e-5, fuse_first: bool = True) -> torch.Tensor:
    """The fragment MLP after shared affine tables, returning `(slots, d_model)`.

    `pooled` is contiguous `(slots, 3d)` BF16 (or FP32 outside autocast).
    `first_weight` is the ORIGINAL `(2d, 7d)` parameter, or its `(2d, 3d)`
    pooled-block view; slices need not be contiguous. Biases/norm parameters
    retain their normal FP32 storage. The caller builds the four tables with
    the original weights: `per_cut`, `per_mol`, `cuts_table` are contiguous
    FP32; `per_form` is contiguous at activation precision, or FP32. No
    parameter composition, altered GELU approximation, or changed cast order.

    `directed` is contiguous `(slots, 3)` int32/int64, every index in range:
    append the dummy zero row to `per_cut` first. Missing cuts each reference
    that row; its adjoint is returned normally (concatenation drops it).
    The three other indices are contiguous `(slots,)`, in range; padding
    slots still participate and may all point at row zero. Empty destination
    segments are supported. Indices may change in place on graph replay.

    Use under the same BF16 autocast context as the original MLP; supports
    arbitrary widths including d=256/384/512. Apply the unchanged `frag_proj`
    to the result (d_pair=128/256), visible to the enclosing compiled graph.
    CUDA-only, first-order autograd; no eager/CPU fallback. Shape/dtype checks
    are host metadata only, so this compiles with fullgraph=True.

    BF16 uses fused first-affine/GELU forward and Linear2-input/GELU backward
    GEMMs with FP32 dot accumulators and the original BF16 rounding boundaries.
    These GEMMs may round differently from cuBLAS (they are not bitwise
    equivalent). `fuse_first=False` keeps the compiler's first GEMM and still
    uses fused GELU backward. FP32 uses its own library-GEMM implementation.
    """
    d = second_weight.shape[0]
    slots = pooled.shape[0]
    if pooled.device.type != "cuda" or pooled.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("fragment_mlp requires CUDA FP32/BF16 pooled states")
    if pooled.shape != (slots, 3*d) or second_weight.shape != (d, 2*d):
        raise ValueError("fragment_mlp needs pooled (slots, 3d) and second_weight (d, 2d)")
    if first_weight.shape not in ((2*d, 7*d), (2*d, 3*d)):
        raise ValueError("first_weight must be (2d, 7d) or its (2d, 3d) pooled block")
    if first_bias.shape != (2*d,) or second_bias.shape != (d,) or norm_weight.shape != (d,) or norm_bias.shape != (d,):
        raise ValueError("fragment MLP biases and norm parameters have incompatible shapes")
    if any(t.dtype not in (torch.bfloat16, torch.float32) for t in
           (first_weight, first_bias, second_weight, second_bias, norm_weight, norm_bias)):
        raise ValueError("fragment MLP parameters must be FP32/BF16")
    tables = (per_cut, per_form, per_mol, cuts_table)
    indices = (directed, frag_formula, frag_mol, frag_cuts)
    if any(t.ndim != 2 or t.shape[1] != 2*d or not t.is_contiguous() for t in tables):
        raise ValueError("fragment affine tables must be contiguous (rows, 2d)")
    if any(t.dtype != torch.float32 for t in (per_cut, per_mol, cuts_table)):
        raise ValueError("cut/molecule/count affine tables must be FP32")
    if per_form.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("formula affine table must be FP32/BF16")
    if not pooled.is_contiguous() or directed.shape != (slots, 3):
        raise ValueError("pooled states and (slots, 3) directed indices must be contiguous")
    if any(t.shape != (slots,) for t in indices[1:]):
        raise ValueError("formula/molecule/count indices must have shape (slots,)")
    if any(t.dtype not in (torch.int32, torch.int64) or not t.is_contiguous() for t in indices):
        raise ValueError("fragment indices must be contiguous int32/int64")
    if any(t.device != pooled.device for t in (*tables, *indices, first_weight, first_bias,
                                               second_weight, second_bias, norm_weight, norm_bias)):
        raise ValueError("all fragment_mlp tensors must share a CUDA device")
    act = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else pooled.dtype
    if act not in (torch.bfloat16, torch.float32):
        raise ValueError("fragment_mlp supports BF16 autocast and FP32")
    if act == torch.bfloat16:
        save = torch.is_grad_enabled() and any(t.requires_grad for t in
                                              (pooled, first_weight, first_bias, *tables,
                                               second_weight, second_bias))
        out, _, _ = _two_linear(pooled.to(act), first_weight[:, :3*d].to(act), first_bias.to(act),
                                 *tables, second_weight.to(act), second_bias.to(act), *indices, save, fuse_first)
    else:
        h = F.linear(pooled, first_weight[:, :3*d], first_bias)
        save = torch.is_grad_enabled() and any(t.requires_grad for t in (h, *tables))
        hidden, _ = _activation(h, *tables, *indices, save)
        out = F.linear(hidden, second_weight, second_bias)
    return F.layer_norm(out, (d,), norm_weight, norm_bias, eps)
