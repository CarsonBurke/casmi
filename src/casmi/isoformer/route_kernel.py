"""Independent retained-peak contractions over the sorted native edge table."""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _formula_lookup(key, row, lo, hi, valid):
    left = tl.full(row.shape, lo, tl.int64)
    right = tl.full(row.shape, hi, tl.int64)
    while tl.sum((valid & (left < right)).to(tl.int32), 0) > 0:
        mid = (left + right) // 2
        advance = valid & (left < right)
        formula = tl.load(key + mid, advance, other=0)
        lower = formula < row
        left = tl.where(advance & lower, mid + 1, left)
        right = tl.where(advance & ~lower, mid, right)
    found = tl.load(key + left, valid & (left < hi), other=-1)
    return left, valid & (left < hi) & (found == row)


@triton.jit
def _route_span(
    L, R, ROW, START, END, KEY, FRACTION, VALUE, OUT,
    N_EVENT: tl.constexpr, EVENT_BLOCK: tl.constexpr, EDGE_BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    peak = tl.program_id(0)
    left = tl.load(L + peak)
    right = tl.load(R + peak)
    lo = tl.load(START + peak)
    hi = tl.load(END + peak)
    local = tl.arange(0, EDGE_BLOCK)
    event = tl.arange(0, EVENT_BLOCK)
    if BACKWARD:
        upstream = tl.load(VALUE + peak * N_EVENT + event, event < N_EVENT, other=0.0)
    else:
        total = tl.full((EDGE_BLOCK, EVENT_BLOCK), 0.0, tl.float32)
    for offset in range(left, right, EDGE_BLOCK):
        edge = offset + local
        formula = tl.load(ROW + edge, edge < right, other=-1)
        location, matched = _formula_lookup(KEY, formula, lo, hi, edge < right)
        fraction = tl.load(FRACTION + location[:, None] * N_EVENT + event[None, :],
                           matched[:, None] & (event[None, :] < N_EVENT), other=0.0)
        if BACKWARD:
            grad = tl.sum(fraction * upstream[None, :], 1)
            # CPU staging guarantees disjoint peak spans.
            tl.store(OUT + edge, grad, edge < right)
        else:
            pi = tl.load(VALUE + edge, edge < right, other=0.0)
            total += pi[:, None] * fraction
    if not BACKWARD:
        tl.store(OUT + peak * N_EVENT + event, tl.sum(total, 0), event < N_EVENT)


@triton_op("casmi::route_span_vjp", mutates_args={})
def _route_span_vjp(
    left: torch.Tensor, right: torch.Tensor, row: torch.Tensor, start: torch.Tensor, end: torch.Tensor,
    formula: torch.Tensor, fraction: torch.Tensor, grad: torch.Tensor, n_edge: int,
) -> torch.Tensor:
    out = grad.new_zeros((n_edge,))
    width = fraction.shape[1]
    wrap_triton(_route_span)[(left.numel(),)](
        left, right, row.contiguous(), start, end, formula, fraction, grad.contiguous(), out,
        width, triton.next_power_of_2(width), 16, True, num_warps=2, enable_fp_fusion=False,
    )
    return out


@triton_op("casmi::route_span", mutates_args={})
def _route_span_sum(
    left: torch.Tensor, right: torch.Tensor, row: torch.Tensor, start: torch.Tensor, end: torch.Tensor,
    formula: torch.Tensor, fraction: torch.Tensor, pi: torch.Tensor,
) -> torch.Tensor:
    width = fraction.shape[1]
    out = pi.new_empty((left.numel(), width))
    wrap_triton(_route_span)[(left.numel(),)](
        left, right, row.contiguous(), start, end, formula, fraction, pi.contiguous(), out,
        width, triton.next_power_of_2(width), 16, False, num_warps=2, enable_fp_fusion=False,
    )
    return out


def _save_geometry(ctx, inputs, output):
    *geometry, pi = inputs
    ctx.save_for_backward(*geometry)
    ctx.n_edge = pi.numel()


def _route_span_backward(ctx, grad: torch.Tensor):
    return (None,) * 7 + (_route_span_vjp(*ctx.saved_tensors, grad, ctx.n_edge),)


_route_span_sum.register_autograd(_route_span_backward, setup_context=_save_geometry)


def contract_routes(dead, table_row, pi, peak, start, end, formula, fraction):
    """Find each staged peak's exact emitted range without downloading its count."""
    left = torch.searchsorted(dead, peak)
    right = torch.searchsorted(dead, peak, right=True)
    return _route_span_sum(left, right, table_row, start, end, formula, fraction, pi)
