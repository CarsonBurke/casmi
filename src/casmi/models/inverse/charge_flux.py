"""Differentiable product charge in linear work per physical graph.

One program owns an entire drawing. One oriented bond can represent each
non-root site, with the reverse of the first arc representing the root.
Average over *all* outgoing directions to remove any arbitrary choice of
representative. The subtree flow is valid on a complete cut set only.
Never use an individual ring-edge flow as a molecular descriptor.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from casmi.inverse import charge_tree
from casmi.inverse.trajectory_site_pack import _location

HEADS = 4


class Tape(NamedTuple):
    words: Tensor
    table: Tensor
    start: Tensor
    whole: Tensor
    incoming: Tensor
    cuts: int
    rings: int
    bad: Tensor


def tape(context, records, drawings, whole, graph, cuts, rings):
    """Attach the signed tree to the unmodified packed directional addresses."""
    ids = drawings.reshape(-1)
    if (
        records.ndim != 1
        or records.dtype != torch.int32
        or len(records) * 2 != len(context.words)
        or whole.shape != (len(ids), 24)
        or whole.dtype != torch.uint8
        or not whole.is_contiguous()
    ):
        raise ValueError("incompatible native tree")
    table = context.metadata.index_select(0, ids)
    sizes = table[:, 3:].t().contiguous()
    start = sizes.cumsum(1, dtype=torch.int32) - sizes
    bad = torch.zeros((), dtype=torch.int32, device=table.device)
    return Tape(records, table, start, whole, graph.incoming, cuts, rings, bad)


def reference(logits, tree, displaced=False):
    """Full-precision differentiable oracle for small packed fixtures."""
    output = logits.new_zeros((len(logits), HEADS * 2))
    for i, record in enumerate(tree.table.tolist()):
        n = int(tree.whole[i, 5])
        if n <= 1 or tree.whole[i, 0]:
            continue
        first, count, _, c, r, _ = record
        packed = tree.words[first : first + count].cpu().numpy().view("uint32")
        e, width, *_ = charge_tree.decode(packed, n)
        a, b, other = tree.start[:, i].tolist()
        edge = torch.as_tensor(e, dtype=torch.long, device=logits.device)
        edge = torch.where(
            edge < c * 2,
            edge + 2 * a,
            torch.where(
                edge < (c + r) * 2,
                edge + 2 * (b + tree.cuts - c),
                edge + 2 * (other + tree.cuts + tree.rings - c - r),
            ),
        )
        stars = torch.cat((edge[:, None], tree.incoming[:, edge].T ^ 1), dim=1)
        valid = stars >= 0
        x = (logits[stars.clamp_min(0)] * valid.unsqueeze(2)).sum(1) / valid.sum(1, keepdim=True)
        x = x - x.mean(0)
        scaled = 2.5 * x * (0.01 + x.square().mean(0)).rsqrt()
        p = (6 * (scaled / 6).tanh()).softmax(0)
        if displaced:
            p = torch.roll(p, -(n // 2), 0)
        local = ((1 + n * p) / 2).log()
        z = p - (1 / n)
        prefix = z.cumsum(0)
        last = torch.arange(n, device=logits.device) + torch.as_tensor(width, device=logits.device) - 1
        flux = prefix[last] - prefix + z
        output[edge[1:], :HEADS] = flux[1:]
        output[edge[1:] ^ 1, :HEADS] = -flux[1:]
        output[stars[valid], HEADS:] = local[:, None].expand(-1, stars.shape[1], -1)[valid]
    return output


@triton.jit
def _at(x, idx, B: tl.constexpr, D: tl.constexpr):
    return tl.gather(x, tl.broadcast_to(idx[:, None], (B, D)), 0)


@triton.jit
def _integrate(
    X,
    TABLE,
    START,
    WORDS,
    ADJ,
    DST,
    ERROR,
    GRAD,
    row,
    n,
    S,
    N,
    C,
    R,
    K: tl.constexpr,
    BACK: tl.constexpr,
    ROTATE: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
):
    j = tl.arange(0, B)
    lane = tl.arange(0, D)
    live = j < n
    start = tl.load(TABLE + row * 6)
    count = tl.load(TABLE + row * 6 + 1)
    cn = tl.load(TABLE + row * 6 + 3) * 2
    rn = tl.load(TABLE + row * 6 + 4) * 2
    left = tl.load(START + row) * 2
    right = (tl.load(START + row + S) + C) * 2
    extra = (tl.load(START + row + 2 * S) + C + R) * 2
    k = tl.maximum(j - 1, 0)
    raw = tl.load(WORDS + start + k, live & (k < count), 0)
    local = (raw & 1023) ^ (j == 0).to(tl.int32)
    arm = _location(local, cn, rn, left, right, extra)
    last = tl.where(j == 0, n - 1, j + ((raw >> 10) & 127) - 1)
    depth = tl.where(j == 0, 0, (raw >> 17) & 127)
    post = tl.where(j == 0, 0, raw >> 24)
    invalid = (raw < 0) | (k >= count) | (local >= 2 * count) | (arm >= N)
    invalid |= (last < j) | (last >= n) | (depth > j) | (post >= n)
    if tl.max((live & invalid).to(tl.int32), 0):
        tl.atomic_or(ERROR, 1, sem="relaxed")
    else:
        # Padded lanes use valid local gather indices, never addresses in another graph.
        active = live[:, None]
        child = (live & (j > 0))[:, None]
        total = tl.zeros((B, D), tl.float32)
        deg = tl.zeros((B,), tl.float32)
        if BACK:
            adjoint = tl.zeros((B, D), tl.float32)
        for z in tl.static_range(K + 1):
            if z == 0:
                column = arm
                take = live
            else:
                column = tl.load(ADJ + (z - 1) * N + arm, live, -1) ^ 1
                take = column >= 0
            total += tl.load(X + column[:, None] * D + lane[None, :], take[:, None], 0.0).to(tl.float32)
            deg += take.to(tl.float32)
            if BACK:
                src = GRAD + column[:, None] * (2 * D) + D + lane[None, :]
                adjoint += tl.load(src, take[:, None], 0.0).to(tl.float32)
        avg = total / tl.maximum(1.0, deg[:, None])
        mean = tl.sum(avg, 0) / n
        x = tl.where(active, avg - mean[None, :], 0.0)
        inv = tl.rsqrt(0.01 + tl.sum(x * x, 0) / n)
        scale = x * inv[None, :]
        tanh = 2.0 * tl.sigmoid(scale * (5.0 / 6.0)) - 1.0
        exp = tl.where(active, tl.exp(tanh * 6.0), 0.0)
        prob = exp / tl.sum(exp, 0)[None, :]
        if ROTATE:
            pick = tl.where(live, (j + n // 2) % n, 0)
            prob = tl.where(active, _at(prob, pick, B, D), 0.0)
        if BACK:
            # Each open interval contributes its outbound minus inbound adjoint.
            u = tl.load(GRAD + arm[:, None] * (2 * D) + lane[None, :], child, 0.0)
            v = tl.load(GRAD + (arm ^ 1)[:, None] * (2 * D) + lane[None, :], child, 0.0)
            delta = (u - v).to(tl.float32)
            finished = tl.cumsum(_at(delta, post, B, D), 0)
            mass = tl.cumsum(delta, 0) - _at(finished, j - depth, B, D)
            # Softmax removes the arbitrary constant in the atom gradient.
            gp = mass + adjoint * (n / (1.0 + n * prob))
            gs = prob * (gp - tl.sum(prob * gp, 0)[None, :])
            if ROTATE:
                undo = tl.where(live, (j + n - n // 2) % n, 0)
                gs = tl.where(active, _at(gs, undo, B, D), 0.0)
            dy = gs * (2.5 * (1.0 - tanh * tanh))
            effect = dy - (tl.sum(dy, 0) / n)[None, :] - scale * (tl.sum(dy * scale, 0) / n)[None, :]
            value = effect * inv[None, :] / tl.maximum(1.0, deg[:, None])
        else:
            centered = tl.where(active, prob - 1.0 / n, 0.0)
            prefix = tl.cumsum(centered, 0)
            flow = _at(prefix, tl.where(live, last, 0), B, D) - prefix + centered
            tl.store(DST + arm[:, None] * (2 * D) + lane[None, :], flow, child)
            tl.store(DST + (arm ^ 1)[:, None] * (2 * D) + lane[None, :], -flow, child)
            value = tl.log((1.0 + n * prob) * 0.5)
        # Each outgoing arm has exactly one owner site, so no atomics even
        # when the physical drawing appears several times in a batch.
        for z in tl.static_range(K + 1):
            if z == 0:
                column = arm
                take = live
            else:
                column = tl.load(ADJ + (z - 1) * N + arm, live, -1) ^ 1
                take = column >= 0
            if BACK:
                tl.store(DST + column[:, None] * D + lane[None, :], value, take[:, None])
            else:
                dest = DST + column[:, None] * (2 * D) + D + lane[None, :]
                tl.store(dest, value, take[:, None])


@triton.jit
def _site(
    X,
    TABLE,
    START,
    WORDS,
    WHOLE,
    ADJ,
    DST,
    ERROR,
    GRAD,
    S,
    N,
    C,
    R,
    K: tl.constexpr,
    BACK: tl.constexpr,
    ROTATE: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    n = tl.load(WHOLE + row * 24 + 5).to(tl.int32)
    off = tl.load(WHOLE + row * 24).to(tl.int32)
    if (n <= 1) | (n > 128) | (off != 0):
        a = tl.load(TABLE + row * 6 + 3)
        b = tl.load(TABLE + row * 6 + 4)
        if a + b:
            tl.atomic_or(ERROR, 1, sem="relaxed")
    else:
        if n <= 32:
            _integrate(
                X, TABLE, START, WORDS, ADJ, DST, ERROR, GRAD, row, n, S, N, C, R, K, BACK, ROTATE, 32, D
            )
        else:
            _integrate(
                X, TABLE, START, WORDS, ADJ, DST, ERROR, GRAD, row, n, S, N, C, R, K, BACK, ROTATE, 128, D
            )


def _cuda(logits, tree, displaced, grad=None):
    n = len(logits)
    if grad is None:
        out = logits.new_zeros((n, 2 * HEADS), dtype=torch.float32)
    else:
        out = torch.zeros_like(logits)
        grad = grad.contiguous()
    if n:
        with torch.cuda.device(logits.device):
            _site[(len(tree.table),)](
                logits,
                tree.table,
                tree.start,
                tree.words,
                tree.whole,
                tree.incoming,
                out,
                tree.bad,
                grad,
                len(tree.table),
                n,
                tree.cuts,
                tree.rings,
                len(tree.incoming),
                grad is not None,
                displaced,
                HEADS,
                num_warps=1,
            )
    return out


class _Flux(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, tree, displaced):
        ctx.save_for_backward(logits)
        ctx.tree, ctx.displaced = tree, displaced
        return _cuda(logits, tree, displaced)

    @staticmethod
    def backward(ctx, grad):
        (logits,) = ctx.saved_tensors
        return _cuda(logits, ctx.tree, ctx.displaced, grad), None, None


def integrate(logits, tree, *, displaced=False):
    if (
        logits.shape != (tree.incoming.size(1), HEADS)
        or logits.ndim != 2
        or not isinstance(displaced, bool)
        or not all(x.device == logits.device and x.is_contiguous() for x in tree if isinstance(x, Tensor))
    ):
        raise ValueError("invalid native integration input")
    if not logits.is_cuda:
        return reference(logits, tree, displaced)
    return _Flux.apply(logits.contiguous(), tree, displaced)
