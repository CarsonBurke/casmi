"""Fused conditional-density evaluation and adjoints for learned calibration."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from casmi.inverse import path_primary, residual_density
from casmi.inverse import precision_density as oracle
from casmi.inverse.residual_density_cuda import _interval


@triton.jit
def _support(HIT, LIVE, EDGE, CAND, OUT, N, FIRST: tl.constexpr, SURVIVING: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    live = tl.load(LIVE + x, x < N, 0).to(tl.int1)
    event = tl.load(HIT + x, live, 0)
    edge = tl.load(EDGE + x, live, 0) if FIRST else x
    candidate = tl.load(CAND + edge, live, 0)
    d = (event >> 32).to(tl.int16).to(tl.int32)
    lost = (event >> 48).to(tl.int16).to(tl.int32)
    a = (d != 32767) & (d != -32768)
    b = (lost != 32767) & (lost != -32768)
    keep = (a | b) if SURVIVING else (a & b)
    point = candidate * 96 + (event & 255).to(tl.int32)
    code = (point.to(tl.int64) << 32) | ((event >> 32) & 0xFFFFFFFF)
    tl.store(OUT + x, tl.where(live & keep, code, -1), x < N)


@torch.no_grad()
def support(one, two, peaks, width, *, surviving=False):
    if not peaks.is_cuda:
        return oracle.support(one, two, peaks, width, surviving=surviving)
    rows = residual_density._dimensions(one, two, peaks, width)
    codes = torch.empty(len(one.hit) + len(two.hit), device=peaks.device, dtype=torch.int64)
    with torch.cuda.device(peaks.device):
        offset = 0
        for batch in (one, two):
            n = len(batch.hit)
            if n:
                _support[(triton.cdiv(n, 256),)](
                    batch.hit.view(torch.int64),
                    batch.hit_live,
                    one.edge,
                    batch.candidate,
                    codes[offset:],
                    n,
                    batch is one,
                    surviving,
                    256,
                )
            offset += n
    return oracle.Support(codes, rows, width)


@triton.jit
def _kernel(d, e, r, center, q, GRAD: tl.constexpr):
    # q = twice variance. Split at the first interval's upper endpoint.
    left = tl.minimum(e, 0.0) - center
    right = tl.maximum(e, 0.0) - center
    a, b = left - r, left + r
    c, f = tl.maximum(b, right - r), right + r
    z = _interval(a, b, q) + _interval(c, f, q)
    span = 2 * r + tl.minimum(2 * r, tl.abs(e))
    y = d - center
    w = tl.rsqrt(y * y + q)
    density = (span * q) * (w * w * w) / z
    if GRAD:
        # Primitive x/sqrt(x²+q). Its endpoint derivatives are
        # q/(x²+q)^(3/2) and -q*x/(x²+q)^(3/2) under d/dx and d/dlog(scale).
        u = tl.rsqrt(a * a + q)
        v = tl.rsqrt(b * b + q)
        h = tl.rsqrt(c * c + q)
        k = tl.rsqrt(f * f + q)
        aa = q * u * u * u
        bb = q * v * v * v
        cc = q * h * h * h
        ff = q * k * k * k
        dcenter = density * (3 * y * w * w - ((aa - bb) + (cc - ff)) / z)
        dscale = density * (2 - 3 * q * w * w - ((a * aa - b * bb) + (c * cc - f * ff)) / z)
        return density - 1.0, dcenter, dscale
    else:
        return density - 1.0, 0.0, 0.0


@triton.jit
def _forward(SIG, ROW, PEAKS, SOURCE, OUT, J, N, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    code = tl.load(SIG + x, x < N, -1)
    active = code >= 0
    row = tl.load(ROW + x, active, 0)
    direct = code.to(tl.int16).to(tl.int32)
    loss = (code >> 16).to(tl.int16).to(tl.int32)
    a = (direct != -32768) & (direct != 32767)
    b = (loss != -32768) & (loss != 32767)
    d = tl.where(a, direct, -loss).to(tl.float32)
    e = tl.where(a & b, direct + loss, 0).to(tl.float32)
    m = tl.load(PEAKS + row * 16, active, 0.0)
    p = tl.load(PEAKS + row * 16 + 2, active, 0.0)
    u = tl.load(SOURCE + row * 8 + 4, active, 0.0)
    v = tl.load(SOURCE + row * 8 + 5, active, 0.0)
    scale = tl.exp(2 * tl.load(SOURCE + row * 8 + 6, active, 0.0))
    tau = tl.maximum(2000.0, 5 * p)
    broad = (20000.0 + 0.5 * m * m) * scale
    narrow = (800.0 + 0.08 * m * m) * scale
    frac = m / tl.maximum(p, 1.0)
    centers = (u, u, u + frac * (e - v), u + e - v)
    variances = (broad, narrow, narrow + 1650.0 * scale, broad)
    relevant = (a, a, a & b, b)
    total = tl.full((B,), 0, tl.float32)
    du = tl.full((B,), 0, tl.float32)
    dv = tl.full((B,), 0, tl.float32)
    ds = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(4):
        value, dc, dw = _kernel(d, e, tau, centers[j], variances[j], J is not None)
        prob = tl.load(SOURCE + 8 * row + j, active & relevant[j], 0.0)
        total += prob * value
        if J is not None:
            tl.store(J + 8 * x + j, tl.where(relevant[j], value, 0.0), active)
            dmu = prob * dc
            du += dmu
            ds += prob * dw
            if j == 2:
                dv -= frac * dmu
            if j == 3:
                dv -= dmu
    tl.store(OUT + x, total, x < N)
    if J is not None:
        tl.store(J + 8 * x + 4, du, active)
        tl.store(J + 8 * x + 5, dv, active)
        tl.store(J + 8 * x + 6, ds, active)


@triton.jit
def _backward(SIG, ROW, J, DY, OUT, N, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    valid = tl.load(SIG + x, x < N, -1) >= 0
    grad = tl.load(DY + x, valid, 0.0)
    active = grad != 0
    row = tl.load(ROW + x, active, 0)
    for j in tl.static_range(7):
        term = tl.load(J + x * 8 + j, active, 0.0)
        tl.atomic_add(OUT + 8 * row + j, grad * term, mask=active, sem="relaxed")


class _Response(torch.autograd.Function):
    @staticmethod
    def forward(ctx, params, peaks, code, point):
        n = len(code)
        result = params.new_empty(n)
        jacobian = params.new_empty((n, 8)) if ctx.needs_input_grad[0] else None
        _forward[(triton.cdiv(n, 256),)](code, point, peaks, params, result, jacobian, n, 256)
        ctx.save_for_backward(code, point, jacobian)
        ctx.shape = params.shape
        return result

    @staticmethod
    def backward(ctx, dy):
        code, point, jacobian = ctx.saved_tensors
        g = dy.new_zeros(ctx.shape)
        with torch.cuda.device(g.device):
            _backward[(triton.cdiv(len(dy), 256),)](code, point, jacobian, dy.contiguous(), g, len(dy), 256)
        return g, None, None, None


def relative(s, peaks, params, *, chemistry=True):
    if (
        not peaks.is_cuda
        or not len(s.signature)
        or params.dtype != torch.float32
        or (params.requires_grad and torch.are_deterministic_algorithms_enabled())
    ):
        return oracle.relative(s, peaks, params, chemistry=chemistry)
    key, point = oracle.coordinates(s, peaks, params)
    with torch.cuda.device(peaks.device):
        centered = _Response.apply(params.contiguous(), peaks, s.signature, point)
        if not chemistry:
            return 1 + centered
        first = residual_density.leaders(s.signature).float()
        count = path_primary.pool(key, first, s.rows)
        total = path_primary.pool(key, centered * first, s.rows)
        mean = path_primary.read(total / count.clamp_min(1), key)
        nuisance = path_primary.read(params[:, 7], point)
        ratio = (1 + centered) / (1 + nuisance * mean)
        return torch.where(s.signature >= 0, ratio, 1.0)
