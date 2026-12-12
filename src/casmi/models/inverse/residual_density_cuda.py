"""FP32 window likelihoods and pooled derivatives on the signed path stream."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from casmi.inverse import residual_density as oracle


@triton.jit
def _interval(x, y, q):
    """Twice the t2 probability. Rationalization preserves same-tail intervals."""
    u = tl.rsqrt(x * x + q)
    v = tl.rsqrt(y * y + q)
    a, b = x * u, y * v
    same = x * y > 0
    # (b-a)(b+a)=q*(y*y-x*x)*u*u*v*v, preserving the exact interval length.
    diff = q * ((y - x) * (y + x)) * (u * v) * (u * v)
    return tl.where(same, diff / tl.where(same, b + a, 1.0), b - a)


@triton.jit
def _component(d, e, r, center, q):
    # q = 2 * scale**2. Split the union at the first interval's right edge.
    a = tl.minimum(e, 0.0) - center
    b = tl.maximum(e, 0.0) - center
    z = _interval(a - r, a + r, q) + _interval(tl.maximum(a + r, b - r), b + r, q)
    span = (2.0 * r) + tl.minimum(tl.abs(e), 2.0 * r)
    residual = d - center
    w = tl.rsqrt(residual * residual + q)
    return (span * q) * (w * w * w) / z - 1.0


@triton.jit
def _basis(
    HIT,
    LIVE,
    EDGE,
    CAND,
    PEAKS,
    OUT,
    KEY,
    CLASS,
    N,
    WIDTH: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tl.load(LIVE + x, x < N, 0).to(tl.int1)
    event = tl.load(HIT + x, live, 0)
    edge = tl.load(EDGE + x, live, 0) if FIRST else x
    candidate = tl.load(CAND + edge, live, 0)
    peak = (event & 255).to(tl.int32)
    direct = (event >> 32).to(tl.int16).to(tl.int32)
    lost = (event >> 48).to(tl.int16).to(tl.int32)
    known = live & (direct != 32767) & (direct != -32768) & (lost != 32767) & (lost != -32768)
    idx = (candidate // WIDTH * 96 + peak) * 16
    m = tl.load(PEAKS + idx, known, 0.0)
    p = tl.load(PEAKS + idx + 2, known, 0.0)
    d = direct.to(tl.float32)
    e = d + lost
    r = tl.maximum(2000.0, 5.0 * p)
    broad = 20000.0 + 0.5 * m * m
    narrow = 800.0 + 0.08 * m * m
    drift = e * (m / tl.maximum(1.0, p))
    values = (
        _component(d, e, r, 0.0, broad),
        _component(d, e, r, 0.0, narrow),
        _component(d, e, r, drift, narrow + 1650.0),
        _component(d, e, r, e, broad),
    )
    slot = candidate * 96 + peak
    word = (slot.to(tl.int64) << 32) | ((event >> 32) & 0xFFFFFFFF)
    tl.store(KEY + x, tl.where(known, slot, -1), x < N)
    tl.store(CLASS + x, tl.where(known, word, -1), x < N)
    for j in tl.static_range(4):
        tl.store(OUT + x * 4 + j, tl.where(known, values[j], 0.0), x < N)


@torch.no_grad()
def support(one, two, peaks, width):
    if not peaks.is_cuda:
        return oracle.reference(one, two, peaks, width)
    rows = oracle._dimensions(one, two, peaks, width)
    n = len(one.hit) + len(two.hit)
    site = torch.empty(n, dtype=torch.int32, device=peaks.device)
    classes = torch.empty(n, dtype=torch.int64, device=peaks.device)
    features = peaks.new_empty((n, 4))
    start = 0
    with torch.cuda.device(peaks.device):
        for batch in (one, two):
            if len(batch.hit):
                _basis[(triton.cdiv(len(batch.hit), 256),)](
                    batch.hit.view(torch.int64),
                    batch.hit_live,
                    one.edge,
                    batch.candidate,
                    peaks,
                    features[start:],
                    site[start:],
                    classes[start:],
                    len(batch.hit),
                    width,
                    batch is one,
                    256,
                )
            start += len(batch.hit)
    return oracle.Support(site, classes, features, rows, width)


@triton.jit
def _reduce(LEAD, KEY, X, OUT, N, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    keep = tl.load(LEAD + x, x < N, 0).to(tl.int1)
    site = tl.load(KEY + x, keep, 0)
    tl.atomic_add(OUT + 5 * site + 4, 1.0, mask=keep, sem="relaxed")
    for j in tl.static_range(4):
        v = tl.load(X + 4 * x + j, keep, 0.0)
        tl.atomic_add(OUT + 5 * site + j, v, mask=keep, sem="relaxed")


@triton.jit
def _project(KEY, X, PROB, NULL, OUT, DY, DP, N, WIDTH: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    source = tl.load(KEY + x, x < N, -1)
    live = source >= 0
    slot = tl.where(live, source, 0)
    row = slot // (WIDTH * 96) * 96 + slot % 96
    num = tl.full((B,), 1.0, tl.float32)
    den = tl.full((B,), 1.0, tl.float32)
    if NULL is not None:
        count = tl.load(NULL + slot * 5 + 4, live, 1.0)
    values = ()
    mean = ()
    for j in tl.static_range(4):
        obs = tl.load(X + x * 4 + j, live, 0.0)
        values += (obs,)
        num += tl.load(PROB + row * 8 + j, live, 0.0) * obs
        if NULL is not None:
            avg = tl.load(NULL + slot * 5 + j, live, 0.0) / count
            mean += (avg,)
            den += tl.load(PROB + row * 8 + j + 4, live, 0.0) * avg
    weight = num / den
    if DY is None:
        tl.store(OUT + x, weight, x < N)
    else:
        grad = tl.load(DY + x, live, 0.0) / den
        for j in tl.static_range(4):
            tl.atomic_add(DP + 8 * row + j, grad * values[j], mask=live, sem="relaxed")
            if NULL is not None:
                tl.atomic_add(DP + 8 * row + j + 4, -grad * weight * mean[j], mask=live, sem="relaxed")


class _Relative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coefficients, s, null):
        y = coefficients.new_empty(len(s.site))
        _project[(triton.cdiv(len(s.site), 256),)](
            s.site, s.features, coefficients, null, y, None, None, len(y), s.width, 256
        )
        ctx.save_for_backward(s.site, s.features, coefficients, null)
        ctx.width = s.width
        return y

    @staticmethod
    def backward(ctx, grad):
        site, features, coefficients, null = ctx.saved_tensors
        g = torch.zeros_like(coefficients)
        with torch.cuda.device(grad.device):
            _project[(triton.cdiv(len(site), 256),)](
                site, features, coefficients, null, None, grad.contiguous(), g, len(site), ctx.width, 256
            )
        return g, None, None


def relative(s, coefficients, chemistry):
    if (
        coefficients.shape != (s.rows // s.width, 8)
        or coefficients.dtype != torch.float32
        or coefficients.device != s.site.device
    ):
        raise ValueError("expected FP32 per-peak density mixture")
    if not coefficients.is_cuda or not len(s.site) or torch.are_deterministic_algorithms_enabled():
        return oracle.relative_reference(s, coefficients, chemistry)
    with torch.cuda.device(coefficients.device):
        null = None
        if chemistry:
            head = oracle.leaders(s.signature)
            null = coefficients.new_zeros((s.rows, 5))
            _reduce[(triton.cdiv(len(s.site), 256),)](head, s.site, s.features, null, len(s.site), 256)
        return _Relative.apply(coefficients.contiguous(), s, null)
