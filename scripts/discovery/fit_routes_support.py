"""Read-only streaming diagnostics of probability mass before physical pruning."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _union(a, b):
    return a | b


@triton.jit
def _add(pointer, peak, size):
    # Keep double precision between tiles. Only the within-tile positive sum
    # is rounded to float, as in ordinary mixed-precision softmax.
    local = peak + tl.log(size).to(tl.float64)
    old = tl.load(pointer)
    center = tl.maximum(local, old)
    updated = center + tl.log(1.0 + tl.exp(tl.minimum(local, old) - center))
    tl.store(pointer, updated)


@triton.jit
def _observe(STATE, OWNER, FLAG, X, S0, S1, FS, N, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    owner = tl.load(OWNER + i)
    j = tl.arange(0, BLOCK)
    value = tl.load(X + i * S0 + j * S1, j < N, -float("inf"))
    bits = tl.load(FLAG + j * FS, j < N, 0).to(tl.int32)
    live = value > -float("inf")
    active = tl.reduce(tl.where(live, bits, 0), 0, _union)
    peak = tl.max(value, 0)
    if peak > -float("inf"):
        dest = STATE + owner * 7
        weight = tl.exp((value - peak).to(tl.float32))
        _add(dest, peak, tl.sum(weight, 0))
        for k in tl.static_range(6):
            if (active & (1 << k)) != 0:
                member = (bits & (1 << k)) != 0
                mass = tl.sum(tl.where(member, weight, 0.0), 0)
                offset = peak
                # A rare library can be >80 nats below the tile leader.
                # Preserve its finite log mass even at zero float probability.
                if mass < 1.0e-30:
                    masked = tl.where(member, value, -float("inf"))
                    offset = tl.max(masked, 0)
                    mass = tl.sum(tl.exp((masked - offset).to(tl.float32)), 0)
                _add(dest + k + 1, offset, mass)


def initial(n, device="cuda"):
    return torch.full((n, 7), -torch.inf, dtype=torch.float64, device=device)


def _check(state, owners, flags, energy):
    if (
        owners.unique().numel() != len(owners)
        or owners.min() < 0
        or owners.max() >= len(state)
        or (flags < 0).any()
        or (flags > 63).any()
        or (flags != flags.int()).any()
        or torch.isposinf(energy).any()
        or torch.isnan(energy).any()
    ):
        raise ValueError("invalid membership projection")
    i = torch.arange(min(len(owners), 32), device=owners.device)
    rows = owners[i].long()
    x = energy[i]
    masses = [x.logsumexp(1)]
    for k in range(6):
        masses.append(x.masked_fill((flags.int() & (1 << k)) == 0, -torch.inf).logsumexp(1))
    return rows, torch.logaddexp(state[rows], torch.stack(masses, 1))


def observe(state, owners, flags, energy, *, verify=False):
    """Consume one legal tile exactly once. Each row names a distinct owner."""
    if (
        energy.shape != (len(owners), len(flags))
        or flags.ndim != 1
        or owners.ndim != 1
        or not owners.is_contiguous()
        or energy.dtype != torch.float64
        or owners.dtype not in (torch.int32, torch.int64)
        or state.ndim != 2
        or state.shape[1] != 7
        or not state.is_contiguous()
        or state.dtype != torch.float64
        or not state.device == owners.device == flags.device == energy.device
    ):
        raise ValueError("misaligned membership stream")
    if not len(owners) or not len(flags):
        return
    if verify:
        rows, expected = _check(state, owners, flags, energy)
    _observe[(len(owners),)](
        state,
        owners,
        flags,
        energy,
        *energy.stride(),
        flags.stride(0),
        energy.shape[1],
        triton.next_power_of_2(energy.shape[1]),
        num_warps=8,
    )
    if verify:
        torch.testing.assert_close(state[rows], expected, atol=3.0e-6, rtol=1.0e-8)


def finish(state):
    """Log totals over all offers, then over each membership bit from low to high."""
    return state.float()
