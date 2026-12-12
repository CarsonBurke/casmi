"""Transfer-aware mass rows and matrix updates for an indexable spectral inverse."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor, nn

from casmi.optim import POLAR_EXPRESS


def reliability(x, batch: int, *, horizon: int = 10) -> np.ndarray:
    """Scale learned amplitudes by the effective number of distinct supporting owners.

    CSR rows use each non-padding coordinate once. A token whose weight is carried
    entirely by one owner has k=1 even if it occurs almost everywhere.
    """
    if batch < 1 or horizon < 1 or not len(x):
        raise ValueError("empty ownership or invalid schedule")
    second = np.zeros(x.width, dtype=np.float64)
    fourth = np.zeros_like(second)
    for start in range(0, len(x.indices), 1 << 20):
        where = slice(start, start + (1 << 20))
        key = x.indices[where]
        sq = np.square(x.values[where], dtype=np.float64)
        second += np.bincount(key, weights=sq, minlength=x.width)
        fourth += np.bincount(key, weights=sq**2, minlength=x.width)
    # k/(k+c) = second²/(second²+c*fourth) avoids two small denominators.
    live = fourth > 0
    second **= 2
    return np.sqrt(
        np.divide(
            second, second + (len(x) / (batch * horizon)) * fourth, out=np.zeros_like(second), where=live
        )
    ).astype(np.float32)


@dataclass
class Support:
    cells: Tensor
    remap: Tensor
    amplitude: Tensor
    width: int

    @classmethod
    def from_weights(cls, confidence, device, *, alignment=128):
        if confidence.ndim != 1 or alignment < 1 or not np.all((confidence >= 0) & (confidence <= 1)):
            raise ValueError("invalid cell amplitudes")
        observed = np.flatnonzero(confidence > 0)
        if not len(observed):
            raise ValueError("empty observation bank")
        size = math.ceil(len(observed) / alignment) * alignment
        # The last index is a distinct padding column, beyond all real weights.
        remap = np.full(len(confidence) + 1, size, np.int32)
        remap[observed] = np.arange(len(observed))
        return cls(
            torch.tensor(observed, device=device),
            torch.tensor(remap, device=device),
            torch.tensor(np.append(confidence, np.float32(0)), device=device, dtype=torch.float32),
            size,
        )

    def compress(self, full: Tensor) -> Tensor:
        out = full.new_zeros((self.width, full.shape[1]))
        out[: len(self.cells)].copy_(full.index_select(0, self.cells))
        return out

    def observations(self, indices: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
        return self.remap[indices], (weights * self.amplitude[indices]).to(weights.dtype)

    def restore(self, compact: Tensor) -> Tensor:
        """Absorb confidence into the public mass projection. All other maps are untouched."""
        out = compact.new_zeros((len(self.remap) - 1, compact.shape[1]))
        out.index_copy_(0, self.cells, compact[: len(self.cells)] * self.amplitude[self.cells, None])
        return out

    def attach(self, net: nn.Module):
        net.mass = nn.Parameter(self.compress(net.mass.detach()))

        def restore(module, state, prefix, metadata):
            key = prefix + "mass"
            state[key] = self.restore(state[key])

        net.register_state_dict_post_hook(restore)


def polar(x):
    """One polar factor per matrix. Batches use the shorter axis for the Gram."""
    tall = x.size(-2) > x.size(-1)
    x = x.mT if tall else x
    length = torch.linalg.vector_norm(
        x, dim=(-2, -1), keepdim=True, dtype=torch.promote_types(x.dtype, torch.float32)
    )
    x = x / (length * 1.02 + 1e-6).to(x.dtype)
    for a, b, c in POLAR_EXPRESS:
        gram = x @ x.mT
        step = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, step, x, beta=a)
    return x.mT if tall else x


@triton.jit
def _velocity(grad, fast, slow, update, size, slow_rate: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    mask = idx < size
    g = tl.load(grad + idx, mask, 0.0)
    f = tl.load(fast + idx, mask, 0.0)
    s = tl.load(slow + idx, mask, 0.0)
    f += 0.15 * (g - f)
    s += slow_rate * (g - s)
    tl.store(fast + idx, f, mask)
    tl.store(slow + idx, s, mask)
    tl.store(update + idx, 0.1 * g + 0.45 * (f + s), mask)


@triton.jit
def _apply(weight, update, rate, size, scale: tl.constexpr, decay: tl.constexpr, block: tl.constexpr):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    mask = idx < size
    lr = tl.load(rate)
    x = tl.load(weight + idx, mask, 0.0)
    direction = tl.load(update + idx, mask, 0.0).to(tl.float32)
    tl.store(weight + idx, x - lr * (scale * direction + decay * x), mask)


class Bank:
    """Keep gradients and weights stacked in place for serial CUDA graph replay."""

    def __init__(self, parameters, steps_per_pass):
        p = torch.stack([t.detach() for t in parameters])
        self.weight = p
        self.grad = torch.zeros_like(p)
        self.fast = torch.zeros_like(p)
        self.slow = torch.zeros_like(p)
        self.slow_rate = 1.0 / steps_per_pass
        self.scale = 0.2 * math.sqrt(max(p.shape[-2:]))
        self.params = tuple(parameters)
        for t, w, g in zip(parameters, p.unbind(), self.grad.unbind(), strict=True):
            t.data = w
            t.grad = g

    def step(self, rate, decay):
        if any(
            t.grad is None or t.grad.data_ptr() != g.data_ptr()
            for t, g in zip(self.params, self.grad.unbind(), strict=True)
        ):
            raise RuntimeError("hidden gradient no longer belongs to its bank")
        if self.grad.is_cuda:
            n = self.grad.numel()
            grid = (triton.cdiv(n, 1024),)
            direction = torch.empty_like(self.grad, dtype=torch.bfloat16)
            _velocity[grid](self.grad, self.fast, self.slow, direction, n, self.slow_rate, 1024)
            v = polar(direction).contiguous()
            _apply[grid](self.weight, v, rate, n, self.scale, decay, 1024)
        else:
            # Independent CPU fixture, never a training or issuance path.
            self.fast.lerp_(self.grad, 0.15)
            self.slow.lerp_(self.grad, self.slow_rate)
            direction = 0.1 * self.grad + 0.45 * (self.fast + self.slow)
            v = polar(direction)
            self.weight.sub_(rate * (self.scale * v + decay * self.weight))


class MatrixStep:
    """The sparse IO and explicit fingerprint axes retain the original AdamW policy."""

    def __init__(self, net, rate, steps_per_pass, *, decay=0.025):
        hidden, ordinary = {}, []
        for name, p in net.named_parameters():
            if p.ndim == 2 and (".block." in name or name == "query.weight"):
                hidden.setdefault(p.shape, []).append(p)
            else:
                ordinary.append(p)
        if sum(map(len, hidden.values())) != 7 or steps_per_pass <= 1:
            raise ValueError("expected three residual blocks and a learned comparison")
        self.banks = tuple(Bank(ps, steps_per_pass) for ps in hidden.values())
        self.rate = rate
        self.decay = decay
        self.adam = torch.optim.AdamW(ordinary, lr=rate, weight_decay=decay, fused=True, capturable=True)
        self.state = self.adam.state

    def zero_grad(self, *, set_to_none):
        self.adam.zero_grad(set_to_none=set_to_none)
        torch._foreach_zero_([b.grad for b in self.banks])

    @torch.no_grad()
    def step(self):
        self.adam.step()
        for bank in self.banks:
            bank.step(self.rate, self.decay)
