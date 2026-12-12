"""Apply the vector-pair kernel to the full directed assignment reader."""

from __future__ import annotations

import torch.nn.functional as F

from casmi.inverse import path_fast, path_kernels
from casmi.inverse.path_ops import gather


class Reader(path_fast.Reader):
    def secondary_events(self, total, k, link, rates, hidden, second, n):
        a, bond = link.unbind(1)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        route = path_kernels.pair_sum(hidden, link)
        signal = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        amplitude = gather(rates, a >> 1) * gather(rates, bond >> 1) * k.hit_live * 64
        mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
        key = k.candidate * n + k.hit[:, 0].int()
        return total.index_add(0, key, mass)
