"""Model a scan's mixture of chemically distinct fragmentation processes.

Within each process, formation propensities of the two participating edges
factor. Across processes they need not. Sum over the mechanisms *after*
forming the pair. This keeps the exact inventory integral linear in bonds.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import cleavage, ion_hazard, path_kernels, path_reader, yield_reader
from casmi.inverse.path_primary import pool, read

ARMS = ("metadata", "bundle", "scan", "public")
CHANNELS = 8


def features(peaks: Tensor) -> Tensor:
    """A common state for each acquisition. Scan numbers enter only as keys."""
    x = ion_hazard.exposure_features(peaks)
    active = peaks[..., 2] > 0
    ids = peaks[..., 5]
    same = (ids[:, None, :] == ids[:, :, None]) & active[:, None, :]
    agg = same.float() / same.sum(-1, keepdim=True).clamp_min(1)
    observed = torch.bmm(agg, x)
    adducts = peaks[..., 6:7] == torch.arange(22, device=peaks.device)
    energies = peaks[..., 10:] / 50
    count = peaks[..., 8].clamp_min(1)
    valid = torch.arange(6, device=peaks.device) < peaks[..., 8:9]
    known = torch.where(valid, energies, 0)
    average = known.sum(-1) / count
    metadata = torch.stack(
        (
            peaks[..., 2] / 500,
            peaks[..., 7],
            peaks[..., 8] / 3,
            peaks[..., 9].log1p() / 2,
            average,
            known.square().sum(-1) / count,
            known.amax(-1),
            (known - average[..., None]).masked_fill(~valid, 0).abs().sum(-1) / count,
            average / (peaks[..., 2] / 500).clamp_min(0.25),
            (peaks[..., 8] > 0).float(),
        ),
        -1,
    )
    state = torch.cat((adducts.float(), metadata, observed), -1)
    return state.masked_fill(~active[..., None], 0)


def cache(peaks: Tensor, block=256) -> Tensor:
    result = torch.empty((*peaks.shape[:2], 48), dtype=torch.bfloat16, device=peaks.device)
    for i in range(0, len(peaks), block):
        result[i : i + block] = features(peaks[i : i + block])
    return result


def two_edge_integral(first: Tensor, ring: Tensor, b, k, rows: int) -> Tensor:
    """One central product for bridge pairs, both arcs for edges in one cycle."""
    add = path_kernels.pool
    take = path_kernels.gather
    chain_sum = add(b.candidate, first, rows)
    chain = first * (take(chain_sum, b.candidate) - first)
    group = path_reader.group_index(k.ring_candidate, k.group)
    arc_sum = add(group, ring, len(group))
    arc = ring * (take(arc_sum, group) - ring)
    return 0.5 * add(b.candidate, chain, rows) + add(k.ring_candidate, arc, rows)


def by_scan(rate: Tensor, mixture: Tensor, owner: Tensor, ion: Tensor) -> Tensor:
    """Each latent regime uses the same mixture within one acquisition."""
    key = owner * mixture.size(1) + ion
    selected = path_kernels.gather(mixture.flatten(0, 1), key)
    return (rate * selected).sum(-1)


def conditional(signal: Tensor, integral: Tensor, mix: Tensor, reliability: Tensor, scans: Tensor):
    """Exact normalizer for each acquisition at every candidate."""
    # A single rounded sum after marginalization, even under AMP.
    with torch.autocast(integral.device.type, enabled=False):
        normalizer = torch.bmm(integral.float(), mix.float().transpose(1, 2))
    mass = signal.reshape_as(normalizer)
    evidence = mass.log1p() - normalizer.log1p()
    return (evidence * reliability[:, None]).sum(-1) * scans.float().clamp_min(1).rsqrt()[:, None]


class Reader(yield_reader.Reader):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown acquisition hypothesis")
        super().__init__("repeat")
        self.arm = arm
        self.select = nn.Sequential(
            nn.Linear(32 if arm == "metadata" else 48, 32), nn.SiLU(), nn.Linear(32, CHANNELS)
        )
        self.primary_shift = nn.Linear(cleavage.HIDDEN, CHANNELS)
        self.secondary_shift = nn.Linear(path_reader.DIM, CHANNELS)
        for layer in self.primary_shift, self.secondary_shift:
            nn.init.zeros_(layer.bias)
            nn.init.zeros_(layer.weight)

    def mixture(self, peaks, context, *, erase=False):
        if context.shape != (*peaks.shape[:2], 48):
            raise ValueError("misaligned acquisition context")
        if erase:
            return peaks.new_full((*peaks.shape[:2], CHANNELS), 1 / CHANNELS)
        if self.arm == "metadata":
            context = context[..., :32]
        scores = self.select(context.to(peaks.dtype)).float()
        weights = scores.softmax(-1)
        if self.arm == "bundle":
            # Collapse scan variation while preserving the mean regime mix
            # over observed ions. A bundle with no marks contributes zero.
            live = (peaks[:, :, 2:3] > 0).float()
            average = (weights * live).sum(1, keepdim=True) / live.sum(1, keepdim=True).clamp_min(1)
            weights = average.expand_as(weights).contiguous()
        return weights

    def single(self, primary, state, mix):
        b, _, marks, _, width, n = primary
        rows = len(mix) * width
        original = 3 * (self.rate(state).float() / 3).tanh()
        shift = 2 * (self.primary_shift(state).float() / 2).tanh()
        rate = 0.004375 * torch.exp(original + shift)
        directed = rate.view(-1, 2, CHANNELS).sum(1)
        integral = path_kernels.pool(b.candidate, directed, rows, b.cut_live.float())
        side = 2 * b.edge + b.hit[:, 2].int()
        ion = b.hit[:, 0].int()
        address = b.candidate.index_select(0, b.edge)
        key = address * n + ion
        path = self.observation(marks) + path_kernels.gather(self.context(state), side)
        hit_rate = by_scan(path_kernels.gather(rate, side), mix, address // width, ion)
        scale = hit_rate * b.hit_live * 64

        def distribution(hidden):
            val = scale * (5 * (self.event(hidden).squeeze(1).float() / 5).tanh()).exp()
            return val, pool(key, val, rows * n)

        hidden = F.silu(path)
        mass, total = distribution(hidden)
        posterior = mass / (1 + read(total, key))
        sent = self.send(hidden).float() * posterior[:, None]
        collected = path_kernels.pool(side, sent, len(rate))
        same = path_kernels.gather(collected, side) - sent
        opposite = path_kernels.gather(collected, side ^ 1)
        feedback = self.receive(torch.cat((same, opposite), -1)).tanh()
        _, value = distribution(F.silu(path + feedback))
        return value, integral

    def edge_rate(self, hidden, active):
        base = path_reader.edge_rates(self.propensity(hidden), active)
        delta = self.secondary_shift(hidden).float().view(-1, 2, CHANNELS).mean(1)
        return base[:, None] * (1.5 * (delta / 1.5).tanh()).exp()

    def measure(self, primary, environment, second, mix):
        b, sides, _, _, width, n = primary
        state = self.states(sides, environment)
        total, area = self.single(primary, state, mix)
        k = second.batch
        u, v = self.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
        ring = F.silu(u + v.flip(1)).flatten(0, 1)
        chain = self.first_pair(state)
        beta = self.edge_rate(chain, b.cut_live)
        rho = self.edge_rate(ring, k.ring_live)
        area = area + two_edge_integral(beta, rho, b, k, len(area))
        ab = torch.cat((beta, rho))
        a, other = k.link.unbind(1)
        pair = path_kernels.gather(ab, a >> 1) * path_kernels.gather(ab, other >> 1)
        ion = k.hit[:, 0].int()
        formation = by_scan(pair, mix, k.candidate // width, ion)
        route = path_kernels.pair_sum(torch.cat((chain, ring)), k.link)
        product = self.product(second.inventory.flatten(1))
        mark = self.mark(second.marks)
        response = self.secondary(F.silu(route + product + mark)).squeeze(1).float()
        mass = formation * k.hit_live * 64 * (5 * (response / 5).tanh()).exp()
        total = total + pool(k.candidate * n + ion, mass, total.numel())
        return total, area.view(-1, width, CHANNELS)

    def forward(self, primary, peaks, environment, second, neighbors, context, *, erase=False):
        mix = self.mixture(peaks, context, erase=erase)
        signal, area = self.measure(primary, environment, second, mix)
        reliability = self.reliability(peaks, neighbors)
        return conditional(signal, area, mix, reliability, primary[3])
