"""Conditional path evidence over the graph of measured charged assignments.

A peak's unit measurement budget is divided among its assignments and a
unit background. A daughter can have an invisible precursor (unit weight)
or any compatible earlier assignment (its current posterior weight).
The update is a mixture of these conditional likelihood ratios. All visible
routes with ratio one therefore leave the independent likelihood unchanged.

Two rounds expose each daughter to possible grandparents. Each round
updates the original independent mass, so it never prices the same link
twice in a path. Different daughters can share the same charged precursor.
This is conditional evidence in a discriminatively trained reader, not an
exact generative partition over entire fragmentation trees.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from casmi.inverse import (
    cleavage,
    cooperative_cleavage,
    path_kernels,
    path_reader,
    withheld_ion,
)
from casmi.inverse.fragment_lineage_pack import Links
from casmi.inverse.path_primary import pool, read

ARMS = ("lineage",)
CONTROLS = ("one_step", "exchangeable", "erased")
WIDTH = 16


def posterior(key: Tensor, mass: Tensor, total: Tensor, count=None):
    """Allocation per physical measurement, including all independent alternatives."""
    if count is None:
        return mass / (1 + read(total, key))
    # Fixed-weight intervention. Preserve aggregate foreground and background
    # odds, but spread foreground uniformly across all alternative assignments.
    return read(total / ((1 + total) * count.clamp_min(1)), key)


def route_ratio(links: Links, change: Tensor, sender: Tensor):
    """Marginalize one unknown predecessor for each daughter, including hidden."""
    prior = read(sender, links.parent) * links.active
    normalizer = 1 + pool(links.child, prior, len(sender))
    return 1 + pool(links.child, prior * change, len(sender)) / normalizer


def propagate(key, mass, total, links, change, count=None):
    """One and two-step evidence, before any scan weighting or price offsets."""
    q = posterior(key, mass, total, count)
    revised = mass * route_ratio(links, change, q)
    first = pool(key, revised, len(total))
    updated = posterior(key, revised, first, count)
    final = mass * route_ratio(links, change, updated)
    return first, pool(key, final, len(total))


class Reader(cooperative_cleavage.Reader):
    """Read joint endpoint chemistry, an exact neutral loss and two ion assignments."""

    first_events = withheld_ion.Reader.first_events
    second_events = withheld_ion.Reader.second_events

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown lineage model")
        super().__init__("geometry")
        self.direct = nn.Linear(cleavage.HIDDEN, WIDTH * 2)
        self.central = nn.Linear(path_reader.DIM, WIDTH * 2)
        self.reaction = nn.Linear(32, WIDTH, bias=False)
        self.new_bond = nn.Linear(cleavage.HIDDEN, WIDTH, bias=False)
        self.effect = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.effect.weight)
        nn.init.zeros_(self.effect.bias)

    def evidence(self, signals, state, flow):
        parent, child = signals.chunk(2, -1)
        links = flow.links
        source = path_kernels.gather(parent.contiguous(), links.parent)
        target = path_kernels.gather(child.contiguous(), links.child)
        loss = self.reaction(flow.marks)
        chemistry = path_kernels.gather(self.new_bond(state), flow.bond)
        raw = self.effect(F.silu((source + target) + (loss + chemistry)))
        # 1 + ELU is positive with value and derivative one at zero.
        return F.elu(raw.flatten().float())

    def forward(
        self,
        primary,
        peaks,
        environment,
        second,
        neighbors,
        context,
        marks,
        exposure,
        count,
        graph,
        flow,
        *,
        controls=False,
    ):
        primary, second = self.transform(primary, second, graph, "aligned")
        gain, _ = self.infer(primary, environment, marks, exposure, count)
        b, sides, measured, scans, width, n = primary
        state = self.states(sides, environment)
        f, integral, _, first = self.first_events(b, state, width, peaks, measured)
        s, chain, arc, _ = self.second_events(b, first, second, n, len(integral))
        key = torch.cat((f.key, s.key))
        mass = torch.cat((f.mass(), s.mass()))
        total = pool(key, mass, len(integral) * n)
        signals = torch.cat((self.direct(f.state), self.central(s.state)))
        change = self.evidence(signals, state, flow)
        short, revised = propagate(key, mass, total, flow.links, change)
        area = (integral + chain + arc).view(-1, width)
        quality = self.encode(context.to(peaks.dtype))

        def score(value):
            return self.marginal((value, area), scans, peaks, (neighbors, quality)) + gain

        result = score(revised)
        if not controls:
            return result
        # Version of the chain where assignments are unidentified within
        # each measured peak. Keep every original link, lost neutral, new
        # bond, peak mass, total foreground and instrumental observation.
        live = torch.cat((b.hit_live, second.batch.hit_live)).float()
        size = pool(key, live, len(total))
        shared = path_kernels.pool(key, signals, len(total), live) / size.clamp_min(1)[:, None]
        avg = path_kernels.gather(shared.to(signals.dtype), key)
        pooled = self.evidence(avg, state, flow)
        _, shuffled = propagate(key, mass, total, flow.links, pooled, size)
        return result, score(short), score(shuffled), score(total)
