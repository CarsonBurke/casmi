"""A normalized cut-reachable route with a full-lattice escape distribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from casmi.chem import ELEMENT_INDEX
from casmi.specworld.physics_lattice import LatticePhysics

H, OXYGEN = (ELEMENT_INDEX[element] for element in ("H", "O"))


def digits(counts, upper):
    """Use the geometry's certified precursor count box as a collision-free index."""
    strides = np.r_[1, np.cumprod(upper[:-1].astype(np.int64) + 1)]
    return counts.astype(np.int64) @ strides


@dataclass(frozen=True)
class CutDistribution:
    """Finite graph-origin compositions and normalized mass for each carrier."""

    codes: np.ndarray
    log_mass: np.ndarray
    upper: np.ndarray

    def lookup(self, counts, carrier):
        keys = digits(counts, self.upper)
        index = np.searchsorted(self.codes, keys).clip(0, len(self.codes) - 1)
        return np.where(self.codes[index] == keys, self.log_mass[carrier, index], -np.inf)


def cut_distribution(formulas, frag_formula, frag_cuts, upper, lower):
    """Weight each reachable formula by its cheapest cut and its H/water pathways."""
    cost = np.full(len(formulas), np.iinfo(np.int16).max, np.int16)
    np.minimum.at(cost, frag_formula, frag_cuts)
    connected = cost < np.iinfo(np.int16).max
    depth = cost[connected].astype(np.float64)
    formulas = formulas[connected].astype(np.int32)
    if not len(formulas):
        raise ValueError("cut support needs a connected graph fragment")
    offsets = np.array([(hydrogen - 2 * water, -water, abs(hydrogen), water)
                        for water in range(3) for hydrogen in range(-3, 4)])
    strides = np.r_[1, np.cumprod(upper[:-1].astype(np.int64) + 1)]
    shifts = offsets[:, 0] * strides[H] + offsets[:, 1] * strides[OXYGEN]
    hydrogen = formulas[:, H, None] + offsets[:, 0]
    oxygen = formulas[:, OXYGEN, None] + offsets[:, 1]
    other = np.arange(upper.size)
    other = other[(other != H) & (other != OXYGEN)]
    compatible = ((formulas[:, other] >= 0) & (formulas[:, other] <= upper[other])).all(1)
    allowed = compatible[:, None] & (hydrogen >= 0) & (hydrogen <= upper[H]) & (oxygen >= 0) & (oxygen <= upper[OXYGEN])
    keys = ((formulas @ strides)[:, None] + shifts)[allowed]
    scores = np.exp(-.75 * depth[:, None] - .8 * offsets[:, 2] - 1.5 * offsets[:, 3])[allowed]
    codes, inverse = np.unique(keys, return_inverse=True)
    if not len(codes):
        raise ValueError("connected fragments fall outside the neutral reservoir")
    mass = np.broadcast_to(np.bincount(inverse, scores), (len(lower), len(codes))).copy()
    for element in np.flatnonzero(lower.any(0)):
        count = (codes // strides[element]) % (int(upper[element]) + 1)
        mass[count[None] < lower[:, element, None]] = 0.
    total = mass.sum()
    if total == 0.:
        raise ValueError("connected fragment support has no legal charge carrier")
    log_mass = np.full_like(mass, -np.inf, dtype=np.float32)
    np.log(mass / total, out=log_mass, where=mass > 0.)
    return CutDistribution(codes, log_mass, upper)


def mix_reachability(escape_log_prob, cut_log_prob, route_logit):
    """Combine separately normalized routes before isotope and peak densities."""
    return torch.logaddexp(F.logsigmoid(-route_logit) + escape_log_prob,
                           F.logsigmoid(route_logit) + cut_log_prob)


class ReachableLatticePhysics(LatticePhysics):
    """Each lattice node receives graph-origin mass or pays the escape probability."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cut_route = nn.Linear(self.cfg.d_model, 1)
        nn.init.zeros_(self.cut_route.weight)
        nn.init.zeros_(self.cut_route.bias)

    def node_log_prob(self, batch, graph, cond):
        log_escape = super().node_log_prob(batch, graph, cond)
        i_spec = batch["i_spec"][batch["lattice_inst"].long()].long()
        route = self.cut_route(cond).float().squeeze(-1)[i_spec]
        return mix_reachability(log_escape, batch["cut_log_prob"], route)
