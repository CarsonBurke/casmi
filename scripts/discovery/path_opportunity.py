"""Fixed next-break competition and foreground activity on the signed two-boundary reader."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import cleavage, ion_hazard, path_reader
from scripts.discovery import event_issue
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_two_channel
from scripts.discovery import products_opportunity as k1
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_opportunity_20261212")
FIT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
CONTROL = "76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515"
MODEL = "path_reader_issue"
PEER = ("linear_rate", "saturated_rate")
ARMS = (
    "competition",
    "stopping",
    "mix",
    "tempered_mix",
    "common_mix",
    "half",
    "double",
    "secondary_mix",
    "edge_mix",
    "independent_mix",
    "quarter_secondary",
    "half_secondary",
    "double_secondary",
    "half_chain",
    "half_ring",
    "half_primary",
    "no_chain",
    "no_ring",
    "no_pairs",
    "dedup",
    "unit_alias",
    "no_rare",
    "no_repeat",
    "no_secondary_rare",
    "no_absence",
    "no_chain_penalty",
    "no_ring_penalty",
)
CHANNELS = ("primary", "chain", "ring")
COMPONENTS = ("share", "pressure", "area", "count", "rare", "earned")
FIELDS = (
    "native",
    "integral",
    "absence",
    "foreground",
    "cuts",
    "collapsed",
    "repeated",
    "rare",
    "covered",
    "raw_count",
    "sharp",
    "sensitivity",
    "ring_bonds",
    "nscan",
    "reliability",
    "competition_area",
    "stopping_area",
    "chain_events",
    "ring_events",
    "high_ce",
    "weak_ions",
    *(f"{k}_{key}" for k in CHANNELS for key in COMPONENTS),
)
COLUMNS = (*ARMS, *FIELDS)


def contract():
    run = direct.event.trial(MODEL)
    return dict(
        schema="casmi.path-opportunity.v1",
        roles=list(direct.event.ROLES),
        path=CONTROL,
        fit=FIT,
        reader=direct.proof(run, FIT),
        changes=list((*ARMS, *PEER)),
        fields=list(FIELDS),
        driver=data.digest(__file__),
        shared=data.digest(k1.__file__),
        implementation=data.digest(path_reader.__file__),
        allow_promotion=False,
    )


def pressure(rate, group, cardinality):
    """Partner hazards for all eligible routes, excluding self."""
    return (cleavage.pool(group, rate, cardinality)[group] - rate).clamp_min(0.0)


def normalize(rate, candidate, remaining, size, *, random=False):
    """Attenuation to integrate over alternative next breaks and its exact partition."""
    if random:
        h = (1.0 + remaining).reciprocal()
    else:
        h = torch.where(remaining > 0, -torch.expm1(-remaining) / remaining.clamp_min(1e-30), 1.0)
    return h, cleavage.pool(candidate, rate * remaining * h, size)


def marginals(single, pair, i, j, weight, scans):
    """Same efficiency, separate efficiencies, a second-step nuisance, or one per-bond multiplier."""
    scale = scans.clamp_min(1).rsqrt()[:, None]
    only, edge, both = [], [], []
    outcomes = {}

    def add(a, b):
        return k1.likelihood(a * single + b * pair, a * i + b * j, weight)

    for a, p in zip(k1.SCALES, k1.PRIOR, strict=True):
        logp = math.log(p / 16)
        for b, q in zip(k1.SCALES, k1.PRIOR, strict=True):
            lp = add(a, b)
            both.append(lp + logp + math.log(q / 16))
            if a == 1.0:
                only.append(lp + math.log(q / 16))
                if b in (0.25, 0.5, 2.0):
                    tag = {0.25: "quarter_secondary", 0.5: "half_secondary", 2.0: "double_secondary"}[b]
                    outcomes[tag] = scale * lp
            if a == 0.5 and b == 1.0:
                outcomes["half_primary"] = scale * lp
        edge.append(add(a, a * a) + logp)

    def mix(z):
        return torch.where(i + j > 0, torch.stack(z).logsumexp(0) * scale, 0.0)

    outcomes.update(secondary_mix=mix(only), edge_mix=mix(edge), independent_mix=mix(both))
    return outcomes


def credit(scores):
    """Three-player Shapley allocation from the seven non-empty coalition scores."""
    grand = scores[7]
    shares = []
    for i, j, k in ((1, 2, 4), (2, 4, 1), (4, 1, 2)):
        shares.append(
            (scores[i] + grand - scores[j + k]) / 3.0
            + (scores[i + j] - scores[j] + scores[i + k] - scores[k]) / 6.0
        )
    return shares


def readout(net, primary, peaks, env, secondary, frequency, offered):
    b, s, marks, scan, width, n = primary
    state = net.states(s, env)
    base, initial, first, message = net.primary(b, state, width, peaks, marks)
    if message is not None:
        raise ValueError("independent checkpoint expected")
    w = net.exposure(peaks)
    v = secondary.batch
    left, right = net.ring_root(torch.cat((secondary.roots, secondary.environment), 2)).chunk(2, -1)
    ring = F.silu(left + right.flip(1)).flatten(0, 1)
    rc = path_reader.edge_rates(net.propensity(first), b.cut_live)
    rr = path_reader.edge_rates(net.propensity(ring), v.ring_live)
    size = len(base)
    order = path_reader.group_index(v.ring_candidate, v.group)
    xc = pressure(rc, b.candidate, size)
    xr = pressure(rr, order, len(order))
    chain = cleavage.pool(b.candidate, rc * xc, size) * 0.5
    arc = cleavage.pool(v.ring_candidate, rr * xr, size)
    rates = torch.cat((rc, rr))
    hidden = torch.cat((first, ring))
    a, d = v.link.unbind(1)
    route = hidden[a] + hidden[d]
    assignment = net.product(secondary.inventory.flatten(1)) + route
    signal = net.secondary(F.silu(assignment + net.mark(secondary.marks))).squeeze(1).float()
    amplitude = rates[a >> 1] * rates[d >> 1] * v.hit_live * 64
    mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
    key = v.candidate * n + v.hit[:, 0].int()
    slot = b.candidate[b.edge] * n + b.hit[:, 0].int()
    chain_hit = (a >> 1) < len(rc)

    def peak(val):
        return cleavage.pool(key, val, size * n).view(-1, width, n)

    def cuts(val):
        return cleavage.pool(b.candidate, val, size).view(-1, width)

    def rings(val):
        return cleavage.pool(v.ring_candidate, val, size).view(-1, width)

    total = initial.index_add(0, key, mass).view(-1, width, n)
    parts = (initial.view(-1, width, n), peak(mass * chain_hit), peak(mass * ~chain_hit))
    areas = tuple(x.view(-1, width) for x in (base, chain, arc))
    integral = areas[0] + areas[1] + areas[2]
    norm = scan.float().clamp_min(1).rsqrt()[:, None]
    weighted = w[:, None, :] * norm[:, :, None]
    weight = w.sum(1, keepdim=True) * norm

    def score(m, i):
        return ion_hazard.conditional(m, i, w, scan)

    z = k1.integrated(total, integral, w, scan)
    z.update(marginals(parts[0], parts[1] + parts[2], areas[0], areas[1] + areas[2], w, scan.float()))
    for stop, name in ((False, "competition"), (True, "stopping")):
        hc, c = normalize(rc, b.candidate, xc, size, random=stop)
        hr, r = normalize(rr, v.ring_candidate, xr, size, random=stop)
        imp = torch.cat((hc, hr))
        scaled = mass * 0.5 * (imp[a >> 1] + imp[d >> 1])
        active = (base + c * 0.5 + r).view(-1, width)
        z[name] = score(parts[0] + peak(scaled), active)
        z[name + "_area"] = active

    signed = score(total, integral)
    foreground = total.log1p() * weighted
    count1 = cleavage.pool(slot, b.hit_live, size * n).view(-1, width, n)
    count2 = peak(v.hit_live)
    mult = count1 + count2
    valid = mult > 0
    rarity = (frequency[:, None, :] - valid.int()) * 10 <= (offered[:, None, None] - 1)
    rare = valid & rarity
    repeat = k1.cleavage_audit.scan_context(peaks)[1]
    repeated = (repeat[:, None, :] < 1) & valid
    occluded = ((s[:, :, 14] > 0).any(1) | (b.cut[:, 2] == b.cut[:, 3])) & b.cut_live
    high = (peaks[:, :, 8] > 0) & (peaks[:, :, 10:].sum(-1) >= 40 * peaks[:, :, 8])
    weak = peaks[:, :, 3] < 0.01
    primary_precise = (marks[:, 25] >= 0.5) | (marks[:, 27] >= 0.5)
    secondary_precise = (secondary.marks[:, 25] >= 0.5) | (secondary.marks[:, 27] >= 0.5)
    accurate1 = cleavage.pool(slot, primary_precise & b.hit_live, size * n).view(-1, width, n)
    accurate2 = peak(secondary_precise & v.hit_live)
    # The decomposition uses the exact released primary+index_add path for the
    # grand coalition. Splitting K2 messages reorders positive FP32 additions.
    coalition = {7: signed}
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        coalition[1 << i] = score(parts[i], areas[i])
        coalition[7 - (1 << i)] = score(parts[j] + parts[k], areas[j] + areas[k])
    shares = credit(coalition)
    for label, part, area, share in zip(CHANNELS, parts, areas, shares, strict=True):
        earned = (part / (1.0 + total) * weighted).sum(2)
        z[label + "_share"] = share
        z[label + "_pressure"] = earned - weight * area / (1.0 + integral)
        z[label + "_area"] = area
        z[label + "_count"] = (part > 0).sum(2)
        z[label + "_rare"] = ((part > 0) & rare).sum(2)
        z[label + "_earned"] = earned

    def q(x):
        return x.expand(-1, width)

    z.update(
        native=signed,
        integral=integral,
        absence=integral.log1p() * weight,
        foreground=foreground.sum(2),
        cuts=cuts(b.cut_live),
        collapsed=cuts(occluded),
        ring_bonds=rings(v.ring_live),
        covered=valid.sum(2),
        rare=rare.sum(2),
        repeated=repeated.sum(2),
        raw_count=q((peaks[:, :, 2] > 0).sum(1, keepdim=True)),
        sharp=((accurate1 + accurate2) > 0).sum(2),
        sensitivity=(total / (1.0 + total) * weighted).sum(2) - weight * integral / (1.0 + integral),
        nscan=q(scan[:, None]),
        reliability=q(w.sum(1, keepdim=True)),
        chain_events=peak(v.hit_live & chain_hit).sum(2),
        ring_events=peak(v.hit_live & ~chain_hit).sum(2),
        high_ce=(foreground * high[:, None, :]).sum(2),
        weak_ions=(foreground * weak[:, None, :]).sum(2),
        no_rare=signed - (foreground * rare).sum(2),
        no_repeat=signed - (foreground * repeated).sum(2),
        no_secondary_rare=signed - ((total.log1p() - parts[0].log1p()) * weighted * rare).sum(2),
        no_absence=foreground.sum(2),
        no_chain=coalition[5],
        no_ring=coalition[3],
        no_pairs=coalition[1],
        half_chain=score(parts[0] + 0.5 * parts[1] + parts[2], areas[0] + 0.5 * areas[1] + areas[2]),
        half_ring=score(parts[0] + parts[1] + 0.5 * parts[2], areas[0] + areas[1] + 0.5 * areas[2]),
        no_chain_penalty=score(total, areas[0] + areas[2]),
        no_ring_penalty=score(total, areas[0] + areas[1]),
        dedup=ion_hazard.conditional(total, integral, w * repeat, scan),
        unit_alias=score(total / mult.clamp_min(1.0), integral),
    )
    return torch.stack([z[k] for k in COLUMNS])
