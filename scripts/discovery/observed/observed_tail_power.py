"""Conditional likelihood on whole physical owner groups in the frozen path reader.

All measured responses on a common directed K1 bond contribute to one
posterior message. K2 rates are reused across dose policies. The complete
base and every selected page of an owner must be together in a batch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from casmi.inverse import cleavage, path_reader
from scripts.discovery import observed_ion_tail as tags
from scripts.discovery import path_reader_fit as train
from scripts.discovery.refit_model_data import require

ARMS = ("zero", "all", "repeat", "other", "first", "power", "repeat_power", "flat", "uncapped", "no_feedback")
PRIMARY = "repeat_power"
ZERO = ARMS.index("zero")
CAP = 0.25


def masses(exposure, fraction, flags, ordinal, group, groups):
    """Return per-measured-peak likelihood power and K1 message fractions."""
    old = (ordinal == 0)[:, None]
    added = ((~old) & (exposure > 0)).float()
    repeat = added * ((flags & tags.REPEAT) > 0)
    power = (fraction * 96.0).clamp(0.0, 1.0).sqrt()
    dose = repeat * power
    # The base exposure budget does not depend on candidates or matches.
    reference = cleavage.pool(group, (old * exposure).sum(1), groups)

    def capped(scale, weight):
        proposed = cleavage.pool(group, (scale * weight).sum(1), groups)
        factor = (CAP * reference / proposed.clamp_min(1.0e-12)).clamp_max(1.0)
        return scale * factor[group, None]

    bounded = capped(dose, exposure)
    flat = capped(dose, torch.ones_like(exposure))
    alpha = torch.stack(
        (
            added * 0,
            added,
            repeat,
            added - repeat,
            repeat * (ordinal[:, None] == 1),
            capped(added * power, exposure),
            bounded,
            flat,
            dose,
            bounded,
        ),
        -1,
    )
    weight = alpha * exposure[:, :, None]
    weight[:, :, ARMS.index("flat")] = flat
    alpha[:, :, ARMS.index("no_feedback")] = 0
    return weight + (old * exposure)[:, :, None], alpha + old[:, :, None]


def secondary(net, k, second, edges, b, positions):
    """The independent K2 mark and potential rate, unchanged across policies."""
    u, v = net.ring_root(torch.cat((second.roots, second.environment), 2)).chunk(2, -1)
    ring = F.silu(u + v.flip(1)).flatten(0, 1)
    chain_rate = path_reader.edge_rates(net.propensity(edges), b.cut_live)
    ring_rate = path_reader.edge_rates(net.propensity(ring), k.ring_live)
    chain, arc = path_reader.combine_integrals(chain_rate, ring_rate, b, k, positions)
    rates = torch.cat((chain_rate, ring_rate))
    hidden = torch.cat((edges, ring))
    a, d = k.link.unbind(1)
    route = hidden[a] + hidden[d]
    # Keep the same BF16 addition order as path_reader.Reader.
    signal = (
        net.secondary(F.silu(route + net.product(second.inventory.flatten(1)) + net.mark(second.marks)))
        .squeeze(1)
        .float()
    )
    amplitude = rates[a >> 1] * rates[d >> 1] * k.hit_live * 64
    mass = amplitude * (5 * (signal * 0.2).tanh()).exp()
    return chain, arc, mass


def scalar(linear, x):
    """Retain the frozen accumulation order on BF16 32→1 projections.

    39622 verified a 65,536 to 262,144-row regime for the reference
    GEMV. Balance large batches into full blocks, never padding a graph.
    """
    if not x.is_cuda:
        return linear(x).squeeze(-1).float()
    values = x.reshape(-1, 32)
    n = len(values)
    batch = (n + 196607) // 196608
    if batch > 1:
        size = (n + 256 * batch - 1) // (256 * batch) * 256
        y = torch.cat([linear(block) for block in values.split(size)])
    elif n < 65536:
        y = linear(F.pad(values, (0, 0, 0, 65536 - n)))[:n]
    else:
        y = linear(values)
    return y.reshape(x.shape[:-1]).float()


def score(net, args, flags, ordinal, group, shift, groups, *, exposure=None, split=False):
    """Shapes of group, shift and ordinal are the number of represented pages."""
    primary, peaks, environment, second = args
    b, sides, marks, scan, width, n = primary
    state = net.states(sides, environment)
    count = len(peaks) * width
    if exposure is None:
        exposure = net.exposure(peaks)
    weight, fraction = masses(exposure, peaks[:, :, 3], flags, ordinal, group, groups)
    log_rate = scalar(net.rate, state)
    rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
    integral = cleavage.pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, count)
    k = second.batch
    chain, arc, mass2 = secondary(net, k, second, net.first_pair(state), b, count)
    integral = integral + chain + arc
    side = 2 * b.edge + b.hit[:, 2].int()
    slot = b.candidate[b.edge]
    peak = b.hit[:, 0].int()
    q = slot // width
    key = slot * n + peak
    path = net.observation(marks) + net.context(state)[side]
    scale = rate[side] * b.hit_live * 64
    hidden = F.silu(path)
    mass = scale * (5 * (scalar(net.event, hidden) * 0.2).tanh()).exp()
    belief = mass / (1 + cleavage.pool(key, mass, count * n)[key])
    sent = net.send(hidden).float() * belief[:, None]
    # Same local cut ordinal on every page. Shift duplications to the base
    # row before summing. Keep both directional addresses separate.
    anchor = side + 2 * shift[q]
    message = sent[:, None, :] * fraction[q, peak, :, None]
    pool = cleavage.pool(anchor, message, len(rate))
    context = torch.cat((pool[anchor] - message, pool[anchor ^ 1]), -1)
    response = F.silu(path[:, None] + net.receive(context).tanh())
    val = scale[:, None] * (5 * (scalar(net.event, response) * 0.2).tanh()).exp()
    total = cleavage.pool(key, val, count * n)
    extra = k.candidate * n + k.hit[:, 0].int()
    total.index_add_(0, extra, mass2[:, None].expand(-1, len(ARMS)))
    # Preserve the contiguous 96-wide conditional reduction of the original
    # reader. Reducing a strided peak axis changes the floating point order.
    powers = weight.permute(2, 0, 1).contiguous()
    evidence = total.T.contiguous().view(len(ARMS), len(scan), width, n).log1p()
    if split:
        # The two 48-slot halves still have independent assignment paths
        # and a shared directed posterior. Restore measurement order only
        # for the final conditional sum, avoiding a second subtraction.
        require(len(scan) == 2 * groups and n == 96, "not an identity partition")
        powers = torch.cat((powers[:, ::2, :48], powers[:, 1::2, :48]), -1)
        evidence = torch.cat((evidence[:, ::2, :, :48], evidence[:, 1::2, :, :48]), -1)
        integral = integral.view(-1, width)[::2]
        scan = scan[::2]
    observed = (evidence * powers[:, :, None]).sum(-1)
    expected = integral.view(-1, width).log1p() * powers.sum(-1, keepdim=True)
    result = (observed - expected) * scan.clamp_min(1).rsqrt()[:, None]
    return result if split else cleavage.pool(group, result.transpose(0, 1), groups).transpose(0, 1)


@dataclass(frozen=True, slots=True)
class Batch:
    ids: np.ndarray
    base: np.ndarray
    group: np.ndarray
    shift: np.ndarray
    cap: tuple


def schedule(cost, origin, owners, *, target=1250000):
    """Pack full groups, retaining a base row even for an owner without additions."""
    n = len(cost) - len(origin)
    require(np.all(np.diff(origin) >= 0) and len(owners) == len(np.unique(owners)), "noncanonical page order")
    start, stop = np.searchsorted(origin, owners), np.searchsorted(origin, owners, side="right")
    spans = stop - start + 1
    rowcost = cost @ np.array([2, 5, 2, 1])
    cumulative = np.r_[0, np.cumsum(rowcost[n:])]
    size = rowcost[owners] + cumulative[stop] - cumulative[start]
    lo = 0
    while lo < len(owners):
        hi = lo + 1
        total = size[lo]
        cnt = spans[lo]
        while hi < len(owners) and total + size[hi] <= target and cnt + spans[hi] <= 128:
            total += size[hi]
            cnt += spans[hi]
            hi += 1
        base = owners[lo:hi]
        group = np.repeat(np.arange(len(base), dtype=np.int32), spans[lo:hi])
        first = np.cumsum(spans[lo:hi]) - spans[lo:hi]
        local = np.arange(len(group)) - first[group]
        rows = np.where(local == 0, base[group], n + start[lo:hi][group] + local - 1).astype(np.int32)
        demand = cost[rows]
        cuts = demand[:, 0]
        require(np.array_equal(cuts, cuts[first[group]]), "split physical slots require keyed cut offsets")
        prior = np.cumsum(cuts) - cuts
        shift = (prior[first[group]] - prior).astype(np.int32)
        cap = tuple(max(256, (int(v) + 255) // 256 * 256) for v in demand.sum(0))
        yield Batch(rows, base, group, shift, cap)
        lo = hi


def combine(v, two, inc):
    """One measurement CSR and graph dictionary. The base always comes first."""
    require(
        np.array_equal(v.index[inc.origin], inc.bridge.index), "carrier split requires slot-level aggregation"
    )

    def offsets(a, b):
        require(int(a[-1]) + int(b[-1]) < 2**31, "event count exceeds signed addresses")
        return np.concatenate((a, a[-1] + b[1:]))

    first = replace(
        v.source,
        index=np.concatenate((v.index, inc.bridge.index)),
        values=np.concatenate((v.values, inc.bridge.values)),
        hit_off=offsets(v.hit_off, inc.bridge.hit_off),
        hits=np.concatenate((v.hits, inc.bridge.hits)),
    )
    second = replace(
        two,
        off=offsets(two.off, inc.two.off),
        hits=np.concatenate((two.hits, inc.two.hits)),
        isotope=None,
    )
    return first, second


class Table:
    def __init__(self, v, two, inc):
        first, second = combine(v, two, inc)
        self.store = train.cleavage_pack.Store(first, v.sites, "cuda")
        self.extra = train.cleavage_two_pack.Store(self.store, first, second, v.sites)
        self.peaks = train.rel_reader_data.upload(first.values)
        self.sites = train.rel_reader_data.upload(v.sites)
        self.flags = train.rel_reader_data.upload(np.concatenate((inc.base_flags, inc.flags)))
        self.ordinal = train.rel_reader_data.upload(np.r_[np.zeros(len(v.index), np.int32), inc.ordinal])
        self.cost = np.column_stack((self.store.cost, self.extra.cost))
        self.origin = inc.origin
        self.split = bool(getattr(inc, "identity_partition", False))
        self._exposure = None

    def prepare(self, net):
        """Match the frozen 128×96 reliability MLP, with no graph padding.

        The first 16→16 GEMM applies its BF16 bias on opposite sides of
        rounding at different row counts. See experiment 39581.
        """
        require(not net.training and self._exposure is None, "expected one frozen reader")
        values = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x in self.peaks.split(train.BATCH):
                block = F.pad(x, (0, 0, 0, 0, 0, train.BATCH - len(x))) if len(x) < train.BATCH else x
                values.append(net.exposure(block)[: len(x)])
        self._exposure = torch.cat(values)

    def run(self, net, batch):
        plan = torch.from_numpy(np.stack([batch.ids, batch.group, batch.shift]))
        ids, group, shift = plan.to("cuda", non_blocking=True).unbind()
        self.cap = self.sentinel = batch.cap
        args = train.Physical.batch(self, ids, self.cap)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = score(
                net,
                args,
                self.flags[ids],
                self.ordinal[ids],
                group,
                shift,
                len(batch.base),
                exposure=None if self._exposure is None else self._exposure[ids],
                split=self.split,
            )
        bad = args[0][0].overflow | args[3].batch.overflow
        return result, bad
