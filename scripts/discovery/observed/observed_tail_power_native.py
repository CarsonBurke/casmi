"""Original-order 39185 owner blocks with one physical posterior across all their pages.

The source and each added block produce their own sparse mark states and
one set of directed K1 messages. Added blocks are free to use a different
budget. All source operations retain exactly their measured batch geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from casmi.inverse import cleavage, ion_hazard
from scripts.discovery import observed_tail_power as trial
from scripts.discovery.refit_model_data import require

CONTROLS = ("plain", "split")


def plans(cost, origin, owners, live, cap, *, target=1250000):
    """Gather complete owner sets. Only additional events use variable capacities."""
    n = len(cost) - len(origin)
    old = trial.Batch(
        owners, owners, np.arange(len(owners), dtype=np.int32), np.zeros(len(owners), np.int32), cap
    )
    lengths = cost[owners, 0]
    base = lengths.cumsum() - lengths
    start = np.searchsorted(origin, owners)
    counts = (np.searchsorted(origin, owners, side="right") - start) * live
    group = np.repeat(old.group, counts)
    ordinal = np.arange(len(group)) - (counts.cumsum() - counts)[group]
    ids = (n + start[group] + ordinal).astype(np.int32)
    need = cost[ids]
    require(np.array_equal(need[:, 0], lengths[group]), "split inventory")
    prefix = (need @ np.array([2, 5, 2, 1])).cumsum()
    lo = 0
    result = [old]
    while lo < len(ids):
        stop = target + (prefix[lo - 1] if lo else 0)
        hi = min(len(ids), lo + 128, max(lo + 1, int(np.searchsorted(prefix, stop, side="right"))))
        cuts = need[lo:hi, 0]
        shift = (base[group[lo:hi]] - (cuts.cumsum() - cuts)).astype(np.int32)
        bounds = tuple(max(256, (int(t) + 255) // 256 * 256) for t in need[lo:hi].sum(0))
        result.append(trial.Batch(ids[lo:hi], owners, group[lo:hi], shift, bounds))
        lo = hi
    return result


@dataclass(frozen=True, slots=True)
class Evidence:
    integral: torch.Tensor
    scan: torch.Tensor
    side: torch.Tensor
    key: torch.Tensor
    path: torch.Tensor
    scale: torch.Tensor
    sent: torch.Tensor
    extra: torch.Tensor
    mass2: torch.Tensor


def partition(key, size):
    """Map (...,96) mark keys to two disjoint (...,48) mark spaces."""
    return (key % 96 // 48) * (size * 48) + key // 96 * 48 + key % 48


def form(net, args, shift, *, split=False):
    primary, peaks, environment, second = args
    b, sides, marks, scan, width, n = primary
    state = net.states(sides, environment)
    count = len(peaks) * width
    log_rate = net.rate(state).squeeze(1).float()
    rate = 0.004375 * (3 * (log_rate / 3).tanh()).exp()
    integral = cleavage.pool(b.candidate, rate.view(-1, 2).sum(1) * b.cut_live, count)
    side = 2 * b.edge + b.hit[:, 2].int()
    slot = b.candidate[b.edge]
    key = slot * n + b.hit[:, 0].int()
    path = net.observation(marks) + net.context(state)[side]
    scale = rate[side] * b.hit_live * 64
    hidden = F.silu(path)
    mass = scale * (5 * (net.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
    if split:
        key = partition(key, count)
    assigned = mass / (1 + cleavage.pool(key, mass, count * n)[key])
    sent = net.send(hidden).float() * assigned[:, None]
    if shift is not None:
        side = torch.where(b.hit_live, side + 2 * shift[slot // width], 0)
    k = second.batch
    chain, arc, mass2 = trial.secondary(net, k, second, net.first_pair(state), b, count)
    extra = k.candidate * n + k.hit[:, 0].int()
    if split:
        extra = partition(extra, count)
    return Evidence(
        (integral + chain + arc).view(-1, width), scan, side, key, path, scale, sent, extra, mass2
    ), len(rate)


def source(net, x, pooled, exposure, *, split=False):
    """Exact original K1 second-pass and K2 sum at unmodified 39185 shapes."""
    context = torch.cat((pooled[x.side] - x.sent, pooled[x.side ^ 1]), dim=-1)
    hidden = F.silu(x.path + net.receive(context).tanh())
    mass = x.scale * (5 * (net.event(hidden).squeeze(1).float() * 0.2).tanh()).exp()
    total = cleavage.pool(x.key, mass, x.integral.numel() * 96).index_add(0, x.extra, x.mass2)
    if split:
        # The two pages had independent K1 competitions and K2 mark rates.
        # Reassemble original peak order for a single conditional reduction.
        total = total.view(2, -1, 48).transpose(0, 1).contiguous()
    return ion_hazard.conditional(total, x.integral, exposure, x.scan)


def suffix(net, x, sent, pooled, weight):
    """Project all reliability interventions at once on the additional events."""
    ctx = torch.cat((pooled[x.side] - sent, pooled[x.side ^ 1]), dim=-1)
    hidden = F.silu(x.path[:, None] + net.receive(ctx).tanh())
    mass = x.scale[:, None] * (5 * (net.event(hidden).squeeze(-1).float() * 0.2).tanh()).exp()
    total = cleavage.pool(x.key, mass, x.integral.numel() * 96)
    total.index_add_(0, x.extra, x.mass2[:, None].expand(-1, len(trial.ARMS)))
    evidence = total.view(*x.integral.shape, 96, -1).log1p()
    marked = (evidence * weight[:, None]).sum(2)
    expected = x.integral[:, :, None].log1p() * weight.sum(1)[:, None]
    return (marked - expected) * x.scan.clamp_min(1).rsqrt()[:, None, None]


def dose(net, table, plans):
    """Use all measurements of each owner for the exposure cap."""
    layout = np.concatenate([np.stack((p.ids, p.group, p.shift)) for p in plans], axis=1)
    ids, groups, shift = torch.from_numpy(layout).to("cuda", non_blocking=True).unbind()
    width = len(plans[0].ids)
    weights, alpha = trial.masses(
        table._exposure[ids], table.peaks[ids, :, 3], table.flags[ids], table.ordinal[ids], groups, width
    )
    bad = torch.zeros((), device="cuda", dtype=torch.bool)

    def physical(part, cap):
        table.cap = table.sentinel = cap
        args = trial.train.Physical.batch(table, part, cap)
        bad.logical_or_(args[0][0].overflow | args[3].batch.overflow)
        return args

    base_args = physical(ids[:width], plans[0].cap)
    plain = net(*base_args)
    exposure = table._exposure[ids[:width]]
    split, size = form(net, base_args, None, split=True)
    split_score = source(net, split, cleavage.pool(split.side, split.sent, size), exposure, split=True)
    del split
    base, size = form(net, base_args, None)
    del base_args
    original = cleavage.pool(base.side, base.sent, size)
    added = original.new_zeros(size, len(trial.ARMS), original.size(1))
    pending = []
    start = width
    for extra in plans[1:]:
        span = slice(start, start + len(extra.ids))
        x, _ = form(net, physical(ids[span], extra.cap), shift[span])
        message = x.sent[:, None] * alpha[span][x.key // (96 * x.integral.shape[1]), x.key % 96, :, None]
        added.index_add_(0, x.side, message)
        pending.append((x, message, span))
        start = span.stop
    posterior = original[:, None] + added
    del added, original
    values = [source(net, base, posterior[:, j], exposure) for j in range(len(trial.ARMS))]
    result = torch.stack(values, dim=-1)
    for x, message, span in pending:
        result.index_add_(0, groups[span], suffix(net, x, message, posterior, weights[span]))
    return torch.cat((result.permute(2, 0, 1), plain[None], split_score[None])), bad


@torch.no_grad()
def run(net, inputs):
    start = perf_counter()
    table = trial.Table(*inputs)
    table.prepare(net)
    train = trial.train
    n = len(inputs[0].index)
    cost, _, cap = train.budget(table.cost[:n, :2], table.cost[:n, 2:], 1)
    ids, live, _ = train.cleavage_fit.schedule(cost, 1, train.BATCH)
    all_plans = [plans(table.cost, table.origin, a, k, cap) for a, k in zip(ids[0], live[0], strict=True)]
    new = np.concatenate([p.ids for group in all_plans for p in group[1:]])
    require(np.array_equal(np.sort(new), np.arange(n, len(table.cost))), "incomplete incidence coverage")
    torch.cuda.synchronize()
    loaded = perf_counter()
    values = []
    invalid = torch.zeros((), device="cuda", dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for group in all_plans:
            out, bad = dose(net, table, group)
            invalid.logical_or_(bad)
            values.append(out)
    result = torch.stack(values, 1).cpu().numpy()
    require(not invalid.item() and np.isfinite(result).all(), "invalid native conditional")
    flat = result[:, live[0]][:, ids[0][live[0]].argsort()]
    stats = dict(
        source=len(all_plans),
        added=sum(len(p) - 1 for p in all_plans),
        capacity=list(cap),
        peak_group=max(sum(len(p.ids) for p in group) for group in all_plans),
        setup=loaded - start,
        scoring=perf_counter() - loaded,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    return flat, stats
