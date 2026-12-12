"""Captured integral, derivative and observed-route checks against explicit enumeration."""

from __future__ import annotations

import json

import numpy as np
import torch
from numba import njit

from casmi import usage
from casmi.inverse import cleavage_pack as k1
from casmi.inverse import cleavage_two_pack as k2
from casmi.inverse import path_fast
from casmi.inverse import path_multiplicity as multi
from scripts.discovery import cleavage_two_profile as profile
from scripts.discovery import ion_bridge_live, ion_two_cut, path_counts_issue
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest


@njit(cache=True)
def _expand(slots, index, co, ro, group, off, hits, offsets, codes, c, e, count):
    # Independent forward pass through the source CSR rows. Never read any
    # packed GPU group labels or link addresses to determine the expected m.
    all_pairs = np.empty((4, count), np.int32)
    primary = np.zeros(c * 2, np.int32)
    observed = np.zeros(e, np.int32)
    table = np.zeros((256, 256, 3), np.int32)
    cut, ring, event, pos = 0, c, 0, 0
    for d in range(len(slots)):
        s = slots[d]
        draw = index[s]
        nc = co[draw + 1] - co[draw]
        start = ro[draw]
        end = ro[draw + 1]
        ptr = offsets[draw]
        for i in range(2 * nc):
            primary[2 * cut + i] = codes[ptr]
            ptr += 1
        for i in range(nc):
            for j in range(i):
                m = codes[ptr]
                table[i, j, 0] = table[j, i, 0] = m
                all_pairs[0, pos], all_pairs[1, pos] = d, cut + i
                all_pairs[2, pos], all_pairs[3, pos] = cut + j, m
                pos += 1
                ptr += 1
        for ii in range(start, end):
            for jj in range(start, ii):
                if group[ii] == group[jj]:
                    i, j = ii - start, jj - start
                    for side in range(2):
                        m = codes[ptr]
                        table[i, j, 1 + side] = m
                        all_pairs[0, pos], all_pairs[1, pos] = d, ring + i
                        all_pairs[2, pos], all_pairs[3, pos] = ring + j, m
                        pos += 1
                        ptr += 1
        if ptr != offsets[draw + 1]:
            raise ValueError("different physical span")
        for x in range(off[s], off[s + 1]):
            mode = hits[x, 1] >> 5
            i, j = hits[x, 2], hits[x, 3]
            observed[event] = table[i, j, 0 if mode < 2 else mode - 1]
            event += 1
        cut += nc
        ring += end - start
    if pos != count:
        raise ValueError("different physical count")
    return primary, observed, all_pairs


def _run():
    bridge = ion_bridge_live.load()
    two = ion_two_cut.load("historical", bridge)
    sites = ion_bridge_live.unique_sites()
    one_store = k1.Store(bridge, sites, "cuda")
    two_store = k2.Store(one_store, bridge, two, sites)
    data = path_counts_issue.load(bridge, two)
    start = torch.cuda.memory_allocated()
    store = multi.Store(bridge, two, "cuda")
    device_bytes = torch.cuda.memory_allocated() - start
    rows, sizes = profile.balanced(np.column_stack((one_store.cost, two_store.cost)), 128)
    c, h, r, e = map(int, sizes.max(0) + 15)
    ids = torch.as_tensor(rows, device="cuda")
    active = ids[0].clone()
    gather, (b, k, index) = profile._capture(
        lambda: (one_store.batch(active, c, h), two_store.batch(active, c, r, e), one_store.index[active])
    )
    n = index.numel()

    def varying(size):
        return (0.003 + (torch.arange(size, device="cuda") % 997).float() / 50000).requires_grad_()

    chain, ring = varying(c), varying(r)
    alpha = torch.linspace(0, 1, n, device="cuda", requires_grad=True)
    seed = torch.linspace(-1, 1, n, device="cuda")

    def compute():
        context = store.batch(index, b, k)
        area = context.integral(chain, ring, alpha)
        return context.primary, context.hits, area, *torch.autograd.grad(area, (chain, ring, alpha), seed)

    def analytic():
        ch, rr = path_fast.combine_integrals(chain * b.cut_live, ring * k.ring_live, b, k, n)
        area = ch + rr
        return area, *torch.autograd.grad(area, (chain, ring), seed)

    graph, output = profile._capture(compute)
    baseline, previous = profile._capture(analytic)
    timings = []
    for ix in range(5):
        pair = (graph, baseline) if ix % 2 else (baseline, graph)
        sample = profile._timings(active, ids, gather, pair)
        timings.append(sample[:, ::-1] if ix % 2 else sample)
    stats = np.percentile(np.concatenate(timings), (50, 95), axis=0).tolist()
    errors, analytic_errors = [], []
    for ix, host in enumerate(rows):
        active.copy_(ids[ix])
        gather.replay()
        graph.replay()
        baseline.replay()
        if bool(b.overflow | k.overflow):
            raise ValueError("overflow")
        slots = (host[:, None] * two_store.width + np.arange(two_store.width)).ravel()
        count = int(two.exposure[bridge.index[host]].sum())
        p, a, expanded = _expand(
            slots,
            bridge.index.ravel(),
            bridge.cut_off,
            two.ring_off,
            two.group,
            two.off,
            two.hits,
            data.offsets,
            data.codes,
            c,
            e,
            count,
        )
        labels = torch.as_tensor(data.values.copy().astype(np.float32), device="cuda").log()
        owner, i, j, code = torch.as_tensor(expanded, device="cuda").unbind()
        rates = torch.cat((chain, ring))
        q = rates[i] * rates[j] * torch.exp(-alpha[owner] * labels[code])
        full = rates.new_zeros(n).index_add(0, owner, q)
        target = (
            labels[torch.as_tensor(p, device="cuda")],
            labels[torch.as_tensor(a, device="cuda")],
            full,
            *torch.autograd.grad(full, (chain, ring, alpha), seed),
        )
        for x, y in zip(output, target, strict=True):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=1e-6)
        errors.append([float((x - y).detach().abs().max()) for x, y in zip(output, target, strict=True)])
        zero = torch.zeros((), device="cuda", requires_grad=True)
        ctx = store.batch(index, b, k)
        area = ctx.integral(chain, ring, zero)
        same = area, *torch.autograd.grad(area, (chain, ring), seed)
        for x, y in zip(previous, same, strict=True):
            torch.testing.assert_close(x, y, rtol=2e-5, atol=1e-6)
        analytic_errors.append(
            [float((x - y).detach().abs().max()) for x, y in zip(previous, same, strict=True)]
        )
    # Only one event packer is over capacity at a time.
    over_one = one_store.batch(active, c, 0)
    over_two = two_store.batch(active, c, r, 0)
    if not bool(over_one.overflow and over_two.overflow):
        raise ValueError("missing independent budget rejection")
    for first, second in ((over_one, k), (b, over_two)):
        rejected = store.batch(index, first, second)
        if bool(rejected.primary.any() | rejected.hits.any() | rejected.integral(chain, ring, zero).any()):
            raise ValueError("nonempty rejected context")
    return dict(
        measurements=len(two.hits),
        owners=len(np.unique(rows)),
        caps=[c, h, r, e],
        measured_trials=len(rows),
        device_bytes=device_bytes,
        p50_p95_ms=stats,
        explicit_max_abs=np.max(errors, axis=0).tolist(),
        unadjusted_max_abs=np.max(analytic_errors, axis=0).tolist(),
        peak_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        result = _run()
    result.update(
        profile=digest(__file__), kernel=digest(multi.__file__), process=usage.process(), scope=scope.report()
    )
    print(json.dumps(result, allow_nan=False))
