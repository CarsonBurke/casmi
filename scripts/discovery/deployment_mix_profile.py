"""Exact signed mixed resident geometry, static bytes and physical replay against both sources."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_pack, cleavage_two_pack
from scripts.discovery import deployment_mix as mix
from scripts.discovery import deployment_mix_plan as planning
from scripts.discovery.refit_model_data import require


def audit(initial, table):
    checks = []
    first = 0
    for x, rows in zip(initial.inputs, initial.slots.picks, strict=True):
        if not len(rows):
            continue
        sizes = initial.slots.costs[first : first + len(rows)]
        sample = np.unique(
            np.r_[np.linspace(0, len(rows) - 1, 64, dtype=np.int64), sizes.argmax(0), sizes.argmin(0)]
        )
        ids = sample + first
        original = rows[sample]
        actual = torch.as_tensor(ids, dtype=torch.int32, device=table.sites.device)
        c, h, r, e = map(int, sizes[sample].sum(0))
        # Leave zeroed tails in all four output domains to check full padding.
        cap = (c + 13, h + 17, r + 19, e + 23)
        left = table.store.batch(actual, cap[0], cap[1])
        right = table.extra.batch(actual, cap[0], cap[2], cap[3])
        reference1 = cleavage_pack.reference(x.bridge, x.sites, original, *cap[:2])
        reference2 = cleavage_two_pack.reference(x.bridge, x.two, x.sites, original, cap[0], cap[2], cap[3])
        for direct, packed in ((reference1, left), (reference2, right)):
            for label, want, observed in zip(direct._fields, direct, packed, strict=True):
                require(torch.equal(want, observed.cpu()), f"different physical {label}")
        np.testing.assert_array_equal(table.peaks[actual].cpu().numpy(), x.bridge.values[original])
        np.testing.assert_array_equal(table.targets[actual].cpu().numpy(), initial.targets[ids])
        np.testing.assert_array_equal(table.prior[actual].cpu().numpy(), x.offsets.transfer[original])
        np.testing.assert_array_equal(table.offsets.joint[ids], x.offsets.joint[original])
        checks.append(dict(role=x.menu.role, n=len(ids), cuts=c, hits=h, rings=r, events=e))
        first += len(rows)
    require(first == len(table), "omitted training origin")
    return checks


@torch.no_grad()
def run(path_pin, label_pin, device):
    start = perf_counter()
    initial = planning.prepare(path_pin, label_pin)
    prepared = perf_counter()
    print("Projection", json.dumps(initial.proof), prepared - start, flush=True)
    if not device:
        return
    table = mix.Table.from_prepared(initial)
    torch.cuda.synchronize()
    loaded = perf_counter()
    peak = torch.cuda.memory_allocated()
    require(abs(peak - table.static_bytes) < 32 << 20, "different resident payload")
    checks = audit(initial, table)
    ids, _, cap = table.schedule()
    order = torch.as_tensor(ids[:1, :64].reshape(-1, ids.shape[-1]), device=table.sites.device)
    bad = torch.zeros((), dtype=torch.bool, device=order.device)
    span = []
    for group in order.chunk(2):
        left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        left.record()
        for which in group:
            primary, _, _, second = table.batch(which, cap)
            bad.logical_or_(primary[0].overflow | second.batch.overflow)
            del primary, second
        right.record()
        span.append((left, right))
    require(not bad.item(), "mixed profile overflow")
    print(
        "Replay",
        json.dumps(
            dict(
                checks=checks,
                prepare=prepared - start,
                load=loaded - prepared,
                resident=peak,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                n=len(order),
                milliseconds=[a.elapsed_time(b) for a, b in span],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--device", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.path, args.labels, args.device)
    print(usage.process(), scope.report(), flush=True)
