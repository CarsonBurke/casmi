"""Signed receiver bandwidth and BF16 parity for both directed feature decoders."""

from __future__ import annotations

import json

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage_features as decode
from casmi.inverse import cleavage_pack
from scripts.discovery import cleavage_pack_profile as schedule
from scripts.discovery import ion_bridge, rel_site_inputs
from scripts.discovery.refit_model import configure
from scripts.discovery.refit_model_data import digest, require


def distances(actual, target, valid):
    require(actual.dtype == torch.bfloat16 and target.dtype == torch.float32, "unexpected decoder dtype")
    require(bool(torch.isfinite(actual).all() & torch.isfinite(target).all()), "nonfinite decoder value")
    require(not bool(actual[~valid].count_nonzero()), "padding contributed to a feature")

    # Order floating representations across signed zero before counting
    # adjacent BF16 values. Both signs of zero are one numerical value.
    def ordered(x):
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    reference = target.bfloat16()
    ulp = (ordered(actual) - ordered(reference)).abs().view(-1, 32)
    absolute = (actual.float() - reference.float()).abs_().view(-1, 32)
    return torch.stack((ulp.amax(0).float(), (ulp > 1).sum(0).float(), absolute.amax(0)))


def summarize(values, fields, elapsed):
    values = torch.stack(values)
    worst = values[:, 0].amax(0).tolist()
    above = values[:, 1].sum(0).tolist()
    error = values[:, 2].amax(0).tolist()
    return dict(
        changed={
            field: dict(ulp=u, above_one=n, abs=e)
            for field, u, n, e in zip(fields, worst, above, error, strict=True)
            if u
        },
        above_one=int(sum(above)),
        abs=max(error),
        p50_p95_ms=np.percentile(elapsed, [50, 95]).tolist(),
        total_ms=sum(elapsed),
    )


def profile():
    bridge = ion_bridge.load("receiver")
    sites = rel_site_inputs.load("receiver")
    require(bridge.menu == sites.menu and np.array_equal(bridge.index, sites.index), "unaligned site axis")
    store = cleavage_pack.Store(bridge, sites.unique, "cuda")
    rows, counts, maximum, cases = schedule._schedule(store.cost)
    width = store.width
    ids = torch.as_tensor(rows, device="cuda")
    all_peaks = torch.as_tensor(bridge.values.copy(), device="cuda")
    cap = tuple(map(int, maximum))
    inputs = ids[0].clone()
    prep = torch.cuda.CUDAGraph()
    store.batch(inputs, *cap)
    with torch.cuda.graph(prep, stream=torch.cuda.current_stream()):
        batch = store.batch(inputs, *cap)
        peaks = all_peaks[inputs]
    prep.replay()
    decode.sides(batch)
    decode.marks(batch, peaks, width)
    two = torch.cuda.CUDAGraph()
    one = torch.cuda.CUDAGraph()
    with torch.cuda.graph(one, stream=torch.cuda.current_stream()):
        sides = decode.sides(batch)
    with torch.cuda.graph(two, stream=torch.cuda.current_stream()):
        marks = decode.marks(batch, peaks, width)
    side_errors, mark_errors = [], []
    for case in cases:
        inputs.copy_(ids[case])
        prep.replay()
        one.replay()
        two.replay()
        require(not bool(batch.overflow), "changed physical dimensions")
        side_errors.append(distances(sides, decode.sides_reference(batch), batch.cut_live))
        mark_errors.append(distances(marks, decode.marks_reference(batch, peaks, width), batch.hit_live))

    events = []
    for row in ids.unbind(0):
        inputs.copy_(row)
        prep.replay()
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        one.replay()
        b.record()
        two.replay()
        c.record()
        events.append((a, b, c))
    torch.cuda.synchronize()
    side_ms = [a.elapsed_time(b) for a, b, _ in events]
    marks_ms = [b.elapsed_time(c) for _, b, c in events]
    combined = np.add(side_ms, marks_ms)
    output_bytes = (2 * cap[0] + cap[1]) * 32 * 2
    return dict(
        bridge=bridge.sha256,
        sites=sites.sha256,
        measured_owners=len(store.cost),
        batch=schedule.BATCH,
        capacities=cap,
        steps=len(events),
        parity_rows=len(np.unique(rows[cases])),
        parity_cuts_hits=counts[cases].sum(0).tolist(),
        side=summarize(side_errors, decode.SIDE_FIELDS, side_ms),
        mark=summarize(mark_errors, decode.MARK_FIELDS, marks_ms),
        output_bytes=output_bytes,
        output_gb_s=output_bytes / np.median(combined) / 1e6,
        p50_p95_ms=np.percentile(combined, [50, 95]).tolist(),
        cuda_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        cuda_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )


def main():
    configure()
    with usage.Scope() as scope, torch.cuda.stream(torch.cuda.Stream()):
        stats = profile()
    stats.update(
        features=digest(decode.__file__),
        pack=digest(cleavage_pack.__file__),
        profile=digest(__file__),
        process=usage.process(),
        scope=scope.report(),
    )
    print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
