"""Interleave both tensor projections and the signed FP32 path on real physical windows."""

from __future__ import annotations

import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_bank, observed_bank_io, observed_runtime, refit_model
from scripts.discovery import observed_fast as fast
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_release as release
from scripts.discovery.refit_model_data import digest, require

STATE = "71aa5d0b6d69c69ee4b1efefb25813a5166b845a0b3df560ff078743cc6e58f6"


def dist(x):
    return np.percentile(x, [5, 50, 95, 100]).tolist()


@torch.inference_mode()
def profile():
    start = perf_counter()
    bank = observed_bank.open_bank("test", release.PINS["test"][0])
    layout = issue.Layout(bank)
    model = observed_runtime.restore(observed_runtime.ROOT / "structure.pt", STATE)
    q = issue.encode(model, bank.search.sparse, layout)
    lut = fast.lookup(q)
    reader = issue.Retiring(observed_bank_io.Stream(bank, layout), bank.bits)
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    arrays = [
        lambda bits, ids: issue._projection(q.index_select(0, ids), model, bits, shifts, False)[:, 0],
        fast.Projector(model, q, lut),
        fast.Projector(model, q, lut, split=True),
    ]
    names = ["signed", "half", "split"]
    history = defaultdict(list)
    errors, counts, bit_check = [], [], []
    torch.cuda.synchronize()
    setup = perf_counter() - start
    count = 0
    for lo in (layout.rows // 16, layout.rows // 2, 7 * layout.rows // 8):
        hi = lo + 32 * fast.TILE
        plan = layout.tiles(lo, hi)
        ids = torch.as_tensor(np.concatenate([s.owners for _, _, s in plan]), device="cuda")
        cursor = 0
        for index, (_, _, span, packed) in enumerate(reader.read(lo, hi)):
            take = ids[cursor : cursor + len(span.owners)]
            cursor += len(span.owners)
            if index == 0:
                dense = issue.refit.unpack(packed, shifts).float()
                require(torch.equal(fast.expand(packed), dense), "different bit order")
                formula = q[take, : fast.BITS] @ torch.nn.functional.normalize(dense).T
                bit_check.append((fast.explicit(packed, take, lut) - formula).abs().max().item())
                counts.append(dist(dense.sum(1).cpu().numpy()))
                del dense
            results = [None] * 3
            for j in (0, 1, 2) if count % 2 else (2, 1, 0):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                results[j] = arrays[j](packed, take)
                b.record()
                if index:
                    history[names[j]].append((a, b))
            errors.append(torch.stack([(x - results[0]).abs().view(-1) for x in results[1:]]))
            count += 1
    torch.cuda.synchronize()
    timings = {name: dist([a.elapsed_time(b) for a, b in events]) for name, events in history.items()}
    diff = torch.cat(errors, 1).cpu().numpy()
    require(np.isfinite(diff).all(), "nonfinite scores")
    return dict(
        timings=timings,
        errors={name: dist(e) for name, e in zip(names[1:], diff, strict=True)},
        explicit=bit_check,
        popcount=counts,
        count=count,
        rows=count * fast.TILE,
        checks=diff.shape[1],
        elapsed_s=perf_counter() - start,
        setup_s=setup,
        reader_s=reader.read_seconds,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        source=digest(fast.__file__),
        script=digest(__file__),
    )


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope, fast.precision():
        results = profile()
    results.update(process=usage.process(), scope=scope.report())
    print(json.dumps(results, allow_nan=False), flush=True)
