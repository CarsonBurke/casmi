"""Complete the remaining masked parent prices with the verified FP32 projection."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_paired as paired
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

base = paired.base
ROOT = base.ROOT
PIN = "fa50a23e737f71da418f412e4465dddb511799f0795377b2d99fad0f1e74019a"


def binding():
    return dict(
        prior=PIN,
        pricing=paired.binding(),
        method="joined FP32",
        operator=io.digest(__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


@torch.inference_mode()
def run():
    start = perf_counter()
    proof = read_receipt(ROOT / "paired.json", PIN)
    checks = proof["timing"]
    require(
        proof["binding"] == paired.binding()
        and checks["changed"][0] == 0
        and checks["worst"][0] == 0
        and not any(checks["changes"]["joined"].values()),
        "inexact acceleration",
    )
    table, a, q, routes, stems = paired.inputs()
    _, windows = paired.windows(table)
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    combined = paired.binary_projection.BinaryStems(stems)
    handles = paired.prepare(q.device, table, a)
    state = base.Prefix(len(q))
    loaded = perf_counter()
    priced = joint = active = 0
    print("prepared", len(windows), loaded - start, flush=True)
    for k, (block, ids, jobs, counts, packed) in enumerate(base.stream(table, routes, windows)):
        owners, pieces, bits = map(base.upload, (ids, jobs, packed))
        x = q[owners]
        native = paired.prices("joined", x, stems, combined, counts, shifts, bits)
        if k % 2048 == 0:
            reference = base.project(x, stems, counts, shifts, bits, False)
            require(torch.equal(native, reference), "runtime projection changed")
            del reference
        paired.push(state, handles, block, owners, pieces, native)
        priced += native.numel()
        joint += int(np.all(counts))
        active += len(packed) * int(np.count_nonzero(counts))
        del native
        if (k + 1) % 1024 == 0:
            print("progress", k + 1, "seconds", perf_counter() - loaded, flush=True)
    values = state.values()
    done = perf_counter()
    return dict(
        binding=binding(),
        sha=paired.save("market", values, windows),
        routing=io.sha(routes),
        tiles=len(windows),
        joint=joint,
        padded=priced,
        active=active,
        setup_s=loaded - start,
        loop_s=done - loaded,
        total_s=perf_counter() - start,
    )


def load(pin):
    doc = read_receipt(ROOT / "market.json", pin)
    require(doc["binding"] == binding(), "wrong priced inventory")
    with np.load(checked(ROOT / "market.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    base.refit_model.configure()
    with usage.Scope() as scope:
        result = run()
    result.update(
        scope=scope.report(),
        process=usage.process(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        gpu=torch.cuda.max_memory_allocated() / 2**30,
    )
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "market.json", result)
