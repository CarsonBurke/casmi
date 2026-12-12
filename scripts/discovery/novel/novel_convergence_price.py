"""Project only independent additional private placements on the immutable Structure query scale."""

import argparse
import mmap
import os
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_encode as encode
from scripts.discovery import novel_parent_price as model
from scripts.discovery import unified_writer
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = encode.ROOT


def binding(pin):
    return dict(
        projection=pin,
        source=model.binding(),
        pricing=io.digest(unified_writer.__file__),
        operator=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


@torch.inference_mode()
def run(pin):
    before = perf_counter()
    doc, links = encode.load(pin)
    query, receipt = model.caps.data(model.bank.issue.binding()["model_query"])
    for role, source in doc["roles"].items():
        q = receipt["roles"][role]
        require(
            (source["roster"], source["raw"], source["n"]) == (q["owners"], q["raw"], q["n"]),
            "different query",
        )
    net = model.observed_issue.restore()
    query = torch.from_numpy(query).cuda()
    bits = torch.empty(
        (doc["physical"], encode.encoder.pack.bits.WIDTH), device=query.device, dtype=torch.uint8
    )
    with checked(ROOT / "product.u8", doc["bits"]).open("rb") as f:
        packed = np.memmap(f, mode="c", dtype="u1", shape=tuple(bits.shape))
        for start in range(0, len(bits), 65536):
            sl = slice(start, start + 65536)
            bits[sl].copy_(torch.from_numpy(packed[sl]))
            packed._mmap.madvise(mmap.MADV_DONTNEED)
            os.posix_fadvise(f.fileno(), start * packed.shape[1], packed[sl].nbytes, os.POSIX_FADV_DONTNEED)
        del packed
    torch.cuda.synchronize()
    ready = perf_counter()
    value = unified_writer.costs(net, query, bits, links["ptr"], links["slot"]).cpu().numpy()
    require(len(value) == doc["active"] and np.isfinite(value).all(), "unknown price")
    issued = perf_counter()
    test = np.linspace(0, len(value) - 1, min(256, len(value)), dtype=np.int64)
    owner = np.searchsorted(links["ptr"][1:], test, side="right")
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    direct = model.model_ops.embed(net, bits[links["slot"][test]], shifts)
    predicted = (direct * query[owner]).sum(1).cpu().numpy()
    require(np.allclose(predicted, value[test], atol=2e-5, rtol=1e-5), "unverified product pricing")
    with (ROOT / "fresh.f32").open("xb") as f:
        require(f.write(value) == value.nbytes, "truncated price tape")
    return dict(
        binding=binding(pin),
        sha=io.sha(value),
        n=len(value),
        physical=len(bits),
        owners=len(query),
        check=len(test),
        maximum=float(np.max(np.abs(predicted - value[test]))),
        load_s=ready - before,
        price_s=issued - ready,
        check_s=perf_counter() - issued,
    )


def load(pin):
    meta = read_receipt(ROOT / "prices.json", pin)
    source = meta["binding"]["projection"]
    require(meta["binding"] == binding(source), "changed Structure model")
    doc, rows = encode.load(source)
    value = np.fromfile(checked(ROOT / "fresh.f32", meta["sha"]), "<f4")
    require(len(value) == doc["active"] == meta["n"] and np.isfinite(value).all(), "unknown placement")
    return doc, rows, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection")
    input_pin = parser.parse_args().projection
    model.refit_model.configure()
    with usage.Scope() as scope:
        result = run(input_pin)
    result.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "prices.json", result)
