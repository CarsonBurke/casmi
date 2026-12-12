"""Price each physical product by the identical Structure call used for earlier raw generation."""

import argparse
import mmap
import os
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_encode as encoding
from scripts.discovery import novel_parent_price as prices
from scripts.discovery import unified_writer
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = prices.ROOT


def binding(pin):
    return dict(
        product=pin,
        model=prices.binding(),
        encoder=io.digest(encoding.__file__),
        operator=io.digest(unified_writer.__file__),
        code=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


@torch.inference_mode()
def score(pin):
    before = perf_counter()
    doc, rows = encoding.load(pin)
    proposal = read_receipt(ROOT / "drawings.json", encoding.PIN)
    query, receipt = prices.caps.data(prices.bank.issue.binding()["model_query"])
    require(len(query) == doc["n"] == len(rows["ptr"]) - 1, "query offsets changed")
    for role, axis in proposal["roles"].items():
        meta = receipt["roles"][role]
        require(
            (axis["raw"], axis["roster"], axis["n"]) == (meta["raw"], meta["owners"], meta["n"]),
            "wrong query axis",
        )
    model = prices.observed_issue.restore()
    q = torch.from_numpy(query).cuda()
    with checked(ROOT / "product.u8", doc["bits"]).open("rb") as f:
        packed = np.memmap(f, mode="c", dtype="u1", shape=(doc["physical"], encoding.pack.bits.WIDTH))
        bits = torch.empty(packed.shape, device=q.device, dtype=torch.uint8)
        for start in range(0, len(packed), 65536):
            sl = slice(start, start + 65536)
            bits[sl].copy_(torch.from_numpy(packed[sl]))
            packed._mmap.madvise(mmap.MADV_DONTNEED)
            os.posix_fadvise(f.fileno(), start * packed.shape[1], packed[sl].nbytes, os.POSIX_FADV_DONTNEED)
    torch.cuda.synchronize()
    ready = perf_counter()
    value = unified_writer.costs(model, q, bits, rows["ptr"], rows["slots"]).cpu().numpy()
    require(value.shape == rows["slots"].shape and np.isfinite(value).all(), "unpriced candidate")
    priced = perf_counter()
    test = np.linspace(0, len(value) - 1, 256, dtype=np.int64)
    owners = np.searchsorted(rows["ptr"][1:], test, side="right")
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    ref = prices.model_ops.embed(model, bits[rows["slots"][test]], shifts)
    direct = (ref * q[owners]).sum(1).cpu().numpy()
    require(np.allclose(direct, value[test], atol=2e-5, rtol=1e-5), "product score mismatch")
    with (ROOT / "score.f32").open("xb") as f:
        require(f.write(value) == value.nbytes, "incomplete product scores")
    return dict(
        binding=binding(pin),
        sha=io.sha(value),
        n=len(value),
        owners=len(query),
        maximum=float(np.max(np.abs(direct - value[test]))),
        load_s=ready - before,
        score_s=priced - ready,
        check_s=perf_counter() - priced,
    )


def load(pin):
    meta = read_receipt(ROOT / "score.json", pin)
    index = meta["binding"]["product"]
    require(meta["binding"] == binding(index), "unverified scoring policy")
    data, rows = encoding.load(index)
    value = np.fromfile(checked(ROOT / "score.f32", meta["sha"]), dtype="<f4")
    require(len(value) == meta["n"] == len(rows["slots"]), "unexpected score shape")
    return data, rows, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    prices.refit_model.configure()
    with usage.Scope() as scope:
        result = score(parser.parse_args().pin)
    result.update(scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(result)
    io.stamp(ROOT / "score.json", result)
