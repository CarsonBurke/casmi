"""Original frozen Structure prices on new measured parent requests, without outcome access."""

from __future__ import annotations

import argparse
import hashlib
import os
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_visible_pack as pack
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_price as model
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = pack.ROOT


def binding(pin):
    return dict(
        packed=pin,
        source=pack.binding(),
        operator=io.digest(__file__),
        checkpoint=model.caps.source.STRUCTURE,
        encoder=io.digest(model.caps.__file__),
        architecture=io.digest(model.observed_issue.__file__),
        embedding=io.digest(model.model_ops.__file__),
        promotion=False,
        oracle_inventory=False,
    )


@torch.inference_mode()
def issue(pin):
    start = perf_counter()
    manifest = read_receipt(ROOT / "packed.json", pin)
    require(manifest["binding"] == pack.binding(), "changed parent stream")
    panel = pack.source.observed_search.load("test", pack.source.RAW)
    require(io.sha(panel.ids) == manifest["owners"] and len(panel) == 400, "different raw projection")
    net = model.observed_issue.restore()
    query = model.caps.query(net, panel)
    with np.load(checked(ROOT / pack.TEMP[0], manifest["layout"]), allow_pickle=False) as f:
        ptr, counts = f["ptr"], f["counts"]
        owners, src, dest = (torch.from_numpy(f[k]).cuda() for k in ("owners", "src", "dest"))
    values = query.new_full((len(dest),), torch.nan)
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    torch.cuda.synchronize()
    ready = perf_counter()
    probes = []
    processed = blocks = 0
    tile = pack.TILE
    chunk = 16 * tile
    rows = manifest["rows"]
    checksum = hashlib.sha256()
    with (ROOT / pack.TEMP[1]).open("rb", buffering=0) as f:
        for i in range(0, rows, chunk):
            h = min(rows - i, chunk)
            nbytes = h * pack.bank.WIDTH
            cpu = np.empty((h, pack.bank.WIDTH), np.uint8)
            require(f.readinto(cpu) == nbytes, "incomplete parent stream")
            checksum.update(cpu)
            os.posix_fadvise(f.fileno(), i * pack.bank.WIDTH, nbytes, os.POSIX_FADV_DONTNEED)
            block = torch.from_numpy(cpu).cuda()
            for b, part in enumerate(block.split(tile), i // tile):
                subset = query[owners[slice(*counts[b : b + 2])]]
                code = model.model_ops.embed(net, part, shifts)
                native = subset @ code.T
                span = slice(*ptr[b : b + 2])
                values[dest[span]] = native.view(-1)[src[span]]
                if b % 19 == 0:
                    probe = src[span][:: max(1, (span.stop - span.start) // 16)]
                    direct = (subset[probe // len(part)] * code[probe % len(part)]).sum(1)
                    probes.append(torch.stack([direct, native.view(-1)[probe]]))
                processed += native.numel()
                blocks += 1
        require(not f.read(1) and checksum.hexdigest() == manifest["bits"], "different parent bytes")
    require(model.model_ops.finite(values) and blocks == len(ptr) - 1, "unknown parent score")
    samples = torch.cat(probes, dim=1)
    require(torch.allclose(*samples, atol=2e-5, rtol=1e-5), "pointwise score mismatch")
    priced = perf_counter()
    data = values.cpu().numpy()
    with (ROOT / "price.f32").open("xb") as f:
        require(f.write(data) == data.nbytes, "short score write")
    return dict(
        binding=binding(pin),
        sha=io.sha(data),
        cells=len(data),
        kernels=blocks,
        expanded=processed,
        checks=samples.size(1),
        discrepancy=float((samples[0] - samples[1]).abs().max()),
        load_s=ready - start,
        price_s=priced - ready,
        dump_s=perf_counter() - priced,
        owners=manifest["owners"],
    )


def load(pin):
    doc = read_receipt(ROOT / "price.json", pin)
    require(doc["binding"] == binding(doc["binding"]["packed"]), "changed inference")
    info, rows, unique = pack.source.load(pack.PIN)
    prices = np.memmap(checked(ROOT / "price.f32", doc["sha"]), dtype="<f4", mode="r")
    require(
        doc["owners"] == info["owners"]
        and len(prices) == doc["cells"] == info["cost"]
        and len(unique) == info["unique"]
        and np.isfinite(prices).all(),
        "different inventory",
    )
    return doc, rows, prices


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    pin = parser.parse_args().pin
    model.refit_model.configure()
    with usage.Scope() as scope:
        doc = issue(pin)
    doc.update(
        scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30
    )
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "price.json", doc)
