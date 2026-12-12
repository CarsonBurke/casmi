"""Project post-dedup raw drawings once, gather only authorised owner-drawing pairs."""

import argparse
import mmap
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_issue, refit_model, unified_writer
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery import rel_completion_raw_issue as issue
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery.frontier_real import require


def binding(pin):
    return dict(
        products=pin,
        fit=source.STRUCTURE,
        controls=supply.JOINT,
        raw=issue.PIN,
        operator=grammar.digest(__file__),
        kernel=grammar.digest(unified_writer.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def owners(menu, n):
    route = np.searchsorted(menu["owner"], np.arange(n + 1))
    ptr = menu["ptr"][route]
    require(
        len(ptr) == n + 1 and ptr[-1] == len(menu["slots"]) and ptr[0] == 0 and (np.diff(ptr) >= 0).all(),
        "bad owner projection",
    )
    return ptr


@torch.inference_mode()
def price(pin):
    started = perf_counter()
    menu, doc = issue.load(pin)
    query, meta = caps.data(issue.PIN)
    require(meta["roles"] == doc["roles"], "unmatched prices")
    ptr = owners(menu, len(query))
    model = observed_issue.restore()
    packed = np.memmap(
        checked(issue.ROOT / "bits.u8", doc["bits"]),
        mode="c",
        dtype="u1",
        shape=(doc["physical"], supply.pack.bits.WIDTH),
    )
    q = torch.from_numpy(query).cuda()
    bits = torch.empty(packed.shape, device=q.device, dtype=torch.uint8)
    for start in range(0, len(packed), 131072):
        sl = slice(start, start + 131072)
        bits[sl].copy_(torch.from_numpy(packed[sl]))
        packed._mmap.madvise(mmap.MADV_DONTNEED)
    torch.cuda.synchronize()
    ready = perf_counter()
    z = unified_writer.costs(model, q, bits, ptr, menu["slots"]).cpu().numpy()
    require(z.shape == menu["slots"].shape and np.isfinite(z).all(), "unpriced raw proposal")
    with (supply.ROOT / "prices.f32").open("xb") as f:
        f.write(z)
    return dict(
        binding=binding(pin),
        ptr=grammar.sha(ptr),
        ordered=grammar.sha(z),
        physical=len(bits),
        n=len(z),
        load_s=ready - started,
        price_s=perf_counter() - ready,
    )


def load(pin):
    report = source.read_receipt(supply.ROOT / "prices.json", pin)
    menu_pin = report["binding"]["products"]
    require(report["binding"] == binding(menu_pin), "foreign score model")
    menu, doc = issue.load(menu_pin)
    values = np.fromfile(checked(supply.ROOT / "prices.f32", report["ordered"]), "<f4")
    n = sum(doc["roles"][role]["n"] for role in supply.ROLES)
    ptr = owners(menu, n)
    require(
        len(values) == len(menu["slots"]) and np.isfinite(values).all() and grammar.sha(ptr) == report["ptr"],
        "changed assignment",
    )
    return menu, values, doc, ptr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products")
    refit_model.configure()
    with usage.Scope() as scope:
        doc = price(parser.parse_args().products)
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(supply.ROOT / "prices.json", doc)
