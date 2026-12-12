"""One frozen Structure pass on the sealed, complete H-exchange proposals."""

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
from scripts.discovery import rel_completion_raw_shift_pack as pack
from scripts.discovery.frontier_real import require

ROOT = pack.screen.ROOT


def binding(pin):
    return dict(
        products=pin,
        fit=source.STRUCTURE,
        index=pack.screen.PIN,
        code=grammar.digest(__file__),
        inputs=pack.prior.PIN,
        kernel=grammar.digest(unified_writer.__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


@torch.inference_mode()
def issue(pin):
    t = perf_counter()
    menu, doc = pack.load(pin)
    selected = pack.screen.load(pack.PIN)
    q, meta = pack.prior.caps.data(pack.prior.PIN)
    ptr = selected["ptr"]
    require(
        len(q) + 1 == len(ptr)
        and np.array_equal(selected["owner"], np.arange(len(q)))
        and np.array_equal(menu["action"][menu["back"]], selected["action"]),
        "unexpected inverse assignment",
    )
    model = observed_issue.restore()
    query = torch.as_tensor(q, device="cuda")
    archive = checked(pack.ROOT / "bits.u8", doc["files"]["bits.u8"])
    mapped = np.memmap(archive, mode="c", dtype="u1", shape=(doc["unique"], pack.WIDTH))
    valid = np.diff(menu["ptr"]) > 0
    ids = np.flatnonzero(valid)
    require(len(ids) + doc["refused"] == len(mapped), "different canonical refusals")
    bits = torch.empty((len(ids), pack.WIDTH), dtype=torch.uint8, device="cuda")
    for start in range(0, len(bits), 65536):
        sl = slice(start, start + 65536)
        bits[sl].copy_(torch.from_numpy(mapped[ids[sl]]))
        mapped._mmap.madvise(mmap.MADV_DONTNEED)
    torch.cuda.synchronize()
    ready = perf_counter()
    used = valid[menu["back"]]
    liveptr = np.r_[0, used.cumsum()][ptr]
    slots = np.cumsum(valid, dtype=np.int32)[menu["back"][used]] - 1
    z = np.full(len(used), -np.inf, np.float32)
    z[used] = unified_writer.costs(model, query, bits, liveptr, slots).cpu().numpy()
    require(z.shape == selected["action"].shape and np.array_equal(np.isfinite(z), used), "unpriced actions")
    end = perf_counter()
    with (ROOT / "costs.f32").open("xb") as f:
        f.write(z)
    return dict(
        binding=binding(pin),
        roles=meta["roles"],
        ptr=grammar.sha(ptr),
        sha=grammar.sha(z),
        n=len(z),
        physical=len(bits),
        load_s=ready - t,
        price_s=end - ready,
    )


def load(pin):
    doc = source.read_receipt(ROOT / "costs.json", pin)
    require(doc["binding"] == binding(doc["binding"]["products"]), "foreign inverse")
    values = np.fromfile(checked(ROOT / "costs.f32", doc["sha"]), "<f4")
    menu, _ = pack.load(doc["binding"]["products"])
    selected = pack.screen.load(pack.PIN)
    require(
        len(values) == len(menu["back"]) == len(selected["action"])
        and grammar.sha(selected["ptr"]) == doc["ptr"],
        "unmatched inverse slots",
    )
    return selected, menu, values, doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("products")
    args = p.parse_args()
    refit_model.configure()
    with usage.Scope() as scope:
        doc = issue(args.products)
    doc.update(scope=scope.report(), usage=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "costs.json", doc)
