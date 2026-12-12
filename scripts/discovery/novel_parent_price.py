"""One Structure price per requested parent. A joint, signed physical stream across roles."""

import mmap
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import local_spans
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_bits as bank
from scripts.discovery import observed_issue, refit_model
from scripts.discovery import rel_completion_raw_caps as caps
from scripts.discovery import unified_projection as model_ops
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "60a517ecebe9256abb4fcaeb973eba890796bac1b795ffa2df2704aec944e881"
TILE = 8192
ROOT = bank.ROOT


def binding():
    return dict(
        projection=bank.PIN,
        physical=PIN,
        checkpoint=caps.source.STRUCTURE,
        model=io.digest(observed_issue.__file__),
        layout=io.digest(local_spans.__file__),
        operator=io.digest(model_ops.__file__),
        code=io.digest(__file__),
        fit=False,
        oracle_inventory=False,
        allow_promotion=False,
    )


def spans(doc, data, sid):
    start = first = 0
    parts = []
    for role in bank.issue.supply.ROLES:
        rows = data[role]
        used = np.zeros(len(rows["groups"]), bool)
        used[rows["parent"]] = True
        cols = np.zeros_like(rows["sid"])
        live = np.repeat(used, np.diff(rows["off"]))
        cols[live] = np.searchsorted(sid, rows["sid"][live])
        require(np.array_equal(sid[cols[live]], rows["sid"][live]), "unpriced graph")
        lo = rows["off"][rows["parent"]]
        width = rows["off"][rows["parent"] + 1] - lo
        parts.append((cols, first + lo, width, start + rows["owner"]))
        first += len(cols)
        start += doc["roles"][role]["n"]
    return local_spans.index(*(np.concatenate(x) for x in zip(*parts, strict=True)), start, len(sid), TILE)


def inputs(pin):
    proof = read_receipt(ROOT / "bits.json", pin)
    require(
        proof["binding"] == bank.PIN and proof["code"] == io.digest(bank.__file__), "unverified graph order"
    )
    doc, data, sid = bank.routes()
    query, receipt = caps.data(doc["binding"]["model_query"])
    for role, entry in doc["roles"].items():
        q = receipt["roles"][role]
        require(
            (entry["roster"], entry["raw"], entry["n"]) == (q["owners"], q["raw"], q["n"]),
            "different raw Structure queries",
        )
    require(proof["sids"] == io.sha(sid) and proof["rows"] == len(sid), "wrong parent address roster")
    return doc, data, sid, query, proof


@torch.inference_mode()
def run():
    started = perf_counter()
    doc, data, sid, query, proof = inputs(PIN)
    ptr, counts, live, source, output = spans(doc, data, sid)
    del sid, data
    indexed = perf_counter()
    checkpoint = observed_issue.restore()
    q = torch.from_numpy(query).cuda()
    owners = torch.from_numpy(live).cuda()
    dest = torch.from_numpy(output).cuda()
    src = torch.from_numpy(source).cuda()
    del live, source, output
    price = q.new_full((len(dest),), torch.nan)
    packed = np.memmap(
        checked(ROOT / "parents.u8", proof["bits"]),
        mode="c",
        dtype=np.uint8,
        shape=(proof["rows"], bank.bank.WIDTH),
    )
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    torch.cuda.synchronize()
    ready = perf_counter()
    seen = 0
    probes = []
    for lo in range(0, len(packed), TILE * 16):
        block = torch.from_numpy(packed[lo : lo + TILE * 16]).cuda()
        packed._mmap.madvise(mmap.MADV_DONTNEED)
        for k, chunk in enumerate(block.split(TILE), lo // TILE):
            selected = q[owners[slice(*counts[k : k + 2])]]
            code = model_ops.embed(checkpoint, chunk, shifts)
            native = selected @ code.T
            take = slice(*ptr[k : k + 2])
            price[dest[take]] = native.view(-1)[src[take]]
            if k % 19 == 0:
                probe = src[take][:: max(1, (take.stop - take.start) // 16)]
                explicit = (selected[probe // len(chunk)] * code[probe % len(chunk)]).sum(1)
                probes.append(torch.stack([explicit, native.view(-1)[probe]]))
            seen += native.numel()
        del block
    require(model_ops.finite(price), "unserved parent position")
    sample = torch.cat(probes, dim=1)
    require(torch.allclose(*sample, atol=2e-5, rtol=1e-5), "pointwise price mismatch")
    priced = perf_counter()
    values = price.cpu().numpy()
    with (ROOT / "price.f32").open("xb") as f:
        require(f.write(values) == values.nbytes, "truncated prices")
    return dict(
        binding=binding(),
        n=len(values),
        rows=proof["rows"],
        sha=io.sha(values),
        checks=sample.size(1),
        max_diff=float((sample[0] - sample[1]).abs().max()),
        expanded=seen,
        layout_s=indexed - started,
        load_s=ready - indexed,
        price_s=priced - ready,
        write_s=perf_counter() - priced,
    )


def load(pin):
    proposal = read_receipt(ROOT / "price.json", pin)
    require(proposal["binding"] == binding(), "unverified parent pricing")
    doc, data, sid, query, proof = inputs(PIN)
    tape = np.memmap(checked(ROOT / "price.f32", proposal["sha"]), mode="r", dtype="<f4")
    require(
        len(tape) == proposal["n"] == sum(x["cost"] for x in doc["roles"].values()), "changed price axis"
    )
    return doc, data, tape


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), process=usage.process(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    io.stamp(ROOT / "price.json", doc)
