"""Verify the streamed deployment fold against all separately scored 40852 offers."""

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery import observed_writer_c_rank as rank
from scripts.discovery.observed_bundle import require
from scripts.discovery.refit_model_data import digest, sha

PIN = "de8e952fdc832c5de4cf59bd86fe9a18ce0a64a4d85eddffbd745efe82838d24"


def replay(req, ledger, bits, scorer):
    stream = io.writer.Projection(req, scorer)
    order = np.argsort(req.group, kind="stable")
    _, first = np.unique(req.group[order], return_index=True)
    offset = 0
    for group in np.split(order, first[1:]):
        result = {j: (ledger.slots[slice(*ledger.cut[j : j + 2])] - offset, None) for j in group}
        count = max((row.max(initial=-1) + 1 for row, _ in result.values()), default=0)
        if count:
            require(all(row.min(initial=0) >= 0 for row, _ in result.values()), "misaligned group axis")
            stream(bits[offset : offset + count], result)
            offset += count
    require(offset == len(bits), "incomplete stream")
    return stream.finish()


@torch.inference_mode()
def run():
    root = io.ROOT / "test"
    score = io.read(root, "score", "test", PIN)
    built = io.read(root, "build", "test", score["upstream"])
    prepared, req, ledger, raw, _ = rank.inputs(root, "test", PIN)
    require(digest(root / "bits.u8") == built["bits"], "changed features")
    bits = np.memmap(root / "bits.u8", mode="r", dtype="u1", shape=(built["physical"], 1152))
    torch.set_float32_matmul_precision("highest")
    with io.query.reader(io.query.TEST) as scorer:
        require(scorer.proof["reports"]["test"]["owners"] == prepared["owners"], "different roster")
        start = perf_counter()
        prices = replay(req, ledger, bits, scorer)
    require(np.array_equal(prices, raw), "changed streamed scores")
    return dict(
        values=sha(prices),
        count=len(prices),
        seconds=perf_counter() - start,
        producer=digest(__file__),
        writer=digest(io.writer.__file__),
        source=PIN,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    path = io.ROOT / "test" / "stream.json"
    with path.open("x") as f:
        io.json.dump(doc, f, indent=2)
    print(digest(path), doc)
