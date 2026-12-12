"""Restore only the temporary capped scores, authenticated against the original Structure release."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import panel_nested, refit_model
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_completion_20261212")
FRAGMENTS = "684d59d83a4c5b7c247f1625c882a0e28f233888fefa41f756a87cfb84a7cec3"
PRICES = "8e769294ececcdc78cdd900f9d658931abf90671be728d902399f80f0c227686"


def release():
    doc = source.fragment_receipt("structure", FRAGMENTS)
    require(doc["binding"]["fit"] == source.STRUCTURE, "unexpected generator")
    return doc


def queries():
    path = checked(source.ROOT / "structure" / "encoded.f32", release()["query"])
    return np.fromfile(path, "<f4").reshape(1470, source.WIDTH)


def scores():
    path = checked(ROOT / "caps.f32", release()["fragments"])
    return np.memmap(path, mode="r", dtype="<f4", shape=(1470, source.p.SIZE))


@torch.inference_mode()
def run():
    start = perf_counter()
    model = source.network("structure", source.STRUCTURE, panel_nested.Plan())
    q = torch.from_numpy(queries()).cuda()
    p = source.p
    pack = torch.from_numpy(p.fragments.verified()).cuda()
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    values = q.new_empty((len(q), p.SIZE))
    torch.cuda.synchronize()
    ready = perf_counter()
    for lo in range(0, p.SIZE, p.TILE):
        part = slice(lo, lo + p.TILE)
        values[:, part] = q @ p.embed(model, pack[part], shifts).T
    require(p.finite(values), "missing fragment prices")
    projected = perf_counter()
    ROOT.mkdir(exist_ok=False)
    path = ROOT / "caps.f32"
    with path.open("xb") as f:
        for part in values.split(64):
            f.write(part.cpu().numpy())
    checked(path, release()["fragments"])
    return dict(
        original=FRAGMENTS,
        restored=release()["fragments"],
        loader=grammar.digest(__file__),
        load_s=ready - start,
        project_s=projected - ready,
        save_s=perf_counter() - projected,
        allow_promotion=False,
    )


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "caps.json", doc)
