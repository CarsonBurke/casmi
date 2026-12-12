"""Development-only emission of reachable balanced rooted-fragment logits."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_portable_proof as proof
from scripts.discovery import inverse_writer as io
from scripts.discovery.observed_bundle import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = proof.ROOT
PLAN = "1021ad54b35d2c02bc39f6bf71d3311e134b0c0e8d48998c05e9f0016097a087"


def binding():
    return dict(
        plan=PLAN,
        operator=io.digest(__file__),
        query=proof.query.binding(proof.query.DEV),
        recipe=proof.binding(),
        may_submit=False,
    )


def issue():
    start = perf_counter()
    requests, _ = proof.load(PLAN)
    with proof.query.reader(pin=proof.QUERY) as scorer:
        ready = perf_counter()
        values = proof.op.project(proof.assets.ASSET, proof.ASSET, requests, scorer)
        done = perf_counter()
    target = ROOT / "caps.npy"
    with target.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    return dict(
        binding=binding(),
        sha=io.digest(target),
        size=len(values),
        minimum=float(values.min()),
        maximum=float(values.max()),
        load_s=ready - start,
        project_s=done - ready,
        publish_s=perf_counter() - done,
    )


def load(pin):
    doc = read_receipt(ROOT / "caps.json", pin)
    require(doc["binding"] == binding(), "foreign cap logits")
    y = np.load(checked(ROOT / "caps.npy", doc["sha"]), mmap_mode="r", allow_pickle=False)
    p, _ = proof.load(PLAN)
    require(y.shape == p.addresses.shape and y.dtype == np.float32, "missing measured cap logits")
    return p, y


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    with usage.Scope() as scope:
        doc = issue()
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    io.stamp(ROOT / "caps.json", doc)
