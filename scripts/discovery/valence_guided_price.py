"""Seal parent evidence and complete graph scores before any answer access."""

import argparse
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import valence_guided_products as stage
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = stage.ROOT
io = stage.io
ARMS = ("direct", "guided", "natural_extra", "uncurated", "union", "native")


def ledger(pin):
    folder = ROOT / "products"
    doc = read_receipt(folder / "receipt.json", pin)
    require(doc["binding"] == stage.binding() and not doc["promotion"], "changed inputs")
    x = io.load(folder / "ledger.npz", doc["payload"])
    require(
        len(x.digest) == len(x.sk) == len(x.off) - 1 == doc["report"]["active"]
        and x.owner.shape == x.mode.shape == x.precursor.shape == x.slots.shape
        and len(x.owner) == doc["report"]["total"]
        and np.all(np.diff(x.owner) >= 0)
        and x.weights.shape == (len(x.owner), 5)
        and ((x.weights > 0) == ((x.mode[:, None] & np.array([1, 2, 4, 8, 15])) != 0)).all(),
        "misaligned offers",
    )
    return doc, x


def score(pin):
    import torch

    from scripts.discovery import observed_writer_query as query
    from scripts.discovery import observed_writer_release as release

    start = perf_counter()
    doc, x = ledger(pin)
    path = checked(ROOT / "products" / "bits", doc["bits"])
    bits = np.memmap(path, dtype=np.uint8, mode="c").reshape(-1, 1152)
    header = read_receipt(ROOT / "receipt.json", stage.PIN)
    require(len(bits) == len(x.digest) and tuple(query.DEV) == io.ROLES, "bad authorities")
    torch.set_float32_matmul_precision("highest")
    with query.reader(query.DEV) as reader:
        reports = reader.proof["reports"]
        for role in query.DEV:
            require(
                reports[role]["owners"] == header["reports"][role]["owners"]
                and reports[role]["n"] == doc["owners"][role],
                "different role",
            )
        ready = perf_counter()
        native = reader(bits, x.owner, x.slots)
        done = perf_counter()
    require(np.isfinite(native + x.precursor).all(), "nonfinite costs")
    return dict(
        inputs=pin,
        authority=release.PINS[query.DEV],
        query=digest(query.__file__),
        program=digest(__file__),
        read_s=ready - start,
        compute_s=done - ready,
        payload=io.save(ROOT / "native.npz", native=native),
        arms=ARMS,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def arms(x, native):
    for i, name in enumerate(ARMS[:-1]):
        take = x.weights[:, i] > 0
        yield name, take, native[take] + x.precursor[take] + np.log(x.weights[take, i])
    yield ARMS[-1], np.ones(len(native), bool), native


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    with usage.Scope() as scope:
        result = score(p.parse_args().pin)
        print(result, flush=True)
        io.publish(ROOT / "prices.json", scope, **result)
