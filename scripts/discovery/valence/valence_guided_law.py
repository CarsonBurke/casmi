"""Project the fixed chemistry/ion model onto every directly nominated product."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import valence_global as source
from scripts.discovery import valence_guided_price as issue
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

LAW = source.law
ROOT = issue.ROOT / "law"
PIN = "ef8bfa4ad10b43efef1836a8b8801ba18455df3b9bea27795e386245e4900ef9"
ASSET = "2e5d6da42f151383f5ad39e3812279ff551d2424a5de9b3e82d6d37d6cf60fc4"
ARMS = ("union", "chemistry", "products", "both", "alone")
io = issue.io


def inputs():
    doc = read_receipt(issue.ROOT / "prices.json", PIN)
    require(doc["program"] == digest(issue.__file__) and doc["arms"] == list(issue.ARMS), "changed model")
    release, x = issue.ledger(doc["inputs"])
    data = np.memmap(checked(issue.ROOT / "products" / "data", release["raw"]), mode="r", dtype="<i4")
    native = io.load(issue.ROOT / "native.npz", doc["payload"]).native
    require(len(data) == x.off[-1] and native.shape == x.owner.shape, "unaligned")
    return x, data, native


def training():
    model = read_receipt(source.fit.ROOT / "prices.json", source.LAW)
    require(
        model["code"] == digest(source.fit.__file__) and model["arms"] == list(source.fit.ARMS),
        "changed chemistry",
    )
    bank = io.load(source.ROOT / "transfer" / "chemistry.npz", ASSET)
    vocab = source.restore(bank.tags, bank.frequency)
    carriers = LAW.observed_bridge.carriers()
    require(np.array_equal(carriers, LAW.evidence.match.carriers()), "wrong inventory")
    return vocab, carriers, np.array(model["coef"])


def run():
    start = perf_counter()
    x, data, native = inputs()
    vocab, carriers, beta = training()
    proposed = read_receipt(issue.ROOT / "receipt.json", issue.stage.PIN)
    observations = []
    for role in io.ROLES:
        db, _ = source.src.transfer.incumbent.inputs.catalogue(role)
        require(sha(db.owners) == proposed["reports"][role]["owners"], "owner mismatch")
        observations.append(db.values)
    ions = np.concatenate(observations)
    out = np.empty((len(native), len(ARMS)), np.float32)
    ptr = np.searchsorted(x.owner, np.arange(len(ions) + 1))
    require(ptr[-1] == len(native), "foreign owner")

    def work(j):
        sl = slice(ptr[j], ptr[j + 1])
        if sl.stop == sl.start:
            return
        a = np.zeros((sl.stop - sl.start, LAW.WIDTH), np.float32)
        a[:, 0] = native[sl]
        LAW.project(data, x.off, x.slots[sl], ions[j], carriers, *vocab, 2, a)
        z = (a @ beta.T).astype(np.float32)
        require(np.array_equal(z[:, 0], a[:, 0]), "wrong reference")
        out[sl, :4] = z + x.precursor[sl, None] + np.log(x.weights[sl, -1:])
        out[sl, -1] = z[:, -1]

    first = np.arange(0, len(ions), 64)
    rest = np.setdiff1d(np.arange(len(ions)), first)
    with ThreadPoolExecutor(grant()) as pool:
        work(first[0])
        t = perf_counter()
        list(pool.map(work, first[1:]))
        print("profile", perf_counter() - t, "setup", t - start, flush=True)
        list(pool.map(work, rest))
    require(
        np.isfinite(out).all() and np.array_equal(out[:, 0], native + x.precursor + np.log(x.weights[:, -1])),
        "changed order",
    )
    return dict(
        pin=PIN,
        asset=ASSET,
        program=digest(__file__),
        law=source.LAW,
        arms=ARMS,
        elapsed=perf_counter() - start,
        payload=io.save(ROOT / "prices.npz", scores=out),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        io.publish(ROOT / "receipt.json", scope, **run())
