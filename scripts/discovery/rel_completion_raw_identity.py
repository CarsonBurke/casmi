"""Emit query-independent skeleton witnesses for the raw product bank."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as emit
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_issue as issue
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery.frontier_real import require

PRODUCTS = "bd5662881cfb41b5f3a676e6e08dcaa24355b3e2e6c8f6835045cc0b90c3dfcf"


def drawings(menu, doc):
    ptr = np.r_[0, menu["length"].cumsum()]
    data = np.memmap(checked(issue.ROOT / "exact.i32", doc["exact"]), dtype="<i4", mode="r")
    require(len(data) == ptr[-1] and len(ptr) == doc["physical"] + 1, "wrong physical row offsets")
    return data, ptr


def load(pin):
    report = source.read_receipt(supply.ROOT / "skeleton.json", pin)
    require(
        report["products"] == PRODUCTS
        and report["code"] == grammar.digest(__file__)
        and report["emitter"] == grammar.digest(emit.__file__),
        "changed skeleton",
    )
    return np.fromfile(checked(supply.ROOT / "skeleton.u64", report["sha"]), "<u8")


def project():
    menu, doc = issue.load(PRODUCTS)
    raw, ptr = drawings(menu, doc)
    block = 16384
    start = perf_counter()

    def tile(a):
        return emit.skeletons(raw, ptr[a : a + block + 1])

    first = tile(0)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        result = np.concatenate([first, *pool.map(tile, range(block, len(ptr) - 1, block))])
    require(len(result) == doc["physical"], "invalid skeleton count")
    with (supply.ROOT / "skeleton.u64").open("xb") as f:
        f.write(result)
    ready = perf_counter()
    ids = np.linspace(0, len(result) - 1, 256, dtype=int)
    texts = emit.literals(raw, ptr, ids, 1)
    spelled = perf_counter()
    words = chem.metric_keys([s or None for s in texts], workers=1)
    return dict(
        products=PRODUCTS,
        code=grammar.digest(__file__),
        emitter=grammar.digest(emit.__file__),
        sha=grammar.sha(result),
        unknown=int((result == 0).sum()),
        spelled=int(sum(bool(s) for s in texts)),
        keyed=int((words != b"").sum()),
        projection_s=ready - start,
        spell_s=spelled - ready,
        key_s=perf_counter() - spelled,
        allow_promotion=False,
        oracle_inventory=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = project()
    report.update(usage=usage.process(), scope=scope.report())
    print(report)
    grammar.stamp(supply.ROOT / "skeleton.json", report)
