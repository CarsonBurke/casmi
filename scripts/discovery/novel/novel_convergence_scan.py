"""Stream canonical graph identities in the portable native parent order and retain compact moves."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import convergent_products as kernel
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_select as source
from scripts.discovery import novel_parent_encode as previous
from scripts.discovery import observed_sites, unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "3409674ede37c6b1487ccf4932e5d79e48dc1db3c51474a552b64879ddc09b7a"
ROOT = source.ROOT
STEP = 384
native = source.graph.native


def binding():
    return dict(
        requests=PIN,
        old=previous.PIN,
        native=native.GRAPH_PIN,
        operator=io.digest(__file__),
        products=io.digest(kernel.__file__),
        loader=io.digest(observed_sites.__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


def profile_mask(sid):
    """Systematically straddle the whole mass axis without rereading measured blocks."""
    return (sid // observed_sites.TILE) % 32 == 11


def prior(rows):
    """Use one old contributing query's complete action set for each repeated equation."""
    _, old = source.selection.load(source.graph.PIN)
    _, ledger, _, _ = source.graph.load(previous.PIN)
    indices = np.flatnonzero(rows["reused"] >= 0)
    which = old["block"][rows["reused"][indices]]
    lookup = np.full(len(old["owner"]), -1, np.int32)
    lookup[which] = np.arange(len(indices))
    eq = lookup[ledger["request"]]
    keep = np.flatnonzero(eq >= 0)
    key = ledger["digest"][ledger["graph"][keep]]
    order = np.lexsort((key, eq[keep]))
    chosen = keep[order]
    packed = (ledger["move"][chosen].astype("<u2") + np.uint16(1)).view("<u8").ravel()
    data = np.column_stack([key[order], packed])
    width = np.bincount(eq[chosen], minlength=len(indices))
    return indices, width, data


def tasks(sid, shift):
    unique, inv = np.unique(sid, return_inverse=True)
    inv = inv.ravel()
    start = np.searchsorted(sid, unique)
    start = np.r_[start, len(sid)]
    for sl, table in observed_sites.ordered(native.GRAPH, unique, native.GRAPH_PIN):
        for i in range(start[sl.start], start[sl.stop], STEP):
            end = min(start[sl.stop], i + STEP)
            yield inv[i:end] - sl.start, shift[i:end], table


def process(*args):
    t = perf_counter()
    a, b, c, refused = kernel.process(*args)
    return a, b, c, refused, perf_counter() - t


def scan(path, rows, indices):
    jobs = iter(tasks(rows["sid"][indices], rows["shift"][indices]))
    sizes = np.zeros(len(indices), np.int32)
    digest = hashlib.sha256()
    workers = grant()
    position = actions = progress = refused = 0
    start = perf_counter()
    first = process(*next(jobs))
    warm = perf_counter()
    summed = 0
    with path.open("xb", buffering=4 << 20) as f, ThreadPoolExecutor(max_workers=workers) as pool:

        def groups():
            yield first
            yield from unified_graphs.bounded(pool, jobs, process, workers * 4)

        for n, chunk, total, missed, elapsed in groups():
            refused += missed
            sizes[position : position + len(n)] = n
            position += len(n)
            actions += total
            summed += elapsed
            if len(chunk):
                require(f.write(chunk) == chunk.nbytes, "incomplete product chunk")
                digest.update(chunk)
            if position - progress >= 200000:
                print(
                    "equations",
                    position,
                    "raw",
                    actions,
                    "wall s",
                    round(perf_counter() - start, 3),
                    flush=True,
                )
                progress = position
        require(position == len(indices) and f.tell() == sizes.sum() * 16, "incomplete role expansion")
    return sizes, dict(
        equations=len(indices),
        actions=actions,
        refused=refused,
        products=int(sizes.sum()),
        sha=digest.hexdigest(),
        distinct_work_s=summed,
        warmup_s=warm - start,
        stream_s=perf_counter() - warm,
    )


def run(profile, tmp):
    start = perf_counter()
    doc, rows = source.load(PIN)
    measured = profile_mask(rows["sid"])
    fresh = rows["reused"] < 0
    selection = measured & fresh if profile is None else ~measured & fresh
    name = "profile" if profile is None else "screen"
    if profile is not None:
        checked_indices, _, _, _ = load("profile", profile)
        require(np.array_equal(checked_indices, np.flatnonzero(measured & fresh)), "wrong profile slice")
    selected = np.flatnonzero(selection)
    work = selected
    if profile is None:
        old, width, pre = prior(rows)
        candidates = np.flatnonzero(measured[old])
        check = candidates[np.linspace(0, len(candidates) - 1, 256, dtype=int)]
        work = np.sort(np.r_[selected, old[check]])
    ready = perf_counter()
    path = tmp / (name + ".u64")
    index = tmp / (name + ".npz")
    sizes, report = scan(path, rows, work)
    if profile is None:
        # Preserve the compatibility controls for verification. The complete
        # screen always reuses all old products, never the duplicate checks.
        ref = np.r_[0, width.cumsum()]
        part = np.r_[0, sizes.cumsum()]
        actual = np.memmap(path, mode="r", dtype="<u8").reshape(-1, 2)
        for k, j in zip(check, np.searchsorted(work, old[check]), strict=True):
            require(
                np.array_equal(pre[ref[k] : ref[k + 1], 0], actual[part[j] : part[j + 1], 0]),
                "native product drift",
            )
        report.update(verified=len(check), control_drawings=int(width[check].sum()), old_products=len(pre))
    with index.open("xb") as fp:
        np.savez(fp, work=work.astype(np.int32), sizes=sizes, selected=selection[work])
    report.update(
        index=io.digest(index),
        binding=binding(),
        load_s=ready - start,
        profile=profile,
        active=len(selected),
        name=name,
        owners=doc["n"],
        remains=int(fresh.sum() - len(selected)) if profile is None else 0,
    )
    for src in (index, path):
        dst = ROOT / src.name
        require(not dst.exists(), "already committed")
        src.rename(dst)
    return report


def load(name, pin):
    doc = read_receipt(ROOT / (name + ".json"), pin)
    contract = binding()
    if name == "profile" and pin == "322a548c180e1cbe02e9b3c86c788522a68ab878b04a02addd5e9f1c06772d95":
        # The first profile failed on any refused product. Its complete output
        # has no such rows and is identical under the counted-exclusion rule.
        contract.update(
            operator="2af25eaa81a5911c13c618a6dadb64dfdad8fc99dc0ffe590f6027ce23631b58",
            products="10fb0e441c3d0f0b00a03d0e9bff78aae0706f4aff93e5fbe2422aee91c620f0",
        )
    require(doc["binding"] == contract and doc["name"] == name, "changed screen")
    with np.load(checked(ROOT / (name + ".npz"), doc["index"]), allow_pickle=False) as f:
        work, sizes, selected = f["work"], f["sizes"], f["selected"]
    ptr = np.r_[0, sizes.cumsum()]
    rows = np.memmap(checked(ROOT / (name + ".u64"), doc["sha"]), mode="r", dtype="<u8").reshape(-1, 2)
    require(
        len(work) == len(sizes) == doc["equations"] and ptr[-1] == len(rows) == doc["products"],
        "unknown action order",
    )
    return work[selected], ptr[:-1][selected], sizes[selected], rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    args = parser.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp, usage.Scope() as scope:
        report = run(args.profile, Path(tmp))
    report.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in report.items() if k != "binding"})
    io.stamp(ROOT / (report["name"] + ".json"), report)
