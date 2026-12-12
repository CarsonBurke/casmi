"""Reconcile existing and new parent edits on blind visible inputs, before exact validation."""

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_visible_select as selected
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_support as support
from scripts.discovery import novel_convergence_verify as proof
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "265246a0047033abbcd8de7cfeec71856ab2890f9e58c7eaa3d30d33816610d2"
ROOT = selected.ROOT
scan = support.scan
pack = selected.price.pack


def binding():
    return dict(
        selection=PIN,
        scan=scan.binding(),
        old=proof.PIN,
        old_operator=io.digest(support.__file__),
        prior_tape=scan.PIN,
        join=io.digest(support.kernel.__file__),
        operator=io.digest(__file__),
        promotion=False,
        diagnostics_only=True,
    )


def release():
    price = read_receipt(ROOT / "price.json", selected.PIN)
    receipt = read_receipt(ROOT / "packed.json", price["binding"]["packed"])
    # No derived graph result depends on these scratch files.
    held = [ROOT / name for name in pack.TEMP]
    if not any(p.exists() for p in held):
        return 0
    confirmed = [checked(p, receipt[k]) for p, k in zip(held, ("layout", "bits"), strict=True)]
    size = sum(p.stat().st_size for p in confirmed)
    for p in confirmed:
        p.unlink()
    return size


def old_actions(shared):
    doc = read_receipt(support.ROOT / "candidates.json", proof.PIN)
    screen = doc["binding"]["screen"]
    require(doc["binding"] == support.binding(screen), "untrusted action authority")
    _, old = scan.source.load(scan.PIN)
    layer, offset, width, *tapes = support.sources(old, screen)
    length = width[shared]
    start = np.r_[0, np.cumsum(length, dtype=np.int64)]
    stream = np.empty((start[-1], 2), np.uint64)
    for j, tape in enumerate(tapes):
        chosen = np.flatnonzero(layer[shared] == j)
        k = shared[chosen]
        sizes = width[k]
        lo = np.cumsum(sizes, dtype=np.int64) - sizes
        local = np.arange(sizes.sum()) - np.repeat(lo, sizes)
        stream[local + np.repeat(start[chosen], sizes)] = tape[local + np.repeat(offset[k], sizes)]
    return length, start[:-1], stream


def votes(rows, new, work, sizes):
    old = np.flatnonzero(rows["reused"] >= 0)
    width = np.zeros(len(rows["sid"]), np.int32)
    start = np.zeros(len(width), np.int64)
    width[old], start[old], previous = old_actions(rows["reused"][old])
    width[work] = sizes
    start[work] = np.cumsum(sizes, dtype=np.int64) - sizes
    layer = (rows["reused"] < 0).astype(np.int8)
    empty = np.empty(0, np.uint64)
    assert len(work) + len(old) == len(width)

    def join(i):
        return support.kernel.join(
            rows["ptr"][i],
            rows["ptr"][i + 1],
            rows["eq"],
            rows["score"],
            rows["skeleton"],
            layer,
            start,
            width,
            previous,
            new,
            new,
            0,
            empty,
        )

    answers = [join(0)]
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        answers.extend(pool.map(join, range(1, len(rows["ptr"]) - 1)))
    digest, prior, counts, opportunity, request, move = (
        np.concatenate([r[i] for r in answers]) for i in range(6)
    )
    ptr = np.r_[0, np.cumsum([len(r[0]) for r in answers])]
    path = np.r_[0, counts[:, 0].cumsum()]
    stats = np.array([r[-1] for r in answers]).sum(0)
    require(
        len(request) == len(move) == path[-1]
        and (counts[:, -1] >= 2).all()
        and (prior < 0).all()
        and np.array_equal(
            np.searchsorted(rows["ptr"][1:], request, side="right"),
            np.repeat(np.arange(len(ptr) - 1), np.diff(path[ptr])),
        ),
        "crossed visible action axes",
    )
    return dict(
        ptr=ptr,
        path=path,
        digest=digest,
        counts=counts,
        opportunity=opportunity,
        request=request,
        move=move,
        legal=width,
    ), dict(
        raw=int(stats[0]),
        merged=stats[1:].tolist(),
        proposals=len(digest),
        actions=len(request),
        slots=int((np.diff(ptr) > 0).sum()),
        reused_actions=len(previous),
        levels=(counts[:, -1, None] >= np.array([2, 3, 4, 5, 10, 20])).sum(0).tolist(),
    )


def issue(tmp):
    start = perf_counter()
    info, rows = selected.load(PIN)
    removed = release()
    require((rows["narrow"] < 0).all(), "singleton reuse needs separate stream")
    work = np.flatnonzero(rows["reused"] < 0)
    require(len(work) == info["new"], "wrong expansion count")
    ready = perf_counter()
    path = tmp / "fresh.u64"
    sizes, report = scan.scan(path, rows, work)
    print("expanded", report, flush=True)
    new = np.memmap(path, dtype="<u8", mode="r").reshape(-1, 2)
    require(len(new) == sizes.sum() and len(sizes) == len(work), "broken move stream")
    expanded = perf_counter()
    record, stats = votes(rows, new, work, sizes)
    address = tmp / "screen.npz"
    with address.open("xb") as f:
        np.savez(f, **record)
    doc = dict(
        binding=binding(),
        owners=info["owners"],
        sha=io.digest(address),
        retired=removed,
        expansion=report,
        votes=stats,
        load_s=ready - start,
        expansion_s=expanded - ready,
        merge_s=perf_counter() - expanded,
    )
    for p in (path, address):
        require(not (ROOT / p.name).exists(), "previous visible release")
        p.rename(ROOT / p.name)
    return doc


def load(pin):
    doc = read_receipt(ROOT / "screen.json", pin)
    require(doc["binding"] == binding(), "different visible expansion")
    with np.load(checked(ROOT / "screen.npz", doc["sha"]), allow_pickle=False) as f:
        packed = dict(f)
    require(
        packed["ptr"][-1] == doc["votes"]["proposals"] and packed["path"][-1] == doc["votes"]["actions"],
        "shifted graph positions",
    )
    return doc, packed


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as tmp, usage.Scope() as scope:
        doc = issue(io.Path(tmp))
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "screen.json", doc)
