"""Verify every supporting edit against the complete proposed drawing and measured composition."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import disk, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import convergent_verify as kernel
from casmi.inverse import local_drawings as drawings
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_support as support
from scripts.discovery import observed_search, unified_graphs
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = support.ROOT
PIN = "450029bb409d1f4e21e53ea792f99b83e575ad72071e62f4e4fbcb774a1c383d"
scan = support.scan
narrow = support.narrow


def binding():
    return dict(
        screen=PIN,
        source=scan.binding(),
        kernel=io.digest(kernel.__file__),
        certificates=io.digest(drawings.__file__),
        prior=io.digest(scan.previous.__file__),
        operator=io.digest(__file__),
        allow_promotion=False,
        oracle_inventory=False,
    )


def replay(path, sid, shift, move, digest):
    def jobs():
        pos = 0
        for index, rule, columns in scan.tasks(sid, shift):
            span = slice(pos, pos + len(index))
            yield index, rule, move[span], digest[span], columns
            pos += len(index)
        require(pos == len(sid), "incomplete native tasks")

    width = np.empty(len(sid), np.int32)
    workers = grant()
    tasks = iter(jobs())
    first = kernel.verify(*next(tasks))
    with path.open("xb", buffering=4 << 20) as f, ThreadPoolExecutor(max_workers=workers) as pool:

        def pieces():
            yield first
            yield from unified_graphs.bounded(pool, tasks, kernel.verify, 4 * workers)

        pos = 0
        for sizes, words in pieces():
            require(f.write(words) == words.nbytes, "short graph write")
            width[pos : pos + len(sizes)] = sizes
            pos += len(sizes)
        require(pos == len(sid) and f.tell() == 4 * width.sum(), "incomplete graph verification")
    return np.memmap(path, mode="r", dtype="<i4"), np.r_[0, width.cumsum()]


def run(tmp):
    before = perf_counter()
    doc, assist = support.load(PIN)
    _, req = scan.source.load(scan.PIN)
    prev, old, _, ptr = narrow.graph.load(scan.previous.PIN)
    require(prev["roles"] == doc["roles"], "different owner axes")
    base = len(old["digest"])
    index, keys = kernel.slots(old["digest"], assist["digest"])
    eq, move, part = kernel.actions(req, assist, index, base)
    sid, shift = req["sid"][eq], req["shift"][eq]
    ready = perf_counter()
    stream, offset = replay(tmp / "verification.i32", sid, shift, move, keys[part])
    expanded = perf_counter()
    grid = observed_search.catalogue()
    group = np.searchsorted(grid.off, sid, side="right") - 1
    expected = grid.formula[group].astype(np.int16) + scan.source.law.DELTA[shift]
    require(drawings.formula_matches(stream, offset, expected, np.arange(len(part))), "wrong formula")
    chosen = np.full(len(keys) - base, -1, np.int64)
    new = part >= base
    chosen[part[new] - base] = np.flatnonzero(new)
    require((chosen >= 0).all(), "missing physical product")
    data, size = drawings.trim(stream, offset, chosen)
    path = tmp / "converged.i32"
    disk.clone(narrow.ROOT / "exact.i32", path)
    require(io.digest(path) == prev["exact"], "changed inherited prefix")
    with path.open("ab") as f:
        require(f.write(data) == data.nbytes, "short product write")
    del data
    final = np.memmap(path, mode="r", dtype="<i4")
    off = np.r_[ptr, ptr[-1] + size.cumsum()]
    require(
        off[-1] == len(final) and scan.previous._matches(stream, offset, final, off, part),
        "nonidentical convergent drawings",
    )
    book = tmp / "verified.npz"
    with book.open("xb") as f:
        np.savez(f, digest=keys, slots=index, offset=off, ptr=assist["ptr"])
    report = dict(
        binding=binding(),
        n=doc["n"],
        roles=doc["roles"],
        base=base,
        physical=len(keys),
        entries=len(index),
        expanded=len(eq),
        paths=len(assist["request"]),
        exact=io.digest(path),
        addresses=io.digest(book),
        load_s=ready - before,
        replay_s=expanded - ready,
        verify_s=perf_counter() - expanded,
    )
    for source in (path, book):
        target = ROOT / source.name
        require(not target.exists(), "output already sealed")
        source.rename(target)
    return report


def load(pin):
    doc = read_receipt(ROOT / "verified.json", pin)
    require(doc["binding"] == binding(), "changed graph verification policy")
    with np.load(checked(ROOT / "verified.npz", doc["addresses"]), allow_pickle=False) as f:
        rows = dict(f)
    raw = np.memmap(checked(ROOT / "converged.i32", doc["exact"]), mode="r", dtype="<i4")
    require(
        rows["ptr"][-1] == len(rows["slots"]) == doc["entries"]
        and rows["offset"][-1] == len(raw)
        and len(rows["offset"]) == len(rows["digest"]) + 1 == doc["physical"] + 1,
        "changed graph identities",
    )
    return doc, rows, raw


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as folder, usage.Scope() as scope:
        result = run(Path(folder))
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("roles", "binding")})
    io.stamp(ROOT / "verified.json", result)
