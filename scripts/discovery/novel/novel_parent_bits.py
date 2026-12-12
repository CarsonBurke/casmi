"""Gather a one-use Structure stream for the union of the requested parent rows."""

import hashlib
import os
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_issue as issue
from scripts.discovery import observed_bank as bank
from scripts.discovery import observed_bank_io as stream
from scripts.discovery import observed_search
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "03014ac902e5a2f330d029dee24ae891038a184a42d4b8aaa684d16ae7dc8a65"
ROOT = issue.ROOT


def routes():
    doc = read_receipt(ROOT / "issue.json", PIN)
    require(
        doc["binding"] == issue.binding() and doc["code"] == io.digest(issue.__file__), "changed issue"
    )
    data, wanted = {}, []
    for role in issue.supply.ROLES:
        info = doc["roles"][role]
        path = ROOT / (role + ".npz")
        with np.load(checked(path, info["lookup"]), allow_pickle=False) as arrays:
            rows = dict(arrays)
        data[role] = rows
        used = np.zeros(len(rows["groups"]), bool)
        used[rows["parent"]] = True
        blocked = observed_search.exclusions(role)
        require(
            io.sha(blocked) == info["mask"]
            and len(rows["sid"]) == info["physical"]
            and np.all(rows["sid"][1:] > rows["sid"][:-1])
            and not np.isin(rows["sid"], blocked).any()
            and np.all(rows["owner"][1:] >= rows["owner"][:-1])
            and int(np.diff(rows["off"])[rows["parent"]].sum()) == info["cost"],
            "different owner or mask",
        )
        mine = rows["sid"][np.repeat(used, np.diff(rows["off"]))]
        require(len(mine) == info["unique"], "different address count")
        wanted.append(mine)
    return doc, data, np.union1d(*wanted)


def addresses(grid, sid):
    """Convert physical sids to logical representative-only offsets and verify the inverse."""
    group = np.searchsorted(grid.off, sid, side="right") - 1
    relative = sid - grid.off[group]
    require(np.all((relative >= 0) & (relative < grid.reps[group])), "non-representative parent")
    compact = np.r_[0, np.cumsum(grid.reps, dtype=np.int64)]
    logical = (compact[group] + relative).astype(np.int32)
    index = np.searchsorted(compact, logical, side="right") - 1
    require(
        np.array_equal(grid.off[index] + logical - compact[index], sid)
        and np.all(logical[1:] > logical[:-1]),
        "logical addresses changed",
    )
    return logical


def run():
    start = perf_counter()
    doc, data, sid = routes()
    del data
    logical = addresses(observed_search.catalogue(), sid)
    table = bank.index(bank.ROOT, doc["binding"]["authority"])
    bits = bank.Packed(table, logical, False)
    ready = perf_counter()
    scratch = ROOT / "parents.u8"
    count = blocks = 0
    seen = hashlib.sha256()
    buffer = np.empty((bank.TILE, bank.WIDTH), np.uint8)
    with scratch.open("xb", buffering=0) as target:
        for window in stream.blocks(bits, 0, len(bits), workers=grant()):
            block, a, b, _ = window
            require(a == count, "physical hole")
            part = buffer[: b - a]
            stream.transfer(bits, window, part, a, b)
            seen.update(part)
            require(target.write(part) == part.nbytes, "incomplete parent stream")
            count = b
            blocks += 1
            if blocks % 512 == 0:
                begin = int(table.off[max(0, block - 768)])
                end = int(table.off[block + 1])
                with table.file.open("rb", buffering=0) as reader:
                    os.posix_fadvise(reader.fileno(), begin, end - begin, os.POSIX_FADV_DONTNEED)
            if blocks % 2048 == 0:
                print(blocks, count, perf_counter() - ready, flush=True)
    require(count == len(sid) and scratch.stat().st_size == count * bank.WIDTH, "short write")
    return dict(
        binding=PIN,
        code=io.digest(__file__),
        sids=io.sha(sid),
        logical=io.sha(logical),
        rows=len(sid),
        blocks=blocks,
        bits=seen.hexdigest(),
        load_s=ready - start,
        issue_s=perf_counter() - ready,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print(result)
    io.stamp(ROOT / "bits.json", result)
