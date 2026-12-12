"""Exact FIT-only distributions over distinct representatives of each composition."""

from __future__ import annotations

import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import fit_projection, observed_bank_codec, rel_bank, rel_bank_io
from scripts.discovery import refit_model_data as data
from scripts.discovery.observed_bank_codec import _trailing_zeroes
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_motif_20261212")
BANK = ROOT / "moments"
N = 18_957
BITS = 9216
BLOCK = 16384
# Two certificate-v1 alias pairs present in the FIT owner formula universe.
ALIASES = ((37_652_557, 37_652_610), (37_652_676, 37_653_091))


def binding():
    return dict(
        schema="casmi.discovery.motif.v1",
        producer=data.digest(__file__),
        sources=[
            data.digest(k.__file__) for k in (fit_projection, rel_bank, rel_bank_io, observed_bank_codec)
        ],
        fit=fit_projection.RECEIPT_SHA,
        catalogue=rel_bank.RECEIPT_SHA,
        teacher=[0],
        owners=fit_projection.OWNERS_SHA,
        exclusions=[list(p) for p in ALIASES],
        shape=[N, BITS],
        dtype="<u2",
        allow_promotion=False,
    )


def axis(bank):
    formulas, restore = np.unique(bank.formula, axis=0, return_inverse=True)
    groups = restore.reshape(-1)[bank.group]
    require(
        len(formulas) == N and len(groups) == 70902 and np.array_equal(np.unique(groups), np.arange(N)),
        "incomplete FIT axis",
    )
    return groups


def exceptions(bank):
    ids = np.asarray(ALIASES, dtype=np.int64)
    g = np.searchsorted(bank.rep_start, ids, side="right") - 1
    slot = ids - bank.rep_start[g] + bank.off[g]
    require(
        (g >= 0).all() and (g[:, 0] == g[:, 1]).all() and np.array_equal(rel_bank.sids(bank, slot), ids),
        "unresolved alias",
    )
    return slot[:, 1]


@njit(cache=True, nogil=True)
def count_bits(rows, offsets, out):
    # MSB-first fingerprint bytes in little-endian u64 words.
    for g in range(len(out)):
        for i in range(offsets[g], offsets[g + 1]):
            for j in range(rows.shape[1]):
                value = rows[i, j]
                while value:
                    out[g, j * 64 + (_trailing_zeroes(value) ^ 7)] += 1
                    value &= value - np.uint64(1)


def cuts(off, block):
    """Assign every group to one contiguous worker range, never split a group."""
    lo = 0
    while lo < len(off) - 1:
        hi = int(np.searchsorted(off, int(off[lo]) + block, side="left"))
        hi = min(hi, len(off) - 1)
        yield lo, hi
        lo = hi


def census(bank, profile):
    all_sizes = np.diff(bank.off)
    require(all_sizes.max() <= np.iinfo(np.uint16).max and all_sizes.min() > 0, "count width")
    excluded = exceptions(bank)
    sizes = all_sizes.copy()
    np.subtract.at(sizes, np.searchsorted(bank.off, excluded, side="right") - 1, 1)
    require(int(sizes.sum()) == rel_bank.ROWS - len(ALIASES) and sizes.min() > 0, "bad alias exclusions")
    counts = np.zeros((len(sizes), BITS), np.uint16)
    plan = list(cuts(bank.off, BLOCK))
    if profile:
        plan = plan[::16]
    workers = max(1, grant() - 1)
    buffers = np.empty(
        (workers + 1, max(bank.off[hi] - bank.off[lo] for lo, hi in plan), BITS // 8), dtype=np.uint8
    )
    inflight = deque()
    read = wait = 0.0
    total = 0
    # Compile once before parallel counting.
    count_bits(buffers[0, :0].view(np.uint64), np.zeros(2, np.int64), counts[:1])
    started = perf_counter()
    with rel_bank_io.open_readers(bank.bits) as sources, ThreadPoolExecutor(max_workers=workers) as pool:
        for j, (lo, hi) in enumerate(plan):
            if len(inflight) == len(buffers):
                then = perf_counter()
                inflight.popleft().result()
                wait += perf_counter() - then
            start, stop = bank.off[lo], bank.off[hi]
            chunk = buffers[j % len(buffers), : stop - start]
            then = perf_counter()
            rel_bank_io.direct(bank.bits, sources, start, chunk)
            read += perf_counter() - then
            drop = excluded[(excluded >= start) & (excluded < stop)] - start
            chunk[drop] = 0
            edges = bank.off[lo : hi + 1] - start
            inflight.append(pool.submit(count_bits, chunk.view(np.uint64), edges, counts[lo:hi]))
            total += len(chunk)
            if profile and j % 8 == 0:
                inflight[-1].result()
                pivot = int(np.argmax(np.diff(edges)))
                sample = chunk[edges[pivot] : edges[pivot + 1]]
                expected = sum(
                    np.unpackbits(sample[a : a + 512], axis=1).sum(0) for a in range(0, len(sample), 512)
                )
                require(
                    np.array_equal(counts[lo + pivot], expected), "physical bit order or coverage changed"
                )
        for future in inflight:
            future.result()
    stats = dict(
        workers=workers,
        groups=sum(hi - lo for lo, hi in plan),
        rows=total,
        in_flight_bytes=buffers.nbytes,
        read_s=read,
        wait_s=wait,
        elapsed=perf_counter() - started,
    )
    print("Physical read", stats, flush=True)
    return counts, sizes, stats


def check(counts, sizes):
    require(
        counts.shape == (N, BITS)
        and counts.dtype == np.uint16
        and sizes.shape == (N,)
        and int(sizes.sum()) == rel_bank.ROWS - len(ALIASES)
        and (sizes > 0).all(),
        "invalid census",
    )
    active = 0
    for i in range(0, N, 256):
        c = counts[i : i + 256]
        n = sizes[i : i + 256, None]
        require((c <= n).all() and (c.sum(1) > 0).all(), "incomplete bit population")
        active += int(np.count_nonzero((c > 0) & (c < n)))
    return active


def publish(profile, scope):
    require(not BANK.exists() and not BANK.is_symlink(), "existing census")
    meta = binding()
    bank, _ = rel_bank.open_bank()
    groups = axis(bank)
    counts, sizes, stats = census(bank, profile)
    if profile:
        return
    active = check(counts, sizes)
    require(
        stats["rows"] == len(bank.bits) and stats["groups"] == N and meta == binding(),
        "coverage or policy drift",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "moments"
        stage.mkdir()
        files = {}
        for k, column in (
            ("bits", counts),
            ("sizes", sizes.astype("<i8")),
            ("group", bank.group.astype("<i8")),
        ):
            path = stage / k
            with path.open("xb") as f:
                column.tofile(f)
            files[k] = data.sha(column)
            require(files[k] == data.digest(path), "different emitted column")
        doc = dict(
            binding=meta,
            groups=data.sha(groups),
            files=files,
            stats=stats,
            active=active,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(BANK)
    print("Moments", data.digest(BANK / "receipt.json"), active, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("profile", "issue"))
    args = p.parse_args()
    with usage.Scope() as scope:
        publish(args.command == "profile", scope)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
