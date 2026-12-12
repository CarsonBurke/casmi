"""One mounted graph scan for both primary and two-boundary ion evidence.

build(root, sid, pin, values) returns (virtual, two). Feed the same virtual
query indices to both model stores. Restore response corrections through
virtual.restore before comparing offers in different carrier groups. The
original measured tuples remain in virtual.source.values. Only the virtual
profile carries measured events.
"""

from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_build as codec
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as modal
from scripts.discovery import observed_sites as native
from scripts.discovery import observed_two_channel as secondary
from scripts.discovery.observed_sites import require


def _tile(span, cols):
    n = span.stop - span.start
    require(n > 0 and n == len(cols["status"]), "bad native slice")
    rows = np.arange(n, dtype=np.int32)
    sites = bridge.rel_sites.encode(cols, rows)
    first, _ = bridge.graph._part(rows, np.full(n, -1, np.int32), cols, None, False)
    padded = np.zeros((n + 1, 24), np.uint8)
    padded[1:] = first.whole
    empty = codec.cache.Prefix.empty(n + 1)
    off, ring, group, exposure = codec.graph.block(
        *(cols[k] for k in codec.ARGS),
        rows,
        rows + 1,
        padded,
        np.r_[np.int32(0), first.cut_off],
        empty.row,
        empty.prefix,
        empty.low,
        empty.high,
    )
    return span, sites, first, k2.Inventory(off, ring, group, exposure)


def _project(chunks, workers):
    """Overlap one sequential verified tile reader with bounded native transforms."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for span, cols in chunks:
            pending.append(pool.submit(_tile, span, cols))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for task in pending:
            yield task.result()


def drawings(root, sid, pin, *, workers=None):
    """Sorted physical ids, including pad -1, to aligned site and incidence tables."""
    count = min(4, grant()) if workers is None else min(workers, grant())
    n = len(sid)
    require(count > 0 and n and sid[0] == -1, "expected positive workers and drawing pad")
    sites = np.zeros((n, 48, 8), np.uint8)
    whole = np.zeros((n, 24), np.uint8)
    exposure = np.zeros((n, 2), np.int32)
    cut_off = np.zeros(n + 1, np.int32)
    ring_off = np.zeros(n + 1, np.int32)
    cuts, masks = [np.empty((0, 24), np.uint8)], [np.empty((0, 2), np.uint64)]
    rings, groups = [np.empty((0, 24), np.uint8)], [np.empty(0, np.uint8)]
    done = 1
    chunks = native.ordered(root, sid[1:], pin)
    for span, local, first, second in _project(chunks, count):
        lo, hi = span.start + 1, span.stop + 1
        require(lo == done and hi <= n, "nonsequential graph tile")
        sites[lo:hi] = local
        whole[lo:hi] = first.whole
        exposure[lo:hi] = second.exposure
        for target, source in ((cut_off, first.cut_off), (ring_off, second.ring_off)):
            require(int(target[lo]) + int(source[-1]) < 2**31, "graph incidence overflow")
            target[lo + 1 : hi + 1] = target[lo] + source[1:]
        # The native kernels reserve all atoms or bonds. Keep realized rows.
        cuts.append(first.cuts.copy())
        masks.append(first.mask.copy())
        rings.append(second.ring.copy())
        groups.append(second.group.copy())
        done = hi
    require(done == n and np.all(whole[1:, 5] > 0), "incomplete graph stream")
    first = bridge.graph.Inventory(whole, cut_off, np.concatenate(cuts), np.concatenate(masks))
    second = k2.Inventory(ring_off, np.concatenate(rings), np.concatenate(groups), exposure)
    return sites, first, second


def build(root, sid, pin, values, *, workers=None, stats=None):
    """Physical menu ids [N,K] (-1 for padding), signed float32 ion tuples [N,96,16]."""
    start = perf_counter()
    sid = np.asarray(sid)
    require(
        sid.ndim == 2
        and sid.dtype.kind == "i"
        and sid.size
        and sid.min() >= -1
        and sid.max() < native.PHYSICAL,
        "invalid offer ids",
    )
    physical = np.unique(sid).astype(np.int32)
    if physical[0] != -1:
        physical = np.r_[np.int32(-1), physical]
    index = np.searchsorted(physical, sid).astype(np.int32)
    sites, first, second = drawings(root, physical, pin, workers=workers)
    assembled = perf_counter()
    base = bridge.Inputs(
        physical,
        sites,
        values,
        first.whole,
        first.cut_off,
        first.cuts,
        first.mask,
        index,
        None,
        None,
        menu=hashlib.sha256(np.ascontiguousarray(sid, dtype=np.int32)).hexdigest(),
    )
    virtual = modal.condition(base)
    covered = perf_counter()
    paired = secondary.assign(virtual, second)
    if stats is not None:
        stats.update(
            physical=len(physical) - 1,
            graph_s=assembled - start,
            k1_s=covered - assembled,
            k2_s=perf_counter() - covered,
            cuts=len(first.cuts),
            ring=len(second.ring),
            k1_hits=len(virtual.hits),
            k2_hits=len(paired.hits),
        )
    return virtual, paired
