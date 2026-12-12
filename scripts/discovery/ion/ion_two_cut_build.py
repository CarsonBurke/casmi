"""Streaming projection on signed catalogues, historical overlays or serving tiles."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import ion_two_cut as k2
from scripts.discovery import ion_two_cut_cache as cache
from scripts.discovery import ion_two_cut_graph as graph
from scripts.discovery import observed_sites
from scripts.discovery.refit_model_data import require

ROOT = k2.ROOT.parent / "discovery_observed_sites_20261212" / "graph"
PIN = "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b"
ARGS = ("atom_off", "atom", "bond_off", "bond", "bond_feat")


def parts(single, prefix: cache.Prefix, *, root=ROOT, pin=PIN, workers=None):
    """One sequential scan of authenticated native graph tiles."""

    def process(chunk):
        span, cols = chunk
        slots = np.arange(span.start + 1, span.stop + 1, dtype=np.int32)
        seq = np.arange(len(slots), dtype=np.int32)
        return slots, graph.block(
            *(cols[key] for key in ARGS),
            seq,
            slots,
            single.whole,
            single.cut_off,
            prefix.row,
            prefix.prefix,
            prefix.low,
            prefix.high,
        )

    count = min(4, grant()) if workers is None else workers
    with ThreadPoolExecutor(max_workers=count) as pool:
        pending = []
        for chunk in observed_sites.ordered(root, single.sid[1:], pin):
            pending.append(pool.submit(process, chunk))
            if len(pending) == count * 2:
                yield pending.pop(0).result()
        for task in pending:
            yield task.result()


def assemble(n, blocks):
    """Assemble in-memory on historical, profile and deployment-sized axes."""
    exposure = np.zeros((n, 2), np.int32)
    counts = np.zeros(n, np.int32)
    for slots, (off, _, _, values) in blocks:
        counts[slots] = np.diff(off)
        exposure[slots] = values
    offsets = np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)]
    require(int(offsets[-1]) == sum(len(part[1]) for _, part in blocks), "unaddressable ring projection")
    ring = np.empty((len_ := int(offsets[-1]), 24), np.uint8)
    group = np.empty(len_, np.uint8)
    for slots, (off, rows, labels, _) in blocks:
        ix = np.repeat(offsets[slots] - off[:-1], np.diff(off)) + np.arange(len(rows))
        ring[ix] = rows
        group[ix] = labels
    return k2.Inventory(offsets, ring, group, exposure)
