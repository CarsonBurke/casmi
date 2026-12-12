"""Sparse file access during frozen Forward proposal scoring on a shared store."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi.cache import random_access, read_ahead
from casmi.compile_cache import grant
from casmi.molstore import MolStore
from casmi.v33.joint_forward_pairformer import fragment_chunks


def _offsets(ms: MolStore, rows: np.ndarray) -> None:
    """Hint unique graph/fragment bounds before the size pass first touches them."""
    if (rows < 0).any() or (rows >= len(ms)).any():
        raise ValueError("Invalid molecule row in Pass-1")
    rows = np.unique(rows)
    for name in ms._groups:
        column = ms._mapped[name if name is not None else "status"]
        random_access(column)
        # One status per molecule and a start/end offset pair per CSR row.
        read_ahead(column, rows, rows + (2 if name is not None else 1))


def visit_pass1_chunks(
    ms: MolStore,
    rows: np.ndarray,
    consume: Callable[[int, int], None],
    *,
    max_slots: int,
    max_pairs: int,
    max_instances: int,
    sparse_reads: bool,
) -> None:
    """Overlap one chunk of mmap advice with live packing and Forward.

    The caller still performs the original gather and any OOM bisections on
    the main thread. The worker sees only immutable row IDs and source maps,
    never touches a device, and cannot retain any host batches.
    """
    if sparse_reads:
        _offsets(ms, rows)
    chunks = fragment_chunks(ms, rows, max_slots=max_slots, max_pairs=max_pairs, max_instances=max_instances)

    def hint(lo: int, hi: int) -> None:
        ms.read_ahead(rows[lo:hi], threads=1, compute=False)

    if not sparse_reads or len(chunks) < 2 or grant() < 2:
        for lo, hi in chunks:
            if sparse_reads:
                hint(lo, hi)
            consume(lo, hi)
        return

    hint(*chunks[0])
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pass1-io") as worker:
        for i, (lo, hi) in enumerate(chunks):
            pending = worker.submit(hint, *chunks[i + 1]) if i + 1 < len(chunks) else None
            consume(lo, hi)
            if pending is not None:
                pending.result()
