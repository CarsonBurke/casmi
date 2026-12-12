"""Compute V34's measured-ion grid once for a requested scan × molecule census.

Call PhysicalGrid.from_forward on an existing full Forward evaluation when
available. This path issues fresh instances for callers without those tensors.
The caller owns checkpoint verification and the acquisition/store namespace.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.v33.async_pack import materialize_host_batch_to_device, pack_mol_scan_host
from casmi.v33.joint_forward_pairformer import fragment_chunks, score_bag_candidates_differentiable
from casmi.v33.pass1_io import _offsets
from casmi.v34.physical_grid import MAX_PEAKS, PhysicalGrid, extract_forward, unique_instances


def peak_ordinals(spectra, scan_ids):
    """Choose measured centroids once per scan, keeping original positions and stable weight ties."""
    ids, inverse = np.unique(scan_ids, return_inverse=True)
    if len(ids) and (ids[0] < 0 or ids[-1] >= len(spectra.kept)):
        raise ValueError("Acquisition outside the packed spectra")
    spectra.check(ids)
    slots = np.empty((len(ids), MAX_PEAKS), np.int64)
    lengths = np.empty(len(ids), np.int64)
    for j, sid in enumerate(ids):
        lo, hi = spectra.off[sid : sid + 2]
        mz, w = spectra.mz[lo:hi], spectra.w[lo:hi]
        keep = np.flatnonzero((mz > 1) & (mz < spectra.precursor_mz[sid] - 1.5) & (w > 0))
        if len(keep) > MAX_PEAKS:
            keep = np.sort(keep[np.argsort(-w[keep], kind="stable")[:MAX_PEAKS]])
        slots[j, : len(keep)] = keep
        lengths[j] = len(keep)
    off = np.r_[0, lengths[inverse].cumsum()]
    source = np.repeat(np.arange(len(scan_ids)), lengths[inverse])
    return off, slots[inverse[source], np.arange(len(source)) - off[source]]


def _prefetch(ms, spectra, ids, rows, chunks, workers):
    """Prepare up to two future CPU buffers, returning them in packed order."""

    def prepare(lo, hi):
        if hasattr(ms, "_mapped"):
            ms.read_ahead(rows[lo:hi], threads=1, compute=False)
        return pack_mol_scan_host(ms, spectra, rows[lo:hi], ids[lo:hi])

    workers = min(workers, grant() - 1, len(chunks) - 1, 2)
    if workers <= 0:
        for lo, hi in chunks:
            yield lo, hi, prepare(lo, hi)
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="physical-grid") as pool:
        pending = deque()
        for start, stop in chunks:
            pending.append((start, stop, pool.submit(prepare, start, stop)))
            if len(pending) > workers:
                lo, hi, job = pending.popleft()
                yield lo, hi, job.result()
                del job
        while pending:
            lo, hi, job = pending.popleft()
            yield lo, hi, job.result()
            del job


@torch.no_grad()
def score_unique(
    model, ms, spectra, ids, rows, device, *, fragments=120_000, instances=512, workers=2, graph_first=False
):
    """Evaluate unique keys in scan order or group scans of the same graph into one Forward block.

    The grid exposes the actual packed key order. Use grid.pairs for keyed
    lookup. Changing blocks can affect rounding in the underlying Forward.
    """
    if model.training or fragments < 1 or instances < 1:
        raise ValueError("Expected frozen Forward in eval mode and positive block limits")
    ids, rows = unique_instances(ids, rows)
    if len(rows) and rows.max() >= len(ms):
        raise ValueError("Unrecognized molecule store row")
    if graph_first:
        order = np.lexsort((ids, rows))
        ids, rows = ids[order], rows[order]
    device = torch.device(device)
    off, slots = peak_ordinals(spectra, ids)
    obs = torch.empty((off[-1], 16), dtype=torch.float32, device=device)
    scores = torch.empty((len(rows), 4), dtype=torch.float32, device=device)

    if len(rows) and hasattr(ms, "_mapped"):
        _offsets(ms, rows)
    chunks = fragment_chunks(ms, rows, max_slots=fragments, max_pairs=fragments, max_instances=instances)
    for lo, hi, host in _prefetch(ms, spectra, ids, rows, chunks, workers):
        batch, matching, meta = materialize_host_batch_to_device(host, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            result = score_bag_candidates_differentiable(
                model,
                batch,
                matching,
                edges=meta["edges_cap"],
                hits=4,
                identical_numerics=False,
                return_pred_ions=False,
                return_absent_state=False,
            )
        section = slice(off[lo], off[hi])
        obs[section], scores[lo:hi] = extract_forward(
            result,
            host,
            scan_ids=ids[lo:hi],
            rows=rows[lo:hi],
            off=off[lo : hi + 1] - off[lo],
            slots=slots[section],
        )

        del result, batch, matching, host
    return PhysicalGrid(ids, rows, off, obs, scores)
