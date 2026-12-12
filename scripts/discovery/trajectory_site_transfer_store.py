"""Authenticate and compact only the requested intervals into final GPU storage."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit

from casmi.compile_cache import grant
from scripts.discovery import path_archive
from scripts.discovery import trajectory_site_archive as archive
from scripts.discovery import trajectory_site_fit as fit
from scripts.discovery import trajectory_site_transfer_build as build
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def _gather(starts, ends, offset, raw, dst, scale):
    """A chunk may bisect a selected interval. Only copy its local overlap."""
    first = np.searchsorted(ends, offset, side="right")
    limit = offset + len(raw) // scale
    pos = 0
    for k in range(first, len(starts)):
        if starts[k] >= limit:
            break
        a = max(np.int64(0), np.int64(starts[k]) - offset) * scale
        b = min(limit, np.int64(ends[k])) * scale - offset * scale
        for j in range(a, b):
            dst[pos] = raw[j]
            pos += 1
    return pos


class Slice:
    def __init__(self, destination, spans=None, column=None):
        self.destination = destination
        self.written = self.consumed = 0
        self.tmp = None
        if spans is not None:
            field = 0 if column == "words" else 2
            self.width = 16 if field == 0 else 2
            self.unit = np.uint64 if field == 0 else np.uint16
            self.scale = 2 if field == 0 else 1
            # Both vectors use the same immutable, contiguous, read-only
            # convention as the fixture to avoid JIT on the GPU lease.
            self.starts = np.ascontiguousarray(spans[:, field])
            self.ends = self.starts + spans[:, field + 1]
            self.starts.setflags(write=False)
            self.ends.setflags(write=False)
            require(
                (self.ends >= self.starts).all()
                and self.starts[0] >= 0
                and np.all(self.starts[1:] >= self.ends[:-1])
                and len(destination) == self.width * spans[:, field + 1].sum(),
                "invalid reuse intervals",
            )
            self.tmp = np.empty(path_archive.CHUNK, np.uint8)

    def write(self, offset, block):
        require(offset == self.consumed, "noncontiguous authenticated input")
        self.consumed += len(block)
        if self.tmp is not None:
            require(offset % self.width == 0 and len(block) % self.width == 0, "partial native word")
            n = _gather(
                self.starts,
                self.ends,
                offset // self.width,
                block.view(self.unit),
                self.tmp.view(self.unit),
                self.scale,
            )
            block = self.tmp[: n * np.dtype(self.unit).itemsize]
        if len(block):
            end = self.written + len(block)
            require(end <= len(self.destination), "destination overflow")
            self.destination[self.written : end].copy_(torch.from_numpy(block), non_blocking=False)
            self.written = end


def _transfer(entry):
    col, dst, spans = entry

    def stage(c):
        return Slice(dst, spans, c.path.name)

    _, copy, _ = col.read(stage)
    require(copy.written == len(dst) and copy.consumed == col.size, "incomplete local projection")


def assemble(root, doc, device):
    """No kernel interpreting the layout runs before all checks return."""
    cols = build.columns(root, doc)
    index = torch.empty(cols["index"].size, dtype=torch.uint8, device=device)
    words = torch.empty(doc["bonds"] * 16, dtype=torch.uint8, device=device)
    span = torch.empty(doc["pairs"] * 2, dtype=torch.uint8, device=device)
    plan = [(cols["index"], index, None)]
    first = last = 0
    for name, (n, size, count) in doc["reuse"].items():
        if not n:
            continue
        old = archive.inspect(name, fit.PINS[name])
        _, native, central = archive._columns(archive.ROOT / name, old)
        spans = cols["reuse_" + name].read()[0]
        require(
            spans.shape == (n, 4)
            and int(spans[-1, 0] + spans[-1, 1]) <= old["bonds"]
            and int(spans[-1, 2] + spans[-1, 3]) <= old["pairs"],
            "unaligned reuse range",
        )
        plan.append((native, words[first : first + size * 16], spans))
        plan.append((central, span[last : last + count * 2], spans))
        first += size * 16
        last += count * 2
    plan.extend(((cols["words"], words[first:], None), (cols["span"], span[last:], None)))
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        list(pool.map(_transfer, sorted(plan, key=lambda p: -p[0].size)))
    return (
        index.view(torch.int32).reshape(-1, 3),
        words.view(torch.int64),
        span.view(torch.int16),
        doc["degree"],
    )


def virtual_draws(router, stored):
    """An owner’s ordered placements, restoring physical padding exactly once."""
    offset = router.back
    address = offset + router.start[:, None] * stored.size(1)
    keep = offset >= 0
    values = stored.flatten().index_select(0, torch.where(keep, address, 0).flatten()).reshape_as(offset)
    return torch.where(keep, values, 0)
