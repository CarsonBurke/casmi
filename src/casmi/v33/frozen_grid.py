"""Lossless, process-local replay of a *frozen* whole-slate physical calculation.

Recompute the trainable moment projection and every judge layer on each call.
The anonymous backing file cannot be consumed by a later fit or by another model.
No support for a trainable or stochastic Forward, or learned axis selection.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class _Entry:
    start: int
    size: int
    digest: bytes
    shapes: dict
    absent: list
    moment_count: int


@dataclass(frozen=True, slots=True)
class FrozenHit:
    """Verified bytes from one immutable entry, or a demand read for large hits."""

    entry: _Entry
    payload: bytes | None

    def __post_init__(self):
        if self.payload is not None and (
            not isinstance(self.payload, bytes)
            or len(self.payload) != self.entry.size
            or hashlib.sha256(self.payload).digest() != self.entry.digest
        ):
            raise ValueError("Frozen slate content damaged")

    @property
    def nbytes(self) -> int:
        return 0 if self.payload is None else len(self.payload)


def _precision(device: torch.device) -> tuple:
    return device, torch.is_autocast_enabled(device.type), torch.get_autocast_dtype(device.type)


@dataclass(frozen=True, slots=True)
class FrozenReader:
    """Read-only worker probe. Never access model tensors, RNGs or CUDA in a worker."""

    cache: FrozenGrid
    precision: tuple
    depth: int
    max_bytes: int

    def probe(self, batch) -> FrozenHit | None:
        cache = self.cache
        if not batch.training or not batch.joint_cfg.freeze_forward:
            raise ValueError("Frozen prefetch requires frozen training inputs")
        if batch.store is not cache.ms or batch.spectra is not cache.spectra:
            raise ValueError("Frozen prefetch store changed")
        key = (_slate(batch, batch.store, batch.spectra), *self.precision)
        with cache._lock:
            if cache.file.closed:
                raise ValueError("Frozen prefetch cache closed")
            item = cache.index.get(key)
            if item is None:
                return None
            if item.size > self.max_bytes:
                return FrozenHit(item, None)
            # Don't race close/reuse of a file descriptor. pread does not
            # advance the append cursor shared with the main thread.
            fd = os.dup(cache.file.fileno())
        try:
            payload = os.pread(fd, item.size, item.start)
        finally:
            os.close(fd)
        return FrozenHit(item, payload)


def _slate(inputs, ms, spectra) -> bytes:
    """Bind the effective, possibly truncated batch including all censoring data."""
    h = hashlib.sha256()

    def append(a):
        if a is None:
            h.update(b"-")
            return
        a = np.ascontiguousarray(a)
        h.update(repr((a.dtype.str, a.shape)).encode())
        h.update(a)

    for bag, rows, sids, formula in zip(
        inputs.eff_bags, inputs.bag_cands, inputs.bag_scans, inputs.bag_fids, strict=True
    ):
        h.update(repr((bag.owner_id, bag.fold_id)).encode())
        append(rows)
        append(formula)
        append(sids)
        append(bag.scan_instrument_ids)
        for scans in (bag.scan_raw_mz, bag.scan_suppressed_mz):
            h.update(repr(None if scans is None else len(scans)).encode())
            if scans is not None:
                for a in scans:
                    append(a)
        # The query pack can include more measured ions than the judge sees.
        for sid in sids:
            a, b = spectra.off[sid : sid + 2]
            append(spectra.mz[a:b])
            append(spectra.w[a:b])
        for name in (
            "adduct_id",
            "lib_id",
            "domain_id",
            "ce",
            "precursor_mz",
            "charge",
            "carrier_mass",
            "carrier_h",
            "kept",
        ):
            append(getattr(spectra, name)[sids])
    # A MolStore row is immutable within its store. Never interchange stores.
    h.update(repr((id(ms), id(spectra), hasattr(inputs, "host_all"))).encode())
    return h.digest()


class FrozenGrid:
    """An append-only file, an in-memory index, and sparse FP32 posterior rows."""

    def __init__(self, model, ms, spectra, directory: Path):
        if (
            not model.joint_cfg.freeze_forward
            or getattr(model.joint_cfg, "absent_rank_mode", "max_minus_median") != "max_minus_median"
        ):
            raise ValueError("Frozen replay requires a frozen Forward and fixed discovery policy")
        fwd = model.forward_model
        if any(p.requires_grad for p in fwd.parameters()):
            raise ValueError("Attempted to cache a trainable Forward")
        if any(float(getattr(fwd.cfg, k, 0)) for k in ("dropout", "lib_dropout")):
            raise ValueError("Forward dropout incompatible with caching")
        if any(
            (isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.p)
            or isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
            for m in fwd.modules()
        ):
            raise ValueError("Forward contains stochastic or stateful layers")
        self.fwd, self.ms, self.spectra = fwd, ms, spectra
        self.config = repr((fwd.cfg, model.joint_cfg, model.pairformer.cfg))
        self.state = self._versions()
        self.index = {}
        directory.mkdir(parents=True, exist_ok=True)
        self.file = tempfile.TemporaryFile(dir=directory, buffering=0)  # noqa: SIM115 - spans all epochs, closed before validation
        self._lock = threading.Lock()
        self.hits = self.written = self.raw = 0
        self.prefetched = self.staged_bytes = 0
        self.active = None

    def _versions(self):
        return tuple(
            (id(t), t._version, t.requires_grad) for t in (*self.fwd.parameters(), *self.fwd.buffers())
        )

    def close(self):
        with self._lock:
            self.file.close()
            self.index.clear()

    def stats(self):
        return dict(
            entries=len(self.index), hits=self.hits, bytes=self.written, dense_bytes=self.raw,
            prefetched=self.prefetched, staged_bytes=self.staged_bytes,
        )

    def reader(self, device: torch.device, depth: int, *, budget_bytes: int = 64 << 20) -> FrozenReader:
        """Capture the training thread's autocast settings under its usual context.

        Reserve for the bounded worker queue, the current batch and a writable
        copy at consumption. Larger hits still need no molecule pack.
        """
        if depth < 1 or budget_bytes < 0:
            raise ValueError("Invalid frozen prefetch depth or byte budget")
        return FrozenReader(self, _precision(device), depth, budget_bytes // (depth + 2))

    def lookup(self, model, inputs, ms, spectra, device):
        if (
            self.file.closed
            or model.forward_model is not self.fwd
            or ms is not self.ms
            or spectra is not self.spectra
            or self.config != repr((self.fwd.cfg, model.joint_cfg, model.pairformer.cfg))
            or self.state != self._versions()
            or not self.fwd.training
        ):
            raise ValueError("Frozen replay model, settings or store changed")
        if self.active is not None:
            raise RuntimeError("Unfinished frozen grid")
        key = (_slate(inputs, ms, spectra), *_precision(device))
        item = self.index.get(key)
        staged = getattr(inputs, "frozen_hit", None)
        if staged is not None and staged.entry is not item:
            raise ValueError("Frozen prefetch key, precision or cache changed")
        if item is None:
            # A changed RNG state in discovery would shift all downstream dropout.
            rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            self.active = key, torch.get_rng_state(), rng
            return None
        if staged is not None and staged.payload is not None:
            # Only immutable bytes cross the worker boundary after SHA-256.
            # torch.frombuffer requires writable storage.
            payload = bytearray(staged.payload)
            self.prefetched += 1
            self.staged_bytes += item.size
        else:
            payload = bytearray(item.size)
            if (
                os.preadv(self.file.fileno(), [payload], item.start) != item.size
                or hashlib.sha256(payload).digest() != item.digest
            ):
                raise ValueError("Frozen slate content damaged")
        flat = torch.frombuffer(payload, dtype=torch.float32).to(device)
        off = 0
        grid = {}
        for k, shape in item.shapes.items():
            if k in ("frag_post", "cleavage"):
                continue
            n = shape.numel()
            grid[k] = flat[off : off + n].view(shape)
            off += n
        shape = item.shapes["frag_post"]
        post = flat.new_zeros(shape)
        n = item.moment_count
        if n:
            idx = flat[off : off + n].view(torch.int32).long()
            off += n
            end = off + n * shape[-1]
            post.view(-1, shape[-1]).index_copy_(0, idx, flat[off:end].view(n, shape[-1]))
            off = end
        grid["frag_post"] = post
        if "cleavage" in item.shapes:
            sites = flat.new_zeros(item.shapes["cleavage"])
            idx, values = flat[off:].chunk(2)
            sites.view(-1).index_copy_(0, idx.view(torch.int32).long(), values)
            grid["cleavage"] = sites
        self.hits += 1
        return grid, item.absent

    @torch.no_grad()
    def insert(self, grid, absent):
        key, state, cuda = self.active
        if (
            not torch.equal(state, torch.get_rng_state())
            or (cuda is not None and not torch.equal(cuda, torch.cuda.get_rng_state(key[1])))
            or self.state != self._versions()
        ):
            raise ValueError("The supposedly frozen scorer consumed randomness or updated state")
        if any(x.requires_grad or x.dtype != torch.float32 for x in grid.values()):
            raise ValueError("Only detached FP32 Forward grids may be saved")
        shapes = {k: v.shape for k, v in grid.items()}
        arrays = [x.reshape(-1) for k, x in grid.items() if k not in ("frag_post", "cleavage")]
        post = grid["frag_post"]
        n = 0
        if post.shape[-1]:
            rows = post.flatten(0, -2).contiguous()
            idx = rows.view(torch.int32).ne(0).any(1).nonzero().flatten()
            n = idx.numel()
            arrays.extend((idx.int().view(torch.float32), rows.index_select(0, idx).flatten()))
        if "cleavage" in grid:
            # Few local atom positions participate in each ion. Preserve the
            # exact FP32 payload, including sign bits, at nonzero positions.
            sites = grid["cleavage"].flatten()
            idx = sites.view(torch.int32).ne(0).nonzero().flatten()
            arrays.extend((idx.int().view(torch.float32), sites.index_select(0, idx)))
        packed = torch.cat(arrays).cpu().numpy()
        if self.file.write(packed) != packed.nbytes:
            raise OSError("Short write to frozen cache")
        item = _Entry(self.written, packed.nbytes, hashlib.sha256(packed).digest(), shapes, absent, n)
        with self._lock:
            self.index[key] = item
        self.raw += sum(t.nbytes for t in grid.values())
        self.written += packed.nbytes
        self.active = None
