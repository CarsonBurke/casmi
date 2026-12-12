"""Lossless, process-local replay of a *frozen* whole-slate physical calculation.

Recompute the trainable moment projection and every judge layer on each call.
The anonymous backing file cannot be consumed by a later fit or by another model.
No support for a trainable or stochastic Forward, or learned axis selection.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(slots=True)
class _Entry:
    start: int
    size: int
    digest: bytes
    shapes: dict
    absent: list
    moment_count: int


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
        self.hits = self.written = self.raw = 0
        self.active = None

    def _versions(self):
        return tuple(
            (id(t), t._version, t.requires_grad) for t in (*self.fwd.parameters(), *self.fwd.buffers())
        )

    def close(self):
        self.file.close()
        self.index.clear()

    def stats(self):
        return dict(entries=len(self.index), hits=self.hits, bytes=self.written, dense_bytes=self.raw)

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
        key = (
            _slate(inputs, ms, spectra),
            device,
            torch.is_autocast_enabled(device.type),
            torch.get_autocast_dtype(device.type),
        )
        item = self.index.get(key)
        if item is None:
            # A changed RNG state in discovery would shift all downstream dropout.
            rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            self.active = key, torch.get_rng_state(), rng
            return None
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
            if k == "frag_post":
                continue
            n = shape.numel()
            grid[k] = flat[off : off + n].view(shape)
            off += n
        shape = item.shapes["frag_post"]
        post = flat.new_zeros(shape)
        n = item.moment_count
        if n:
            idx = flat[off : off + n].view(torch.int32).long()
            post.view(-1, shape[-1]).index_copy_(0, idx, flat[off + n :].view(n, shape[-1]))
        grid["frag_post"] = post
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
        arrays = [x.reshape(-1) for k, x in grid.items() if k != "frag_post"]
        post = grid["frag_post"]
        n = 0
        if post.shape[-1]:
            rows = post.flatten(0, -2).contiguous()
            idx = rows.view(torch.int32).ne(0).any(1).nonzero().flatten()
            n = idx.numel()
            arrays.extend((idx.int().view(torch.float32), rows.index_select(0, idx).flatten()))
        packed = torch.cat(arrays).cpu().numpy()
        if self.file.write(packed) != packed.nbytes:
            raise OSError("Short write to frozen cache")
        self.index[key] = _Entry(
            self.written, packed.nbytes, hashlib.sha256(packed).digest(), shapes, absent, n
        )
        self.raw += sum(t.nbytes for t in grid.values())
        self.written += packed.nbytes
        self.active = None
