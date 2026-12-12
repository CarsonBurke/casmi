"""One Structure state for raw admission and any non-rectangular set of writer proposals."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

PACKED = 1152
TILE = 8192
WIDTH = 10240


def _require(ok, error):
    if not ok:
        raise ValueError(error)


def _vector(value, limit):
    x = np.asarray(value)
    _require(
        x.ndim == 1 and x.dtype.kind in "iu" and (not len(x) or (x.min() >= 0 and x.max() < limit)),
        "invalid proposal axis",
    )
    return x.astype(np.int32, copy=False)


def plan(owner, index, width):
    """Map arbitrarily repeated positions into tile-local contractions without repeating the encoder."""
    if not len(index):
        return
    tile = index // width
    order = np.argsort(tile, kind="stable") if np.any(tile[1:] < tile[:-1]) else np.arange(len(index))
    owner = owner[order]
    sorted_index = index[order]
    tile = tile[order]
    starts = np.r_[0, np.flatnonzero(tile[1:] != tile[:-1]) + 1, len(tile)]
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        offset = int(tile[a]) * width
        live, inverse = np.unique(owner[a:b], return_inverse=True)
        yield offset, live, inverse.ravel(), sorted_index[a:b] - offset, order[a:b]


class Structure:
    """Raw FP32 log energies with no native coefficient, prior or temperature."""

    def __init__(self, model, query, unpack):
        _require(
            not model.training
            and query.ndim == 2
            and query.size(1) == WIDTH
            and query.dtype == torch.float32
            and 0 < len(query) < 2**31
            and query.device == model.mass.device,
            "invalid Structure measurement or reader",
        )
        self.model = model
        self.query = query
        self.unpack = unpack
        self.shifts = torch.arange(7, -1, -1, device=query.device).byte()

    @classmethod
    @torch.inference_mode()
    def encode(cls, runtime, model, projection, *, admitted=None):
        """Keep the existing active queries, adding observed owners with no visible candidates."""
        ptr = projection.sparse[0]
        eligible = np.diff(ptr) > 0
        routes = projection.routes
        visible = np.zeros(len(eligible), bool)
        visible[routes.owner[routes.active & (routes.visible > 0)]] = True
        _require((~visible | eligible).all(), "empty admitted measurement")

        def evaluate(active):
            layout = SimpleNamespace(offsets=np.r_[0, np.cumsum(active)])
            return runtime.encode(model, projection.sparse, layout)

        q = evaluate(visible) if admitted is None else admitted
        missing = eligible & ~visible
        if missing.any():
            q = q.clone()
            idx = torch.as_tensor(missing, device=q.device)
            q[idx] = evaluate(missing)[idx]
        return cls(model, q, runtime.unpack)

    @torch.inference_mode()
    def embed(self, packed):
        _require(
            packed.ndim == 2
            and packed.size(1) == PACKED
            and packed.dtype == torch.uint8
            and packed.device == self.query.device,
            "incorrect physical fingerprint",
        )
        return self.model.candidate(self.unpack(packed, self.shifts).float())

    @torch.inference_mode()
    def __call__(self, bits, owner, index):
        """Score each requested cell exactly once. Return CPU FP32 in the caller's original order."""
        _require(
            bits.ndim == 2 and bits.shape[1] == PACKED and bits.dtype == np.uint8 and len(bits) < 2**31,
            "expected packed MSB-first 9,216-bit fingerprints",
        )
        owner = _vector(owner, len(self.query))
        index = _vector(index, len(bits))
        _require(len(index) == len(owner), "different number of owners and proposals")
        if not len(index):
            return np.empty(0, np.float32)
        device = self.query.device
        out = torch.empty(len(owner), dtype=torch.float32, device=device)

        def addresses(x):
            return torch.as_tensor(np.ascontiguousarray(x), device=device)

        for start, rows, q, c, dest in plan(owner, index, TILE):
            block = bits[start : start + TILE]
            if not block.flags.writeable or not block.flags.c_contiguous:
                block = block.copy(order="C")
            code = self.embed(torch.as_tensor(block, device=device))
            value = self.query.index_select(0, addresses(rows)) @ code.T
            out[addresses(dest)] = value[addresses(q), addresses(c)]
            del code, value
        result = out.cpu().numpy()
        _require(np.isfinite(result).all(), "non-finite novel Structure price")
        return result
