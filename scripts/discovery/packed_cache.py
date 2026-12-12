"""Shrink a grouped V5 decoder cache at an existing whole-owner EOS check."""

from __future__ import annotations

from itertools import pairwise
from numbers import Integral

import torch

from casmi.denovo.model import DecodeCache


def _move_prefix(cache, owners, index, prefix):
    # Strictly increasing owners imply that all stationary rows come first.
    count = len(owners)
    first = next((i for i, owner in enumerate(owners) if i != owner), count)
    if not prefix or first == count:
        return
    _, heads, length, dim = cache.keys[0].shape
    shape = (len(cache.mask), cache.cross_draws * heads, length, dim)
    # A disjoint tail can land directly in its final storage. For overlapping
    # ranges, reuse a single prefix buffer across both K and V of every layer.
    origin = owners[first] if owners[first] >= count else 0
    select = index[first:] - origin if origin else index[first:]
    scratch = None if origin else cache.keys[0].new_empty((count - first, shape[1], prefix, dim))
    for tensor in (*cache.keys, *cache.values):
        view = tensor.view(shape)[:, :, :prefix]
        target = view[first:count]
        if scratch is None:
            torch.index_select(view[origin:], 0, select, out=target)
        else:
            torch.index_select(view, 0, select, out=scratch)
            target.copy_(scratch)


@torch.no_grad()
def compact(cache: DecodeCache, owners: tuple[int, ...], prefix: int) -> DecodeCache:
    """Retain increasing old owner offsets, including any retired bin fillers.

    The scheduler owns EOS decisions, bin sizes and the consumed position.
    Self KV is destructively compacted in place. Continue with the returned
    cache only. Its position also advances the original full-width sampler.
    The original owner projections and masks survive for the next round.
    """
    n, draws = len(cache.mask), cache.cross_draws
    if (
        not cache.grouped_cross
        or draws < 1
        or not cache.keys
        or not len(cache.keys) == len(cache.values) == len(cache.cross)
    ):
        raise ValueError("Expected one grouped cross-attention cache per layer")
    if (
        not 0 < len(owners) < n
        or any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < n for i in owners)
        or any(a >= b for a, b in pairwise(owners))
    ):
        raise ValueError("Expected an increasing strict subset of old owner offsets")
    first = cache.keys[0]
    if (
        first.ndim != 4
        or first.shape[0] != n * draws
        or any(
            t.shape != first.shape
            or t.dtype != first.dtype
            or t.device != first.device
            or not t.is_contiguous()
            for t in (*cache.keys, *cache.values)
        )
    ):
        raise ValueError("Invalid draw-major self-attention cache")
    if (
        not isinstance(prefix, Integral)
        or isinstance(prefix, bool)
        or not 0 <= prefix <= first.shape[2]
        # Use the scheduler's known prefix on device without another synchronization.
        or (cache.position.device.type == "cpu" and int(cache.position) != prefix)
    ):
        raise ValueError("Expected the consumed token prefix at the current EOS check")
    if (cache.ctx is None) != (cache.ctx_mask is None) or (cache.ctx is None) != (cache.ctx_some is None):
        raise ValueError("Incomplete context cache")
    index = torch.as_tensor(owners, dtype=torch.long, device="cpu").to(first.device, non_blocking=True)

    def take(t):
        if len(t) != n:
            raise ValueError("Expected one memory row per old owner")
        # Preserve the projected head / token strides used by grouped attention.
        return torch.index_select(t, 0, index, out=torch.empty_like(t[: len(owners)]))

    lanes = len(owners) * draws
    result = DecodeCache(
        keys=[k[:lanes] for k in cache.keys],
        values=[v[:lanes] for v in cache.values],
        cross=[(take(k), take(v)) for k, v in cache.cross],
        mask=take(cache.mask),
        position=cache.position,
        ctx=[(take(k), take(v)) for k, v in cache.ctx] if cache.ctx is not None else None,
        ctx_mask=take(cache.ctx_mask) if cache.ctx is not None else None,
        ctx_some=take(cache.ctx_some) if cache.ctx is not None else None,
        cross_draws=draws,
        grouped_cross=True,
    )
    _move_prefix(cache, owners, index, prefix)
    return result
