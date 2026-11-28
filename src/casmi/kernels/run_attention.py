"""FP16 inference attention over contiguous, disjoint fragment runs."""

from __future__ import annotations

import torch

from casmi.molstore import MAX_FRAGMENTS

_QUERY_TILE = 64


def run_attention_plan(
    run: torch.Tensor, valid: torch.Tensor, max_runs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split queries at run boundaries and tile boundaries, keeping each run's full key span.

    Fixed-length offset arrays make the plan device-only and graph safe. Unused entries
    have empty query spans. Padding queries use one dummy key and are zeroed in the result.
    """
    n = run.numel()
    i = torch.arange(n, dtype=torch.int32, device=run.device)
    tile_start = i.remainder(_QUERY_TILE) == 0
    tile_start[1:] |= run[1:] != run[:-1]
    tile = tile_start.cumsum(0, dtype=torch.int32) - 1
    max_tiles = min(n, max_runs + (n - 1) // _QUERY_TILE)
    q_start = torch.searchsorted(tile, torch.arange(max_tiles + 1, device=run.device, dtype=torch.int32),
                                 out_int32=True)
    safe_start = q_start[:-1].clamp_max(n - 1)
    tile_run = run[safe_start]
    key_first = torch.searchsorted(run, tile_run, out_int32=True)
    key_end = torch.searchsorted(run, tile_run, out_int32=True, right=True)
    real_tile = valid[safe_start] & (q_start[:-1] < n)
    k_start = torch.cat((torch.where(real_tile, key_first, q_start[:-1]), q_start[-1:]))
    k_len = torch.where(real_tile, key_end - key_first, 1)
    return q_start, k_start, k_len


def fp16_run_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, valid: torch.Tensor,
    q_start: torch.Tensor, k_start: torch.Tensor, k_len: torch.Tensor,
) -> torch.Tensor:
    """CUTLASS scaled dot-product attention for packed (positions, heads, head_dim) tensors.

    Distinct query tiles can address the same contiguous key span through the independent
    per-tile key lengths. The constant maximum query span keeps the CUDA grid proportional
    to packed slots, including when one molecule has far more fragments than its batch peers.
    """
    out = torch.ops.aten._efficient_attention_forward(
        q[None], k[None], v[None], None, q_start, k_start,
        _QUERY_TILE, min(q.shape[0], MAX_FRAGMENTS), 0.0, 0, seqlen_k=k_len,
    )[0]
    return out[0].masked_fill(~valid[:, None, None], 0.0)
