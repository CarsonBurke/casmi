"""Exact shared-universe retrieval with one host corpus traversal per session.

Development condition interventions share one permitted universe. Loading and
normalizing its 8.6 GB embedding bank separately for every query is unnecessary.
Keep the original one-query GEMV/top-k shapes and order, including tie behavior,
but reuse each loaded corpus block across every pending query. This deliberately
avoids replacing GEMV by GEMM: rounding can change the bound relative scores.
"""
from __future__ import annotations

import numpy as np
import torch

BLOCK = 65536


def _merge_rowwise(condition: torch.Tensor, bank: torch.Tensor, rows: torch.Tensor,
                   values: torch.Tensor, ids: torch.Tensor, k: int) -> None:
    """Perform exactly the legacy per-query operations on a shared loaded block."""
    for query in range(len(condition)):
        score = condition[query:query + 1].float() @ bank.T
        v, i = score.topk(min(k, len(rows)), dim=1)
        joined = torch.cat([values[query:query + 1], v], 1)
        all_ids = torch.cat([ids[query:query + 1], rows[i]], 1)
        updated, top = joined.topk(k, dim=1)
        values[query:query + 1].copy_(updated)
        ids[query:query + 1].copy_(all_ids.gather(1, top))


@torch.no_grad()
def retrieve_shared(condition: torch.Tensor, embeddings: np.ndarray, rows: np.ndarray,
                    k: int, *, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Return byte-equivalent legacy contexts for a COMMON permitted row universe.

    Query-dependent masks must be grouped into identical universes by the caller;
    this function never broadens or combines masks. It runs only on CUDA, with
    FP32 ranking arithmetic matching ``data.retrieve``. No model executes here.
    """
    if condition.device.type != 'cuda':
        raise ValueError('shared retrieval requires queued CUDA')
    if condition.ndim != 2 or condition.shape[1] != embeddings.shape[1]:
        raise ValueError('query and bank embedding dimensions differ')
    if block < 1 or k < 0 or np.asarray(rows).ndim != 1:
        raise ValueError('invalid retrieval block, capacity or permitted rows')
    k = min(k, len(rows))
    if not k:
        return np.empty((len(condition), 0), np.int64), np.empty((len(condition), 0), np.float32)
    values = torch.full((len(condition), k), -torch.inf, device=condition.device)
    ids = torch.full((len(condition), k), -1, device=condition.device, dtype=torch.long)
    for start in range(0, len(rows), block):
        selected = rows[start:start + block]
        bank = torch.from_numpy(np.array(embeddings[selected], dtype=np.float32)).to(condition.device)
        bank = torch.nn.functional.normalize(bank, dim=-1)
        row_ids = torch.as_tensor(selected, device=condition.device)
        _merge_rowwise(condition, bank, row_ids, values, ids, k)
    return ids.cpu().numpy(), values.cpu().numpy()
