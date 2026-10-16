"""Exact ranking arithmetic and immutable-context resume selection, without models."""
import numpy as np
import polars as pl
import torch

from casmi.denovo.condition_factorial import commit_outputs, pending_context_queries
from casmi.denovo.generation_retrieval import _merge_rowwise, retrieve_shared


def test_shared_blocks_match_legacy_each_query_order_scores_and_ties():
    rng = np.random.default_rng(20261016)
    bank = torch.from_numpy(rng.normal(size=(23, 8)).astype(np.float32))
    bank[3] = bank[4]  # Deliberate boundary ties across permitted-row order.
    bank = torch.nn.functional.normalize(bank, dim=-1)
    condition = torch.cat([bank[3:4], torch.from_numpy(rng.normal(size=(4, 8)).astype(np.float32))])
    rows = torch.tensor([18, 4, 3, 19, 2, 22, 1, 0, 5, 8, 13, 11])
    k, block = 4, 5
    values = torch.full((len(condition), k), -torch.inf)
    ids = torch.full((len(condition), k), -1, dtype=torch.long)
    for start in range(0, len(rows), block):
        selected = rows[start:start + block]
        _merge_rowwise(condition, bank[selected], selected, values, ids, k)
    for q in range(len(condition)):
        expected_values = torch.full((1, k), -torch.inf)
        expected_ids = torch.full((1, k), -1, dtype=torch.long)
        for start in range(0, len(rows), block):
            selected = rows[start:start + block]
            score = condition[q:q + 1].float() @ bank[selected].T
            v, i = score.topk(min(k, len(selected)), dim=1)
            joined = torch.cat([expected_values, v], 1)
            all_ids = torch.cat([expected_ids, selected[i]], 1)
            expected_values, top = joined.topk(k, dim=1)
            expected_ids = all_ids.gather(1, top)
        torch.testing.assert_close(values[q:q + 1], expected_values, atol=0, rtol=0)
        assert torch.equal(ids[q:q + 1], expected_ids)


def test_shared_retrieval_rejects_cpu_execution():
    import pytest

    with pytest.raises(ValueError, match='queued CUDA'):
        retrieve_shared(torch.ones(1, 2), np.ones((3, 2)), np.arange(3), 1)


def test_context_preparation_reuses_bound_contexts_and_ignores_unsupported(tmp_path):
    queries = pl.DataFrame({'qid': [0, 1, 2, 3], 'metric_key': ['u', 'a', 'b', 'c'],
                            'supported': [False, True, True, True]})
    cells = ['measured_fixed', 'clean_fixed']
    root = tmp_path / 'shards'
    relatives = pl.DataFrame({'corpus_row': [7], 'score': [.5], 'metric_key': ['r']})
    commit_outputs(root / '000001' / 'context', 'binding', {'relatives.parquet': relatives})
    payload = {name: pl.DataFrame({'x': [1]}) for name in ('raw.parquet', 'products.parquet', 'readout.parquet')}
    for cell in cells:
        commit_outputs(root / '000003' / cell, 'binding', payload)
    assert [q['qid'] for q in pending_context_queries(queries, tmp_path, 'binding', cells)] == [2]
    # Existing certification context is already reusable; don't prepare queries
    # that the one-identity CUDA certificate will never decode.
    assert pending_context_queries(queries, tmp_path, 'binding', cells, certify=True) == []
