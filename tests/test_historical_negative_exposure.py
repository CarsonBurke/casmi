"""Loss-mask checks for historical conditional candidate replay, without model execution."""
import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    'historical_negative_exposure',
    Path(__file__).resolve().parents[1] / 'scripts/inverse_architecture/historical_negative_exposure.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def batch():
    # Two spectra, three own molecule slots each and one dummy slot.
    return {'mol_valid': np.array([1, 1, 1, 1, 1, 1, 0], bool),
            'spec_valid': np.array([1, 1], bool),
            'mol_hash': np.array([10, 20, 30, 40, 50, 60, 0]),
            'target_hash': np.array([10, 40])}


def test_packed_negative_is_supervised_across_batch_and_own_cross_head():
    assert audit.loss_exposure(batch(), 1, 1.) == {
        'collated': True, 'retrieval_negative_queries': 2,
        'cross_negative_queries': 1, 'counted_queries': 2}


def test_graph_packing_lost_positive_excludes_its_losses_but_keeps_other_retrieval():
    views = batch()
    views['mol_valid'][0] = False
    result = audit.loss_exposure(views, 1, 1.)
    assert result['retrieval_negative_queries'] == 1
    assert result['cross_negative_queries'] == 0


def test_hash_equivalent_excluded_from_retrieval_but_cross_uses_slot_identity():
    views = batch()
    views['mol_hash'][1] = 10
    result = audit.loss_exposure(views, 1, 1.)
    assert result['retrieval_negative_queries'] == 1
    assert result['cross_negative_queries'] == 1
    assert audit.loss_exposure(views, 1, 0.)['cross_negative_queries'] == 0


def test_entry_or_graph_dropped_negative_has_no_supervision():
    views = batch()
    views['mol_valid'][1] = False
    result = audit.loss_exposure(views, 1, 1.)
    assert not result['collated']
    assert result['retrieval_negative_queries'] == result['cross_negative_queries'] == 0


def test_owner_pruning_covers_every_conflict_possible_full_batch():
    order = np.array([8, 2, 4, 1, 9, 3, 6, 7, 5])
    # Owner5 is in the incomplete tail, which is never trained. Repeated
    # reachable owners are supported: each qualifying full batch remains.
    assert audit.reachable_batches(order, 2, {2, 9, 5}).tolist() == [0, 2]
    assert audit.reachable_batches(order, 2, set()).tolist() == []
    full = order[:8].reshape(4, 2)
    selected = set(audit.reachable_batches(order, 2, {2, 9, 5}).tolist())
    assert all(not set(chunk) & {2, 9, 5} for i, chunk in enumerate(full) if i not in selected)
