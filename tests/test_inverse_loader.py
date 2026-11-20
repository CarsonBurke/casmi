"""Source loading and bounded worker pools preserve the deterministic recipe."""
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from torch.utils.data import DataLoader

import casmi.inverse.train as train
from casmi.inverse.data import FingerprintStore


def test_disabled_sources_do_not_load_and_preserve_training_plans(monkeypatch):
    frames = {
        train.OWNER: pl.DataFrame({'mol_id': [0, 1], 'key': ['a', 'b'], 'formula': ['C2H6O', 'C2H6O'],
                                  'smiles': ['owner0', 'owner1']}),
        train.DECOY: pl.DataFrame({'key': ['c', 'd', 'b'], 'formula': ['C2H6O'] * 3,
                                  'smiles': ['decoy0', 'decoy1', 'decoy2']}),
        train.FOREIGN: pl.DataFrame({'mol_id': [0, 1], 'key': ['e', 'f'], 'formula': ['CH4'] * 2,
                                    'smiles': ['foreign0', 'foreign1']}),
        train.HARD: pl.DataFrame({'mol_id': [0, 1], 'key': ['g', 'h'], 'formula': ['C2H6O'] * 2,
                                 'smiles': ['hard0', 'hard1']})}
    table_reads, fp_reads, graph_reads = [], [], []
    def read(path, columns):
        source = train.TABLES.index(str(path.relative_to(train.ROOT)))
        table_reads.append(source)
        return frames[source].select(columns)
    def fp_load(path):
        fp_reads.append(path.name)
        n = 3 if str(path).endswith('decoys/fp') else 2
        return FingerprintStore(np.arange(n, dtype=np.int16), np.ones(n, np.uint8), np.arange(n + 1))
    class Cache:
        def generation(self):
            return None  # an unwritten cache: the tables' arrays are computed, not read from file_arrays

        def rows(self, smiles):
            graph_reads.extend(smiles.to_list())
            return np.arange(len(smiles))
    monkeypatch.setattr(train.pl, 'read_parquet', read)
    monkeypatch.setattr(train.pl, 'read_parquet_schema',
                        lambda path: frames[train.TABLES.index(str(path.relative_to(train.ROOT)))].schema)
    monkeypatch.setattr(train.FingerprintStore, 'load', fp_load)
    monkeypatch.setattr(train, 'graph_cache', Cache)
    monkeypatch.setattr(train.GraphStore, 'cached', lambda cache: SimpleNamespace(atoms=lambda rows: np.ones(len(rows))))
    monkeypatch.setattr(train, 'key_hash', lambda key: ord(key))
    full = train.MoleculeData(np.array([1]), graphs=True)
    table_reads.clear()
    fp_reads.clear()
    graph_reads.clear()
    subset = train.MoleculeData(np.array([1]), graphs=True, enabled_sources=(train.OWNER, train.DECOY))
    assert sorted(set(table_reads)) == [train.OWNER, train.DECOY]  # enabled sources only (each may be read twice: rows, then table_arrays)
    assert fp_reads == ['fp', 'fp']
    assert not any(s.startswith(('foreign', 'hard')) for s in graph_reads)
    assert subset.foreign_rows(0).size == subset.hard_rows(0).size == 0
    for field in ('lo', 'hi', 'decoy_ok', 'formula'):
        np.testing.assert_array_equal(getattr(full, field), getattr(subset, field))
    cfg = train.InverseTrainConfig(batch_mols=2, decoys=1, foreign=0, hard=0)
    groups = {0: np.array([10, 11]), 1: np.array([12, 13])}
    first = train.ContrastiveBatches(groups, full, None, cfg, 37)
    second = train.ContrastiveBatches(groups, subset, None, cfg, 37)
    for epoch in range(4):
        first.epoch = second.epoch = epoch
        for left, right in zip(first.plan(0), second.plan(0), strict=True):
            np.testing.assert_array_equal(left, right)
    import casmi.inverse.provenance as provenance
    requested = []
    def masks(root, manifest, held_out, sizes, tables):
        requested.append(set(sizes))
        train_masks = {name: np.array([False, True, False]) if name == 'decoys' else np.zeros(size, bool)
                       for name, size in sizes.items()}
        return train_masks, {'decoys': np.array([True, False, False])}
    monkeypatch.setattr(provenance, 'negative_masks_and_selection', masks)
    audited_full = train.MoleculeData(np.array([1]), True, 'audit.json')
    audited_subset = train.MoleculeData(np.array([1]), True, 'audit.json', (train.OWNER, train.DECOY))
    assert requested == [{'decoys', 'foreign', 'hard'}, {'decoys'}]
    np.testing.assert_array_equal(audited_full.decoy_ok, audited_subset.decoy_ok)
    assert not audited_subset.decoy_ok[1]
    np.testing.assert_array_equal(audited_subset.decoy_rows(0, train=False), [1, 2])


def test_source_selection_retains_historical_eval_and_requested_negatives():
    cfg = train.InverseTrainConfig()
    assert train.enabled_training_sources(cfg) == (0, 1, 2, 3)
    cfg.ranking_manifest = 'frozen.json'
    assert train.enabled_training_sources(cfg) == (0, 1)
    cfg.foreign = 3
    assert train.enabled_training_sources(cfg) == (0, 1, 2)
    cfg.hard = 2
    assert train.enabled_training_sources(cfg) == (0, 1, 2, 3)


class BoundedBatches(train.ContrastiveBatches):
    def __init__(self, start, stop):
        self.skip, self.stop = start, stop
        self.cfg = SimpleNamespace(batch_mols=1)
        self.mol_ids = np.arange(12)

    def plan(self, index):
        return (index,)

    def build(self, index):
        return torch.tensor([index])


@pytest.mark.parametrize('workers', [0, 2])
def test_bounded_training_iterator_exhausts_workers_before_evaluation(workers):
    dataset = BoundedBatches(3, 8)
    loader = DataLoader(dataset, batch_size=None, num_workers=workers, pin_memory=False,
                        **({'prefetch_factor': 2} if workers else {}))
    iterator = iter(loader)
    assert [item['index'] for item in iterator] == list(range(3, 8))
    if workers:
        assert all(not worker.is_alive() for worker in iterator._workers)
    # The next evaluation period resumes exactly at the prior stop, independent
    # of the prior worker count and prefetch depth.
    dataset.skip, dataset.stop = 8, 12
    assert [item['index'] for item in loader] == list(range(8, 12))
