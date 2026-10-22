"""CPU checks of diagnostic tail mapping and worker payload preservation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader


def diagnostic():
    path = Path(__file__).resolve().parents[1]/'scripts/inverse_architecture/ranking_diagnostic.py'
    spec = importlib.util.spec_from_file_location('ranking_diagnostic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tail_mapping_preserves_sparse_global_destinations_and_local_unit_slots():
    module = diagnostic()
    units = np.array([[3, 0, 3], [3, 3, 4], [8, 19, 21]], np.int64)
    u, c, dest = module.candidate_indices(units)
    np.testing.assert_array_equal(u, [0, 0, 0, 1, 2, 2])
    np.testing.assert_array_equal(c, [0, 1, 2, 0, 0, 1])
    np.testing.assert_array_equal(dest, [0, 1, 2, 3, 19, 20])
    # Exact production gather/scatter, including a short last unit and skipped global rows.
    vectors = torch.arange(12).reshape(3, 4)
    observed = torch.full((21,), -1)
    observed[torch.from_numpy(dest)] = vectors[torch.from_numpy(u), torch.from_numpy(c)]
    assert observed.tolist() == [0, 1, 2, 4, *([-1]*15), 8, 9]


class FakeRanking:
    def __init__(self):
        self.shape = SimpleNamespace(fragment_seconds=0.)

    def __len__(self):
        return 3

    def __getitem__(self, i):
        self.shape.fragment_seconds += .001*(i+1)
        return {'index': i, 'buf': torch.arange(47, dtype=torch.uint8)+i}


def test_instrumented_dataset_preserves_flat_bytes_and_resets_worker_fragment_counter():
    module = diagnostic()
    original = FakeRanking()
    measured = module.TimedDataset(original)
    for i in (2, 0, 1):
        value = measured[i]
        assert value['index'] == i
        assert torch.equal(value['buf'], torch.arange(47, dtype=torch.uint8)+i)
        assert value['worker_fragment_seconds'] == .001*(i+1)
        assert value['worker_wall_seconds'] >= 0
        assert value['worker_cpu_seconds'] >= 0


def test_loader_preserves_all_indexed_payloads_and_timer_metadata():
    module = diagnostic()
    items = list(DataLoader(module.TimedDataset(FakeRanking()), batch_size=None, num_workers=0))
    assert [item['index'] for item in items] == [0, 1, 2]
    for i, item in enumerate(items):
        assert torch.equal(item['buf'], torch.arange(47, dtype=torch.uint8)+i)
        assert item['worker_fragment_seconds'] == .001*(i+1)
