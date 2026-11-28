from itertools import islice
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.specworld import flow_data


def test_donor_filters_precede_limit_and_cover_same_key_copy_aliases():
    # The second owner of the query key supplies the only shared copy root
    # with candidate 2. Candidate 5 was embargoed before archive lookup.
    keys = np.array([0, 0, 1, 2, 2, 3, 4], dtype=np.int32)
    scans = np.arange(len(keys))
    roots = np.array([13, 9, 9, 4, 7, 18, 21])
    offsets, key_roots = flow_data._key_roots(scans, scans, keys, roots)
    selected = flow_data._pick_donors(
        np.array([0]), np.array([0]), scans, np.array([0, 1, 2, 3, 4, -1, 6]),
        np.array([[1, 2, 5, 3, 4, 6]]), np.full((1, 6), .8), scans[:, None],
        keys, offsets, key_roots, 2,
    )
    np.testing.assert_array_equal(selected, [[3, 6]])


def test_flow_reuses_signed_graph_roles_without_collating_graphs(monkeypatch):
    class Store:
        peak_off = np.arange(0, 11, 2)
        adduct_id = np.zeros(5, dtype=np.int64)
        adducts = SimpleNamespace(names=("[M+H]+",), charge=(1,))
        ce = np.full((5, 3), 10.)
        precursor_mz = np.full(5, 100.)

        def __len__(self):
            return 5

        def peaks(self, scan):
            return np.array([20., 30.]), np.array([1., 1.])

    members = pl.DataFrame({"mol_id": np.arange(5), "key": [c * 14 for c in "ABCDE"]})
    graph = SimpleNamespace(
        source=SimpleNamespace(raw=Store(), members=members), binding={"corpus": {"sha256": "source"}},
        vocab={"[M+H]+": 0}, rows=np.arange(5), scan_counts=np.ones(5, dtype=np.int64),
        scan_positions=np.arange(5), scan_offsets=np.arange(6), fit=np.array([0, 1, 2]),
        held=np.array([3, 4]), selection=np.array([3]), locked=np.array([4]),
        atom_counts=np.array([8, 8, 9, 9, 9]), counts=np.zeros((5, 16), dtype=np.int16),
    )
    monkeypatch.setattr(flow_data, "_copy_roots", lambda _: (np.array([0, 1, 2, 1, 4]), {"sha256": "copy-proof"}))
    data = flow_data.FlowData(graph_data=graph, analogs=False)
    np.testing.assert_array_equal(data.fit, [0, 2])
    assert data.binding["removed_cross_root_fit_owners"] == 1
    assert data.binding["held_root_cross_fit_scans"] == 1
    (batch,) = data.batches(2, split="locked", owner_indices=[4])
    np.testing.assert_array_equal(batch.indices, [4])
    assert batch.atom_width == 16
    batch.spec_batch("cpu").validate()
    assert data.coverage("locked")["donor_slots"] == 0
    with pytest.raises(ValueError, match="distinct signed members"):
        list(data.batches(2, split="locked", owner_indices=[3]))

    with monkeypatch.context() as probe:
        seen = []
        allocate = flow_data.spectrum_arrays

        def track_allocation(*args, **kwargs):
            seen.append(args[1])
            return allocate(*args, **kwargs)

        expected = [batch.indices.tolist() for batch in islice(data.batches(1), 5, 9)]
        probe.setattr(flow_data, "spectrum_arrays", track_allocation)
        resumed = [batch.indices.tolist() for batch in islice(data.batches(1, skip_batches=5), 4)]
        assert resumed == expected
        assert len(seen) == len(resumed)
