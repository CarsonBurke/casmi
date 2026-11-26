from types import SimpleNamespace

import numpy as np
import pytest

from casmi.e2s.kpack import COSTS
from scripts.path_ion_full.pack import lookup_edges, make_plan, ordered_instances


def test_ordered_instances_retains_each_original_owner_scan_pair(monkeypatch):
    monkeypatch.setattr("scripts.path_ion_full.pack.LOCALITY", 1)
    groups = SimpleNamespace(
        row=np.array([9, 5, 3, 2]),
        spec=np.array([44, 13, 5, 82, 110]),
        spec_off=np.array([0, 2, 2, 4, 5]),
        trains=np.array([True, False, True, True]),
    )
    row, spec = ordered_instances(groups)
    assert sorted(zip(row, spec, strict=True)) == [(2, 110), (3, 5), (3, 82), (9, 13), (9, 44)]
    assert np.array_equal(spec, ordered_instances(groups)[1])


def test_edge_lookup_uses_exact_graph_and_physical_scan(tmp_path):
    path = tmp_path / "edge.npz"
    row = np.array([3, 3, 4])
    scans = np.array([4, 9, 0])
    np.savez(path, keys=(row << 32) | scans, edges=np.array([5, 0, 19]))
    assert lookup_edges(path, row[::-1], scans[::-1]).tolist() == [19, 0, 5]
    with pytest.raises(ValueError, match="for 2 positive instances"):
        lookup_edges(path, row[::-1], scans)


def test_positive_plan_keeps_final_scan_and_uses_only_ragged_layout():
    store = SimpleNamespace(
        atom_off=np.array([0, 80, 180, 240]), frag_off=np.array([0, 6, 8, 11]),
        formula_off=np.array([0, 2, 4, 7]), bond_off=np.array([0, 72, 166, 211]),
    )
    spectra = SimpleNamespace(off=np.array([0, 3, 7, 8, 10, 14]), check=lambda scans: None)
    row = np.array([2, 0, 0, 1, 1])
    scans = np.array([0, 3, 1, 4, 2])
    off, bucket, shapes, costs = make_plan(store, spectra, row, scans, np.ones(5, np.int64), 9, 4, 2)
    assert off.tolist() == [0, 2, 4, 5]
    assert costs[:, COSTS.index("spectra")].tolist() == [2, 2, 1]
    assert costs[:, COSTS.index("pairs")].tolist() == [9, 8, 2]
    assert all(sh.spectra > n and not sh.units and not sh.drop
               for n, sh in zip(np.diff(off), (shapes[b] for b in bucket), strict=True))
