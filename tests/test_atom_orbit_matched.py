from types import SimpleNamespace

import numpy as np
import torch

from scripts.discovery import atom_orbit_matched as matched


def test_match():
    # Owners 0..2 share 20 eV. Duplicate 30 eV scans on owner 1 cannot attract
    # owner 0 away from the larger distinct-owner group. 3 and 4 differ in polarity.
    x = SimpleNamespace(
        owner_offsets=np.array([0, 2, 6, 7, 8, 9]),
        charge=np.array([1] * 8 + [-1]),
        adduct=np.ones(9),
        ce=np.column_stack(([30, 20, 30, 30, 30, 20, 20, 20, 20], np.full(9, np.nan))),
    )
    picked, local, peer, _, scan = matched.select(np.arange(5), np.array([9, 9, 9, 10, 9]), x)
    np.testing.assert_array_equal(picked, [0, 1, 2])
    np.testing.assert_array_equal(local, [1, 3, 0])
    np.testing.assert_array_equal(scan, [1, 5, 6])
    np.testing.assert_array_equal(peer, [1, 2, 0])


def test_single_scan():
    q = matched.atom_strict.q
    counts = torch.tensor([4, 3, 9, 17, 498])
    size = q.POINTS * q.VIEWS
    point = torch.arange(q.POINTS)
    ranks = point * q.VIEWS + ((torch.arange(q.VIEWS)[:, None] - 3 * point) % q.VIEWS)
    table = ((2 * ranks[None] + 1) * counts[:, None, None]) // (2 * size)
    crop = SimpleNamespace(counts=counts, grid=point, original=SimpleNamespace(table=table))
    start = torch.tensor([0, 1, 8, 4, 476])
    for view in range(q.VIEWS):
        selected = matched.addresses(crop, torch.arange(len(counts)), start, view)
        assert torch.all(selected == start[:, None])


def test_clusters_and_grade():
    np.testing.assert_array_equal(
        matched.clusters(np.array([0, 0, 1, 2]), np.array([6, 7, 7, 8])), [0, 0, 0, 1]
    )
    valid = np.array([[True, True, False], [True, True, True]])
    values = np.array([[[1, 1, 4], [1, 2, 0]]])
    g = matched.grade(values, valid)
    np.testing.assert_array_equal(g["rr"], [[0.75, 0.5]])
    np.testing.assert_array_equal(g["margin"], [[0.0, -1.0]])
    scores = np.broadcast_to(values, (2, 2, 3, 2, 3))
    report = matched.results(scores, valid, np.array([1, 2]), np.array([1, 1]))
    assert report["paired"]["after_joint_rr"] == [0.0, 0.0, 0.0]
