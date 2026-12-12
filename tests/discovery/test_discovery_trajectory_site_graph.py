"""Stereofree local chemistry and intact-ring distance at physical boundaries."""

import numpy as np
import pytest
import torch
import torch.utils._triton

from casmi.inverse import cleavage_environment
from scripts.discovery import rel_sites
from scripts.discovery import trajectory_site_graph as g


def drawing(site=3, reorder=False):
    # Attach an oxygen and a nitrogen to an otherwise uniform eight-ring.
    edges = [(i, (i + 1) % 8) for i in range(8)] + [(0, 8), (site, 9)]
    bonds = np.asarray(edges, np.uint8)
    columns = np.array([(4, 1, 1)] * 8 + [(1, 1, 0)] * 2, np.int8)
    atoms = np.zeros((10, 9), np.int8)
    atoms[:8] = (0, 2, 1, 0, 1, 1, 8, 2, 4)
    atoms[0, 1:3] = atoms[site, 1:3] = (3, 0)
    atoms[8] = (3, 1, 1, 0, 0, 0, 0, 3, 2)
    atoms[9] = (2, 1, 2, 0, 0, 0, 0, 3, 3)
    if reorder:
        atoms = atoms[::-1].copy()
        bonds = (9 - bonds)[::-1, ::-1].copy()
        columns = columns[::-1].copy()
    sites = np.zeros((48, 8), np.uint8)
    rel_sites._pack(atoms, bonds.astype(np.int64), columns, sites)
    head, links = g.native(atoms, bonds, columns)
    states = g.refine(atoms, head, links)
    cuts = np.zeros((10, 24), np.uint8)
    cuts[:, :2] = cuts[:, 2:4] = bonds
    cuts[:, 4] = columns[:, 0]
    codes, pos = g.describe(sites, atoms, head, links, cuts, states)
    return sites, cuts, codes, pos, head, links


@pytest.mark.slow(reason="First-use Numba compilation of graph signatures")
def test_permutation_invariance_and_positional_alias():
    first = drawing(3)[2]
    second = drawing(4)[2]
    assert np.array_equal(first[8, :, :3], second[8, :, :3])
    assert (first[8, :, 3:] != second[8, :, 3:]).all()
    assert np.array_equal(first, drawing(3, reorder=True)[2][::-1, ::-1])


def test_separation_is_through_retained_arc():
    _, _, _, pos, head, links = drawing()
    q = np.empty(10, np.int32)
    dist = np.empty(10, np.uint8)
    # Cut 0-1 and 6-7. Endpoints 1 and 6 are five steps apart, not three.
    assert g.separation(head, links, pos[0] ^ 1, pos[6], q, dist) == 5
    assert g.separation(head, links, pos[6] ^ 1, pos[0], q, dist) == 1
    assert g.separation(head, links, pos[0] ^ 1, pos[1], q, dist) == 0
    with pytest.raises(ValueError, match="disconnected"):
        g.separation(head, links, pos[0], pos[6], q, dist)


def test_legacy_reconstruction():
    sites, cuts, *_ = drawing()
    cuts[-1, :2] = 0
    sites[2, :4] = [3, 70, 26, 38]
    sites[3, :4] = [5, 56, 18, 16]
    sites[4, :4] = [6, 72, 26, 36]
    sites[5, :4] = [9, 64, 16, 48]
    got = np.empty((len(cuts), 2, 32), np.uint8)
    for k, row in enumerate(cuts):
        for d in (0, 1):
            g.shell(sites, row[d], row[d ^ 1], got[k, d])
    expected = cleavage_environment.reference(
        torch.from_numpy(sites[None]),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.from_numpy(cuts),
        torch.zeros(len(cuts), dtype=torch.int32),
        torch.ones(len(cuts), dtype=torch.bool),
    )
    assert np.array_equal(got, (expected / (1 - expected)).round().numpy())


def test_leading_rival_census():
    from scripts.discovery import trajectory_site_alias as counter

    # Two competing sites differing only beyond two steps, then the identical
    # leader once more. All three share the product and parent inventories.
    selected = np.array([[0, 1, 2], [-1, -1, -1]], np.int64)
    head, links, codes, posa = [], [], [], []
    offset = np.arange(4, dtype=np.int32)
    whole = np.zeros((3, 24), np.uint8)
    cuts = np.zeros((3, 24), np.uint8)
    ring = np.zeros((6, 24), np.uint8)
    whole[:, 5:9] = 10, 128, 8, 8
    cuts[:, 5:9] = 9, 128, 8, 8
    ring[::2, 5:9] = 0, 128, 0, 0
    ring[1::2, 5:9] = 6, 128, 5, 5
    for site in [3, 4, 3]:
        _, _, code, pos, h, lnk = drawing(site)
        block = np.empty((60, 4), np.int16)
        block[: len(lnk)] = lnk
        head.append(h)
        links.append(block)
        codes.append(code[[8, 0, 6]])
        posa.append(pos[[8, 0, 6]])
    graph = counter.Graphs(
        offset * 10,
        np.concatenate(head).astype(np.int16),
        np.concatenate(links),
        offset * 3,
        np.concatenate(codes),
        np.concatenate(posa).astype(np.int16),
    )
    iso = np.zeros(3, np.uint8)
    hits = np.zeros((3, 8), np.uint8)
    hits[:, 3] = 4
    marks = np.zeros((3, 8), np.uint8)
    marks[:, 1:4] = 70, 1, 0
    ans = counter.census(
        graph,
        selected,
        offset[:3],
        offset,
        cuts,
        offset * 2,
        ring,
        whole,
        offset,
        hits,
        iso,
        offset,
        marks,
        iso,
    )
    assert ans.shape == (2, 2, 3, 9) and not ans[1].any()
    assert np.array_equal(ans[0, 0, 0], [2, 2, 2, 2, 1, 1, 1, 2, 1])
    assert np.array_equal(ans[0, 1, 0], [1, 1, 1, 1, 0, 0, 0, 1, 0])
    assert ans[0, 0, 2, 0] == 2
    assert (ans[0, 0, 2] >= 1).all()
    assert ans[0, 0, 1].sum() == 0
