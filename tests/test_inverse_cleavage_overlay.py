"""Native topology on one quotient bond and a high-valence ring."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.utils._triton  # Shared CUDA availability cache.

from casmi.inverse import cleavage_overlay as s
from scripts.discovery import cleavage_overlay_issue as issue


def sample():
    atom = np.zeros((66, 9), np.int8)
    atom[:, 7] = 3
    atom[63, :8] = [3, 2, 0, -1, 0, 0, 0, 2]
    atom[64, :8] = [2, 3, 1, 1, 1, 1, 5, 2]
    atom[55, 0] = 4
    atom[62, 0] = 5
    rows = [(i, i + 1) for i in range(65)] + [(64, 60), (61, 25), (61, 26), (61, 27)]
    edges = np.array(rows, np.uint8)
    atom[:, 1] = np.bincount(edges.flatten())
    kind = np.zeros((len(edges), 3), np.int8)
    kind[:, 0] = 1
    kind[62:65, 0] = [2, 4, 3]
    return dict(
        status=np.zeros(1, np.uint8),
        atom_off=np.array([0, len(atom)]),
        atom=atom,
        bond_off=np.array([0, len(edges)]),
        bond=edges,
        bond_feat=kind,
    )


def build():
    cols = sample()
    one = np.array([0])
    raw = s.Builder(np.array([99999]), np.array([66]))
    raw.add(one, one, cols)
    return raw.finish(), cols


def test_all_directed_native_paths():
    raw, cols = build()
    stats = issue.audit(raw, [(np.array([0]), np.array([0]), cols)])
    assert stats == dict(atoms=66, directed=138, max_degree=5)
    assert raw.roots[63].tolist() == [4, 56, 2, 32]
    assert raw.roots[64].tolist() == [3, 73, 27, 37]
    assert raw.counts[64, 1, 0] == 3
    assert raw.counts[64, 1, 2] == 1
    assert raw.counts[64, 1, 9] == 1
    assert raw.counts[64, 1, 15] == 1
    assert raw.counts[64, 1, 14] == 2


def test_missing_axes_fail_closed():
    raw, cols = build()
    sites = np.zeros((3, 48, 8), np.uint8)
    bridge = SimpleNamespace(sid=np.array([-1, 9, 99999]), whole=np.zeros((3, 24), np.uint8))
    bridge.whole[2, 5] = 66
    with pytest.raises(ValueError, match="unmarked"):
        raw.locate(bridge, sites)
    sites[2, 4, 2] = 128
    assert raw.locate(bridge, sites).tolist() == [-1, -1, 0]
    sites[1, 0, 2] = 64
    with pytest.raises(ValueError, match="missing"):
        raw.locate(bridge, sites)
    empty = s.Builder(np.array([99]), np.array([65]))
    with pytest.raises(ValueError, match="incomplete"):
        empty.finish()
    with pytest.raises(ValueError, match="changed raw"):
        empty.add([0], [0], cols)


@pytest.mark.gpu
def test_overlay_replaces_only_live_affected_cuts():
    raw, cols = build()
    with torch.cuda.stream(torch.cuda.Stream()):
        patch = s.Overlay(raw, np.array([-1, -1, 0], np.int32), "cuda")
        sites = torch.zeros((3, 48, 8), dtype=torch.uint8, device="cuda")
        index = torch.tensor([[2, 1]], dtype=torch.int32, device="cuda")
        n = len(cols["bond"])
        cuts = np.zeros((n + 2, 24), np.uint8)
        cuts[:n, 2:4] = cols["bond"]
        cuts[:n, 4] = cols["bond_feat"][:, 0]
        cut = torch.as_tensor(cuts, device="cuda")
        valid = torch.arange(n + 2, device="cuda") <= n
        owner = torch.zeros((n + 2,), device="cuda", dtype=torch.int32)
        owner[n:] = 1
        roots = torch.full((n + 2, 2, 4), 103, device="cuda", dtype=torch.uint8)
        args = (sites, index, cut, owner, valid, roots)
        assert patch.apply(*args, chemical=False) is None
        patch.apply(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            env = patch.apply(*args)
        graph.replay()
        assert torch.equal(roots[:n].cpu(), torch.from_numpy(raw.roots[cols["bond"]]))
        assert torch.all(roots[n:] == 103) and not env[n:].count_nonzero()
        expected = np.empty((n, 2, 32), np.int32)
        for i, (a, b) in enumerate(cols["bond"]):
            order = cols["bond_feat"][i, 0]
            for d, (x, y) in enumerate(((a, b), (b, a))):
                values = raw.counts[x, 1] - raw.counts[y, 0]
                values[14 if order != 4 else 15] -= order - 1 if order != 4 else 1
                expected[i, d, :16] = values
            for d, y in enumerate((b, a)):
                term = expected[i, 1 - d, :16].copy()
                pi = cols["atom"][y, 4] or cols["atom"][y, 7] in (1, 2)
                term[3], term[4] = term[3:5].sum(), (term[1:5].sum() if pi else 0)
                expected[i, d, 16:] = raw.counts[(a, b)[d], 2] - term
        target = torch.from_numpy(expected).float()
        assert torch.equal(env[:n].cpu(), (target / (1 + target)).bfloat16())
        valid.zero_()
        roots.zero_()
        graph.replay()
        assert not roots.count_nonzero() and not env.count_nonzero()
