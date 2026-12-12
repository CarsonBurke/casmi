"""Directional neighborhoods on chains, triangles, branches and quotient roots."""

import pytest
import torch
import torch.utils._triton  # load the shared CUDA availability cache before test setup

from casmi.inverse import cleavage_environment as env


def fixture():
    sites = torch.zeros((4, 48, 8), dtype=torch.uint8)

    def atom(graph, u, elem=1, h=0, q=0, aromatic=0, rings=0, hyb=3):
        sites[graph, u, :4] = torch.tensor((elem, h + 8 * (8 + q), aromatic * 8 + rings * 16, hyb * 16))

    def bond(graph, u, v, order=1):
        for a, b in ((u, v), (v, u)):
            site = sites[graph, a]
            site[4 + int(site[2] & 7)] = 1 + b + 64 * (order - 1)
            site[2] += 1

    # u0 to v1. Left branches lead to O and protonated N via planar C,
    # and the same oxygen via a saturated branch. The right branch is sulfur.
    atom(1, 0)
    atom(1, 1, elem=3, q=1)
    atom(1, 2, hyb=2)
    atom(1, 3, h=2)
    atom(1, 4, elem=6, h=1)
    atom(1, 5, elem=4, q=-1, hyb=2)
    atom(1, 6, elem=3, h=2, q=1)
    atom(1, 7, elem=5)
    atom(1, 8, elem=4, h=1)
    for edge in ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5, 2), (2, 6), (3, 8), (4, 7)):
        bond(1, *edge)
    atom(2, 0, elem=3, aromatic=1, rings=1, hyb=2)
    atom(2, 1, elem=4, aromatic=1, rings=1, hyb=2)
    atom(2, 2, aromatic=1, rings=2, hyb=2)
    bond(2, 0, 1, 4)
    bond(2, 1, 2, 4)
    bond(2, 0, 2, 4)
    # Maximum fanout and hydrogen count exercise independent packed bytes.
    for i in range(17):
        atom(3, i, elem=8 if i > 4 else 5, h=7, q=-1, rings=3, hyb=1)
    for i in range(4):
        bond(3, 0, i + 1, 3)
        for j in range(3):
            bond(3, i + 1, 5 + i * 3 + j, 3)
    index = torch.tensor([[2, 1], [0, 3]], dtype=torch.int32)
    cut = torch.zeros((7, 24), dtype=torch.uint8)
    cut[:, :2] = torch.tensor([[0, 1], [1, 0], [0, 1], [2, 2], [255, 255], [0, 1], [7, 4]])
    candidate = torch.tensor([1, 1, 0, 1, 99, 3, 1], dtype=torch.int32)
    live = torch.tensor([True, True, True, True, False, True, True])
    return sites, index, cut, candidate, live


def test_directional_substitution_and_nonbacktracking():
    z = env.environment(*fixture())
    assert z.shape == (7, 2, 32) and z.dtype == torch.float32
    assert z.min() >= 0 and z.max() < 1 and len(set(env.FIELDS)) == 32
    assert torch.equal(z[0], z[1].flip(0))
    assert z[3:5].count_nonzero() == 0 and z[6, 0].count_nonzero() == 0
    counts = (z / (1 - z)).round().int()
    values = dict(zip(env.FIELDS, counts[0].T.tolist(), strict=True))
    assert values["near_paths"] == [2, 1]
    assert values["near_branch"] == [1, 0]
    assert values["near_hydrogens"] == [2, 1] and values["near_polar_H"] == [0, 1]
    assert values["near_S"] == [0, 1]
    assert values["near_aliphatic_pi"] == [1, 0]
    assert values["near_N"] == [0, 0] and values["near_cation"] == [0, 0]
    assert values["next_paths"] == [3, 1]
    assert values["next_O"] == [2, 0] and values["next_polar_via_pi"] == [2, 0]
    assert values["next_N"] == [1, 0] and values["next_P_or_S"] == [0, 1]
    assert values["next_cation"] == values["next_anion"] == [1, 0]
    assert values["next_multiple"] == [1, 0]
    assert values["next_polar_H"] == [2, 0]
    ring = dict(zip(env.FIELDS, counts[2].T.tolist(), strict=True))
    assert ring["near_paths"] == ring["next_paths"] == [1, 1]
    assert ring["near_aromatic_bond"] == ring["next_aromatic"] == [1, 1]
    assert ring["near_rings"] == [2, 2] and ring["near_aliphatic_pi"] == [0, 0]
    assert ring["next_N"] == [0, 1] and ring["next_O"] == [1, 0]
    stress = dict(zip(env.FIELDS, counts[5, 0].tolist(), strict=True))
    assert stress["next_paths"] == stress["next_other_element"] == 9
    assert stress["next_multiple"] == stress["next_aliphatic_pi"] == 18
    assert stress["next_hydrogens"] == 63 and stress["next_rings"] == 27


def test_invariant_to_atom_slot_and_row_numbering():
    sites, index, cut, candidate, live = fixture()
    expected = env.environment(sites, index, cut, candidate, live)
    perm = torch.arange(47, -1, -1)
    sites = sites[:, perm].contiguous()
    codes = sites[..., 4:].flip(-1)
    sites[..., 4:] = torch.where(codes == 0, 0, (codes & 192) + 49 - (codes & 63))
    cut[live, :2] = 47 - cut[live, :2]
    cut[:, 2:] = 255
    assert torch.equal(env.environment(sites.flip(0), 3 - index, cut, candidate, live), expected)
    # Switching to saturated C changes only the via-center interaction at radius 2.
    sites[1, 45, 3] = 48
    actual = env.environment(sites, index, cut, candidate, live)
    assert actual[0, 0, env.FIELDS.index("next_polar_via_pi")] == 0
    assert actual[0, 0, env.FIELDS.index("next_O")] == expected[0, 0, env.FIELDS.index("next_O")]


def test_empty_and_invalid():
    sites, index, cut, candidate, live = fixture()
    assert env.environment(sites, index, cut[:0], candidate[:0], live[:0]).shape == (0, 2, 32)
    with pytest.raises(ValueError):
        env.environment(sites, index.long(), cut, candidate, live)
    with pytest.raises(ValueError):
        env.environment(sites, index, cut, candidate, live.byte())


@pytest.mark.gpu
def test_mutable_cuda_graph_against_oracle():
    inputs = fixture()
    with torch.cuda.stream(torch.cuda.Stream()):
        cuda = [x.cuda() for x in inputs]
        env.environment(*cuda)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            z = env.environment(*cuda)
        for value in (1, 2, 3):
            inputs[1][0, 1] = value
            inputs[-1][0] = value != 2
            cuda[1].copy_(inputs[1])
            cuda[-1].copy_(inputs[-1])
            graph.replay()
            expected = env.reference(*inputs).bfloat16()
            assert torch.equal(z.cpu(), expected)
