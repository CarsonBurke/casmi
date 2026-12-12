import numpy as np

from scripts.discovery.masked_partners_build import project


def resolve(labels, order, orientation=0, ring=False):
    old = np.arange(len(labels))
    order = np.array(order)
    inverse = order.argsort()
    atoms = np.array(labels, np.int32)[order] + (16 << 11)
    x, y = inverse[old[:-1]], inverse[old[1:]]
    if orientation:
        x, y = y, x
    code = np.full(len(x), 2)
    code[0] = code[-1] = 1
    edges = (x + (y << 8) + (code << 16)).astype(np.int32)
    if ring:
        edges[1:-1] += 8 << 16
        edges = np.r_[edges, np.int32(inverse[1] + (inverse[-2] << 8) + (9 << 16))]
    out = np.zeros((1, 8), np.uint8)
    project(0, 1, np.array([0, len(atoms)]), np.array([0, len(edges)]), atoms, edges, out)
    return out[0]


def test_bridge_direction_and_formula():
    labels = [6, 0, 3, 2, 0, 7]
    initial = resolve(labels, np.arange(6))
    for order in (np.arange(6), np.array([2, 1, 5, 3, 4, 0]), np.arange(6)[::-1]):
        row = resolve(labels, order, 1)
        assert set(row[:2]) == {0, 4}
        assert set(map(tuple, order[row[2:6]].reshape(-1, 2))) == {(0, 1), (5, 4)}
        assert row[6] == 8 and row[7] == initial[7]
    alternative = [7, 0, 3, 2, 0, 6]
    assert resolve(alternative, np.arange(6))[7] == initial[7]


def test_symmetry_and_second_shell():
    symmetric = [6, 0, 3, 3, 0, 7]
    assert resolve(symmetric, np.arange(6))[1] == 255
    deep = [6, 0, 3, 2, 4, 3, 0, 7]
    assert resolve(deep, np.arange(8), ring=True)[6] // 8 == 2


def test_hidden_contacts_and_symmetry():
    import torch

    from casmi.inverse.masked_partners import Partners, disconnect, objective
    from scripts.discovery.atom_context_store import GraphBatch

    atoms = torch.zeros((2, 6, 9), dtype=torch.int32)
    atoms[:, :, 0] = torch.tensor([6, 0, 3, 2, 0, 7])
    bond = torch.zeros(2, 12, dtype=torch.int32)
    bond[:, :5] = 1
    src = torch.zeros_like(bond)
    src[:, :5] = torch.arange(5)
    dst = src + bond
    g = GraphBatch(atoms, torch.ones(2, 6, dtype=torch.bool), src, dst, bond)
    row = torch.tensor([[0, 4, 0, 1, 5, 4, 8, 1], [0, 255, 0, 1, 0, 1, 0, 1]], dtype=torch.uint8)
    altered = g._replace(src=src.clone(), dst=dst.clone())
    altered.src[0, 4] = 1
    altered.dst[0, 0] = 4
    net = Partners()
    original = net(g, row)
    hidden = net(altered, row)
    assert all(torch.equal(a, b) for a, b in zip(original, hidden, strict=True))
    reverse = row.clone()
    reverse[0, 3], reverse[0, 5] = 4, 1
    swapped = net(altered, reverse)
    torch.testing.assert_close(original[0][0], -swapped[0][0])
    assert disconnect(g, row).bond.sum(1).tolist() == [3, 4]
    assert torch.isfinite(objective(original, row)).all()
    assert all(name.split(".")[0] not in ("full", "local") for name in net.trunk())


def test_transfer_only_graph_parameters():
    import pytest
    import torch

    from casmi.inverse.atom_ion import AtomIon
    from casmi.inverse.masked_partners import Partners
    from scripts.discovery.masked_partners_release import install

    dst = AtomIon()
    before = dst.keys.weight.detach().clone()
    identity = id(dst.start.weight)
    donor = Partners().trunk()
    assert install(dst, donor) is dst
    assert torch.equal(dst.start.weight, donor["start.weight"])
    assert id(dst.start.weight) == identity
    assert torch.equal(dst.keys.weight, before)
    with pytest.raises((ValueError, RuntimeError)):
        install(dst, {**donor, "keys.weight": dst.keys.weight})
