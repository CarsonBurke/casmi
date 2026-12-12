"""A path ensemble's values and derivatives against explicit enumeration."""

import pytest
import torch
from test_inverse_observable_products import _args

from casmi.inverse import cooperative_cleavage, trajectory_site
from casmi.inverse import fragment_lineage as reader
from casmi.inverse import fragment_lineage_features as features
from casmi.inverse import fragment_lineage_pack as pack


def _ints(x):
    return torch.tensor(x, dtype=torch.int32)


def _links(parent, child):
    return pack.Links(_ints(parent), _ints(child), _ints(parent) >= 0, torch.tensor(False))


def test_competing_parents_hidden_route_shared_credit_and_gradients():
    key = _ints([0, 0, 1, 2, 2, 3])
    mass = torch.tensor([0.4, 0.8, 1.25, 1.85, 0.275, 1.05], requires_grad=True)
    edges = _links([0, 1, 0, 2, 1, 3, 4], [2, 2, 3, 3, 4, 5, 5])
    change = torch.tensor([0.4, -0.5, 0.5, 0.8, -0.7, 0.2, 0.1], requires_grad=True)
    total = torch.zeros(4).index_add(0, key, mass)
    actual = reader.propagate(key, mass, total, edges, change)
    current = mass
    expected = []
    for _ in range(2):
        result = []
        for j, m in enumerate(mass):
            hidden = torch.ones(())
            numerator, denominator = hidden, hidden
            for p, d, diff in zip(edges.parent, edges.child, change, strict=True):
                if d == j:
                    q = current[p] / (1 + current[key == key[p]].sum())
                    numerator = numerator + q * (1 + diff)
                    denominator = denominator + q
            result.append(m * numerator / denominator)
        current = torch.stack(result)
        expected.append(torch.zeros(4).index_add(0, key, current))
    torch.testing.assert_close(actual, tuple(expected))
    torch.testing.assert_close(
        torch.autograd.grad(actual[1].sum(), (mass, change)),
        torch.autograd.grad(expected[1].sum(), (mass, change)),
    )
    assert not torch.equal(*actual)
    assert actual[1][0] == total[0]


def test_uniformized_parent_posterior_conserves_strength_and_neutral_links_do_nothing():
    key = _ints([0, 0, 1, 1])
    mass = torch.tensor([1.0, 9.0, 0.2, 1.0])
    total = torch.zeros(2).index_add(0, key, mass)
    count = torch.full_like(total, 2.0)
    sender = reader.posterior(key, mass, total, count)
    assert sender[0] == sender[1]
    torch.testing.assert_close(torch.zeros_like(total).index_add(0, key, sender), total / (1 + total))
    a, b = _links([0], [2]), _links([1], [2])
    for intervention in (None, count):
        result = reader.propagate(key, mass, total, a, torch.zeros(1), intervention)
        assert torch.equal(result[0], total) and torch.equal(result[1], total)
        p = reader.propagate(key, mass, total, a, torch.ones(1), intervention)
        q = reader.propagate(key, mass, total, b, torch.ones(1), intervention)
        assert torch.equal(p[0], q[0]) == (intervention is not None)


def _example():
    primary, peaks, env, second, neighbors, counts = _args()
    second.batch.hit[0, 0] = 1
    n = 2 * (len(primary[0].cut) + len(second.batch.ring))
    graph = trajectory_site.Graph(
        torch.randn(n, 32),
        torch.full((2, n), -1, dtype=torch.int32),
        torch.randn(len(second.marks), 16),
        torch.zeros((), dtype=torch.bool),
    )
    args = (
        primary,
        peaks,
        env,
        second,
        neighbors,
        torch.randn(1, 2, 48).bfloat16(),
        torch.randint(0, 256, (7, 2, 32), dtype=torch.uint8),
        torch.ones(1),
        counts.primary,
        graph,
    )
    links = pack.Links(_ints([0, 0]), _ints([2, 0]), torch.tensor([True, False]), torch.tensor(False))
    return args, links


def test_physical_marks_release_new_endpoint_sign_and_neutral_hydrogens():
    args, links = _example()
    primary, peaks, _, second = args[:4]
    b = primary[0]
    primary[2][0, 0] = 0.5
    second.marks[0, 0] = 0.0
    primary[1][0, 0, 23] = 5 / 32
    second.inventory[0, 0, 7] = 3 / 32
    b.hit[0, 4:6] = _ints([246, 255])
    second.batch.hit[0, 4:6] = _ints([20, 0])
    flow = features.describe(primary, peaks, second, links)
    assert flow.bond.tolist() == [3, 0]
    fields = dict(zip(features.FIELDS, flow.marks[0], strict=True))
    assert fields["H"] == 3 / 32 and fields["loss_mass"] == 36 / 128
    assert fields["delta_h"] == 0.5 and fields["gap_error"] < 0
    assert fields["first_parent"] and not fields["first_child"]
    assert not flow.marks[1].any()


def test_initialization_and_training_vs_exact_geometry_control():
    args, links = _example()
    flow = features.describe(args[0], args[1], args[3], links)
    net = reader.Reader("lineage")
    base = cooperative_cleavage.Reader("geometry")
    base.load_state_dict({k: net.state_dict()[k] for k in base.state_dict()})
    expected = base(*args)
    outputs = net(*args, flow, controls=True)
    for value in outputs:
        torch.testing.assert_close(value, expected)
    outputs[0].sum().backward()
    assert net.effect.weight.grad.abs().sum() > 0
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in net.parameters())
    with torch.no_grad():
        net.effect.weight.fill_(0.4)
    net.zero_grad()
    aligned, short, _, erased = net(*args, flow, controls=True)
    torch.testing.assert_close(aligned, short)
    torch.testing.assert_close(erased, expected)
    assert aligned[0, 0] != erased[0, 0] and not aligned[0, 1:].any()
    aligned.sum().backward()
    for layer in (net.direct, net.central, net.reaction, net.new_bond):
        assert layer.weight.grad.abs().sum() > 0


def test_virtual_packing_group_reorder_duplicate_ids_and_padding():
    store = pack.Store(
        _ints([0, 1, 3, 3, 4, 4, 4]),
        _ints([0, 1, 1, 1, 3, 3, 3]),
        2,
        _ints([0, 1, 2, 2, 3, 3, 3]),
        _ints([65536, 1, 2]),
        1,
        5,
    )
    result = store(_ints([1, 2, 0, 1]), 6, 5)
    assert result.parent.tolist() == [7, 1, 3, 10, 0]
    assert result.child.tolist() == [0, 8, 2, 4, 0]
    assert result.active.tolist() == [True] * 4 + [False]
    assert not result.overflow
    for ids, n1, n2 in (([0, 0, 0], 9, 3), ([1, 0], 3, 3), ([1, 0], 4, 2), ([3], 1, 1)):
        failed = store(_ints(ids), n1, n2)
        assert failed.overflow and not failed.active.any()
    with pytest.raises(ValueError, match="inconsistent"):
        pack.Store(store.primary, store.secondary, 2, store.prefix, store.pairs, 3, 7)


def test_registry_and_projection_signatures():
    from scripts.discovery import event_grade
    from scripts.discovery import fragment_lineage_issue as trial

    event_grade.declaration(trial)
    for role in ("receiver", "historical"):
        proof = trial.binding("fit", role)
        assert proof["upstream"]["role"] == role
        assert {"ancestry", "chemistry", "scan_context", "moments", "primary"} <= proof["upstream"].keys()
