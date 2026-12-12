"""Only synthetic neutral graphs and invented two-channel query vectors."""

from dataclasses import replace
from itertools import permutations
from math import log

import numpy as np
import pytest
import torch

from casmi.v35.bridge import EndpointHead, bond_nll, bridge, hide_bond, product_log_probs


def _alcohol(n, site):
    chain = [(i, i + 1, 1) for i in range(n - 1)]
    return hide_bond([6] * n + [8], chain + [(site, n, 1)], (site, n))


def _train_once(head, question, measured, labels):
    loss = bond_nll(head(question, measured), question, labels, objective="balanced").mean()
    (grad,) = torch.autograd.grad(loss, head.response)
    with torch.no_grad():
        head.response.sub_(grad)
    return grad


def test_unmarked_pieces_hide_both_sites_and_atom_classes_under_every_atom_order():
    # The partial drawing is C-C-O plus N-C. Neither endpoint's element is supplied.
    z = [6, 6, 8, 7, 6]
    partial = [(0, 1, 1), (1, 2, 1), (3, 4, 1)]
    q = bridge(z, partial)
    assert len(q.pairs) == 6
    labels = set()
    for a, b in [(0, 3), (1, 3), (2, 4)]:
        edges = partial + [(a, b, 1)]
        ref, label = hide_bond(z, edges, (a, b))
        labels.add(label)
        assert ref == q
        for order in permutations(range(5)):
            # Move the original bond to the beginning, reverse every bond,
            # and permute the hidden endpoints along with all other atoms.
            moved = [(order.index(j), order.index(i), k) for i, j, k in reversed(edges)]
            assert hide_bond([z[j] for j in order], moved, moved[0][:2]) == (q, label)
    assert len(labels) == 3


def test_same_product_action_gradients_and_parameter_cancellation():
    q, terminal = _alcohol(3, 0)
    assert _alcohol(3, 2) == (q, terminal)
    middle_question, middle = _alcohol(3, 1)
    assert middle_question == q and terminal != middle
    order = [i for i, k in enumerate(q.classes) if k == terminal] + [q.classes.index(middle)]
    assert len(order) == 3
    z = torch.zeros(3, dtype=torch.double, requires_grad=True)
    for objective, nll, deriv in [
        ("single", log(3), [-2 / 3, 1 / 3, 1 / 3]),
        ("marginal", log(3 / 2), [-1 / 6, -1 / 6, 1 / 3]),
        ("balanced", log(2), [-1 / 4, -1 / 4, 1 / 2]),
    ]:
        loss = bond_nll(z, q, terminal, objective=objective)
        assert loss.item() == pytest.approx(nll)
        (grad,) = torch.autograd.grad(loss, z)
        torch.testing.assert_close(grad[order], z.new_tensor(deriv))
    # Inside a model tying the correct aliases, the action gradient change
    # can cancel, leaving identical update directions for the first two losses.
    model = EndpointHead(2).double()

    def gradient(name):
        score = model(q, z.new_tensor([[0.7, 0.3]]))
        return torch.autograd.grad(bond_nll(score, q, [terminal], objective=name).sum(), model.response)[0]

    torch.testing.assert_close(gradient("single"), gradient("marginal"))
    assert (gradient("single") - gradient("balanced")).abs().max() > 0.1


@pytest.mark.parametrize("balanced", [False, True])
def test_label_marginal_and_derivatives_with_asymmetric_alias_scores(balanced):
    q, target = _alcohol(3, 0)
    equivalent = [i for i, k in enumerate(q.classes) if k == target]
    wrong = q.classes.index(1 - target)
    values = torch.tensor([0.7, -0.3, 0.4], dtype=torch.double, requires_grad=True)
    objective = "balanced" if balanced else "marginal"
    loss = bond_nll(values, q, target, objective=objective)
    mass = values.detach().exp()
    if balanced:
        mass[equivalent] /= 2
    conditional = mass.clone()
    conditional[wrong] = 0
    assert loss.item() == pytest.approx(log(mass.sum().item() / conditional.sum().item()))
    (grad,) = torch.autograd.grad(loss, values)
    torch.testing.assert_close(grad, mass / mass.sum() - conditional / conditional.sum())
    swap = list(range(3))
    a, b = equivalent
    swap[a], swap[b] = b, a
    moved = bond_nll(values[swap], q, target, objective=objective)
    torch.testing.assert_close(moved, loss)
    torch.testing.assert_close(torch.autograd.grad(moved, values)[0], grad)
    assert bond_nll(values[swap], q, target, objective="single") != bond_nll(
        values, q, target, objective="single"
    )
    # A global softmax followed by a probability sum would underflow here.
    extreme = torch.full((3,), -1200.0, dtype=torch.double)
    extreme[wrong] = 1600.0
    severe = bond_nll(extreme, q, target, objective=objective)
    assert severe.item() == pytest.approx(2800 if balanced else 2800 - log(2))


@pytest.mark.parametrize("n", [3, 4])
def test_identical_hole_exchange_and_erasure_after_one_gradient_step(n):
    channels = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.double)
    head = EndpointHead(2).double()
    q, terminal = _alcohol(3, 0)
    _train_once(head, q, channels, [terminal, _alcohol(3, 1)[1]])
    hole, t = _alcohol(n, 0)
    other, c = _alcohol(n, 1)
    assert hole == other and t != c

    def odds(data):
        logp = product_log_probs(head(hole, data), hole, balanced=True)
        return logp[:, t] - logp[:, c]

    desired = channels.new_tensor([0.32, -0.32])
    torch.testing.assert_close(odds(channels), desired)
    torch.testing.assert_close(odds(channels.flip(0)), -desired)
    torch.testing.assert_close(odds(channels.mean(0).expand(2, -1)), torch.zeros_like(desired))
    # Poison the class mapping in a fabricated example. Even deliberately
    # wrong labels cannot change the prediction path.
    poison = replace(hole, classes=(9,) * len(hole.pairs))
    torch.testing.assert_close(head(hole, channels), head(poison, channels), atol=0, rtol=0)


def test_joint_target_discerns_dependence_when_endpoint_marginals_are_identical():
    chain = [(0, 1, 1), (1, 2, 1), (3, 4, 1), (4, 5, 1)]
    q = bridge([6] * 6, chain)
    outcomes = []
    for a, b in ((0, 3), (1, 4), (0, 4), (1, 3)):
        same, product = hide_bond([6] * 6, chain + [(a, b, 1)], (a, b))
        assert same == q
        outcomes.append(product)
    tt, cc, tc, ct = outcomes
    assert tc == ct and [q.classes.count(t) for t in (tt, cc, tc)] == [4, 1, 4]
    signal = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.double)
    additive = EndpointHead(2, joint=False).double()
    joint = EndpointHead(2).double()
    separate = _train_once(additive, q, signal, outcomes)
    together = _train_once(joint, q, signal, outcomes)
    assert separate.abs().max() < 1e-14
    assert together.abs().max().item() == pytest.approx(1 / 3)
    logp = product_log_probs(joint(q, signal), q, balanced=True)
    torch.testing.assert_close(logp[:, tt], logp[:, cc])
    torch.testing.assert_close(logp[:, tt] - logp[:, tc], signal.new_tensor([0.25, 0.25, -0.5, -0.5]))


def test_no_false_distinction_if_every_action_is_correct():
    q = bridge([6] * 4, [(0, 1, 1), (2, 3, 1)])
    assert q.products == 1 and len(q.pairs) == 4
    z = torch.arange(4.0, requires_grad=True)
    loss = bond_nll(z, q, 0)
    assert loss.item() == 0 and bond_nll(z, q, 0, objective="single") > 0
    assert torch.equal(torch.autograd.grad(loss, z)[0], torch.zeros_like(z))
    assert bridge([6, 8], []).pairs == ((0, 1),)


@pytest.mark.parametrize(
    "atoms,edges",
    [
        ([], []),
        ([6], []),
        ([6] * 3, []),
        ([6, 8], [(0, 1, 1)]),
        ([7, 7, 8], [(0, 1, 3)]),  # no spare valence on the nitrogen pair
        ([6, 8, 6], [(0, 1, 3)]),
        ([6, 7, 6], [(0, 1, 0)]),
        ([6, 6, 6], [(0, 1, 1), (1, 0, 1)]),
        ([8, 6], [(0, 2, 1)]),
        ([8, 6], [(-1, 0, 1)]),
        ([8, 6], [(1, 1, 1)]),
        ([6.0, 8.0], []),
        ([6, 206], []),
        ([[6, 3], [8, 1]], []),  # hidden H counts or atom-map IDs
        ([6, 8, 6], [(0, 1, 1, 99)]),  # ring or source feature
        ([6, 8, 6], np.array([[0.0, 1.0, 1.0]])),
    ],
)
def test_reject_unsupported_or_leaking_inputs(atoms, edges):
    with pytest.raises(ValueError):
        bridge(atoms, edges)


@pytest.mark.parametrize(
    "edges,cut",
    [
        ([(0, 1, 1), (1, 2, 1), (2, 0, 1)], (0, 1)),
        ([(0, 1, 2), (1, 2, 1)], (0, 1)),
        ([(0, 1, 1)], (0, 1)),
        ([(0, 1, 1), (1, 2, 1)], (0, 2)),
        ([(0, 1, 1), (1, 2, 1)], (0, 1, 2)),
    ],
)
def test_allow_only_a_single_bridge_of_connected_product(edges, cut):
    with pytest.raises(ValueError):
        hide_bond([6] * 3, edges, cut)


def test_loss_rejects_wrong_shape_class_or_unknown_objective():
    q, y = _alcohol(3, 0)
    z = torch.ones(3)
    for invalid in (-1, q.products, [y], 1.0):
        with pytest.raises(ValueError):
            bond_nll(z, q, invalid)
    for bad in (z[:2], z.long(), z * torch.nan):
        with pytest.raises(ValueError):
            bond_nll(bad, q, y)
    with pytest.raises(ValueError):
        bond_nll(z, q, y, objective="other")
    with pytest.raises(ValueError):
        EndpointHead(2)(q, z[None])


def test_a_broadcast_target_can_be_satisfied_while_the_bond_is_undetermined():
    q, terminal = _alcohol(3, 0)
    # A toy scalar similarity copied to every action. At the exact optimum of
    # that task the balanced product probabilities remain 1/2 for each site.
    z = torch.full((3,), log(3), dtype=torch.double, requires_grad=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.full_like(z, 0.75))
    (broadcast,) = torch.autograd.grad(loss, z)
    specific = bond_nll(z, q, terminal, objective="balanced")
    (local,) = torch.autograd.grad(specific, z)
    assert broadcast.abs().max() < 1e-14 and specific.item() == pytest.approx(log(2))
    assert local.abs().max().item() == pytest.approx(0.5)


def test_reject_invalid_query_channel_axes():
    with pytest.raises(ValueError):
        EndpointHead(0)
    head = EndpointHead(2)
    for bad in (torch.ones(2, 2, dtype=torch.long), torch.tensor([[0.5, torch.nan]])):
        with pytest.raises(ValueError):
            head(bridge([6, 8], []), bad)
