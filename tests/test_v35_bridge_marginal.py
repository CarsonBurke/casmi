"""All fixtures are invented neutral graphs. No chemistry or measurement store."""

from dataclasses import replace
from itertools import combinations, permutations
from math import log

import pytest
import torch

from casmi.v35.bridge import bridge
from casmi.v35.bridge_marginal import _single_bridges, all_cuts, bind, menu_loss, open_logp, pack

CHAIN = ([6] * 4, [(0, 1, 1), (1, 2, 1), (2, 3, 1)])
STAR = ([6] * 4, [(0, 1, 1), (0, 2, 1), (0, 3, 1)])
RING = ([6] * 3, [(0, 1, 1), (1, 2, 1), (0, 2, 1)])
ATOM = ([8], [])


def _offers():
    # Blind menus assembled directly from unmarked fragments.
    a = bridge([6] * 4, [(0, 1, 1), (1, 2, 1)])  # 1+3 carbons
    b = bridge([6] * 4, [(0, 1, 1), (2, 3, 1)])  # 2+2 carbons
    other = bridge([7, 8], [])
    return a, b, other


def _scores(x):
    return torch.tensor(x, dtype=torch.double, requires_grad=True)


def test_every_bridge_against_literal_edge_deletion():
    n = 5
    edges = list(combinations(range(n), 2))

    def connected(bonds):
        visited = {0}
        for _ in range(n - 1):
            for a, b, _ in bonds:
                if a in visited or b in visited:
                    visited.update((a, b))
        return len(visited) == n

    for mask in range(1 << len(edges)):
        bonds = [(a, b, 2 if i % 4 == 1 else 1) for i, (a, b) in enumerate(edges) if mask & (1 << i)]
        if not connected(bonds):
            with pytest.raises(ValueError):
                _single_bridges(n, bonds)
            continue
        expected = [
            k
            for k, (_, _, order) in enumerate(bonds)
            if order == 1 and not connected(bonds[:k] + bonds[k + 1 :])
        ]
        assert sorted(_single_bridges(n, bonds)) == expected


@pytest.mark.parametrize("drawing", [STAR, CHAIN])
def test_permutation_and_cut_multiplicity(drawing):
    z, edges = drawing
    expected = all_cuts(*drawing)
    a, b, _ = _offers()
    if drawing == CHAIN:
        assert {cut.question: cut.copies for cut in expected} == {a: 2, b: 1}
    else:
        assert {cut.question: cut.copies for cut in expected} == {a: 3}
    for order in permutations(range(4)):
        moved = [(order[j], order[i], kind) for i, j, kind in reversed(edges)]
        assert all_cuts(z, moved) == expected


def test_closed_product_simplex_counts_each_emission_once():
    a, b, _ = _offers()
    menu = bind(pack([CHAIN, STAR]), [[a, b], [a, b]])
    # Only 10 actions require scoring. All four 2+2 actions return the chain.
    assert len(menu.batch.group) == 3 + 4 + 3
    event = menu_loss(menu, torch.zeros(4), torch.zeros(10), torch.zeros(2))
    expected = torch.tensor([1 / 2, 1 / 6])
    torch.testing.assert_close(event.exact_logp.exp(), expected)
    torch.testing.assert_close(event.outside_logp.exp(), torch.full((2,), 1 / 3))
    torch.testing.assert_close(event.event_nll, -expected.log())
    assert event.supported.all()
    assert (event.exact_logp.exp().sum() + event.outside_logp[0].exp()).item() == pytest.approx(1)
    # One offered question is missing for the straight chain. Reverse indexing
    # must never silently add the missing pair back.
    reduced = bind(pack([CHAIN]), [[a]])
    partial = menu_loss(reduced, torch.zeros(1), torch.zeros(3), torch.zeros(1))
    assert partial.exact_logp.exp().item() == pytest.approx(0.25)


@pytest.mark.parametrize("balanced", [True, False])
def test_ragged_event_and_gradients_against_independent_probability_tree(balanced):
    a, b, other = _offers()
    # Identify the central site by degree without using any class markers.
    degrees = [sum(i in (u, v) for u, v, _ in a.bonds) for i in range(4)]
    central = next(k for k, pair in enumerate(a.pairs) if degrees.index(2) in pair)
    ends = [i for i in range(3) if i != central]
    menus = [[a, other, b], [b, other, a], [a], []]
    menu = bind(pack([CHAIN, STAR, RING, ATOM]), menus)
    assert tuple(c.question for c in menu.batch.cuts) == (a, b, a)
    assert menu.owner.tolist() == [0, 0, 0, 1, 1, 1, 2]
    pieces = _scores([0.3, -0.2, 0.5, 0.7, 0.9, -0.3, 0.4])
    joins = _scores([1.0, -0.2, 0.2, 2.0, 0.3, 0.6, -0.1, 0.8, -0.4, 0.1])
    escape = _scores([0.2, 0.1, -0.1, 0.3])
    result = menu_loss(menu, pieces, joins, escape, balanced=balanced)
    assert result.supported.tolist() == [True, True, False, False]
    assert torch.isneginf(result.exact_logp[2:]).all()

    def p_terminal(scores):
        e = scores.exp()
        end = e[ends].sum() / (2 if balanced else 1)
        return end / (end + e[central])

    z0 = pieces[:3].exp().sum() + escape[0].exp()
    z1 = pieces[3:6].exp().sum() + escape[1].exp()
    p0 = (pieces[0].exp() * p_terminal(joins[:3]) + pieces[2].exp()) / z0
    p1 = pieces[5].exp() * (1 - p_terminal(joins[7:])) / z1
    p2 = escape[2].exp() / (pieces[6].exp() + escape[2].exp())
    expected = -torch.stack([p0, p1, p2, p0.new_tensor(1.0)]).log()
    torch.testing.assert_close(result.event_nll, expected, rtol=1e-12, atol=1e-13)
    inputs = pieces, joins, escape
    grads = torch.autograd.grad(result.event_nll.sum(), inputs)
    reference = torch.autograd.grad(expected.sum(), inputs)
    for actual, literal in zip(grads, reference, strict=True):
        torch.testing.assert_close(actual, literal, atol=1e-13, rtol=1e-12)
    assert grads[0][1] > 0  # wrong pair competes in the denominator
    assert grads[2][2] < 0  # a missing answer rewards escape
    assert grads[2][3] == 0  # no other legal outcome in an empty menu


def test_open_writer_preserves_external_denominator_and_credit_shares():
    a, b, _ = _offers()
    batch = pack([CHAIN, STAR, RING, ATOM])
    probs = {a: 0.4, b: 0.1}
    pair = _scores([log(probs[cut.question]) for cut in batch.cuts])
    joins = _scores([0.0] * len(batch.group))
    lp = open_logp(batch, pair, joins)
    torch.testing.assert_close(lp[:2].exp(), lp.new_tensor([0.3, 0.2]))
    assert torch.isneginf(lp[2:]).all()
    posterior = torch.autograd.grad(lp[0], pair)[0]
    expected = [
        (2 / 3 if cut.question == a else 1 / 3) if owner == 0 else 0
        for owner, cut in zip(batch.owner, batch.cuts, strict=True)
    ]
    torch.testing.assert_close(posterior, pair.new_tensor(expected))
    # One generator may assign no mass to the 1+3 emission at all.
    mask = torch.tensor([c.question == a for c in batch.cuts])
    unsupported = open_logp(batch, pair.masked_fill(mask, -torch.inf), joins)
    assert unsupported[0].item() == pytest.approx(log(0.1))
    assert torch.isneginf(unsupported[1:]).all()
    for grad in torch.autograd.grad(unsupported[0], (pair, joins)):
        assert torch.isfinite(grad).all()
    with pytest.raises(ValueError, match="exceed one"):
        open_logp(batch, torch.zeros_like(pair), joins)


def test_irreducible_empty_and_foreign_menus_keep_zero_exact_coverage():
    batch = pack([RING, ATOM, ([6, 8], [(0, 1, 2)])])
    assert not batch.cuts
    assert torch.isneginf(open_logp(batch, _scores([]), _scores([]))).all()
    _, b, _ = _offers()
    menu = bind(batch, [[b], [], []])
    escape = _scores([0.0] * 3)
    event = menu_loss(menu, _scores([0]), _scores([]), escape)
    assert not event.supported.any()
    assert torch.isneginf(event.exact_logp).all()
    torch.testing.assert_close(event.event_nll, escape.new_tensor([log(2), 0.0, 0.0]))
    torch.testing.assert_close(
        torch.autograd.grad(event.event_nll.sum(), escape)[0], escape.new_tensor([-0.5, 0.0, 0.0])
    )


def test_extreme_logits_do_not_turn_rare_drawings_into_missing_support():
    a, b, _ = _offers()
    menu = bind(pack([STAR]), [[a, b]])
    joins = _scores([0 if lab == menu.batch.cuts[0].answer else 1200 for lab in a.classes])
    pair = _scores([-900, 900])
    event = menu_loss(menu, pair, joins, _scores([0]))
    assert event.supported.item() and event.event_nll.item() == pytest.approx(3000)
    for grad in torch.autograd.grad(event.event_nll.sum(), (pair, joins)):
        assert torch.isfinite(grad).all()


def test_reject_invalid_graphs_menus_and_bad_axes():
    a, _, _ = _offers()
    batch = pack([CHAIN])
    for bad in ([], [([6, 6], [])], [([], [])], [([6], [(0, 1, 1)])]):
        with pytest.raises(ValueError):
            pack(bad)
    for rows in ([], [[], []], [[a, a]], [[replace(a, classes=(99,) * 3)]]):
        with pytest.raises(ValueError):
            bind(batch, rows)
    menu = bind(batch, [[a]])
    for p, j, e in [
        ([0, 0], [1, 2, 3], [0]),
        ([0], [1, 2], [0]),
        ([0], [1, 2, 3], []),
        ([torch.inf], [1, 2, 3], [0]),
        ([0], [1, torch.nan, 3], [0]),
    ]:
        with pytest.raises(ValueError):
            menu_loss(menu, _scores(p), _scores(j), _scores(e))


def test_query_offer_permutations_preserve_supervision_and_param_gradients():
    a, b, other = _offers()
    pair = _scores([0.8, 0.1, 0.4])
    x = _scores([0.4, 0.3, 0.7, 0.8, 0.1, 0.2, 0.9])
    outside = _scores([0.7, -0.6])

    def predict(reversed_order):
        order = [2, 1, 0] if reversed_order else [0, 1, 2]
        questions = tuple((a, b, other)[k] for k in order)
        products = [STAR, CHAIN] if reversed_order else [CHAIN, STAR]
        menu = bind(pack(products), [questions, questions])
        joins = torch.cat([x[:3] if c.question == a else x[3:] for c in menu.batch.cuts])
        logits = pair[order].repeat(2)
        e = menu_loss(menu, logits, joins, outside.flip(0) if reversed_order else outside)
        loss = e.event_nll.flip(0) if reversed_order else e.event_nll
        return loss, *torch.autograd.grad(loss.sum(), (pair, x, outside))

    for first, second in zip(predict(False), predict(True), strict=True):
        torch.testing.assert_close(first, second, atol=1e-13, rtol=1e-12)


def test_every_missed_cut_score_has_zero_gradient_and_no_false_hits():
    _, b, _ = _offers()
    batch = pack([STAR, CHAIN, ATOM])
    menu = bind(batch, [[b], [], []])
    assert not menu.batch.cuts
    x = _scores([])
    e = menu_loss(menu, _scores([0.2]), x, _scores([0.1, 0.2, 0.3]))
    assert torch.isneginf(e.exact_logp).all()
    assert torch.autograd.grad(e.event_nll.sum(), x)[0].numel() == 0
    # Even if an external writer can emit no pair for this batch, the loss
    # path must stay connected with zero derivative on unsupported scores.
    s = _scores([-torch.inf] * len(batch.cuts))
    a = _scores([0.0] * len(batch.group))
    lp = open_logp(batch, s, a)
    assert torch.isneginf(lp).all()
    for grad in torch.autograd.grad(lp.exp().sum(), (s, a)):
        assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("balanced", [False, True])
def test_pentane_drawings_conserve_mass_and_end_to_end_gradients(balanced):
    # CH4 + straight butane, CH4 + branched butane, or ethane + propane.
    # All valid joins are one of exactly three five-carbon trees.
    z = [6] * 5
    offers = [bridge(z, CHAIN[1]), bridge(z, STAR[1]), bridge(z, [(0, 1, 1), (2, 3, 1), (3, 4, 1)])]
    products = [(z, CHAIN[1] + [(3, 4, 1)]), (z, CHAIN[1] + [(1, 4, 1)]), (z, STAR[1] + [(0, 4, 1)])]
    batch = pack(products)
    assert torch.bincount(batch.owner).tolist() == [2, 3, 1]
    # The fourth emission is incompatible with all three answers.
    writer = _scores([-0.8, 0.7, 0.2, 0.1])
    endpoint = _scores([k / 6 for k in range(sum(len(q.pairs) for q in offers))])
    offsets = torch.split(endpoint, [len(q.pairs) for q in offers])
    route = [offers.index(c.question) for c in batch.cuts]
    lp = open_logp(
        batch, writer.log_softmax(0)[route], torch.cat([offsets[i] for i in route]), balanced=balanced
    )
    total = lp.exp().sum()
    torch.testing.assert_close(total, writer.softmax(0)[:3].sum())
    (d_endpoint,) = torch.autograd.grad(total, endpoint, retain_graph=True)
    torch.testing.assert_close(d_endpoint, torch.zeros_like(d_endpoint), atol=1e-13, rtol=0)
    # No registered pair in this small menu admits the straight product.
    closed = bind(pack([products[0]]), [[offers[1]]])
    assert not closed.supported.item()
    # Every compatible route receives posterior credit in the open model,
    # even though the first route's prior probability is lower.
    (d_writer,) = torch.autograd.grad(lp[0], writer)
    posterior = d_writer + writer.softmax(0)
    assert (posterior[[0, 2]] > 0).all()
    torch.testing.assert_close(posterior[[1, 3]], torch.zeros(2, dtype=torch.double), atol=1e-13, rtol=0)
