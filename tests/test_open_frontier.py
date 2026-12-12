"""Synthetic graph support and score comparisons. No rendering or molecule parsing."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

from casmi.specworld.bond_frontier import BondFrontierState
from casmi.specworld.open_frontier import Drawing, decode, distance_counts


def _scores(n, edges, gap=10.0):
    out = np.zeros((n, n, 4))
    out[..., 0] = gap
    for i, j, d in edges:
        out[i, j, 0] = out[j, i, 0] = 0
        out[i, j, d] = out[j, i, d] = gap
    return out


@pytest.mark.slow(reason="the initial call may compile the existing greedy frontier and bound kernels")
def test_correct_pair_modes_can_still_trigger_an_absent_edge_in_greedy_frontier():
    state = BondFrontierState.from_formula("C4H11NOS")
    assert state.atoms.tolist() == [6, 6, 6, 6, 7, 8, 16]
    wanted = [(0, 4, 1), (1, 4, 1), (1, 5, 1), (2, 5, 1), (2, 6, 1), (3, 6, 1)]
    score = np.empty((7, 7, 4))
    score[:] = [0.997, 0.001, 0.001, 0.001]
    score[:4, :4] = [0.64, 0.35, 0.005, 0.005]
    for i, j, _ in wanted:
        score[i, j] = score[j, i] = [0.35, 0.64, 0.005, 0.005]
    np.testing.assert_array_equal(score.argmax(-1), _scores(7, wanted).argmax(-1))
    assert 1 - 0.65**6 > 1 - 0.36**2 * 0.999**2
    logits = np.log(score)
    assert state.advance_k(logits, k_steps=1) == 1
    assert np.triu(state.bonds[:4, :4], 1).sum() == 1
    # No generated link was supplied to the whole-inventory decoder.
    out = decode(state.atoms, 11, logits, local_charges=(0,), limit=1)
    assert sorted(out.drawings[0].edges) == wanted
    assert out.drawings[0].score == 0 and out.remaining_upper < 0


def test_neutral_bootstrap_cannot_admit_a_fixed_charge_cation():
    with pytest.raises(ValueError):
        BondFrontierState.from_formula("C4H12N")
    # The lower-level legacy state *does* accept an explicit total charge.
    assert BondFrontierState.from_formula("C4H12N", q_target=1).q_target == 1
    atoms = [6] * 4 + [7]
    edges = [(i, 4, 1) for i in range(4)]
    scores = _scores(5, edges)
    assert not decode(atoms, 12, scores).drawings
    out = decode(atoms, 12, scores, net_charges=(-1, 0, 1), limit=1).drawings[0]
    assert sorted(out.edges) == edges
    assert out.charges == (0, 0, 0, 0, 1) and out.hydrogen == (3, 3, 3, 3, 0)


def test_charge_conditioned_on_topology_can_reverse_initial_neutral_preference():
    z = [6, 7, 8, 8]
    edges = [(0, 1, 1), (1, 2, 2), (1, 3, 1)]
    atom = np.zeros((4, 5))
    atom[:, 2] = 0.1
    original = BondFrontierState.from_formula("CH3NO2", charge_logits=atom)
    assert not original.charges.any() and original.valences[1] == 3
    original.step(0, 1, 1)
    original.step(1, 2, 2)
    assert not original.legal_mask()[1, 3, 1]
    out = decode(z, 3, _scores(4, edges), charge_logits=atom, limit=1).drawings[0]
    assert sorted(out.edges) == edges and out.charges == (0, 1, 0, -1)
    assert out.hydrogen == (3, 0, 0, 0) and out.score == pytest.approx(-0.2)


def test_disconnected_graph_is_an_explicit_opt_in():
    with pytest.raises(ValueError):
        BondFrontierState.from_formula("C2H8")
    scores = _scores(2, [])
    assert not decode([6, 6], 8, scores).drawings
    molecule = decode([6, 6], 8, scores, components=(1, 2)).drawings[0]
    assert not molecule.edges and molecule.hydrogen == (4, 4)


def _canonical(n, edges):
    """Independent edge-code minimum over the 24 carbon permutations."""
    return min(
        tuple(sorted((min(order[i], order[j]), max(order[i], order[j]), d) for i, j, d in edges))
        for order in permutations(range(n))
    )


def _four_carbon_oracle(scores, hydrogen):
    # All 4^6 order patterns, then check valence and connectivity literally.
    ends = list(combinations(range(4), 2))
    optimum = {}
    for orders in product(range(4), repeat=6):
        if sum(orders) != 4:
            continue
        edges = [(*p, d) for p, d in zip(ends, orders, strict=True) if d]
        touched = {0}
        for _ in range(3):
            for i, j, _ in edges:
                if i in touched or j in touched:
                    touched.update((i, j))
        if len(touched) != 4:
            continue
        h = [4 - sum(d for i, j, d in edges if k in (i, j)) for k in range(4)]
        if min(h) < 0:
            continue
        s = sum(scores[i, j, d] - scores[i, j].max() for (i, j), d in zip(ends, orders, strict=True))
        s += sum(hydrogen[i, x] - hydrogen[i].max() for i, x in enumerate(h))
        key = _canonical(4, edges)
        optimum[key] = max(s, optimum.get(key, -np.inf))
    return sorted(optimum.items(), key=lambda item: -item[1])


def test_exact_ranking_and_truncation_bounds_against_all_kekule_orders():
    rng = np.random.default_rng(28)
    scores = rng.normal(size=(4, 4, 4))
    scores += scores.transpose(1, 0, 2).copy()
    hydrogen = rng.normal(size=(4, 5))
    expected = _four_carbon_oracle(scores, hydrogen)
    assert len(expected) == 5

    def run(**kw):
        return decode([6] * 4, 8, scores, hydrogen_logits=hydrogen, local_charges=(0,), **kw)

    full = run()
    assert full.remaining_upper == -np.inf and len(full.drawings) == 5
    for graph, (key, score) in zip(full.drawings, expected, strict=True):
        assert _canonical(4, graph.edges) == key
        assert graph.score == pytest.approx(score)
    for cap in (1, 7, 25, 50):
        partial = run(max_nodes=cap)
        k = len(partial.drawings)
        assert partial.expanded <= cap and partial.drawings == full.drawings[:k]
        if k < len(expected):
            assert partial.remaining_upper >= expected[k][1] - 1e-12
    order = [3, 1, 0, 2]
    moved = decode([6] * 4, 8, scores[order][:, order], hydrogen_logits=hydrogen[order], local_charges=(0,))
    assert [g.key() for g in moved.drawings] == [g.key() for g in full.drawings]
    np.testing.assert_allclose([g.score for g in moved.drawings], [s for _, s in expected])


@pytest.mark.parametrize(("n", "isomers"), [(4, 2), (5, 3), (6, 5)])
def test_inventory_trees_and_ambiguity_of_marginal_scores(n, isomers):
    out = decode([6] * n, 2 * n + 2, np.zeros((n, n, 4)), local_charges=(0,), max_nodes=100000)
    assert out.remaining_upper == -np.inf
    assert len(out.drawings) == isomers
    if n == 6:
        # Two methylpentanes have identical H histograms and the same single
        # bond probability on every pair after a uniform slot permutation.
        two = [g for g in out.drawings if sorted(g.hydrogen) == [1, 2, 2, 3, 3, 3]]
        assert len(two) == 2 and two[0].key() != two[1].key()
        for graph in two:
            counts = np.zeros((6, 6))
            for order in permutations(range(n)):
                for i, j, d in graph.edges:
                    counts[order[i], order[j]] += d
                    counts[order[j], order[i]] += d
            np.testing.assert_array_equal(counts[np.triu_indices(6, 1)], np.full(15, 240))


def test_graph_backend_accepts_scores_beyond_the_default_neural_embedding_limit():
    n = 98
    edges = [(i, i + 1, 1) for i in range(n - 1)]
    result = decode([6] * n, 2 * n + 2, _scores(n, edges), local_charges=(0,), limit=1, max_nodes=210)
    assert sorted(result.drawings[0].edges) == edges and result.expanded <= 210


def test_malformed_or_unbounded_inputs_fail_before_search():
    scores = _scores(2, [])
    with pytest.raises(ValueError):
        decode([], 0, scores)
    with pytest.raises(ValueError):
        decode([6, 6], -1, scores)
    for kw in (
        dict(net_charges=(5,)),
        dict(components=(0,)),
        dict(local_charges=()),
        dict(max_nodes=0),
        dict(charge_logits=np.ones((2, 3))),
    ):
        with pytest.raises(ValueError):
            decode([6, 6], 6, scores, **kw)
    scores[0, 1, 0] = 2.0
    with pytest.raises(ValueError):
        decode([6, 6], 6, scores)
    scores[:] = np.nan
    with pytest.raises(ValueError):
        decode([6, 6], 6, scores)


def test_joint_endpoint_observation_changes_topology_with_equal_atom_and_pair_marginals():
    def resolve(a, b):
        penalty = np.zeros((5, 5))
        penalty[4, :] = penalty[:, 4] = -5.0
        penalty[3, 3] = -4.0
        penalty[a, b] = penalty[b, a] = -1.0
        out = decode([6] * 6, 14, np.zeros((6, 6, 4)), local_charges=(0,), degree_pair_scores=penalty)
        assert len(out.drawings) == 5 and out.remaining_upper == -np.inf
        best = out.drawings[0]
        assert best.score > out.drawings[1].score
        assert sorted(best.hydrogen) == [1, 2, 2, 3, 3, 3]
        return best

    left, right = resolve(1, 2), resolve(2, 2)
    assert left.key() != right.key()
    assert (left.score, right.score) == (-1, 0)


@pytest.mark.parametrize("n,h", [(4, 8), (5, 8), (6, 14)])
def test_identical_slot_pruning_preserves_distinct_outputs(n, h):
    scores = np.zeros((n, n, 4))
    kwargs = dict(local_charges=(0,), limit=1024, max_nodes=100000)
    direct = decode([6] * n, h, scores, quotient=False, **kwargs)
    reduced = decode([6] * n, h, scores, quotient=True, **kwargs)
    assert direct.remaining_upper == reduced.remaining_upper == -np.inf
    assert {g.key() for g in direct.drawings} == {g.key() for g in reduced.drawings}
    if n == 6:
        assert reduced.expanded * 4 < direct.expanded


def test_quotient_does_not_merge_slot_specific_hydrogen_evidence():
    scores = np.zeros((4, 4, 4))
    hydrogen = np.zeros((4, 5))
    hydrogen[-1, 1] = 0.5
    args = dict(local_charges=(0,), hydrogen_logits=hydrogen)
    assert decode([6] * 4, 10, scores, **args) == decode([6] * 4, 10, scores, quotient=False, **args)


@pytest.mark.parametrize("penalty", [np.zeros((4, 4)), np.ones((5, 5)), np.triu(-np.ones((5, 5)))])
def test_positive_or_malformed_potential_cannot_invalidate_bounds(penalty):
    with pytest.raises(ValueError, match="nonpositive"):
        decode([6] * 4, 8, _scores(4, []), degree_pair_scores=penalty)


def _tree(n, links):
    edges = tuple((*sorted(pair), 1) for pair in links)
    h = tuple(4 - sum(k in (i, j) for i, j, _ in edges) for k in range(n))
    return Drawing((6,) * n, edges, (0,) * n, h, 0.0)


def test_distance_supervision_distinguishes_an_adjacency_collision():
    chain = [(i, i + 1) for i in range(6)]
    left = _tree(8, chain + [(2, 7)])
    right = _tree(8, chain + [(3, 7)])
    assert left.key() != right.key()
    np.testing.assert_array_equal(distance_counts(left, 1), distance_counts(right, 1))
    assert not np.array_equal(distance_counts(left, 7), distance_counts(right, 7))
    for graph in (left, right):
        observed = distance_counts(graph, 7)
        assert observed.sum() == 28
        out = decode(
            [6] * 8, 18, np.zeros((8, 8, 4)), local_charges=(0,), limit=32, expected_distance_counts=observed
        )
        assert out.remaining_upper == -np.inf and len(out.drawings) == 18
        assert out.drawings[0].key() == graph.key()
        assert out.drawings[0].score == 0 and out.drawings[1].score < 0


def test_distance_target_and_its_ceiling_on_all_exhausted_ten_carbon_trees():
    out = decode([6] * 10, 22, np.zeros((10, 10, 4)), local_charges=(0,), limit=100, max_nodes=100000)
    assert out.remaining_upper == -np.inf and len(out.drawings) == 75
    signatures = [set() for _ in range(4)]
    for graph in out.drawings:
        expected = distance_counts(graph, 9)
        # Floyd-Warshall gives an independent check of every count and degree bin.
        d = np.full((10, 10), 10)
        np.fill_diagonal(d, 0)
        for u, v, _ in graph.edges:
            d[u, v] = d[v, u] = 1
        for j in range(10):
            d = np.minimum(d, d[:, j, None] + d[None, j, :])
        actual = np.zeros_like(expected)
        for i, j in combinations(range(10), 2):
            a, b = sorted((4 - graph.hydrogen[i], 4 - graph.hydrogen[j]))
            actual[d[i, j] - 1, a, b] += 1
        np.testing.assert_array_equal(expected, actual)
        for depth, group in zip((0, 1, 2, 9), signatures, strict=True):
            group.add((tuple(sorted(graph.hydrogen)), actual[:depth].tobytes()))
    assert list(map(len, signatures)) == [10, 49, 73, 75]


def test_all_distances_still_lose_joint_information_in_rings():
    prism = _tree(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)])
    biclique = _tree(6, list(product(range(3), range(3, 6))))
    assert prism.key() != biclique.key()
    count = distance_counts(prism, 5)
    np.testing.assert_array_equal(count, distance_counts(biclique, 5))
    np.testing.assert_array_equal(count[:, 3, 3], [9, 6, 0, 0, 0])


def test_invalid_predicted_distance_counts_rejected():
    for bad in (np.zeros((1, 4, 4)), np.ones((2, 7, 7)), np.zeros((0, 7, 7)), np.full((2, 7, 7), -1.0)):
        with pytest.raises(ValueError, match="distance counts"):
            decode([6] * 4, 10, _scores(4, []), expected_distance_counts=bad)
