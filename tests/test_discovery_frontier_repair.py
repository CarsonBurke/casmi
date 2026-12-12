"""Construction and grading of connected repair actions, using tiny graph arrays."""

import numpy as np
import pytest

from casmi.chem import ELEMENT_INDEX
from scripts.discovery.frontier_attach import expand_graph, grade, proposals
from scripts.discovery.frontier_ions import compare, rooted
from scripts.discovery.frontier_repair import Start, aggregate, drawing, judge, propose


def arrays(elements, edges, *, aromatic=False, ring=False, order=1):
    a = np.zeros((len(elements), 9), dtype=np.int8)
    a[:, 0] = [ELEMENT_INDEX[e] for e in elements]
    a[:, 4] = aromatic
    a[:, 2] = [dict(C=4, N=3, O=2)[e] for e in elements]
    f = np.zeros((len(edges), 3), dtype=np.int8)
    f[:, 0] = order
    f[:, 2] = ring
    for u, v in edges:
        a[u, 2] -= order
        a[v, 2] -= order
    return a, np.array(edges, dtype=np.uint8), f


def graph(*args, **kwargs):
    return drawing(*arrays(*args, **kwargs))


def policy(*graphs):
    return propose(
        [Start(str(i), i + 1, str(i)) for i in range(len(graphs))],
        dict(zip(map(str, range(len(graphs))), graphs, strict=True)),
    )


def test_relocation_is_invariant_to_numbering():
    chain = graph("CCCC", [(0, 1), (1, 2), (2, 3)])
    branch = graph("CCCC", [(0, 1), (0, 2), (0, 3)])
    other = graph("CCCC", [(3, 0), (1, 3), (2, 3)])
    got, changes = judge(policy(chain), branch)
    assert got["same_single"] and got["core75"] and got["eight75"]
    assert (got, changes) == judge(policy(chain), other)
    assert got["branches"] == 3 + 4 + 3
    assert got["start_formula"]


def test_crossover_and_controlled_shared_labels():
    # Ethanol can be assembled from ethane and water fragments, neither parent has oxygen and two carbons.
    a = graph("CCC", [(0, 1), (1, 2)])
    b = graph("CO", [(0, 1)])
    target = graph("CCO", [(0, 1), (1, 2)])
    left, _ = judge(policy(a), target)
    got, changes = judge(policy(a, b), target)
    assert not left["both"] and left["core50"] and not left["core75"]
    assert got["both"] and not got["same"] and not got["start_formula"]
    assert aggregate([("a", got, changes)], {c: {"a"} for c in changes})["shared"] == 0
    assert aggregate([("a", got, changes)], {c: {"b"} for c in changes})["shared"] == 1


def test_ring_separator_and_aromatic_relaxation():
    ring = graph("CCCC", [(0, 1), (1, 2), (2, 3), (3, 0)], ring=True)
    assert len(ring.cuts) == 6
    assert all(cut.order == 11 for cut in ring.cuts)
    target = graph("CCCN", [(0, 1), (1, 2), (2, 3), (3, 0)], ring=True)
    got, _ = judge(policy(ring), target)
    assert got["core75"] and not got["same"]
    aromatic = graph("CCCC", [(0, 1), (1, 2), (2, 3), (3, 0)], aromatic=True, ring=True, order=4)
    assert all(not cut.x for cut in aromatic.cuts)
    relaxed, _ = judge(policy(aromatic), target)
    assert not relaxed["core50"] and relaxed["skeleton75"]


def test_no_silent_mix_of_components():
    with pytest.raises(ValueError, match="disconnected"):
        graph("CCCC", [(0, 1), (2, 3)])


def test_blind_attachment_deduplicates_symmetric_actions_and_parents():
    chain = expand_graph(arrays("CCCC", [(0, 1), (1, 2), (2, 3)]))
    branch = expand_graph(arrays("CCCC", [(0, 1), (0, 2), (0, 3)]))
    assert chain.attempts == 7
    ranked, short = proposals([Start("key", 1, "chain"), Start("key", 4, "chain")], {"chain": chain})
    assert list(ranked) == [branch.original] and short == {branch.original}
    assert ranked[branch.original] == (12, 1, 2, -1)
    assert grade(ranked, short, branch.original)["support_local_24"] == 1
    assert proposals([Start("x", 1, "a"), Start("y", 1, "b")], {"a": chain, "b": branch}) == ({}, set())


def test_slot_probabilities_tie_only_inside_the_ranked_block():
    scores = {i: (12 if i < 12 else 6, 1, 2, -1) for i in range(60)}
    got = grade(scores, set(), 42)
    assert got["support_local_24"] == 12 / 48 and got["uniform_24"] == 24 / 60
    assert got["support_128"] == 1 and not any(grade(scores, set(), 111).values())


def test_blind_endpoint_reach_matches_independent_decomposition():
    starts = ["CCCO", "COCC", "CCOC", "CCCN", "CCCCO", "NCOCC"]
    examples = [arrays(s, [(i, i + 1) for i in range(len(s) - 1)]) for s in starts]
    graphs = [drawing(*a) for a in examples]
    expansions = [expand_graph(a) for a in examples]
    for i, old in enumerate(expansions):
        for j, new in enumerate(expansions):
            if old.original != new.original:
                assert judge(policy(graphs[i]), graphs[j])[0]["same_single"] == (new.original in old.actions)


def test_rooted_witness_requires_only_one_moving_endpoint():
    a = arrays("CCCN", [(0, 1), (1, 2), (2, 3)])
    b = arrays("CCCN", [(0, 1), (1, 2), (1, 3)])
    c = arrays("CCCC", [(0, 1), (1, 2), (1, 3)])
    d = arrays("CNCC", [(3, 2), (0, 2), (2, 1)])
    assert rooted(a) & rooted(b)
    assert not rooted(a) & rooted(c)
    assert rooted(b) == rooted(d)
    assert expand_graph(b).original in expand_graph(a).actions


def test_fragment_path_support_and_counts_are_distinct():
    formulas = np.array([[1, 2], [2, 3], [3, 4]])
    a = np.zeros((3, 10))
    a[0, 1] = a[1, 2] = a[2, 3] = 1
    b = a.copy()
    b[0, 1] += 1
    b[2, 3] = 0
    b[2, 4] = 1
    counts = compare((formulas, a, 0), (formulas, b, 0))
    assert counts["set1"] == 1 and counts["multi1"] == 0
    assert counts["set2"] == 0 and counts["set3"] == 1 and counts["teacher"] == 0
    assert "set3" not in compare((formulas, a, 0), (formulas, a, 1))
