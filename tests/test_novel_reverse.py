import numpy as np
import pytest
from rdkit import Chem

from casmi.inverse import novel_reverse as reverse
from casmi.structure.graph import drawn_graph
from scripts.discovery.rel_completion_raw_edits import inputs

law = reverse.law


def graph(s):
    return inputs(drawn_graph(Chem.MolFromSmiles(s)))


@pytest.mark.parametrize(
    ("s", "t"),
    [("CCC", "CC(C)O"), ("CCO", "CC=O"), ("CCCO", "C1CCO1"), ("CCCCC", "CCCC"), ("c1ccncc1", "c1ccccc1")],
)
def test_sparse_reverse_matches_full_and_forward(s, t):
    x, y = graph(s), graph(t)
    keys = np.asarray([law.digest(law.code(*x))], np.uint64)
    sid = np.array([18], np.int32)
    keep = reverse.permitted(reverse._formula(y[0])[None], reverse._formula(x[0])[None])[0]
    raw, hits, _, _ = reverse.routes(y, law.ALL, keys, sid, -1)
    short, pairs, _, _ = reverse.routes(y, law.ALL[keep], keys, sid, -1)
    assert len(pairs) > 0 and [(i, r) for i, r, _ in hits] == [(i, r) for i, r, _ in pairs]
    assert len(short) < len(raw)
    for i, k, j in pairs:
        move = (k, *reverse.certify(x, k, short[j], law.code(*y)))
        assert i == 18 and move[1] >= 0
        np.testing.assert_array_equal(law.code(*law.materialize(*x, move)), law.code(*y))
        assert reverse.certify(y, k, short[j], law.code(*y)) == (-1, -1, -1)
    assert not reverse.routes(y, law.ALL[keep], keys, sid, 18)[1]


def test_repeated_keys_preserve_physical_alternatives():
    x, y = graph("CC"), graph("CCC")
    keys = np.full(2, law.digest(law.code(*x)), np.uint64)
    _, hits, _, _ = reverse.routes(y, law.ALL, keys, np.array([1, 2], np.int32), -1)
    assert len(hits) == 4
    assert {i for i, _, _ in hits} == {1, 2}
    assert {law.RULES[k, 0] for _, k, _ in hits} == {law.ADD, law.INSERT}
