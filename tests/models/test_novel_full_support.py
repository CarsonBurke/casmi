import numpy as np
from rdkit import Chem

from casmi.inverse import novel_full_support as full
from casmi.structure.graph import drawn_graph


def test_one_to_one_formula_balance_and_empty_stratum():
    formula = np.array([1, 1, 1, 2, 3, 3, 4, 4, 4, 4])
    indexed = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0], bool)
    pairs = full.matched(formula, indexed)
    assert pairs.shape == (2, 2)
    assert len(np.unique(pairs)) == 4
    assert indexed[pairs[:, 1]].all() and not indexed[pairs[:, 0]].any()
    np.testing.assert_array_equal(formula[pairs[:, 0]], formula[pairs[:, 1]])


def test_digest_fanout_preserves_repeated_actions_and_multiple_owners():
    key = np.array([9, 2, 9, 5, 9, 8], np.uint64)
    q, sid, k = full.expand(
        [2, 4], np.array([21, 7]), key, np.unique(key), np.array([10, 42, 29]), np.array([3, 3, 0])
    )
    assert list(zip(q, sid, k, strict=True)) == [
        (21, 10, 0),
        (7, 10, 2),
        (7, 10, 4),
        (21, 42, 0),
        (7, 42, 2),
        (7, 42, 4),
        (21, 29, 1),
    ]


def test_verifies_every_symmetric_route_and_detects_false_address():
    items = [drawn_graph(Chem.MolFromSmiles(s)) for s in ("CC", "CCC", "CCO")]
    fields = list(zip(*items, strict=True))
    atom, bond, feat = map(np.concatenate, fields)
    ao, bo = (np.r_[0, np.cumsum(list(map(len, group)))] for group in fields[:2])
    native = (ao, atom, bo, bond, feat)
    rows = np.arange(len(items))
    _, data, refused = full.enumerate_keys(np.array([1]), rows, *native)
    target = full.products.native(0, *native)
    key = full.law.digest(full.law.code(*target))
    actions = data[data[:, 0] == key, 1]
    assert len(actions) == 3 and refused == 0
    q = np.ones(3, np.int64)
    good = full.verify(q, np.zeros_like(q), actions, rows, *native)
    assert (good[:, 3] >= 0).all() and len(np.unique(good, axis=0)) == 2
    bad = full.verify(q, np.full_like(q, 2), actions, rows, *native)
    assert (bad[:, 3] < 0).all()
