from types import SimpleNamespace

import numpy as np

from scripts.discovery import multiplex_alternatives as options
from scripts.discovery import multiplex_evidence as task


def test_strict_cardinality_and_population_matching():
    targets = np.array([[3], [1], [7]], np.uint64)
    controls = np.array([[7], [1], [3], [48]], np.uint64)
    a, b, dist, sim = options.match(targets, controls)
    assert a.tolist() == [0, 1, 2] and b.tolist() == [2, 1, 0]
    assert np.all(dist == 0) and np.all(sim == 1)
    a, b, _, _ = options.match(targets, controls[:1])
    assert a.tolist() == [2] and b.tolist() == [0]
    valid = options.legal(
        np.array([0, 1, 2, -1, 3]), dict(status=np.array([0, 1, 0]), atom_off=np.array([0, 4, 6, 140]))
    )
    assert valid.tolist() == [True, False, False, False, False]


def test_product_area_and_multiplicity_do_not_reward_repeated_matches():
    ions = np.zeros((2, 3, 16))
    ions[:, :, 0] = [100.0, 101.0, 111.0]
    ions[:, :, 2] = 111.0
    ions[:, :, 3] = [0.2, 0.3, 0.5]
    weights, good = task.products(ions)
    assert good.all()
    hits = np.zeros((3, 3, 3), bool)
    hits[0, 0, 0] = True
    hits[1, 1, 0] = True
    hits[2, :, 0] = True
    observed = task.pooled(hits, np.array([0, 2, 3]), weights)
    np.testing.assert_allclose(observed[:, :, 0], [[0.6, 0.5, 1, 0], [1, 1, 1, 1]])
    assert not observed[:, :, 1:].any()


def test_swaps_never_cross_formula_cardinality_or_acquisition():
    x = SimpleNamespace(
        formula=np.array([[1], [1], [1], [1], [1], [2]]),
        first=np.arange(6),
        width=np.array([1, 1, 1, 1, 2, 1]),
        ions=np.zeros((6, 1, 16)),
        components=np.array([1, 1, 2, 3, 4, 5]),
    )
    pairs = task.reciprocal(x, np.ones(6, bool))
    assert np.array_equal(np.sort(pairs.ravel()), np.arange(4))
    assert np.all(x.components[pairs[:, 0]] != x.components[pairs[:, 1]])
    x.ions[0, 0, 6] = 1
    assert len(task.reciprocal(x, np.ones(6, bool))) == 1
