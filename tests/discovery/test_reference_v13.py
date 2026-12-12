from types import SimpleNamespace

import numpy as np

from scripts.discovery import reference_v13 as assay


def test_polarity_selection_preserves_all_witnesses_for_veto():
    q = SimpleNamespace(starts=np.array([0, 2, 3]), mode=np.array([-1, 1, 1]))
    index = SimpleNamespace(key=np.array([b"B", b"A", b"A"]), negative=np.array([True, False, True]))
    keys = np.array([[b"A", b"B"], [b"C", b"B"]])
    n = assay.join(keys, index, q)
    np.testing.assert_array_equal(n.owner, [0, 0, 1])
    np.testing.assert_array_equal(n.key, [0, 1, 1])
    np.testing.assert_array_equal(n.all_rows, [1, 2, 0, 0])
    np.testing.assert_array_equal(n.qi, [1, 0, 0])
    np.testing.assert_array_equal(n.ri, [1, 2, 0])
    np.testing.assert_array_equal(n.link, [0, 0, 1])


def test_product_and_uniform_have_exact_masses():
    base = np.log([[0.8, 0.2]])
    owner = np.array([0])
    col = np.array([1])
    for exponent, p in ((0.0, 1.0), (0.5, np.sqrt(0.2)), (1.0, 0.2)):
        score = assay.update(base, owner, col, np.log([24.0]), exponent)
        np.testing.assert_allclose(np.exp(score), [[0.8, 0.2 + p]])
