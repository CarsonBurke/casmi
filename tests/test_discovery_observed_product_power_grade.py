import numpy as np
import pytest

from scripts.discovery import observed_product_power_grade as audit


def test_scope_pairs_and_formula_partition():
    with pytest.raises(ValueError, match="unauthorized"):
        audit.assess(None, None, None, "test")
    pairs = audit.comparisons()
    assert len(pairs) == len(set(frozenset(pair) for pair in pairs)) == 18
    assert ("products.assisted", "products.erased") in pairs
    labels = np.array([1, 2, 2, 3])
    rows = dict(cross=dict(match=np.array([True, True, True, False])))
    losses = {k: (np.zeros(4), np.zeros(4)) for k in audit.issue.MODELS}
    losses["assisted"] = (np.array([1, 2, 0, 77]), np.array([0, 0, 6, 80]))
    data = audit.components(labels, rows, losses)
    for k, expected in (("within", 1), ("formula", 2), ("total", 3)):
        assert data[f"assisted - erased {k}"]["delta"] == expected
