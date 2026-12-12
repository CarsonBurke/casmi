"""Reference comparison of the FIT-only confounding diagnostic to explicit score matrices."""

import numpy as np

from scripts.discovery import join_transfer_audit as audit


def test_transfer_formula_lookup_matches_dense_scores():
    bits = np.array([[63], [16], [59], [17], [7], [56]], np.uint8)
    groups = np.array([0, 1, 0, 1, 2, 3])
    other = np.array([[6], [52], [7], [101], [10], [23]], np.uint8)
    pairs = np.array([[0, 2, 0, 1], [2, 3, 2, 3], [4, 5, 4, 5]])
    report = audit.measure(bits, groups, pairs, other, block=2)
    assert report["identical"] == report["both_single"] == report["neither"]["n"] == 1
    assert report["formulas"] == 4 and report["singletons"] == 2

    def normalized(x):
        dense = np.unpackbits(x, axis=-1)
        return dense / np.linalg.norm(dense, axis=-1, keepdims=True)

    representatives = normalized(bits[[0, 1, 0, 1, 4, 5]])
    rows = pairs[:, :2]
    queries = 40 * representatives[rows]
    truth, distractors = normalized(bits[rows]), normalized(other[pairs[:, 2:]])
    margin = queries @ (truth - distractors).transpose(0, 2, 1)
    direct = margin.diagonal(axis1=1, axis2=2)
    transfer = (direct - margin[:, ::-1].diagonal(axis1=1, axis2=2)) / 2
    for cell, sel in (("all", slice(None)), ("neither", slice(1, 2))):
        for name, values in (("direct", direct[sel]), ("transfer", transfer[sel])):
            read = report[cell][name]
            assert read["win"] == (values > 0).sum() and read["tie"] == (values == 0).sum()
            np.testing.assert_allclose(read["loss"], np.logaddexp(0, -values).mean())
            np.testing.assert_allclose(read["rate"], ((values > 0) + 0.5 * (values == 0)).mean())
