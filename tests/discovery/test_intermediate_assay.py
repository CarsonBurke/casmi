import numpy as np

from scripts.discovery import intermediate_assay as assay


def test_budget():
    off = np.array([0, 4, 7])
    mz = np.array([50.0, 60.0, 90.0, 120.0, 50.001, 60.0, 120.0])
    mask = np.arange(7) == 0
    dot, norm = assay.match(0, 1, 90.0, 200.0, off, mz, np.ones(7), mask)
    np.testing.assert_allclose(dot, [1, 2**-0.5, 1])
    assert norm.tolist() == [2, 1, 1]


def test_family_and_mass_controls():
    q = np.array([[0, 1]])
    donor = np.array([2, 3, 4, 5, 6])
    off = np.array([0, 4, 5])
    fold = np.array([1, 1, 1, 2, 2, 2, 3])
    owner = np.arange(7)
    scan = owner.copy()
    anchor = np.array([100.0, 100, 100, 101, 100, 100, 100])
    parent = np.array([150.0, 150, 160, 160, 150, 160, 170])
    peaks = (np.arange(8), np.full(7, 70.0), np.ones(7), np.zeros(7, bool))
    values = assay.measure(q, q, donor, off, fold, owner, scan, anchor, parent, peaks)
    assert values[0, 6:10].tolist() == [1, 1, 4, 1]
    assert (values[0, :3] == 0).all()
