from types import SimpleNamespace

import numpy as np

from scripts.physics.matched_panel import pair_scans


def test_scans_prefer_known_energy_and_reject_copies_and_wrong_adducts():
    spec = SimpleNamespace(
        kept=np.ones(7, bool),
        charge=np.ones(7, int),
        off=np.arange(8) * 6,
        ce=np.array([[np.nan], [20.0], [np.nan], [20.0], [21.0], [20.0], [20.0]]),
        lib_id=np.zeros(7, int),
        domain_id=np.zeros(7, int),
        adduct_id=np.array([0, 0, 0, 0, 0, 1, 0]),
        precursor_mz=np.array([100, 100, 100, 100, 100, 100, 101]),
    )
    scans = [((1, 20, "A"), [0, 1]), ((2, 30, "B"), [2, 3, 4, 5, 6])]
    copy = np.array([0, 1, 2, 1, 4, 5, 6])
    assert pair_scans(scans, spec, copy) == [(1, 2, 20, 30, "A", "B", 1, 4, 1, 1.0)]


def test_scans_reject_identical_metric_labels():
    spec = SimpleNamespace(
        kept=np.ones(2, bool),
        charge=np.ones(2, int),
        off=np.arange(3) * 6,
        ce=np.full((2, 1), np.nan),
        lib_id=np.zeros(2, int),
        domain_id=np.zeros(2, int),
        adduct_id=np.zeros(2, int),
        precursor_mz=np.full(2, 100.0),
    )
    assert pair_scans([((1, 20, "A"), [0]), ((2, 30, "A"), [1])], spec, [0, 1]) == []
