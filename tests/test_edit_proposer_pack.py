from types import SimpleNamespace

import numpy as np

from casmi.generate.switch import from_smiles
from scripts.editproposer.features import BASE_ATOM_FEATURES, graph_sites, pack_peaks, spectral_sites
from scripts.editproposer.held import matched_permutation
from scripts.editproposer.pack import sample_actions


def test_only_real_donors_are_deliberately_permuted():
    mass = np.array([100., 101., 500., 501., 300.])
    adduct = np.array([1, 1, 2, 2, -1])
    scans = np.array([1, 1, 1, 1, 0])
    formula = np.array(["first", "first", "second", "second", "absent"])
    np.testing.assert_array_equal(matched_permutation(mass, adduct, scans, np.zeros(5), formula), [1, 0, 3, 2, 4])


def test_action_subsampling_preserves_positive_aliases():
    positive = np.array([False, True, False, True, False, False, False, False])
    selected = sample_actions(positive, 4, np.random.default_rng(0))
    assert len(selected) == 4 and positive[selected].sum() == 2
    assert np.all(np.diff(selected) > 0)


def test_fragment_alignment_uses_pack_peaks_and_leaves_structural_channels_fixed():
    graph = from_smiles("CCC")
    atoms = np.zeros((3, 9))
    sites = graph_sites(graph, atoms)
    corpus = SimpleNamespace(
        mz=np.array([17.0385766, 50.]),
        intensity=np.array([100., 50.]),
        peak_off=np.array([0, 2]),
        adducts=SimpleNamespace(names=["[M+H]+"]),
        adduct_id=np.array([0]),
        precursor_mz=np.array([45.]),
        ce=np.array([[20.]]),
    )
    peaks = pack_peaks(corpus, [0], "C3H8")
    evidence = spectral_sites(sites, peaks)
    assert peaks.valid.sum() == 2
    np.testing.assert_array_equal(evidence[:, :BASE_ATOM_FEATURES], sites.atom[:, :BASE_ATOM_FEATURES])
    assert np.max(evidence[:, -2:]) > 0 and np.ptp(evidence[:, -2]) > 0


def test_audited_embargo_removes_only_the_negative_slots():
    from scripts.editproposer.embargo import without_actions

    valid = np.array([[True, True, True], [True, True, False]])
    positive = np.array([[True, False, False], [False, True, False]])
    removed, n = without_actions(valid, positive, [{"case": 0, "slot": 2}, {"case": 0, "slot": 2}])
    np.testing.assert_array_equal(removed, [[True, True, False], [True, True, False]])
    assert n == 1 and valid[0, 2]
