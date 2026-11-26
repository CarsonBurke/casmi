import numpy as np

from scripts.frag_physics.probe import Ion, abundance, shared_ions, swap_weights


def test_shared_ions_requires_charge_identity_and_does_not_duplicate_mass():
    mz = np.array([100., 100.0002, 200., 300.])
    both = {(0, b"same"): Ion(.25, .5, .0002), (1, b"same"): Ion(.25, .5, .0001),
            (2, b"next"): Ion(.75, 1., .0001)}
    truth = both | {(3, b"nominal-mass-alias"): Ion(.25, .4, .0001)}
    rival = both | {(3, b"other-composition"): Ion(.25, .4, .0001)}
    common = shared_ions({"truth": truth, "rival": rival}, mz)
    assert common == {b"same": 1, b"next": 2}
    shape, budget, _ = abundance(truth, common, np.ones(4) / 4)
    assert np.isclose(budget, 0.)
    assert np.isclose(shape, np.log(.25 * .75) / 2)


def test_scan_intensity_swap_preserves_target_support_and_weight():
    features = {b"a": 0, b"b": 1}
    target, other = np.array([.6, .3, .1]), np.array([.1, .7, .2])
    mz = np.array([50., 100., 250.])
    x, ions, mass = swap_weights(features, features, target, other, mz, mz)
    assert ions == features
    assert np.isclose(mass, .9)
    assert np.isclose(x.sum(), 1)
    assert x[2] == target[2]
    assert x[0] < x[1]
    assert swap_weights(features, features, target, target, mz, mz) is None
