import numpy as np

from scripts.discovery.writer_frontier import interventions, oracle


def test_competition_and_empty_sources():
    z = np.full((3, 384), -np.inf)
    z[0, [0, 128, 129, 256]] = [4.0, 2.0, 1.0, 3.0]
    z[1, 128] = 5.0
    x = interventions(z)
    assert np.isclose(np.exp(x["equal"][0, 128:]).sum(), np.exp(4))
    assert np.array_equal(x["equal"][1:], z[1:])
    assert x["2"][0].argmax() == 256
    target = np.zeros(z.shape, bool)
    target[0, 129] = True
    assert oracle(z, target, False)[0].argmax() == 256
    assert oracle(z, target, True)[0].argmax() == 128
    assert np.isneginf(oracle(z, target, True)[1:]).all()
